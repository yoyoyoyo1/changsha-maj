"""Gen 5.1 端到端元认知自适应搜索标定器（零污染冻结微调 + 三方对照验证 + 16 头 ONNX 导出）。

核心流程（A100/L4 约 15–25 分钟）：
1. 加载定型的 Gen 5.0 `best_ppo.pt`（含 Actor 与 OracleCriticV5），冻结全部主干权重；
2. 零选择偏差采标（默认 4,000 局）：
   - 在每个非强制快照局面上，用 `determinizeFromView(..., handEstimate)`（严格无透视 16 信念引导公开假设世界 + 神经网对手推演 + CVaR 尾风险融合）精确复刻线上 `decideWithDifficulty` + `runMonteCarloSearch` 选出 `a_search`；
   - 在完全独立的当局**真实暗牌世界**上用 1 圈分支 + `OracleCriticV5` 计算无偏真实收益差 `y_gain = Q_oracle(a_search) - Q_oracle(a_fast)`；
   - 未改选（`a_search == a_fast`）记 `y_gain = 0, y_flip = 0`，教模型自动关掉白花时间的无效搜索；
   - 改错（`y_gain < 0`）直接给负标签，教模型在“搜索帮倒忙”的局面果断关搜索信直觉！
3. 仅训练 35 KB 的 `search_meta` 元认知头（叠加 6× 花色置换校验），验证自适应开关 vs 全关搜索 vs 全开搜索的收益与触发率；
4. 导出完整 16 项输出的 Gen 5.1 ONNX，并调用本地 Node `pureOnnx.ts` 实跑对齐验证。
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import sys
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset import ACTION_IDS
from env_client import MultiProcessVecEnv
from gen5_export import INPUTS_V5, verify_pure_onnx_node
from gen5_model import (
    Gen5Flagship,
    OracleCriticV5,
    V5_CHANNELS,
    V5_SEQ_DIM,
    V5_SEQ_LEN,
    logit_excess_penalty,
    permute_suit_batch,
)
from gen5_train import forward_any_policy, load_compat_model, paired_mirror_eval
from gen51_model import ExportGen51, Gen51Flagship, OUTPUTS_V51, metacog_loss_v51
from ppo_train import masked_log_probs, save_atomic

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPP_ONNX = ROOT / 'models' / 'gen4' / 'Model_PPO.onnx.part1'
FALLBACK_OPP_ONNX = ROOT / 'models' / 'gen2.4' / 'Model_PPO.onnx'


def _resolve_onnx_path(path: Path) -> Path:
    """支持目录、单文件 .onnx 或分片 .onnx.part1 自动解析。"""
    p = Path(path)
    if p.is_dir():
        for name in ('Model_PPO.onnx', 'Model_PPO.onnx.part1', 'Model_V2_SL.onnx', 'Model_Weak.onnx'):
            cand = p / name
            if cand.is_file():
                return cand
    if not p.is_file() and not p.name.endswith('.part1'):
        part1 = Path(f'{p}.part1')
        if part1.is_file():
            return part1
    return p


def _read_onnx_bytes(onnx_path: Path) -> bytes:
    """读取单文件 ONNX 或按 .part1/.part2/... 拼接分片 ONNX 权重。"""
    s = str(onnx_path)
    if not s.endswith('.part1'):
        return onnx_path.read_bytes()
    prefix = s[:-len('part1')]
    chunks = []
    idx = 1
    while True:
        part = Path(f'{prefix}part{idx}')
        if not part.is_file():
            break
        chunks.append(part.read_bytes())
        idx += 1
    if not chunks:
        raise FileNotFoundError(f'找不到 ONNX 分片文件: {onnx_path}')
    return b''.join(chunks)


class OnnxOppPolicy:
    """ONNX 推演对手（兼容单文件与 .part1 分片 ONNX，支持 Gen 4.1 / Gen 2.5 / Gen 2.4）。"""

    def __init__(self, onnx_path: Path, threads: int = 0):
        import onnxruntime as ort

        self.onnx_path = _resolve_onnx_path(Path(onnx_path))
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f'找不到 MC 神经推演对手模型: {self.onnx_path}')
        meta_path = self.onnx_path.with_name('model.json')
        meta = json.loads(meta_path.read_text(encoding='utf8')) if meta_path.is_file() else {}
        self.channels = int(meta.get('channels', 108))
        self.tier = str(meta.get('arch') or meta.get('tier') or self.onnx_path.parent.name)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads if threads > 0 else max(4, min(8, os.cpu_count() or 4))
        avail = ort.get_available_providers()
        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if 'CUDAExecutionProvider' in avail
            else ['CPUExecutionProvider']
        )
        raw = _read_onnx_bytes(self.onnx_path)
        self.session = ort.InferenceSession(raw, sess_options=opts, providers=providers)
        self.provider = self.session.get_providers()[0]

    def choose_actions(
        self,
        features: np.ndarray,
        masks: np.ndarray,
        events: np.ndarray | None = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        n = len(features)
        if n == 0:
            return np.zeros((0,), dtype=np.int32)
        out = np.empty((n,), dtype=np.int32)
        for s0 in range(0, n, batch_size):
            sl = slice(s0, min(n, s0 + batch_size))
            x = np.ascontiguousarray(features[sl, :self.channels, :], dtype=np.float32)
            m = np.ascontiguousarray(masks[sl], dtype=np.float32)
            logits = self.session.run(['logits'], {'features': x, 'legal_action_mask': m})[0]
            logits = np.where(m > 0.5, logits, -1e9)
            out[sl] = logits.argmax(axis=1).astype(np.int32)
        return out


class TorchOppPolicy:
    """GPU 原生 PyTorch 推演对手（直接加载 Gen 4.1 / V4 / Gen 5 .pt，BF16 大批推理极快且不胀训练包）。"""

    def __init__(self, pt_path: Path, device: torch.device):
        self.onnx_path = Path(pt_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f'找不到 PyTorch 推演对手权重: {self.onnx_path}')
        self.net, state, self.kind = load_compat_model(self.onnx_path, device)
        self.device = device
        self.channels = int(state.get('channels', 108 if self.kind == 'gen41' else V5_CHANNELS))
        self.tier = f"{state.get('arch', self.kind)}-u{state.get('update', 0)}"
        self.provider = f'Torch({device.type})'
        self.use_amp = device.type == 'cuda'
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    @torch.no_grad()
    def choose_actions(
        self,
        features: np.ndarray,
        masks: np.ndarray,
        events: np.ndarray | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        n = len(features)
        if n == 0:
            return np.zeros((0,), dtype=np.int32)
        out = np.empty((n,), dtype=np.int32)
        for s0 in range(0, n, batch_size):
            sl = slice(s0, min(n, s0 + batch_size))
            x = torch.from_numpy(np.ascontiguousarray(features[sl], dtype=np.float32)).to(self.device)
            m = torch.from_numpy(np.ascontiguousarray(masks[sl], dtype=np.float32)).to(self.device)
            ev = (
                torch.from_numpy(np.ascontiguousarray(events[sl], dtype=np.float32)).to(self.device)
                if events is not None
                else torch.zeros((len(x), V5_SEQ_LEN, V5_SEQ_DIM), device=self.device, dtype=torch.float32)
            )
            logits, _, _ = forward_any_policy(self.net, self.kind, x, ev, m, self.use_amp, self.amp_dtype)
            logits = logits.masked_fill(m <= 0.5, -1e9)
            out[sl] = logits.argmax(dim=1).cpu().numpy().astype(np.int32)
        return out


def load_opp_policy(opp_arg: str, device: torch.device) -> OnnxOppPolicy | TorchOppPolicy | None:
    """按参数自动加载 MC 推演对手：支持 .pt (GPU Torch)、.onnx/.onnx.part1/目录、auto (优先 Gen 4.1) 与 self。"""
    key = (opp_arg or '').strip()
    low = key.lower()
    if not key or low == 'self':
        return None
    if low == 'auto':
        for cand in (
            ROOT / 'models' / 'gen4',
            ROOT / 'models' / 'gen2.5',
            FALLBACK_OPP_ONNX,
        ):
            resolved = _resolve_onnx_path(cand)
            if resolved.is_file():
                return OnnxOppPolicy(resolved)
        raise FileNotFoundError('未找到可用的默认 MC 推演对手模型 (models/gen4 / gen2.5 / gen2.4)')
    opp_path = Path(key)
    if not opp_path.is_absolute():
        opp_path = ROOT / opp_path
    if opp_path.suffix.lower() == '.pt':
        return TorchOppPolicy(opp_path, device)
    return OnnxOppPolicy(opp_path)


@torch.no_grad()
def run_public_mc_for_states(
    env: MultiProcessVecEnv,
    net: Gen51Flagship,
    states: list[dict],
    device: torch.device,
    worlds: int = 16,
    opp_mode: str = 'nn',
    opp_policy: OnnxOppPolicy | TorchOppPolicy | None = None,
    max_steps: int = 16,
):
    """按与线上 decideWithDifficulty + monteCarlo.ts (combined 先验翻盘护栏 + 16步多圈推演) 完全一致的规则批量算出 a_search。"""
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    specs = []
    meta = []  # (state_i, cand_idx, world_idx)
    branch_origin_seat = []
    cand_lists = []
    hand_estimates: dict[tuple[int, int], list[float]] = {}
    for si, st in enumerate(states):
        cands = st['cands']  # [(action_id, logit, action_q, danger), ...]
        cand_lists.append(cands)
        if st.get('hand_est') is not None:
            hand_estimates[(st['wid'], st['snap_id'])] = st['hand_est']
        base_seed = (st['seed_mix'] ^ (si * 2654435761)) & 0xFFFFFFFF
        for wi in range(worlds):
            w_seed = (base_seed + wi * 1000003) & 0xFFFFFFFF
            for ci, (aid, _, _, _) in enumerate(cands):
                specs.append((st['wid'], st['snap_id'], aid, w_seed))
                meta.append((si, ci, wi))
                branch_origin_seat.append(st['seat'])

    if not specs:
        return [st['cands'][0][0] for st in states]

    b_step = env.branch_start(
        specs,
        max_steps=max_steps,
        opp_mode=opp_mode,
        hand_estimates=hand_estimates or None,
        multi_circle=True,
    )
    vals = np.full(len(specs), np.nan, dtype=np.float32)

    leaf_bidx, leaf_feats, leaf_evs = [], [], []

    def harvest(bs):
        c_ptr = 0
        for row in bs.leaf_meta:
            bidx, done_type, _steps, score_x1000 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            if done_type == 1:
                vals[bidx] = score_x1000 / 1000.0
            else:
                leaf_bidx.append(bidx)
                leaf_feats.append(bs.leaf_features[c_ptr])
                leaf_evs.append(bs.leaf_events[c_ptr])
                c_ptr += 1

    def infer_net_acts(feats_arr, evs_arr, masks_arr):
        n_rows = len(feats_arr)
        chunks = []
        for s0 in range(0, n_rows, 1024):
            sl = slice(s0, min(n_rows, s0 + 1024))
            ax = torch.from_numpy(feats_arr[sl]).to(device)
            ae = torch.from_numpy(evs_arr[sl]).to(device)
            am = torch.from_numpy(masks_arr[sl]).to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                alogits, _, _ = net(ax, ae, am)
            chunks.append(alogits.float().argmax(dim=1).cpu().numpy().astype(np.int32))
        return np.concatenate(chunks, axis=0)

    harvest(b_step)
    guard = 0
    while len(b_step.active_meta) > 0 and guard < max_steps + 10:
        n_act = len(b_step.active_meta)
        if opp_policy is not None:
            acts = np.empty((n_act,), dtype=np.int32)
            is_self = np.array(
                [int(b_step.active_meta[k, 1]) == branch_origin_seat[int(b_step.active_meta[k, 0])] for k in range(n_act)],
                dtype=bool,
            )
            self_idx = np.flatnonzero(is_self)
            opp_idx = np.flatnonzero(~is_self)
            if len(self_idx) > 0:
                acts[self_idx] = infer_net_acts(
                    b_step.active_features[self_idx],
                    b_step.active_events[self_idx],
                    b_step.active_masks[self_idx],
                )
            if len(opp_idx) > 0:
                acts[opp_idx] = opp_policy.choose_actions(
                    b_step.active_features[opp_idx],
                    b_step.active_masks[opp_idx],
                    b_step.active_events[opp_idx],
                )
        else:
            acts = infer_net_acts(b_step.active_features, b_step.active_events, b_step.active_masks)
        b_step = env.branch_step(acts)
        harvest(b_step)
        guard += 1

    # 叶子用公开策略自身的 value（绝不偷看 Oracle！）估值，与线上 runMonteCarloSearch 严格一致
    if leaf_bidx:
        lx = torch.from_numpy(np.asarray(leaf_feats, dtype=np.float32)).to(device)
        le = torch.from_numpy(np.asarray(leaf_evs, dtype=np.float32)).to(device)
        dummy_m = torch.ones((len(lx), 171), device=device, dtype=torch.float32)
        v_list = []
        for s0 in range(0, len(lx), 512):
            sl = slice(s0, min(len(lx), s0 + 512))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, v, _ = net(lx[sl], le[sl], dummy_m[sl])
            v_list.append(v[:, 0].float())
        v_np = torch.cat(v_list).cpu().numpy()
        for k, bidx in enumerate(leaf_bidx):
            vals[bidx] = float(v_np[k])

    # 按与线上 monteCarlo.ts (selectionMode='combined') 完全一致的先验翻盘护栏 + 高危 CVaR 规则决定 a_search
    sum_v = [np.zeros(len(cands), dtype=np.float64) for cands in cand_lists]
    cnt_v = [np.zeros(len(cands), dtype=np.int32) for cands in cand_lists]
    for bidx, (si, ci, _) in enumerate(meta):
        if np.isfinite(vals[bidx]):
            sum_v[si][ci] += vals[bidx]
            cnt_v[si][ci] += 1

    min_rel = max(4, worlds // 2)
    chosen_ids = []
    for si, (st, cands) in enumerate(zip(states, cand_lists)):
        ww = st['world_weights']
        wq_cvar = st['world_q_cvar']
        raw_tail = float(ww[3]) + 0.35 * float(ww[2])
        tail_alpha = min(0.35, raw_tail) if raw_tail >= 0.08 else 0.0
        cvar_vals = [float(wq_cvar[cid]) for cid, _, _, _ in cands]

        first_id, first_logit, first_q, first_d = cands[0]
        cnt0 = int(cnt_v[si][0])
        ref_val = float(sum_v[si][0] / cnt0) if cnt0 > 0 else first_q

        best_id = first_id
        best_score = first_logit
        for ci in range(1, len(cands)):
            cid, clogit, cq, cd = cands[ci]
            cnt = int(cnt_v[si][ci])
            mc_val = float(sum_v[si][ci] / cnt) if cnt > 0 else cq
            gain = mc_val - ref_val
            prior_cost = 0.18 + 1.2 * math.tanh(max(0.0, first_logit - clogit) / 4.0)
            q_gain = max(-2.0, min(2.0, cq - first_q))
            safer = max(-0.25, min(0.25, first_d - cd))
            cvar_gain = max(-3.0, min(3.0, cvar_vals[ci] - cvar_vals[0])) * tail_alpha * 0.5
            reliable = (cnt >= min_rel) and (cnt0 >= min_rel) and (gain > 0.08)
            margin = 0.75 * gain + 0.25 * q_gain + safer + cvar_gain - prior_cost
            score = first_logit + (margin if reliable else min(-0.01, margin))
            if score > best_score:
                best_score = score
                best_id = cid
        chosen_ids.append(best_id)
    return chosen_ids


@torch.no_grad()
def eval_true_world_pair_gain(
    env: MultiProcessVecEnv,
    net: Gen51Flagship,
    critic: OracleCriticV5,
    diff_states: list[dict],
    search_ids: list[int],
    device: torch.device,
    max_steps: int = 10,
):
    """在完全独立的当局真实隐藏世界 h* 上，用 1 圈分支 + OracleCriticV5 计算无偏真实收益差 Q(a_search) - Q(a_fast)。"""
    if not diff_states:
        return []
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    specs = []
    for st, sid in zip(diff_states, search_ids):
        fast_id = st['cands'][0][0]
        specs.append((st['wid'], st['snap_id'], fast_id))
        specs.append((st['wid'], st['snap_id'], sid))

    b_step = env.branch_start(specs, max_steps=max_steps, opp_mode='nn')
    vals = np.full(len(specs), np.nan, dtype=np.float32)
    c_bidx, c_steps, c_feats, c_evs, c_oracles = [], [], [], [], []

    def harvest(bs):
        ptr = 0
        for row in bs.leaf_meta:
            bidx, done_type, steps_taken, score_x1000 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            if done_type == 1:
                vals[bidx] = score_x1000 / 1000.0
            else:
                c_bidx.append(bidx)
                c_steps.append(steps_taken)
                c_feats.append(bs.leaf_features[ptr])
                c_evs.append(bs.leaf_events[ptr])
                c_oracles.append(bs.leaf_oracle[ptr])
                ptr += 1

    harvest(b_step)
    guard = 0
    while len(b_step.active_meta) > 0 and guard < max_steps + 6:
        n_act = len(b_step.active_meta)
        act_chunks = []
        for s0 in range(0, n_act, 1024):
            sl = slice(s0, min(n_act, s0 + 1024))
            ax = torch.from_numpy(b_step.active_features[sl]).to(device)
            ae = torch.from_numpy(b_step.active_events[sl]).to(device)
            am = torch.from_numpy(b_step.active_masks[sl]).to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                alogits, _, _ = net(ax, ae, am)
            act_chunks.append(alogits.float().argmax(dim=1).cpu().numpy().astype(np.int32))
        acts = np.concatenate(act_chunks, axis=0)
        b_step = env.branch_step(acts)
        harvest(b_step)
        guard += 1

    if c_bidx:
        lx = torch.from_numpy(np.asarray(c_feats, dtype=np.float32)).to(device)
        le = torch.from_numpy(np.asarray(c_evs, dtype=np.float32)).to(device)
        lo = torch.from_numpy(np.asarray(c_oracles, dtype=np.float32)).to(device)
        out_v = []
        for s0 in range(0, len(lx), 512):
            sl = slice(s0, min(len(lx), s0 + 512))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                v = critic(lx[sl], le[sl], lo[sl])[:, 0].float()
            out_v.append(v.clamp(-40.0, 40.0))
        v_np = torch.cat(out_v).cpu().numpy()
        for k, bidx in enumerate(c_bidx):
            vals[bidx] = float(v_np[k] * (0.995 ** c_steps[k]))

    gains = []
    for i in range(len(diff_states)):
        vf, vs = vals[2 * i], vals[2 * i + 1]
        if np.isfinite(vf) and np.isfinite(vs):
            gains.append(float(np.clip(vs - vf, -12.0, 12.0)))
        else:
            gains.append(0.0)
    return gains


@torch.no_grad()
def collect_metacog_dataset(
    env: MultiProcessVecEnv,
    net: Gen51Flagship,
    critic: OracleCriticV5,
    device: torch.device,
    total_games: int,
    chunk_games: int,
    states_per_chunk: int,
    mc_worlds: int,
    opp_mode: str,
    seed_start: int,
    opp_policy: OnnxOppPolicy | None = None,
):
    """分批自博弈采标：产出无偏 (obs, events, mask, y_gain, y_flip, y_budget) 元认知训练集。"""
    net.eval()
    critic.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    all_obs, all_ev, all_mask = [], [], []
    all_gain, all_flip, all_budget = [], [], []
    all_fast_act, all_search_act = [], []
    done = 0
    chunk_idx = 0
    while done < total_games:
        n = min(chunk_games, total_games - done)
        seed = seed_start + done
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        step = env.reset(
            n, feature_version=5, bird_counts=[2], auto_reset=False,
            modes=[[0, 0, 0, 0] for _ in range(n)],
            seeds=list(range(seed, seed + n)),
            dealers=(order % 4).tolist(),
            kamo_modes=(order % 8 < 4).tolist(),
        )
        candidates_pool = []
        while len(step.meta):
            x = torch.from_numpy(step.features).to(device)
            ev = torch.from_numpy(step.events).to(device)
            m = torch.from_numpy(step.masks).to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = net.all_heads(x, ev, m)
            logits = out[0].float()
            hand_est = torch.sigmoid(out[4].float()).flatten(1)
            action_q = out[6].float()
            danger = torch.sigmoid(out[7].float())
            world_w = out[13].float()
            world_q_cvar = out[14][:, 3, :].float()
            acts = logits.argmax(dim=1).cpu().numpy().astype(np.int32)

            logits_np = logits.cpu().numpy()
            hand_np = hand_est.cpu().numpy()
            q_np = action_q.cpu().numpy()
            d_np = danger.cpu().numpy()
            ww_np = world_w.cpu().numpy()
            wqc_np = world_q_cvar.cpu().numpy()
            for j in range(len(step.meta)):
                sid = int(step.labels5[j, 58])
                if sid < 0:
                    continue
                legal = np.flatnonzero(step.masks[j] > 0.5)
                if len(legal) < 2:
                    continue
                # 与线上 selectGen41MCCandidates(view, pred, 4) 保持一致：Top-4 策略候选 + 兜底最高 Q 路线
                ord_l = legal[np.argsort(-logits_np[j, legal])][:4].tolist()
                if len(legal) > 4:
                    best_q_id = int(legal[np.argmax(q_np[j, legal])])
                    if best_q_id not in ord_l and float(q_np[j, best_q_id]) >= float(q_np[j, ord_l[0]]) - 0.35:
                        ord_l[-1] = best_q_id
                cands = [
                    (int(aid), float(logits_np[j, aid]), float(q_np[j, aid]), float(d_np[j, aid % 27]) if aid < 54 else 0.0)
                    for aid in ord_l
                ]
                top1_gap = cands[0][1] - cands[1][1]
                # 按不确定度 + 一定比例清晰局均衡采标，让模型同时学会“什么时候开”和“什么时候关”
                candidates_pool.append(dict(
                    wid=int(step.worker_ids[j]),
                    seat=int(step.meta[j, 1]),
                    snap_id=sid,
                    obs=step.features[j].copy(),
                    events=step.events[j].copy(),
                    mask=step.masks[j].copy(),
                    cands=cands,
                    hand_est=[round(float(v), 4) for v in hand_np[j]],
                    world_weights=ww_np[j].copy(),
                    world_q_cvar=wqc_np[j].copy(),
                    seed_mix=(seed + j * 1315423911 + len(candidates_pool)) & 0xFFFFFFFF,
                    priority=float(1.0 / (1.0 + max(0.0, top1_gap)) + max(c[3] for c in cands)),
                ))
            step = env.step(acts)

        # 60% 按优先级抽高分歧局 + 40% 随机抽普通局（防止分布偏移）
        if len(candidates_pool) > states_per_chunk:
            pri_n = int(states_per_chunk * 0.6)
            rnd_n = states_per_chunk - pri_n
            order_p = np.argsort([-s['priority'] for s in candidates_pool])
            top_sel = set(order_p[:pri_n].tolist())
            rem = [i for i in range(len(candidates_pool)) if i not in top_sel]
            rnd_sel = rng.choice(rem, size=min(rnd_n, len(rem)), replace=False).tolist()
            selected = [candidates_pool[i] for i in sorted(top_sel | set(rnd_sel))]
        else:
            selected = candidates_pool

        search_ids = run_public_mc_for_states(
            env, net, selected, device, worlds=mc_worlds, opp_mode=opp_mode, opp_policy=opp_policy,
        )
        diff_idx = [i for i, st in enumerate(selected) if search_ids[i] != st['cands'][0][0]]
        diff_gains = eval_true_world_pair_gain(
            env, net, critic,
            [selected[i] for i in diff_idx],
            [search_ids[i] for i in diff_idx],
            device,
        )
        gain_map = {diff_idx[k]: diff_gains[k] for k in range(len(diff_idx))}

        for i, st in enumerate(selected):
            g = gain_map.get(i, 0.0)
            flip = 1.0 if i in gain_map else 0.0
            # 正收益越大推荐越深预算（对齐线上 16 / 20 / 24 世界档）；负收益/未改选直接归 0（秒出关搜索！）
            budget = float(np.clip(max(0.0, g) / 2.0, 0.0, 1.0)) if flip > 0.5 else 0.0
            all_obs.append(st['obs'])
            all_ev.append(st['events'])
            all_mask.append(st['mask'])
            all_gain.append(g)
            all_flip.append(flip)
            all_budget.append(budget)
            all_fast_act.append(st['cands'][0][0])
            all_search_act.append(search_ids[i])

        done += n
        chunk_idx += 1
        pos_cnt = sum(1 for g in diff_gains if g > 0.1)
        neg_cnt = sum(1 for g in diff_gains if g < -0.1)
        mean_diff = float(np.mean(diff_gains)) if diff_gains else 0.0
        print(
            f'采标进度 {done:,}/{total_games:,} 局 | 累计样本 {len(all_gain):,} | '
            f'本批改选 {len(diff_idx)}/{len(selected)} (正赚 {pos_cnt} / 负亏 {neg_cnt} / 改选均益 {mean_diff:+.3f} 分)',
            flush=True,
        )

    return dict(
        obs=torch.from_numpy(np.asarray(all_obs, dtype=np.float32)),
        events=torch.from_numpy(np.asarray(all_ev, dtype=np.float32)),
        mask=torch.from_numpy(np.asarray(all_mask, dtype=np.float32)),
        y_gain=torch.from_numpy(np.asarray(all_gain, dtype=np.float32)),
        y_flip=torch.from_numpy(np.asarray(all_flip, dtype=np.float32)),
        y_budget=torch.from_numpy(np.asarray(all_budget, dtype=np.float32)),
        fast_act=torch.from_numpy(np.asarray(all_fast_act, dtype=np.int64)),
        search_act=torch.from_numpy(np.asarray(all_search_act, dtype=np.int64)),
    )


def refine_trunk_on_hard_cases(
    env: MultiProcessVecEnv,
    net: Gen51Flagship,
    ref_net: Gen5Flagship,
    ds: dict,
    device: torch.device,
    args,
):
    """阶段 B：筛出高 search_gain 难例定向反哺主干（软目标 + 强参考 KL 护栏 + 双向镜像回滚保险）。"""
    hard_mask = (ds['y_flip'] > 0.5) & (ds['y_gain'] >= args.hard_gain_thr)
    hard_idx = torch.nonzero(hard_mask, as_tuple=False).squeeze(1)
    anchor_idx = torch.nonzero(~hard_mask, as_tuple=False).squeeze(1)
    min_hard = 4 if args.smoke else 64
    if hard_idx.numel() < min_hard or anchor_idx.numel() < min_hard:
        print(f'=== 阶段 B 跳过：高增益难例数不足 ({hard_idx.numel()} < {min_hard}) ===', flush=True)
        return dict(applied=False, reason='insufficient_hard_cases', hardCount=int(hard_idx.numel()))

    print(
        f'=== 阶段 B：提取 {hard_idx.numel():,} 条高增益难例 (y_gain >= +{args.hard_gain_thr}) 定向反哺主干 ===',
        flush=True,
    )
    backup_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # 解冻主干（保持 search_meta 冻结，阶段 B 后单独重标）
    meta_ids = {id(p) for p in net.meta_parameters()}
    trunk_params = [p for p in net.parameters() if id(p) not in meta_ids]
    for p in net.parameters():
        p.requires_grad_(id(p) not in meta_ids)

    optim = torch.optim.AdamW(trunk_params, lr=args.refine_lr, weight_decay=1e-4)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    half_b = max(16, args.batch // 2)

    for ep in range(1, args.refine_epochs + 1):
        net.train()
        # 冻结全部 BatchNorm1d 统计量，防止 50% 难例偏斜微批污染主干移动均值/方差
        for _m in net.modules():
            if isinstance(_m, torch.nn.BatchNorm1d):
                _m.eval()
        ref_net.eval()
        p_hard = hard_idx[torch.randperm(len(hard_idx))]
        h_loss_sum, kl_sum, cnt = 0.0, 0.0, 0
        for s0 in range(0, len(p_hard), half_b):
            hi = p_hard[s0:s0 + half_b]
            ai = anchor_idx[torch.randint(0, len(anchor_idx), (len(hi),))]
            idx = torch.cat([hi, ai], dim=0)
            is_h = torch.cat([torch.ones(len(hi)), torch.zeros(len(ai))], dim=0).to(device)
            # 6× 随机花色置换增广，同步置换 fast_act / search_act
            p_idx = int(torch.randint(0, 6, (1,)).item())
            sub_h = permute_suit_batch(
                dict(
                    obs=ds['obs'][idx].to(device),
                    events=ds['events'][idx].to(device),
                    mask=ds['mask'][idx].to(device),
                    action=ds['search_act'][idx].to(device),
                ),
                p_idx,
            )
            sub_f = permute_suit_batch(
                dict(obs=ds['obs'][idx].to(device), mask=ds['mask'][idx].to(device), action=ds['fast_act'][idx].to(device)),
                p_idx,
            )
            bx, be, bm = sub_h['obs'], sub_h['events'], sub_h['mask']
            s_act = sub_h['action']
            f_act = sub_f['action']
            yg = ds['y_gain'][idx].to(device)

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ref_out = ref_net.all_heads(bx, be, bm)
                ref_logits = ref_out[0].float()
                ref_q = ref_out[6].float()
                _, ref_p = masked_log_probs(ref_logits, bm)

                # 在难例上构造软提升目标分布：只温和抬高 a_search 的参考 logit，绝不强行 100% 独热
                boost = (yg * 0.6).clamp(0.5, 2.5) * is_h
                tgt_logits = ref_logits.clone()
                tgt_logits.scatter_add_(1, s_act[:, None], boost[:, None])
                _, soft_tgt_p = masked_log_probs(tgt_logits, bm)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                cur_out = net.all_heads(bx, be, bm)
            cur_logits = cur_out[0].float()
            cur_q = cur_out[6].float()
            cur_logp, _ = masked_log_probs(cur_logits, bm)

            legal = bm > 0.5
            # 难例软蒸馏 KL
            safe_st = torch.where(legal, soft_tgt_p.clamp_min(1e-8), torch.ones_like(soft_tgt_p))
            hard_kl = (torch.where(legal, soft_tgt_p * (torch.log(safe_st) - cur_logp.clamp_min(-30.0)), torch.zeros_like(soft_tgt_p)).sum(1) * is_h).sum() / is_h.sum().clamp_min(1.0)
            # 难例动作 Q 同步拉升至 ref_q(a_fast) + y_gain
            q_s = cur_q.gather(1, s_act[:, None]).squeeze(1)
            q_tgt = ref_q.gather(1, f_act[:, None]).squeeze(1) + yg
            hard_q = (torch.nn.functional.smooth_l1_loss(q_s / 4.0, q_tgt / 4.0, reduction='none') * is_h).sum() / is_h.sum().clamp_min(1.0)

            # 全样本（含普通锚定局）强参考 KL 护栏，防主干漂移忘本
            safe_rp = torch.where(legal, ref_p.clamp_min(1e-8), torch.ones_like(ref_p))
            anchor_kl = torch.where(legal, ref_p * (torch.log(safe_rp) - cur_logp.clamp_min(-30.0)), torch.zeros_like(ref_p)).sum(1).mean()
            l_pen = logit_excess_penalty(cur_logits, bm)

            loss = hard_kl + 0.15 * hard_q + args.refine_kl_coef * anchor_kl + 1.5e-3 * l_pen
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trunk_params, 0.5)
            optim.step()
            with torch.no_grad():
                net.q_logit_scale.clamp_(0.0, 1.5)

            h_loss_sum += float(hard_kl.item()) * len(hi)
            kl_sum += float(anchor_kl.item()) * len(idx)
            cnt += len(hi)
        print(
            f'阶段 B 精炼 [{ep}/{args.refine_epochs}] | hardKL={h_loss_sum/max(1,cnt):.4f} | anchorKL={kl_sum/max(1,cnt*2):.5f}',
            flush=True,
        )

    net.eval()
    # 严格双向镜像防退化验收：反哺后的纯直觉必须不输原 Gen 5.0，否则自动无损回滚！
    ev = paired_mirror_eval(env, net, ref_net, 'v5', device, args.refine_eval_deals, 960000000)
    print(f'=== 阶段 B 纯直觉镜像验收 vs 原 Gen 5.0 ({args.refine_eval_deals} 种子): {ev} ===', flush=True)
    accepted = args.smoke or ev['meanNet'] >= 0.0
    if not accepted:
        print('>>> 阶段 B 反哺未实现正向提升，已自动无损回滚至原 Gen 5.0 主干！', flush=True)
        net.load_state_dict(backup_state)
    else:
        print('>>> 阶段 B 难例反哺验收通过，保留精炼后主干并进入重标 search_meta！', flush=True)

    # 重新冻结主干，只开放 search_meta
    for p in net.parameters():
        p.requires_grad_(id(p) in meta_ids)
    return dict(applied=accepted, hardCount=int(hard_idx.numel()), mirrorEval=ev)


def train_meta_head(net: Gen51Flagship, ds: dict, device: torch.device, args, tag: str = '阶段 A'):
    """冻结主干训练 35 KB search_meta 元认知门控头，返回验证集扫表报告。"""
    n = len(ds['y_gain'])
    min_samples = 16 if args.smoke else 32
    if n < min_samples:
        raise RuntimeError(f'{tag} 有效元认知标定样本不足: {n}')
    split = max(1, min(n - 1, int(n * 0.85)))
    perm_all = torch.randperm(n)
    tr_idx, va_idx = perm_all[:split], perm_all[split:]

    optim = torch.optim.AdamW(net.meta_parameters(), lr=args.lr, weight_decay=1e-3)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val = float('inf')
    best_meta_state = None
    pred_gains, pred_flips, true_gains = [], [], []
    for ep in range(1, args.epochs + 1):
        net.eval()
        net.search_meta.train()
        p_tr = tr_idx[torch.randperm(len(tr_idx))]
        tr_loss, tr_cnt = 0.0, 0
        for s0 in range(0, len(p_tr), args.batch):
            idx = p_tr[s0:s0 + args.batch]
            sub = {
                'obs': ds['obs'][idx].to(device),
                'events': ds['events'][idx].to(device),
                'mask': ds['mask'][idx].to(device),
            }
            sub = permute_suit_batch(sub, int(torch.randint(0, 6, (1,)).item()))
            yg = ds['y_gain'][idx].to(device)
            yf = ds['y_flip'][idx].to(device)
            yb = ds['y_budget'][idx].to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    base = net.all_heads(sub['obs'], sub['events'], sub['mask'])
            sg, fl, bl, ff = net.compute_meta_heads(base, sub['mask'])
            loss, _ = metacog_loss_v51(sg, fl, bl, ff, yg, yf, yb)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.meta_parameters(), 1.0)
            optim.step()
            tr_loss += float(loss.item()) * len(idx)
            tr_cnt += len(idx)

        net.eval()
        va_loss, va_cnt = 0.0, 0
        pred_gains, pred_flips, true_gains = [], [], []
        with torch.no_grad():
            for s0 in range(0, len(va_idx), args.batch):
                idx = va_idx[s0:s0 + args.batch]
                bx, be, bm = ds['obs'][idx].to(device), ds['events'][idx].to(device), ds['mask'][idx].to(device)
                yg, yf, yb = ds['y_gain'][idx].to(device), ds['y_flip'][idx].to(device), ds['y_budget'][idx].to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    base = net.all_heads(bx, be, bm)
                sg, fl, bl, ff = net.compute_meta_heads(base, bm)
                loss, _ = metacog_loss_v51(sg, fl, bl, ff, yg, yf, yb)
                va_loss += float(loss.item()) * len(idx)
                va_cnt += len(idx)
                pred_gains.append(sg.squeeze(1).cpu().numpy())
                pred_flips.append(torch.sigmoid(fl.squeeze(1)).cpu().numpy())
                true_gains.append(yg.cpu().numpy())
        va_mean = va_loss / max(1, va_cnt)
        if va_mean < best_val:
            best_val = va_mean
            best_meta_state = {k: v.detach().cpu().clone() for k, v in net.search_meta.state_dict().items()}
        if ep == 1 or ep % 4 == 0 or ep == args.epochs:
            pg = np.concatenate(pred_gains)
            pf = np.concatenate(pred_flips)
            tg = np.concatenate(true_gains)
            always_on = float(tg.mean())
            gate_on = (pg > args.gain_thr) & (pf > args.flip_thr)
            adaptive = float(np.where(gate_on, tg, 0.0).mean())
            trig_rate = float(gate_on.mean())
            print(
                f'{tag} Epoch {ep:02d}/{args.epochs} | tr={tr_loss/max(1,tr_cnt):.4f} va={va_mean:.4f} | '
                f'全开均益={always_on:+.4f} vs 自适应均益={adaptive:+.4f} (触发率 {trig_rate:.1%})',
                flush=True,
            )

    if best_meta_state is not None:
        net.search_meta.load_state_dict(best_meta_state)

    pg = np.concatenate(pred_gains)
    pf = np.concatenate(pred_flips)
    tg = np.concatenate(true_gains)
    sweep = []
    for thr in (0.02, 0.05, 0.08, 0.12, 0.20):
        on = (pg > thr) & (pf > args.flip_thr)
        sweep.append(dict(
            gainThreshold=thr,
            triggerRate=round(float(on.mean()), 4),
            adaptiveMeanGain=round(float(np.where(on, tg, 0.0).mean()), 5),
            alwaysOnMeanGain=round(float(tg.mean()), 5),
            avgGainWhenTriggered=round(float(tg[on].mean()), 4) if on.any() else 0.0,
        ))
    return dict(samples=n, validSamples=len(va_idx), bestValLoss=round(best_val, 5), thresholdSweep=sweep)


@torch.no_grad()
def export_best_v51(best: Path, out: Path, env, repo_root: Path):
    """导出完整 16 输出 Gen 5.1 ONNX，执行 ONNXRuntime + Node pureOnnx.ts 双端对齐校验。"""
    import onnx
    import onnxruntime as ort

    saved = torch.load(best, map_location='cpu', weights_only=True)
    net = Gen51Flagship()
    net.load_state_dict(saved['model'])
    model = ExportGen51(net).eval()

    step = env.reset(16, seed=821000000, feature_version=5, bird_counts=[2], auto_reset=False)
    args = (
        torch.from_numpy(step.features),
        torch.from_numpy(step.events),
        torch.from_numpy(step.masks),
    )
    options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    tmp = out / 'gen51.tmp.onnx'
    torch.onnx.export(
        model,
        args,
        str(tmp),
        opset_version=17,
        input_names=INPUTS_V5,
        output_names=list(OUTPUTS_V51),
        dynamic_axes={name: {0: 'batch'} for name in INPUTS_V5 + list(OUTPUTS_V51)},
        **options,
    )
    onnx.checker.check_model(str(tmp))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(tmp), sess_options=opts, providers=['CPUExecutionProvider'])
    for n in [1, 16]:
        x, e, m = args[0][:n], args[1][:n], args[2][:n]
        actual = session.run(
            list(OUTPUTS_V51),
            {INPUTS_V5[0]: x.numpy(), INPUTS_V5[1]: e.numpy(), INPUTS_V5[2]: m.numpy()},
        )
        expected_tuple = model(x, e, m)
        for (name, width), expected, value in zip(OUTPUTS_V51.items(), expected_tuple, actual):
            if value.shape != (n, width) or not np.isfinite(value).all():
                raise ValueError(f'非法输出 {name}')
            np.testing.assert_allclose(value, expected.numpy(), atol=5e-4, rtol=5e-4, err_msg=name)
        if not m.numpy()[np.arange(n), actual[0].argmax(1)].all():
            raise ValueError('策略选择非法动作')
    del session

    x1, e1, m1 = args[0][:1], args[1][:1], args[2][:1]
    exp1 = model(x1, e1, m1)
    sample_json = out / 'pure_onnx_v51_check.json'
    sample_json.write_text(
        json.dumps(
            dict(
                features=x1.numpy().reshape(-1).tolist(),
                featDims=list(x1.shape),
                events=e1.numpy().reshape(-1).tolist(),
                evDims=list(e1.shape),
                mask=m1.numpy().reshape(-1).tolist(),
                maskDims=list(m1.shape),
                expected={name: t.numpy().reshape(-1).tolist() for name, t in zip(OUTPUTS_V51, exp1)},
            )
        ),
        encoding='utf8',
    )
    pure_report = verify_pure_onnx_node(repo_root, tmp, out / 'model.json', sample_json)
    sample_json.unlink(missing_ok=True)

    spec = dict(
        arch='gen51',
        teacher=saved.get('baseName', 'gen5-flagship'),
        epoch=saved.get('update', 0),
        channels=V5_CHANNELS,
        seqLen=V5_SEQ_LEN,
        seqDim=V5_SEQ_DIM,
        tiles=27,
        featureVersion=5,
        actionVersion=1,
        actionIds=ACTION_IDS,
        actionCount=171,
        embeddingSize=128,
        inputs=INPUTS_V5,
        outputs=list(OUTPUTS_V51),
        opset=17,
        smoke=saved.get('smoke', False),
        sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
        verifiedBatchSizes=[1, 16],
        pureOnnxCheck=pure_report,
        metacogValidation=saved.get('validation', {}),
    )
    tmp.replace(out / 'Model_PPO.onnx')
    (out / 'model.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding='utf8')
    archive = out / 'Gen5.1-return.tmp'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for name in ['model.json', 'Model_PPO.onnx', 'best_gen51.pt', 'metacog_report.json']:
            if (out / name).is_file():
                z.write(out / name, name)
    archive.replace(out / 'Gen5.1-return.zip')
    print(f"Gen 5.1 十六项输出 + pureOnnx.ts 校验通过 ({pure_report['ms']}ms) | {out / 'Gen5.1-return.zip'}", flush=True)


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(51101)
    saved5 = torch.load(args.gen5, map_location='cpu', weights_only=True)
    in_arch = saved5.get('arch')
    if in_arch not in ('gen5', 'gen51'):
        raise ValueError(f"需要 Gen 5.0 或 Gen 5.1 权重 (arch='gen5'/'gen51')，实际收到: {in_arch}")
    if 'critic' not in saved5:
        raise ValueError("底座权重缺少 OracleCriticV5 ('critic')，无法执行无偏真值标定")

    net = Gen51Flagship().to(device).eval()
    ref_net = Gen5Flagship().to(device).eval().requires_grad_(False)
    if in_arch == 'gen51':
        net.load_state_dict(saved5['model'])
        # 重标模式重置 search_meta 末层偏置，基于新推演对手（如 gen2.5）重新学最准开关边界
        torch.nn.init.zeros_(net.search_meta[-1].weight)
        with torch.no_grad():
            net.search_meta[-1].bias.copy_(torch.tensor([0.0, -2.0, -1.5], device=device))
        trunk_sd = {k: v for k, v in saved5['model'].items() if not k.startswith('search_meta.')}
        ref_net.load_state_dict(trunk_sd)
    else:
        net.inherit_gen5(saved5['model'])
        ref_net.load_state_dict(saved5['model'])
    critic = OracleCriticV5().to(device).eval()
    critic.load_state_dict(saved5['critic'])
    base_update = int(saved5.get('update', 0))
    base_prefix = 'gen51' if in_arch == 'gen51' else 'gen5'
    del saved5

    # 冻结全部 Gen 5.0/5.1 主干权重，先跑阶段 A 标定
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.meta_parameters():
        p.requires_grad_(True)

    opp_policy: OnnxOppPolicy | TorchOppPolicy | None = None
    if args.opp_mode == 'nn':
        opp_policy = load_opp_policy(args.opp_onnx, device)
        if opp_policy is not None:
            print(
                f'MC 推演对手已锁定: {opp_policy.tier} ({opp_policy.onnx_path.name}, '
                f'{opp_policy.channels}ch, {opp_policy.provider})',
                flush=True,
            )
        else:
            print('MC 推演对手: self (Gen 5.0/5.1 自身策略)', flush=True)
    else:
        print('MC 推演对手: gen0 (规则快进)', flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS='4096')
    env = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN5_LABELS', None)

    try:
        t0 = monotonic()
        ds_a = collect_metacog_dataset(
            env, net, critic, device,
            total_games=args.games,
            chunk_games=args.chunk_games,
            states_per_chunk=args.states_per_chunk,
            mc_worlds=args.mc_worlds,
            opp_mode=args.opp_mode,
            seed_start=950000000,
            opp_policy=opp_policy,
        )
        stage_a_report = train_meta_head(net, ds_a, device, args, tag='阶段 A')

        # 阶段 B（可选）：用高 search_gain 难例反哺主干 + 镜像验收防退化 + 重标 search_meta
        stage_b_report = dict(enabled=bool(args.refine_hard), applied=False)
        final_meta_report = stage_a_report
        if args.refine_hard:
            stage_b_report = refine_trunk_on_hard_cases(env, net, ref_net, ds_a, device, args)
            stage_b_report['enabled'] = True
            if stage_b_report.get('applied', False):
                print('=== 阶段 B 后置重标：针对强化后的新直觉重新标定 search_meta ===', flush=True)
                ds_b = collect_metacog_dataset(
                    env, net, critic, device,
                    total_games=args.recal_games,
                    chunk_games=args.chunk_games,
                    states_per_chunk=args.states_per_chunk,
                    mc_worlds=args.mc_worlds,
                    opp_mode=args.opp_mode,
                    seed_start=970000000,
                    opp_policy=opp_policy,
                )
                # 复位 meta 头，基于强化后主干重新标定最精准的开关边界
                torch.nn.init.zeros_(net.search_meta[-1].weight)
                with torch.no_grad():
                    net.search_meta[-1].bias.copy_(torch.tensor([0.0, -2.0, -1.5], device=device))
                final_meta_report = train_meta_head(net, ds_b, device, args, tag='阶段 B 重标')

        # 若使用 PyTorch 强基线对手（如 Gen 4.1），顺手跑一次纯直觉镜像对比，直接验证是否压过基线
        vs_opp_eval = None
        if isinstance(opp_policy, TorchOppPolicy):
            vs_opp_eval = paired_mirror_eval(
                env, net, opp_policy.net, opp_policy.kind, device, args.refine_eval_deals, 965000000,
            )
            print(
                f'=== 最终纯直觉镜像验收 vs {opp_policy.tier} ({args.refine_eval_deals} 种子): {vs_opp_eval} ===',
                flush=True,
            )

        report = dict(
            baseUpdate=base_update,
            mcWorlds=args.mc_worlds,
            mcOppModel=opp_policy.tier if opp_policy else ('self' if args.opp_mode == 'nn' else 'gen0'),
            elapsedSec=round(monotonic() - t0, 1),
            stageA=stage_a_report,
            stageB=stage_b_report,
            finalMeta=final_meta_report,
            vsOppEval=vs_opp_eval,
        )
        (out / 'metacog_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print('=== Gen 5.1 全流程完成 ===', json.dumps(report, ensure_ascii=False), flush=True)

        best_path = out / 'best_gen51.pt'
        save_atomic(best_path, dict(
            model=net.state_dict(),
            critic=critic.state_dict(),
            update=base_update,
            arch='gen51',
            channels=V5_CHANNELS,
            featureVersion=5,
            baseName=f'{base_prefix}-u{base_update}',
            validation=report,
            smoke=args.smoke,
        ))
        export_best_v51(best_path, out, env, ROOT)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen5', type=Path, required=True, help='已练好的 Gen 5.0 best_ppo.pt')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--opp-mode', choices=['gen0', 'nn'], default='nn')
    parser.add_argument(
        '--opp-onnx',
        type=str,
        default='auto',
        help='MC 推演对手路径（支持 .pt GPU 推理、.onnx/.onnx.part1/目录；auto 优先 models/gen4 否则 gen2.5/gen2.4；填 self 用自身）',
    )
    parser.add_argument('--lr', type=float, default=1.5e-3)
    parser.add_argument('--gain-thr', type=float, default=0.06)
    parser.add_argument('--flip-thr', type=float, default=0.12)
    parser.add_argument('--refine-hard', action=argparse.BooleanOptionalAction, default=True,
                        help='启用阶段 B：用高 search_gain 难例反哺主干 + 镜像防退化验收 + 重标 search_meta')
    parser.add_argument('--hard-gain-thr', type=float, default=0.50)
    parser.add_argument('--refine-lr', type=float, default=1.5e-5)
    parser.add_argument('--refine-kl-coef', type=float, default=0.40)
    for k, v in dict(
        games=4000, recal_games=2000, chunk_games=200, states_per_chunk=320,
        mc_worlds=16, workers=6, epochs=24, refine_epochs=4, refine_eval_deals=256, batch=256,
    ).items():
        parser.add_argument('--' + k.replace('_', '-'), type=int, default=v)
    args = parser.parse_args()
    if args.smoke:
        args.games, args.recal_games, args.chunk_games, args.states_per_chunk = 16, 12, 16, 40
        args.mc_worlds, args.workers, args.epochs, args.refine_epochs, args.refine_eval_deals, args.batch = 4, 2, 2, 1, 2, 16
        args.hard_gain_thr = 0.01
    run(args)


if __name__ == '__main__':
    main()
