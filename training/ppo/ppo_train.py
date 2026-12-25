"""长沙麻将终极 PPO 自博弈进化：
- 兼容 V1 (64ch 1D-ResNet) 与 V2 (80ch 摸切/手切+大胡先验 Conv+Transformer)
- 多进程并行 Node.js 原版规则引擎（榨干 A100 多核 CPU）
- Rao-Blackwell 期望抓鸟去噪奖励（严格无偏，大幅降低训练方差）
- 非对称 OracleCriticNet 预热 + Cosine 学习率退火 + KL 锚点渐进退火
- PFSP 强对手优先抽样池 + 同桌同档位防“提款机效应”
- 双向 1v3 / 3v1 镜像对抗评估（真实抓鸟）+ 自动校验导出 Model_PPO.onnx
"""
import argparse
import copy
import json
import math
import os
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "colab"))
sys.path.insert(0, str(ROOT_DIR / "ppo"))

from dataset import ACTION_IDS, require  # noqa: E402
from env_client import ACTION_COUNT, MultiProcessVecEnv, TILES  # noqa: E402
from model import SCORE_SCALE, build_actor, build_critic, export_checked, two_hot_value_loss  # noqa: E402


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor):
    """在 FP32 下严格屏蔽非法动作并计算 log_softmax 与概率分布。"""
    masked = logits.float().masked_fill(mask < 0.5, -1e9)
    logp = F.log_softmax(masked, dim=-1)
    probs = logp.exp() * mask
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return logp, probs


def sample_masked(logits: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0, greedy: bool = False):
    """按温度采样合法动作（或贪婪 argmax），返回动作编号与对应 log_prob。"""
    scaled = logits.float() / max(1e-4, temperature)
    logp, probs = masked_log_probs(scaled, mask)
    if greedy:
        action = logp.argmax(dim=-1)
    else:
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)
    chosen_logp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
    return action, chosen_logp


def ppo_cosine(step: int, total: int, start_val: float, end_val: float, schedule: str, warmup_steps: int = 0) -> float:
    """支持 warmup + Cosine 退火（同时用于学习率与 KL 锚定系数）。"""
    if schedule == "constant" or total <= 1:
        return start_val
    if warmup_steps > 0 and step <= warmup_steps:
        return start_val * (step / warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total - warmup_steps)))
    return end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * progress))


def build_env_modes(num_envs: int, self_play_ratio: float, pool_ratio: float):
    """同桌同档位配比：[当前×4] / [当前 + PFSP强历史×3] / [当前 + Gen0×3]，杜绝强弱混坐提款机。"""
    n_self = max(1, int(round(num_envs * self_play_ratio)))
    n_pool = int(round(num_envs * pool_ratio))
    n_gen0 = max(0, num_envs - n_self - n_pool)
    if n_self + n_pool > num_envs:
        n_pool = max(0, num_envs - n_self)
        n_gen0 = 0
    modes = []
    for _ in range(n_self):
        modes.append([0, 0, 0, 0])
    for i in range(n_pool):
        row = [1, 1, 1, 1]
        row[i % 4] = 0
        modes.append(row)
    for i in range(n_gen0):
        row = [2, 2, 2, 2]
        row[i % 4] = 0
        modes.append(row)
    return modes


class PFSPPool:
    """Prioritized Fictitious Self-Play：支持跨版本对手（64ch Gen1 / 80ch Gen2-3 / 88ch Gen4）按压制力动态抽样。"""

    def __init__(self, max_size: int = 8, temp: float = 2.0):
        self.max_size = max(2, max_size)
        self.temp = max(0.2, temp)
        self.entries: list[dict] = []

    def add(self, name: str, state_dict: dict, arch: str, in_channels: int, pinned: bool = False):
        cpu_sd = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self.entries.append(
            dict(name=name, state=cpu_sd, arch=arch, in_channels=int(in_channels), ema_net=0.0, rounds=0, pinned=pinned)
        )
        if len(self.entries) > self.max_size:
            # 淘汰最容易被当前模型打爆（ema_net 最高）的非固定旧快照
            evict_idx = max(
                (i for i, e in enumerate(self.entries) if not e["pinned"]),
                key=lambda i: self.entries[i]["ema_net"],
                default=0,
            )
            self.entries.pop(evict_idx)

    def sample(self) -> int:
        if len(self.entries) == 1:
            return 0
        # learner 对该对手净分越低（ema_net 越负），说明对手越强 -> 抽样权重越高
        scores = np.array([-e["ema_net"] / self.temp for e in self.entries], dtype=np.float64)
        scores -= scores.max()
        probs = np.exp(scores)
        probs /= probs.sum()
        return int(np.random.choice(len(self.entries), p=probs))

    def update_score(self, idx: int, learner_mean_net: float, rounds: int):
        if rounds <= 0 or idx < 0 or idx >= len(self.entries):
            return
        e = self.entries[idx]
        alpha = 0.25 if e["rounds"] > 0 else 1.0
        e["ema_net"] = (1.0 - alpha) * e["ema_net"] + alpha * learner_mean_net
        e["rounds"] += rounds

    def summary(self):
        return [dict(name=e["name"], emaNet=round(e["ema_net"], 3), rounds=e["rounds"]) for e in self.entries]


class TrajectoryStore:
    """按 (env_id, seat) 追踪多智能体回合轨迹，终局用去噪期望净分计算 GAE，同时记录真实对局统计。"""

    def __init__(self, gamma: float = 0.995, gae_lambda: float = 0.95, bird_denoise: bool = True):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.bird_denoise = bird_denoise
        self.open_eps: dict[tuple[int, int], list[dict]] = {}
        self.completed: list[dict] = []
        self.reset_stats()

    def reset_stats(self):
        self.round_stats = dict(
            rounds=0, learner_net=0.0, pool_rounds=0, pool_learner_net=0.0,
            wins=0, dahu=0, deal_ins=0, draws=0,
            total_free=0, kai_shai=0, gang=0, meld=0, chi=0, peng=0,
            haidi_opps=0, haidi_draw=0,
        )

    def add_step(self, env_id: int, seat: int, obs, mask, oracle, action: int, logp: float, value: float, forced: int):
        key = (env_id, seat)
        self.open_eps.setdefault(key, []).append(
            dict(obs=obs, mask=mask, oracle=oracle, action=action, logp=logp, value=value, forced=forced)
        )
        if not forced:
            self.round_stats["total_free"] += 1
            if 108 <= action < 135:
                self.round_stats["kai_shai"] += 1
            elif 54 <= action < 108 or action == 166:
                self.round_stats["gang"] += 1
            elif 162 <= action <= 165:
                self.round_stats["meld"] += 1
                if action <= 164:
                    self.round_stats["chi"] += 1
                else:
                    self.round_stats["peng"] += 1
            if mask[170] > 0.5 and mask[168] > 0.5:
                self.round_stats["haidi_opps"] += 1
                if action == 170:
                    self.round_stats["haidi_draw"] += 1

    def finish_round(self, row: np.ndarray, modes: list[list[int]]):
        env_id = int(row[0])
        actual_scores = [float(row[2 + s]) for s in range(4)]
        train_scores = [float(row[11 + s]) / 1000.0 for s in range(4)] if self.bird_denoise else actual_scores
        win_mask = int(row[6])
        dahu_mask = int(row[7])
        loser = int(row[8])
        is_draw = int(row[9])

        self.round_stats["rounds"] += 1
        self.round_stats["draws"] += is_draw
        is_pool_env = 1 in modes[env_id]

        for seat in range(4):
            key = (env_id, seat)
            steps = self.open_eps.pop(key, None)
            if not steps:
                continue
            target_score = train_scores[seat]
            ret = target_score / SCORE_SCALE
            if modes[env_id][seat] == 0:
                self.round_stats["learner_net"] += actual_scores[seat]
                self.round_stats["wins"] += (win_mask >> seat) & 1
                self.round_stats["dahu"] += (dahu_mask >> seat) & 1
                self.round_stats["deal_ins"] += int(loser == seat)
                if is_pool_env:
                    self.round_stats["pool_rounds"] += 1
                    self.round_stats["pool_learner_net"] += actual_scores[seat]

            gae = 0.0
            next_val = 0.0
            for idx in range(len(steps) - 1, -1, -1):
                st = steps[idx]
                rew = ret if idx == len(steps) - 1 else 0.0
                delta = rew + self.gamma * next_val - st["value"]
                gae = delta + self.gamma * self.gae_lambda * gae
                st["adv"] = float(gae)
                st["ret"] = float(gae + st["value"])
                st["terminal_score"] = float(target_score)
                next_val = st["value"]
            self.completed.extend(steps)

    def count(self) -> int:
        return len(self.completed)

    def pop_batch(self):
        items = self.completed
        self.completed = []
        stats = self.round_stats
        self.reset_stats()
        batch = dict(
            obs=np.stack([it["obs"] for it in items]).astype(np.float32),
            mask=np.stack([it["mask"] for it in items]).astype(np.float32),
            oracle=np.stack([it["oracle"] for it in items]).astype(np.float32),
            action=np.array([it["action"] for it in items], dtype=np.int64),
            logp=np.array([it["logp"] for it in items], dtype=np.float32),
            value=np.array([it["value"] for it in items], dtype=np.float32),
            adv=np.array([it["adv"] for it in items], dtype=np.float32),
            ret=np.array([it["ret"] for it in items], dtype=np.float32),
            terminal_score=np.array([it["terminal_score"] for it in items], dtype=np.float32),
            forced=np.array([it["forced"] for it in items], dtype=np.bool_),
        )
        return batch, stats


@torch.no_grad()
def evaluate_mirror(
    env: MultiProcessVecEnv,
    actor: torch.nn.Module,
    opponent_model: torch.nn.Module | None,
    device: torch.device,
    feature_version: int,
    deals: int,
    first_seed: int,
    learner_seats_per_table: int = 1,
    bird_counts: list[int] | None = None,
    batch_envs: int = 64,
    per_deal_out: np.ndarray | None = None,
):
    """
    独立种子四座轮换确定性评估（始终使用真实抓鸟结算）：
    - learner_seats_per_table = 1: 1 新模型 vs 3 对手（四座轮换）
    - learner_seats_per_table = 3: 3 新模型 vs 1 对手（双向镜像，取 3 位新模型场均净分）
    """
    actor.eval()
    if opponent_model is not None:
        opponent_model.eval()
    opp_role = 1 if opponent_model is not None else 2
    b_list = bird_counts or [4]

    jobs = []
    for d in range(deals):
        seed = first_seed + d
        for seat in range(4):
            if learner_seats_per_table == 1:
                roles = [opp_role, opp_role, opp_role, opp_role]
                roles[seat] = 0
            else:
                roles = [0, 0, 0, 0]
                roles[seat] = opp_role
            jobs.append((d, seed, d % 4, (d % 8) < 4, seat, roles))

    deal_net = np.zeros(deals, dtype=np.float64)
    total_seat_net = 0.0
    total_learner_seats = 0
    wins = dahu = deal_ins = draws = 0
    sample_obs = None
    sample_mask = None

    for start in range(0, len(jobs), batch_envs):
        chunk = jobs[start:start + batch_envs]
        step = env.reset(
            num_envs=len(chunk),
            seed=first_seed,
            feature_version=feature_version,
            bird_counts=b_list,
            auto_reset=False,
            modes=[j[5] for j in chunk],
            seeds=[j[1] for j in chunk],
            dealers=[j[2] for j in chunk],
            kamo_modes=[j[3] for j in chunk],
        )

        def record(fin):
            nonlocal total_seat_net, total_learner_seats, wins, dahu, deal_ins, draws
            for row in fin:
                e = int(row[0])
                deal_idx, _, _, _, _, roles = chunk[e]
                l_seats = [s for s in range(4) if roles[s] == 0]
                net_sum = sum(int(row[2 + s]) for s in l_seats)
                total_seat_net += net_sum
                total_learner_seats += len(l_seats)
                deal_net[deal_idx] += (net_sum / len(l_seats)) / 4.0
                for s in l_seats:
                    wins += (int(row[6]) >> s) & 1
                    dahu += (int(row[7]) >> s) & 1
                    deal_ins += int(int(row[8]) == s)
                draws += int(row[9])

        record(step.finished)
        while len(step.meta) > 0:
            if sample_obs is None and len(step.features) >= 16:
                sample_obs = step.features[:16].copy()
                sample_mask = step.masks[:16].copy()
            roles = step.meta[:, 2]
            actions = np.zeros(len(roles), dtype=np.int32)
            for role_id, net in ((0, actor), (1, opponent_model)):
                idx = np.flatnonzero(roles == role_id)
                if len(idx) == 0 or net is None:
                    continue
                net_in_ch = int(net.body[0].weight.shape[1])
                x = torch.from_numpy(step.features[idx][:, :net_in_ch, :]).to(device)
                m = torch.from_numpy(step.masks[idx]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logits, _, _ = net(x, m)
                act, _ = sample_masked(logits, m, greedy=True)
                actions[idx] = act.cpu().numpy()
            step = env.step(actions)
            record(step.finished)

    total_rounds = deals * 4
    # 可选导出同种子四座平均分，供 4.1 合并两个镜像方向时按种子估计误差。
    if per_deal_out is not None:
        if per_deal_out.shape != (deals,) or total_learner_seats != total_rounds * learner_seats_per_table:
            raise ValueError("镜像评测牌局或输出维度不完整")
        per_deal_out[:] = deal_net
    mean_net = total_seat_net / max(1, total_learner_seats)
    se = float(np.std(deal_net, ddof=1) / math.sqrt(deals)) if deals > 1 else 0.0
    return (
        dict(
            rounds=total_rounds,
            meanNet=round(mean_net, 4),
            ci95=round(1.96 * se, 4),
            winRate=round(wins / max(1, total_learner_seats), 4),
            dahuRate=round(dahu / max(1, total_learner_seats), 4),
            dealInRate=round(deal_ins / max(1, total_learner_seats), 4),
            drawRate=round(draws / max(1, total_rounds), 4),
        ),
        sample_obs,
        sample_mask,
    )


def save_atomic(path: Path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def channels_for_version(feature_version: int) -> int:
    if feature_version == 4:
        return 108
    if feature_version == 3:
        return 92
    return 80 if feature_version == 2 else 64


def export_ppo_onnx(actor, out: Path, feature_version: int, info: dict, sample_obs, sample_mask):
    """按 V1/V2/V3/V4 协议导出 Model_PPO.onnx + model.json，确保服务端与本地 arena.ts 无缝加载。"""
    channels = channels_for_version(feature_version)
    meta = dict(
        featureVersion=feature_version,
        actionVersion=1,
        channels=channels,
        tiles=TILES,
        actionCount=ACTION_COUNT,
        actionIds=ACTION_IDS,
    )
    export_checked(
        actor,
        root=out,
        meta=meta,
        out=out,
        info=info,
        filename="Model_PPO.onnx",
        sample_x=sample_obs,
        sample_mask=sample_mask,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--init-from", type=Path, required=True, help="初始监督/上代 PPO 权重 best.pt")
    parser.add_argument("--extra-opponents", type=Path, nargs="*", default=[], help="常驻历史对手权重列表（支持跨版本 64/80/88ch，如 Gen3/Gen2/Gen1）")
    parser.add_argument("--benchmark-opponent", type=Path, default=None, help="可选强基准对手（如 Gen3 best_ppo.pt），每次评估自动执行 1v3/3v1 镜像对抗")
    parser.add_argument("--out", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--table", type=Path, default=None, help="可选 suit-v1.bin 缓存路径")
    parser.add_argument("--arch", choices=("auto", "v1", "v2", "v3", "v4"), default="auto")
    parser.add_argument("--feature-version", type=int, choices=(0, 1, 2, 3, 4), default=0, help="0=从初始权重自动检测")
    parser.add_argument("--env-workers", type=int, default=0, help="并发 Node.js 进程数（0=自动按 CPU 核心数分配）")
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--critic-warmup", type=int, default=8, help="前 N 轮冻结 Actor 仅预热 Oracle Critic")
    parser.add_argument("--num-envs", type=int, default=320)
    parser.add_argument("--rollout-steps", type=int, default=65536)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--ent-min-coef", type=float, default=0.0, help="<=0 时保持固定 ent-coef；>0 时按 Cosine 衰减至该值")
    parser.add_argument("--react-ent-mult", type=float, default=1.0, help="吃碰杠/海底/开骰等非出牌决策的额外探索熵倍率（Gen 4 推荐 2.5）")
    parser.add_argument("--kl-coef", type=float, default=0.03, help="初始 KL 锚定系数")
    parser.add_argument("--kl-min-coef", type=float, default=0.01, help="后期衰减后的 KL 锚定系数")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--aux-hand-coef", type=float, default=0.5, help="V4 PPO 阶段三家暗手预测辅助头权重")
    parser.add_argument("--aux-wait-coef", type=float, default=0.15, help="V4 PPO 阶段三家听口预测辅助头权重")
    parser.add_argument("--aux-wait-pos-weight", type=float, default=8.0, help="V4 PPO 听口正样本加权")
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--self-play-ratio", type=float, default=0.65)
    parser.add_argument("--pool-ratio", type=float, default=0.25)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--pfsp-temp", type=float, default=2.0)
    parser.add_argument("--bird-counts", type=str, default="4", help="训练抓鸟档位，如 '4' 或 '0,2,4,6'")
    parser.add_argument("--no-bird-denoise", action="store_true", help="关闭期望抓鸟去噪，改用原始随机鸟分")
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=0, help="写入云盘 last_ppo.pt 的间隔轮数（0=跟随 eval-interval，避免 FUSE 卡顿）")
    parser.add_argument("--eval-deals", type=int, default=64)
    parser.add_argument("--seed", type=int, default=40261223)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    bird_counts = [int(x.strip()) for x in args.bird_counts.split(",") if x.strip()]
    require(all(b in (0, 2, 4, 6) for b in bird_counts), "bird-counts 只支持 0,2,4,6")

    if args.env_workers <= 0:
        cpu_n = os.cpu_count() or 4
        args.env_workers = max(2, min(12, cpu_n - 2)) if cpu_n >= 4 else 1
    if args.save_interval <= 0:
        args.save_interval = args.eval_interval

    if args.smoke:
        args.updates = 2
        args.critic_warmup = 1
        args.env_workers = min(2, args.env_workers)
        args.num_envs = 16
        args.rollout_steps = 512
        args.ppo_epochs = 2
        args.minibatch = 128
        args.eval_interval = 1
        args.save_interval = 1
        args.eval_deals = 4
        args.out = args.out / "smoke"

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
    require("model" in init_ckpt, "初始权重缺少 model 键")

    # 自动识别 V1 (64ch)、V2 (80ch, W=192)、V3 Pro (92ch, W=256) 或 V4 (108ch, 读河辅助头+分布价值)
    in_ch = int(init_ckpt["model"]["body.0.weight"].shape[1])
    out_w = int(init_ckpt["model"]["body.0.weight"].shape[0])
    inferred_fv = 4 if in_ch == 108 else (3 if in_ch == 92 else (2 if in_ch == 80 else 1))
    has_v4_heads = "aux_hand.weight" in init_ckpt["model"] or in_ch == 108
    inferred_arch = (
        "v4" if has_v4_heads else
        ("v3" if out_w >= 256 else ("v2" if out_w >= 192 or any(k.startswith("transformer.") for k in init_ckpt["model"]) else "v1"))
    )
    feature_version = args.feature_version if args.feature_version > 0 else init_ckpt.get("featureVersion", inferred_fv)
    arch = init_ckpt.get("arch", inferred_arch) if args.arch == "auto" else args.arch
    channels = channels_for_version(feature_version)
    oracle_ch = 19 if feature_version == 4 else 16
    require(in_ch == channels, f"初始权重通道数({in_ch})与 featureVersion={feature_version}({channels})不符")

    actor = build_actor(arch, in_channels=channels).to(device)
    actor.load_state_dict(init_ckpt["model"])
    ref_actor = copy.deepcopy(actor).to(device).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    critic = build_critic(arch, in_channels=channels).to(device)
    if "critic" in init_ckpt:
        critic.load_state_dict(init_ckpt["critic"])
        print(f"[PPO] 已加载预训练 OracleCritic ({arch}, {channels}+{oracle_ch}ch)", flush=True)
    else:
        critic.init_from_actor(actor)
        print(f"[PPO] 从初始策略热启动 OracleCritic ({arch}, {channels}+{oracle_ch}ch，Oracle 通道零初始化)", flush=True)

    print(
        f"[PPO] 设备={device} arch={arch} featureV={feature_version} workers={args.env_workers} "
        f"envs={args.num_envs} rollout={args.rollout_steps} birds={bird_counts} denoise={not args.no_bird_denoise} "
        f"ratio={args.self_play_ratio:.2f}/{args.pool_ratio:.2f}/{max(0.0, 1 - args.self_play_ratio - args.pool_ratio):.2f}",
        flush=True,
    )

    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    def infer_ckpt_spec(ckpt_dict: dict) -> tuple[str, int]:
        sd = ckpt_dict["model"]
        ch = int(sd["body.0.weight"].shape[1])
        width = int(sd["body.0.weight"].shape[0])
        if ckpt_dict.get("arch") in ("v1", "v2", "v3", "v4", "v4_lite", "v4_small", "v4_tiny"):
            inferred_arch = ckpt_dict["arch"]
        elif ch == 108 or "aux_hand.weight" in sd:
            if width <= 96:
                inferred_arch = "v4_tiny"
            elif width <= 128:
                inferred_arch = "v4_small"
            elif width <= 192:
                inferred_arch = "v4_lite"
            else:
                inferred_arch = "v4"
        elif width >= 256:
            inferred_arch = "v3"
        elif width >= 192 or any(k.startswith("transformer.") for k in sd):
            inferred_arch = "v2"
        else:
            inferred_arch = "v1"
        return inferred_arch, ch

    pfsp = PFSPPool(max_size=args.pool_size, temp=args.pfsp_temp)
    pfsp.add("anchor", ref_actor.state_dict(), arch=arch, in_channels=channels, pinned=True)
    for extra_path in args.extra_opponents:
        if extra_path.is_file():
            ec = torch.load(extra_path, map_location="cpu", weights_only=True)
            if "model" in ec:
                ec_arch, ec_ch = infer_ckpt_spec(ec)
                if ec_ch <= channels:
                    label = extra_path.parent.name + "_" + extra_path.stem
                    pfsp.add(label, ec["model"], arch=ec_arch, in_channels=ec_ch, pinned=True)
                    print(f"[PPO] 已加入跨代常驻对手: {label} ({ec_arch}, {ec_ch}ch <- {extra_path})", flush=True)
                else:
                    print(f"[PPO] 跳过更高维度对手 {extra_path} ({ec_ch}ch > {channels}ch)", flush=True)

    bench_net = None
    bench_name = ""
    if args.benchmark_opponent is not None and args.benchmark_opponent.is_file():
        bc = torch.load(args.benchmark_opponent, map_location="cpu", weights_only=True)
        if "model" in bc:
            b_arch, b_ch = infer_ckpt_spec(bc)
            if b_ch <= channels:
                bench_net = build_actor(b_arch, in_channels=b_ch).to(device).eval()
                bench_net.load_state_dict(bc["model"])
                for p in bench_net.parameters():
                    p.requires_grad_(False)
                bench_name = args.benchmark_opponent.parent.name + "_" + args.benchmark_opponent.stem
                print(f"[PPO] 已加载强基准镜像对手: {bench_name} ({b_arch}, {b_ch}ch)", flush=True)

    opp_nets: dict[tuple[str, int], torch.nn.Module] = {
        (arch, channels): build_actor(arch, in_channels=channels).to(device).eval()
    }

    def get_opp_net(entry: dict) -> tuple[torch.nn.Module, int]:
        e_arch = entry.get("arch", arch)
        e_ch = int(entry.get("in_channels", channels))
        key = (e_arch, e_ch)
        if key not in opp_nets:
            opp_nets[key] = build_actor(e_arch, in_channels=e_ch).to(device).eval()
        net = opp_nets[key]
        net.load_state_dict(entry["state"])
        return net, e_ch

    start_update = 1
    best_eval_score = -1e9
    history = []
    last_pt = args.out / "last_ppo.pt"
    best_pt = args.out / "best_ppo.pt"

    if args.resume and last_pt.exists():
        saved = torch.load(last_pt, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["model"])
        critic.load_state_dict(saved["critic"])
        actor_opt.load_state_dict(saved["actorOpt"])
        critic_opt.load_state_dict(saved["criticOpt"])
        scaler.load_state_dict(saved["scaler"])
        start_update = saved["update"] + 1
        best_eval_score = saved.get("bestEvalScore", -1e9)
        history = saved.get("history", [])
        if "pfsp" in saved:
            pfsp.entries = saved["pfsp"]
        print(f"[PPO] 已从第 {start_update - 1} 轮恢复 (bestEval={best_eval_score:+.3f})", flush=True)

    modes = build_env_modes(args.num_envs, args.self_play_ratio, args.pool_ratio)
    store = TrajectoryStore(gamma=args.gamma, gae_lambda=args.gae_lambda, bird_denoise=not args.no_bird_denoise)

    total_games = sum(h.get("rounds", 0) for h in history)
    session_start = perf_counter()
    session_updates = 0

    with MultiProcessVecEnv(args.repo, workers=args.env_workers, table_path=args.table) as train_env, \
         MultiProcessVecEnv(args.repo, workers=max(1, min(4, args.env_workers)), table_path=args.table) as eval_env:
        step = train_env.reset(
            num_envs=args.num_envs,
            seed=args.seed + start_update * 10000,
            feature_version=feature_version,
            bird_counts=bird_counts,
            modes=modes,
        )
        last_sample_obs = None
        last_sample_mask = None

        for update in range(start_update, args.updates + 1):
            t_roll = perf_counter()
            actor.eval()
            critic.eval()
            opp_idx = pfsp.sample()
            opp_entry = pfsp.entries[opp_idx]
            opp_name = opp_entry["name"]
            cur_opp_net, cur_opp_ch = get_opp_net(opp_entry)
            sim_steps = 0

            with torch.no_grad():
                while store.count() < args.rollout_steps:
                    roles = step.meta[:, 2]
                    actions = np.zeros(len(roles), dtype=np.int32)

                    l_idx = np.flatnonzero(roles == 0)
                    if len(l_idx) > 0:
                        lx = torch.from_numpy(step.features[l_idx]).to(device)
                        lm = torch.from_numpy(step.masks[l_idx]).to(device)
                        lo = torch.from_numpy(step.oracle[l_idx]).to(device)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            logits, _, _ = actor(lx, lm)
                            vals = critic(lx, lo)[:, 0] / SCORE_SCALE
                        act, logp = sample_masked(logits, lm, temperature=args.temperature, greedy=False)
                        act_np = act.cpu().numpy()
                        logp_np = logp.cpu().numpy()
                        vals_np = vals.float().cpu().numpy()
                        actions[l_idx] = act_np
                        if last_sample_obs is None and len(l_idx) >= 16:
                            last_sample_obs = step.features[l_idx[:16]].copy()
                            last_sample_mask = step.masks[l_idx[:16]].copy()
                        for k, row_i in enumerate(l_idx):
                            env_id, seat, _, forced = step.meta[row_i]
                            store.add_step(
                                int(env_id), int(seat),
                                step.features[row_i], step.masks[row_i], step.oracle[row_i],
                                int(act_np[k]), float(logp_np[k]), float(vals_np[k]), int(forced),
                            )

                    o_idx = np.flatnonzero(roles == 1)
                    if len(o_idx) > 0:
                        ox = torch.from_numpy(step.features[o_idx][:, :cur_opp_ch, :]).to(device)
                        om = torch.from_numpy(step.masks[o_idx]).to(device)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            ologits, _, _ = cur_opp_net(ox, om)
                        oact, _ = sample_masked(ologits, om, temperature=1.0, greedy=False)
                        actions[o_idx] = oact.cpu().numpy()

                    step = train_env.step(actions)
                    sim_steps += step.step_total
                    for fin in step.finished:
                        store.finish_round(fin, modes)

            roll_sec = perf_counter() - t_roll
            batch, rstats = store.pop_batch()
            if rstats["pool_rounds"] > 0:
                pfsp.update_score(opp_idx, rstats["pool_learner_net"] / rstats["pool_rounds"], rstats["pool_rounds"])
            n_samples = len(batch["action"])

            adv = batch["adv"]
            free_np = ~batch["forced"]
            if free_np.sum() > 1:
                adv = (adv - adv[free_np].mean()) / (adv[free_np].std() + 1e-8)
            else:
                adv = adv - adv.mean()

            obs_t = torch.from_numpy(batch["obs"]).to(device)
            mask_t = torch.from_numpy(batch["mask"]).to(device)
            oracle_t = torch.from_numpy(batch["oracle"]).to(device)
            act_t = torch.from_numpy(batch["action"]).to(device)
            old_logp_t = torch.from_numpy(batch["logp"]).to(device)
            old_val_t = torch.from_numpy(batch["value"]).to(device)
            adv_t = torch.from_numpy(adv.astype(np.float32)).to(device)
            ret_t = torch.from_numpy(batch["ret"]).to(device)
            tscore_t = torch.from_numpy(batch["terminal_score"]).to(device)
            free_t = torch.from_numpy(free_np).to(device)

            is_warmup = update <= args.critic_warmup
            ppo_total = max(1, args.updates - args.critic_warmup)
            if is_warmup:
                cur_actor_lr = 0.0
                cur_critic_lr = args.critic_lr
                cur_kl_coef = args.kl_coef
                cur_ent_coef = args.ent_coef
                actor.eval()
            else:
                ppo_step = update - args.critic_warmup
                actor_warm = max(1, int(ppo_total * 0.05))
                cur_actor_lr = ppo_cosine(ppo_step, ppo_total, args.lr, args.lr * args.min_lr_ratio, args.schedule, actor_warm)
                cur_critic_lr = ppo_cosine(ppo_step, ppo_total, args.critic_lr, args.critic_lr * args.min_lr_ratio, args.schedule, 0)
                cur_kl_coef = ppo_cosine(ppo_step, ppo_total, args.kl_coef, args.kl_min_coef, args.schedule, 0)
                cur_ent_coef = (
                    ppo_cosine(ppo_step, ppo_total, args.ent_coef, args.ent_min_coef, args.schedule, 0)
                    if args.ent_min_coef > 0.0
                    else args.ent_coef
                )
                actor.train()

            for pg in actor_opt.param_groups:
                pg["lr"] = cur_actor_lr
            for pg in critic_opt.param_groups:
                pg["lr"] = cur_critic_lr
            critic.train()

            ref_logp_all = None
            if not is_warmup:
                with torch.no_grad():
                    chunks = []
                    for s0 in range(0, n_samples, args.minibatch):
                        s1 = min(n_samples, s0 + args.minibatch)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            rl, _, _ = ref_actor(obs_t[s0:s1], mask_t[s0:s1])
                        rlp, _ = masked_log_probs(rl, mask_t[s0:s1])
                        chunks.append(rlp)
                    ref_logp_all = torch.cat(chunks, dim=0)

            t_opt = perf_counter()
            p_loss_sum = v_loss_sum = ent_sum = kl_sum = clip_frac_sum = oracle_mae_sum = 0.0
            aux_hand_sum = aux_wait_sum = 0.0
            mb_count = 0
            is_v4_actor = hasattr(actor, "forward_train")
            is_v4_critic = hasattr(critic, "forward_dist")
            aux_wait_pw = torch.tensor(args.aux_wait_pos_weight, device=device, dtype=torch.float32)

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(n_samples, device=device)
                for s0 in range(0, n_samples, args.minibatch):
                    idx = perm[s0:s0 + args.minibatch]
                    bx, bm, bo = obs_t[idx], mask_t[idx], oracle_t[idx]
                    ba, bold_lp, bold_v = act_t[idx], old_logp_t[idx], old_val_t[idx]
                    badv, bret, btscore, bfree = adv_t[idx], ret_t[idx], tscore_t[idx], free_t[idx]

                    critic_opt.zero_grad(set_to_none=True)
                    if is_warmup:
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            if is_v4_critic:
                                c_exp, c_val_logits = critic.forward_dist(bx, bo)
                                c_val = c_exp[:, 0] / SCORE_SCALE
                            else:
                                c_val = critic(bx, bo)[:, 0] / SCORE_SCALE
                                c_val_logits = None
                        if is_v4_critic:
                            v_loss = 0.35 * two_hot_value_loss(c_val_logits, bret * SCORE_SCALE) + 0.25 * (c_val - bret).square().mean()
                        else:
                            v_loss = 0.5 * (c_val - bret).square().mean()
                        scaler.scale(v_loss).backward()
                        scaler.unscale_(critic_opt)
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                        scaler.step(critic_opt)
                        scaler.update()
                        with torch.no_grad():
                            v_loss_sum += float(v_loss.item())
                            oracle_mae_sum += float(((c_val - bret).abs() * SCORE_SCALE).mean().item())
                            mb_count += 1
                        continue

                    bref_lp = ref_logp_all[idx]
                    actor_opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        if is_v4_actor:
                            logits, pub_val, _, pub_val_logits, aux_hand_pred, aux_wait_logits = actor.forward_train(bx, bm)
                        else:
                            logits, pub_val, _ = actor(bx, bm)
                            pub_val_logits = aux_hand_pred = aux_wait_logits = None
                        if is_v4_critic:
                            c_exp, c_val_logits = critic.forward_dist(bx, bo)
                            c_val = c_exp[:, 0] / SCORE_SCALE
                        else:
                            c_val = critic(bx, bo)[:, 0] / SCORE_SCALE
                            c_val_logits = None

                    logp, probs = masked_log_probs(logits, bm)
                    new_lp = logp.gather(1, ba.unsqueeze(1)).squeeze(1)
                    ratio = (new_lp - bold_lp).exp()
                    surr1 = ratio * badv
                    surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * badv
                    free_f = bfree.float()
                    free_denom = free_f.sum().clamp(min=1.0)
                    policy_loss = -(torch.minimum(surr1, surr2) * free_f).sum() / free_denom

                    entropy = -(probs * logp.clamp(min=-30.0) * bm).sum(dim=-1)
                    ent_mean = (entropy * free_f).sum() / free_denom
                    if args.react_ent_mult > 1.0:
                        # ch 37 为 discard 阶段标志，ch 63 为可开骰标志：放大非出牌与开骰分支探索，打破全求人/海底/开骰死锁
                        special_f = ((bx[:, 37, 0] < 0.5) | (bx[:, 63, 0] > 0.5)).float()
                        ent_weight = 1.0 + (args.react_ent_mult - 1.0) * special_f
                        ent_obj = (entropy * ent_weight * free_f).sum() / free_denom
                    else:
                        ent_obj = ent_mean
                    kl_sl = (probs * (logp - bref_lp).clamp(-30.0, 30.0) * bm).sum(dim=-1)
                    kl_mean = (kl_sl * free_f).sum() / free_denom

                    if is_v4_actor:
                        pub_v_loss = 0.3 * two_hot_value_loss(pub_val_logits, btscore)
                        aux_hand_l = F.smooth_l1_loss(aux_hand_pred, bo[:, [0, 4, 8], :], beta=0.1)
                        aux_wait_l = (
                            F.binary_cross_entropy_with_logits(aux_wait_logits, bo[:, 16:19, :], pos_weight=aux_wait_pw)
                            if bo.shape[1] >= 19
                            else torch.zeros((), device=device)
                        )
                        actor_loss = (
                            policy_loss
                            - cur_ent_coef * ent_obj
                            + cur_kl_coef * kl_mean
                            + 0.1 * pub_v_loss
                            + args.aux_hand_coef * aux_hand_l
                            + args.aux_wait_coef * aux_wait_l
                        )
                    else:
                        pub_v_loss = ((pub_val[:, 0] - btscore) / SCORE_SCALE).square().mean()
                        aux_hand_l = aux_wait_l = None
                        actor_loss = policy_loss - cur_ent_coef * ent_obj + cur_kl_coef * kl_mean + 0.1 * pub_v_loss

                    v_clipped = bold_v + (c_val - bold_v).clamp(-args.clip_eps, args.clip_eps)
                    v_mse = 0.5 * torch.maximum((c_val - bret).square(), (v_clipped - bret).square()).mean()
                    v_loss = 0.35 * two_hot_value_loss(c_val_logits, bret * SCORE_SCALE) + 0.5 * v_mse if is_v4_critic else v_mse
                    total_loss = actor_loss + args.vf_coef * v_loss

                    scaler.scale(total_loss).backward()
                    scaler.unscale_(actor_opt)
                    scaler.unscale_(critic_opt)
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    scaler.step(actor_opt)
                    scaler.step(critic_opt)
                    scaler.update()

                    with torch.no_grad():
                        p_loss_sum += float(policy_loss.item())
                        v_loss_sum += float(v_loss.item())
                        oracle_mae_sum += float(((c_val - bret).abs() * SCORE_SCALE).mean().item())
                        ent_sum += float(ent_mean.item())
                        kl_sum += float(kl_mean.item())
                        clip_frac_sum += float((((ratio - 1.0).abs() > args.clip_eps).float() * free_f).sum().item() / free_denom.item())
                        if aux_hand_l is not None:
                            aux_hand_sum += float(aux_hand_l.item())
                        if aux_wait_l is not None:
                            aux_wait_sum += float(aux_wait_l.item())
                        mb_count += 1

            opt_sec = perf_counter() - t_opt
            total_games += rstats["rounds"]
            session_updates += 1
            elapsed = max(1e-6, perf_counter() - session_start)
            eta_min = (args.updates - update) * (elapsed / session_updates) / 60.0
            free_tot = max(1, rstats["total_free"])
            rec = dict(
                update=update,
                phase="critic_warmup" if is_warmup else "ppo",
                opp=opp_name,
                samples=n_samples,
                rounds=rstats["rounds"],
                totalGames=total_games,
                simStepsPerSec=round(sim_steps / max(1e-6, roll_sec), 1),
                rollSec=round(roll_sec, 2),
                optSec=round(opt_sec, 2),
                etaMin=round(eta_min, 1),
                actorLr=round(cur_actor_lr, 7),
                klCoef=round(cur_kl_coef, 5),
                policyLoss=round(p_loss_sum / max(1, mb_count), 5),
                valueLoss=round(v_loss_sum / max(1, mb_count), 5),
                oracleMAE=round(oracle_mae_sum / max(1, mb_count), 3),
                entropy=round(ent_sum / max(1, mb_count), 4),
                klToAnchor=round(kl_sum / max(1, mb_count), 4),
                clipFrac=round(clip_frac_sum / max(1, mb_count), 4),
                kaiShaiRate=round(rstats["kai_shai"] / free_tot, 4),
                gangRate=round(rstats["gang"] / free_tot, 4),
                meldRate=round(rstats["meld"] / free_tot, 4),
                chiRate=round(rstats["chi"] / free_tot, 4),
                pengRate=round(rstats["peng"] / free_tot, 4),
                haidiDrawRate=round(rstats["haidi_draw"] / max(1, rstats["haidi_opps"]), 4) if rstats["haidi_opps"] else 0.0,
            )
            if is_v4_actor and not is_warmup:
                rec["auxHandLoss"] = round(aux_hand_sum / max(1, mb_count), 5)
                rec["auxWaitLoss"] = round(aux_wait_sum / max(1, mb_count), 5)

            should_eval = (not is_warmup) and (
                (update - args.critic_warmup) % args.eval_interval == 0 or update == args.updates
            )
            if should_eval:
                pfsp.add(f"u{update}", actor.state_dict(), arch=arch, in_channels=channels, pinned=False)
                vs_gen0, s_obs, s_mask = evaluate_mirror(
                    eval_env, actor, None, device, feature_version,
                    deals=args.eval_deals, first_seed=31000000, learner_seats_per_table=1, bird_counts=bird_counts,
                )
                vs_anchor_1v3, _, _ = evaluate_mirror(
                    eval_env, actor, ref_actor, device, feature_version,
                    deals=args.eval_deals, first_seed=32000000, learner_seats_per_table=1, bird_counts=bird_counts,
                )
                vs_anchor_3v1, _, _ = evaluate_mirror(
                    eval_env, actor, ref_actor, device, feature_version,
                    deals=args.eval_deals, first_seed=33000000, learner_seats_per_table=3, bird_counts=bird_counts,
                )
                mirror_net = 0.5 * (vs_anchor_1v3["meanNet"] + vs_anchor_3v1["meanNet"])
                rec["evalVsGen0"] = vs_gen0
                rec["evalVsAnchor1v3"] = vs_anchor_1v3
                rec["evalVsAnchor3v1"] = vs_anchor_3v1
                rec["mirrorAnchorNet"] = round(mirror_net, 4)

                bench_mirror = None
                if bench_net is not None:
                    vs_b_1v3, _, _ = evaluate_mirror(
                        eval_env, actor, bench_net, device, feature_version,
                        deals=args.eval_deals, first_seed=34000000, learner_seats_per_table=1, bird_counts=bird_counts,
                    )
                    vs_b_3v1, _, _ = evaluate_mirror(
                        eval_env, actor, bench_net, device, feature_version,
                        deals=args.eval_deals, first_seed=35000000, learner_seats_per_table=3, bird_counts=bird_counts,
                    )
                    bench_mirror = 0.5 * (vs_b_1v3["meanNet"] + vs_b_3v1["meanNet"])
                    rec["benchmarkName"] = bench_name
                    rec["evalVsBench1v3"] = vs_b_1v3
                    rec["evalVsBench3v1"] = vs_b_3v1
                    rec["mirrorBenchNet"] = round(bench_mirror, 4)

                rec["pfsp"] = pfsp.summary()
                if s_obs is not None:
                    last_sample_obs, last_sample_mask = s_obs, s_mask

                eval_score = (
                    0.5 * bench_mirror + 0.4 * mirror_net + 0.1 * vs_gen0["meanNet"]
                    if bench_mirror is not None
                    else 0.8 * mirror_net + 0.2 * vs_gen0["meanNet"]
                )
                if eval_score > best_eval_score:
                    best_eval_score = eval_score
                    best_state = dict(
                        update=update,
                        arch=arch,
                        featureVersion=feature_version,
                        channels=channels,
                        model={k: v.cpu() for k, v in actor.state_dict().items()},
                        critic={k: v.cpu() for k, v in critic.state_dict().items()},
                        evalVsGen0=vs_gen0,
                        evalVsAnchor1v3=vs_anchor_1v3,
                        evalVsAnchor3v1=vs_anchor_3v1,
                        smoke=args.smoke,
                    )
                    save_atomic(best_pt, best_state)
                    if last_sample_obs is not None and last_sample_mask is not None:
                        extra_meta = {}
                        if bench_mirror is not None:
                            extra_meta = dict(
                                benchmarkName=bench_name,
                                evalVsBench1v3=rec["evalVsBench1v3"],
                                evalVsBench3v1=rec["evalVsBench3v1"],
                                mirrorBenchNet=rec["mirrorBenchNet"],
                            )
                        export_ppo_onnx(
                            copy.deepcopy(actor).cpu(),
                            args.out,
                            feature_version,
                            dict(
                                teacher=f"ppo-selfplay-{arch}",
                                arch=arch,
                                smoke=args.smoke,
                                epoch=update,
                                evalVsGen0=vs_gen0,
                                evalVsAnchor1v3=vs_anchor_1v3,
                                evalVsAnchor3v1=vs_anchor_3v1,
                                **extra_meta,
                            ),
                            last_sample_obs,
                            last_sample_mask,
                        )

            history.append(rec)
            print(f"[PPO #{update}/{args.updates}] {json.dumps(rec, ensure_ascii=False)}", flush=True)
            if update % args.save_interval == 0 or update == args.updates or should_eval:
                save_atomic(
                    last_pt,
                    dict(
                        update=update,
                        arch=arch,
                        featureVersion=feature_version,
                        channels=channels,
                        bestEvalScore=best_eval_score,
                        model={k: v.cpu() for k, v in actor.state_dict().items()},
                        critic={k: v.cpu() for k, v in critic.state_dict().items()},
                        actorOpt=actor_opt.state_dict(),
                        criticOpt=critic_opt.state_dict(),
                        scaler=scaler.state_dict(),
                        pfsp=pfsp.entries,
                        history=history,
                    ),
                )
                (args.out / "ppo_history.json").write_text(
                    json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
                )

    print("[PPO] 训练流程完成，输出目录:", args.out, flush=True)


if __name__ == "__main__":
    main()
