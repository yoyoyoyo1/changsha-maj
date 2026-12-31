"""Gen 6 ExIt 旗舰架构（V7 176ch 纯空间平面 + 12×ResSE + 4×等变 Tile Attn + Attention Pooling + Target-Aware 吃碰头 + Dueling 2-Layer Action-Q）。

设计目标（彻底放弃 PPO，专为 CRN 反事实搜索蒸馏与纯监督学习打造）：
1. 严格 6× 花色置换等变：屏蔽 ch 9..11 绝对花色，所有 176 通道与 171 动作均满足置换等变；
2. 彻底打通吃/碰/杠/过信息瓶颈：通过 ch 168..171 精确路线掩码与 ch 112..115 副露后最优切牌位图，
   以纯 MatMul 提取被鸣牌 + 搭子 + 副露后切牌 token，直接送入 Target-Aware Call Head；
3. 100% 兼容 pureOnnx.ts 与 Wasm SIMD128 算子集，导出标准 2 输入 11 输出（与 4.2 线上协议无缝对接）；
4. 零 PPO、纯监督学习损失：
   - Pairwise 反事实 ΔQ 差价损失（把 100% 梯度打在动作相对收益差上）；
   - 绝对 Q 损失 + 零方差精确点炮 dealin_future 监督；
   - 基于 CRN Q_cf 的 Boltzmann / Soft-Q 策略改进 KL 蒸馏（保留未评估动作尾部，永不崩熵）；
   - 剥离起手胡沉没分，Value 与 Q 统一预测纯未来去噪期望净分。
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

V7_CHANNELS = 176
ORACLE_CHANNELS = 19
EMBEDDING = 128
G6_WIDTH = 256
G6_CONV_BLOCKS = 12
G6_ATTN_LAYERS = 4
G6_ATTN_HEADS = 8
VALUE_BINS = 21
VALUE_MIN = -40.0
VALUE_MAX = 40.0
SCORE_SCALE = 16.0

SUIT_PERMS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def two_hot_value_loss(val_logits: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
    """21 档 Two-Hot 分布价值交叉熵损失，对大胡/抓鸟重尾分布梯度极稳健。"""
    logits = val_logits.float()
    num_bins = logits.shape[-1]
    step = (VALUE_MAX - VALUE_MIN) / float(num_bins - 1)
    clamped = target_scores.float().clamp(VALUE_MIN, VALUE_MAX)
    pos = (clamped - VALUE_MIN) / step
    lo = pos.floor().long().clamp(0, num_bins - 2)
    hi = lo + 1
    w_hi = (pos - lo.float()).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi
    target = torch.zeros_like(logits)
    target.scatter_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
    target.scatter_add_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
    return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    masked = logits.float().masked_fill(mask < 0.5, -1e9)
    logp = F.log_softmax(masked, dim=-1)
    probs = torch.where(mask > 0.5, logp.exp(), torch.zeros_like(logp))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return logp, probs


def average_masked(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.float()
    return (values.float() * w).sum() / w.sum().clamp_min(1.0)


def logit_excess_penalty(
    logits: torch.Tensor,
    mask: torch.Tensor,
    discard_thr: float = 5.0,
    call_thr: float = 4.0,
) -> torch.Tensor:
    """温和防止合法动作 Logit 极化爆炸，保护策略校准度与温度采样质感。"""
    legal = mask > 0.5
    cnt = legal.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_l = torch.where(legal, logits.float(), torch.zeros_like(logits.float())).sum(dim=1, keepdim=True) / cnt
    centered = torch.where(legal, logits.float() - mean_l, torch.zeros_like(logits.float()))
    is_call = (mask[:, 162:166].sum(dim=1, keepdim=True) > 0.5)
    thr = torch.where(is_call, logits.new_tensor(call_thr), logits.new_tensor(discard_thr))
    excess = F.relu(centered.abs() - thr).square()
    free = (mask.sum(dim=1) > 1.5).float()
    return average_masked((excess * legal.float()).sum(dim=1) / cnt.squeeze(1), free)


def _build_tile_rel_buffers():
    idx = torch.arange(27)
    suits = idx // 9
    ranks = idx % 9
    same_tile = (idx[:, None] == idx[None, :]).float()
    same_suit = (suits[:, None] == suits[None, :]).float()
    same_rank = (ranks[:, None] == ranks[None, :]).float()
    return same_tile, same_suit, same_rank


class ResidualSE(nn.Module):
    """三门花色共享 9 阶 1D 卷积 + 跨花色全局通道注意力（ONNX 导出时 BN 自动融合零开销）。"""

    def __init__(self, width: int = G6_WIDTH):
        super().__init__()
        self.width = width
        self.local = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
        )
        self.gate = nn.Sequential(
            nn.Linear(width, max(16, width // 8)),
            nn.SiLU(),
            nn.Linear(max(16, width // 8), width),
            nn.Sigmoid(),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.local(x).reshape(-1, 3, self.width, 9)
        gate = self.gate(z.mean(dim=(1, 3)))
        return self.act(x + (z * gate[:, None, :, None]).reshape(-1, self.width, 9))


class EquivariantTileAttnBlock(nn.Module):
    """严格 6× 花色置换等变 27-Tile 自注意力（纯 MatMul/Softmax/LayerNorm，100% 兼容 pureOnnx.ts）。"""

    def __init__(self, width: int = G6_WIDTH, heads: int = G6_ATTN_HEADS):
        super().__init__()
        if width % heads != 0:
            raise ValueError("width 必须整除 heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
        )
        same_tile, same_suit, same_rank = _build_tile_rel_buffers()
        self.register_buffer("same_tile_m", same_tile)
        self.register_buffer("same_suit_other_m", same_suit - same_tile)
        self.register_buffer("same_rank_other_m", same_rank - same_tile)
        self.bias_self = nn.Parameter(torch.zeros(heads, 1, 1))
        self.bias_suit = nn.Parameter(torch.zeros(heads, 1, 1))
        self.bias_rank = nn.Parameter(torch.zeros(heads, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, width = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rel_bias = (
            self.bias_self * self.same_tile_m.unsqueeze(0)
            + self.bias_suit * self.same_suit_other_m.unsqueeze(0)
            + self.bias_rank * self.same_rank_other_m.unsqueeze(0)
        ).unsqueeze(0)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + rel_bias
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq, width)
        x = x + self.proj(out)
        return x + self.ffn(self.norm2(x))


class Gen6ExIt(nn.Module):
    """Gen 6 ExIt 主网络：176ch 空间平面 + Target-Aware 吃碰头 + 2-Layer Dueling Q + 11 项公开输出。"""

    def __init__(
        self,
        in_channels: int = V7_CHANNELS,
        width: int = G6_WIDTH,
        conv_blocks: int = G6_CONV_BLOCKS,
        attn_layers: int = G6_ATTN_LAYERS,
        heads: int = G6_ATTN_HEADS,
        value_bins: int = VALUE_BINS,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.value_bins = value_bins

        suit_mask = torch.ones(1, in_channels, 1)
        suit_mask[:, 9:12, :] = 0.0
        self.register_buffer("suit_neutral_mask", suit_mask)
        self.register_buffer(
            "val_bins",
            torch.linspace(VALUE_MIN, VALUE_MAX, value_bins).unsqueeze(1),
        )

        # 3×9 花色共享深空间卷积塔
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
        )
        self.res_blocks = nn.Sequential(*[ResidualSE(width) for _ in range(conv_blocks)])

        # 27-Tile 严格等变全局交互 + 双路池化（均值池化 + 注意力池化）
        self.rank_embed = nn.Parameter(torch.zeros(1, 1, 9, width))
        nn.init.normal_(self.rank_embed, std=0.02)
        self.attn_tail = nn.Sequential(*[EquivariantTileAttnBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.pool_attn = nn.Linear(width, 1)
        self.embed = nn.Sequential(nn.Linear(width * 2, EMBEDDING), nn.SiLU())

        # 21 档分布未来价值头
        self.value = nn.Linear(EMBEDDING, value_bins)

        # 1) 牌位动作头（0..161: discard, ting, an_gang, bu_gang, kai_shai, midway_sixi）
        self.tile_pol = nn.Linear(width, 6)
        self.tile_pol_ctx = nn.Linear(EMBEDDING, 6)
        self.tile_q_fc1 = nn.Linear(width, 128)
        self.tile_q_fc2 = nn.Linear(128, 6)
        self.tile_q_ctx = nn.Linear(EMBEDDING, 6)

        # 2) Target-Aware 吃碰路线头（162..165: chi_low, chi_mid, chi_high, peng）
        #    显式消费 [emb(128), route_tok(256), post_discard_tok(256)] + 独立路线类型嵌入
        self.call_fc1 = nn.Linear(EMBEDDING + width * 2, 128)
        self.route_type_embed = nn.Parameter(torch.zeros(1, 4, 128))
        nn.init.normal_(self.route_type_embed, std=0.02)
        self.call_pol = nn.Linear(128, 1)
        self.call_q = nn.Linear(128, 1)

        # 3) Target-Aware 特殊动作头（166..170: gang, hu, pass, qishou_hu, haidi）
        #    显式消费 [emb(128), offered_tile_tok(256)]
        self.spec_fc1 = nn.Linear(EMBEDDING + width, 128)
        self.spec_pol = nn.Linear(128, 5)
        self.spec_q = nn.Linear(128, 5)

        # 4) 8 项公开读牌与防守辅助头（完全兼容五档难度、读牌雷达与复盘教练）
        self.danger = nn.Linear(width, 1)
        self.opp = nn.Linear(width, 3)
        self.plan = nn.Linear(width, 4)
        self.aux_hand = nn.Linear(width, 3)
        self.aux_wait = nn.Linear(width, 3)
        self.opp_tenpai = nn.Linear(EMBEDDING, 3)
        self.opp_threat = nn.Linear(EMBEDDING, 3)

        # 零初始化 Q 残差头保证初期与 Value 平滑对齐
        for layer in (self.tile_q_fc2, self.tile_q_ctx, self.call_q, self.spec_q):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.danger.bias, -4.0)
        nn.init.constant_(self.opp_tenpai.bias, -2.0)

    def _encode_trunk(self, features: torch.Tensor):
        x = features * self.suit_neutral_mask
        suits = x.reshape(-1, self.in_channels, 3, 9).transpose(1, 2).reshape(-1, self.in_channels, 9)
        h = self.res_blocks(self.stem(suits))
        t_conv = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        pos = self.rank_embed.expand(1, 3, 9, self.width).reshape(1, 27, self.width)
        t = self.final_norm(self.attn_tail(t_conv + pos))

        # 均值池化 + 注意力池化（严格 6× 花色等变，纯 MatMul+Softmax）
        mean_emb = t.mean(dim=1)
        pool_w = torch.softmax(self.pool_attn(t).squeeze(-1), dim=-1)
        attn_emb = torch.matmul(pool_w.unsqueeze(1), t).squeeze(1)
        emb = self.embed(torch.cat([mean_emb, attn_emb], dim=1))
        return x, t, emb

    def all_heads(self, features: torch.Tensor, legal_action_mask: torch.Tensor):
        x, t, emb = self._encode_trunk(features)

        val_logits = self.value(emb).float()
        val_probs = torch.softmax(val_logits, dim=-1)
        value = torch.matmul(val_probs, self.val_bins).float()  # [B, 1]

        # 1) 牌位动作 logits & Q 优势
        t_pol = self.tile_pol(t).transpose(1, 2) + self.tile_pol_ctx(emb)[:, :, None]
        t_qh = F.silu(self.tile_q_fc1(t))
        t_q = self.tile_q_fc2(t_qh).transpose(1, 2) + self.tile_q_ctx(emb)[:, :, None]

        # 2) Target-Aware 吃碰路线头（纯 MatMul 精准提取目标牌 + 搭子 + 副露后最优切牌 token）
        route_mask = x[:, 168:172, :]                                           # [B, 4, 27]
        route_tok = torch.matmul(route_mask, t)                                 # [B, 4, W]
        post_w = x[:, 112:116, :]                                               # [B, 4, 27]
        post_w_norm = post_w / (post_w.sum(dim=-1, keepdim=True) + 1e-6)
        post_tok = torch.matmul(post_w_norm, t)                                 # [B, 4, W]
        emb_rep = torch.cat([emb.unsqueeze(1)] * 4, dim=1)                      # [B, 4, 128] (纯 Unsqueeze+Concat, 零 Expand)
        call_h = F.silu(self.call_fc1(torch.cat([emb_rep, route_tok, post_tok], dim=-1)) + self.route_type_embed)
        call_pol = self.call_pol(call_h).squeeze(-1)                            # [B, 4]
        call_q = self.call_q(call_h).squeeze(-1)                                # [B, 4]

        # 3) Target-Aware 特殊动作头（明杠/胡/过/起手/海底，显式看到被鸣牌 token）
        off_tok = torch.matmul(x[:, 6:7, :], t).squeeze(1)                      # [B, W]
        spec_h = F.silu(self.spec_fc1(torch.cat([emb, off_tok], dim=-1)))       # [B, 128]
        spec_pol = self.spec_pol(spec_h)                                        # [B, 5]
        spec_q = self.spec_q(spec_h)                                            # [B, 5]

        raw_logits = torch.cat([t_pol.flatten(1), call_pol, spec_pol], dim=1).float()
        neg_inf = raw_logits * 0.0 - 1e9
        logits = torch.where(legal_action_mask < 0.5, neg_inf, raw_logits)

        q_adv = torch.cat([t_q.flatten(1), call_q, spec_q], dim=1).float()
        action_q = value.detach() + q_adv * 4.0

        danger_log = self.danger(t).squeeze(-1).float()         # [B, 27]
        opp_log = self.opp(t).transpose(1, 2).float()           # [B, 3, 27]
        plan_log = self.plan(t).transpose(1, 2).float()         # [B, 4, 27]
        hand_log = self.aux_hand(t).transpose(1, 2).float()     # [B, 3, 27]
        wait_log = self.aux_wait(t).transpose(1, 2).float()     # [B, 3, 27]
        tenpai_log = self.opp_tenpai(emb).float()               # [B, 3]
        threat_log = self.opp_threat(emb).float()               # [B, 3]

        return (
            logits,
            value,
            emb.float(),
            val_logits,
            action_q,
            danger_log,
            opp_log,
            plan_log,
            hand_log,
            wait_log,
            tenpai_log,
            threat_log,
        )

    def forward(self, features: torch.Tensor, legal_action_mask: torch.Tensor):
        out = self.all_heads(features, legal_action_mask)
        return out[0], out[1], out[2]


class ExportGen6(nn.Module):
    """Gen 6 纯公开 2 输入 11 输出 ONNX 导出壳（支持可选验证集最优 α 将 action_q 融合进输出 logits）。"""

    def __init__(self, net: Gen6ExIt, q_blend_alpha: float = 0.0):
        super().__init__()
        self.net = net
        self.q_blend_alpha = float(q_blend_alpha)

    def forward(self, features: torch.Tensor, legal_action_mask: torch.Tensor):
        (
            logits, value, emb, _, action_q, danger_log, opp_log, plan_log,
            hand_log, wait_log, tenpai_log, threat_log,
        ) = self.net.all_heads(features, legal_action_mask)
        if self.q_blend_alpha != 0.0:
            blended = logits + action_q * self.q_blend_alpha
            neg_inf = blended * 0.0 - 1e9
            out_logits = torch.where(legal_action_mask < 0.5, neg_inf, blended)
        else:
            out_logits = logits
        return (
            out_logits,
            value,
            emb,
            action_q,
            torch.sigmoid(danger_log),
            torch.softmax(opp_log, dim=-1).flatten(1),
            torch.softmax(plan_log, dim=-1).flatten(1),
            torch.sigmoid(hand_log).flatten(1),
            torch.sigmoid(wait_log - 2.0794415416798357).flatten(1),
            torch.sigmoid(tenpai_log),
            torch.sigmoid(threat_log),
        )


class OracleFutureValueNet(nn.Module):
    """离线 CRN 叶子截断专用上帝价值网（176 公开 + 19 暗牌/余墙/听口 -> 纯未来去噪净分，不导出 ONNX）。"""

    def __init__(
        self,
        public_channels: int = V7_CHANNELS,
        oracle_channels: int = ORACLE_CHANNELS,
        width: int = 256,
        blocks: int = 6,
        attn_layers: int = 2,
        heads: int = 8,
        value_bins: int = VALUE_BINS,
    ):
        super().__init__()
        self.public_channels = public_channels
        self.oracle_channels = oracle_channels
        self.width = width
        suit_mask = torch.ones(1, public_channels, 1)
        suit_mask[:, 9:12, :] = 0.0
        self.register_buffer("suit_neutral_mask", suit_mask)
        self.register_buffer(
            "val_bins",
            torch.linspace(VALUE_MIN, VALUE_MAX, value_bins).unsqueeze(1),
        )
        c_in = public_channels + oracle_channels
        self.stem = nn.Sequential(
            nn.Conv1d(c_in, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            *[ResidualSE(width) for _ in range(blocks)],
        )
        self.rank_embed = nn.Parameter(torch.zeros(1, 1, 9, width))
        nn.init.normal_(self.rank_embed, std=0.02)
        self.attn = nn.Sequential(*[EquivariantTileAttnBlock(width, heads) for _ in range(attn_layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU(), nn.Linear(EMBEDDING, value_bins))

    def forward_dist(self, features: torch.Tensor, oracle: torch.Tensor):
        pub = features * self.suit_neutral_mask
        x = torch.cat([pub, oracle], dim=1)
        c_in = self.public_channels + self.oracle_channels
        suits = x.reshape(-1, c_in, 3, 9).transpose(1, 2).reshape(-1, c_in, 9)
        h = self.stem(suits)
        t = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        pos = self.rank_embed.expand(1, 3, 9, self.width).reshape(1, 27, self.width)
        t = self.norm(self.attn(t + pos))
        bins = self.head(t.mean(dim=1)).float()
        val = torch.matmul(torch.softmax(bins, dim=-1), self.val_bins).float()
        return val, bins

    def forward(self, features: torch.Tensor, oracle: torch.Tensor):
        return self.forward_dist(features, oracle)[0]


def _perm_tables(perm_idx: int, device: torch.device):
    p = SUIT_PERMS[perm_idx]
    tile_gather = torch.tensor([s * 9 + r for s in p for r in range(9)], dtype=torch.long, device=device)
    tile_inv = torch.empty(27, dtype=torch.long, device=device)
    tile_inv[tile_gather] = torch.arange(27, dtype=torch.long, device=device)

    act_gather = torch.cat([
        tile_gather + g * 27 for g in range(6)
    ] + [torch.arange(162, 171, dtype=torch.long, device=device)])
    act_inv = torch.empty(171, dtype=torch.long, device=device)
    act_inv[act_gather] = torch.arange(171, dtype=torch.long, device=device)
    return tile_gather, tile_inv, act_gather, act_inv


def permute_suit_batch_v7(batch: dict, perm_idx: int) -> dict:
    """严格 6× 花色置换增强：同步置换 176ch 公开平面、19ch Oracle、171 动作向量及反事实候选动作 ID。"""
    if perm_idx == 0:
        return batch
    ref_tensor = batch["obs"]
    device = ref_tensor.device
    t_gather, t_inv, a_gather, a_inv = _perm_tables(perm_idx, device)
    out = {}
    for k, v in batch.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue
        if k in ("obs", "oracle"):
            out[k] = v.index_select(-1, t_gather)
        elif k in ("mask", "sl_logits", "sl_q", "prev_probs", "tgt_probs"):
            out[k] = v.index_select(-1, a_gather)
        elif k in ("risk", "dealin_future", "sl_danger"):
            out[k] = v.index_select(-1, t_gather)
        elif k == "action":
            out[k] = a_inv[v.clamp(0, 170)]
        elif k == "cf_actions":
            valid = v >= 0
            mapped = torch.where(valid, a_inv[v.clamp(0, 170)], v)
            out[k] = mapped
        elif k in ("opp", "plan"):
            valid = v >= 0
            out[k] = torch.where(valid, t_inv[v.clamp(0, 26)], v)
        else:
            out[k] = v
    return out


def compute_stage0_sl_loss(
    actor: Gen6ExIt,
    oracle_v: OracleFutureValueNet,
    b: dict,
    temperature: float = 1.05,
):
    """Stage 0 纯监督冷启：从 Gen 4.2 ONNX 零损耗迁入 V7 Target-Aware 架构 + 纯未来分 + 精确点炮 Q。"""
    x, mask, oracle = b["obs"], b["mask"], b["oracle"]
    use_amp = x.device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        out = actor.all_heads(x, mask)
        ov_val, ov_bins = oracle_v.forward_dist(x, oracle)

    (
        logits, s_val, _, s_bins, s_q, s_danger, s_opp, s_plan,
        s_hand, s_wait, s_tenpai, s_threat,
    ) = out
    legal = mask > 0.5
    free = mask.sum(1) > 1.5

    # 1) 高温软 KL 蒸馏（保留 4.2 的全部策略结构）
    t_logp, t_p = masked_log_probs(b["sl_logits"] / temperature, mask)
    s_logp, _ = masked_log_probs(logits / temperature, mask)
    kl_pol = average_masked(((t_logp - s_logp.clamp_min(-30.0)) * t_p).sum(1), free) * (temperature ** 2)

    # 2) 纯未来去噪净分监督（已剥离起手胡沉没分！）
    fut = b["future_score"]
    pub_val_loss = 0.30 * two_hot_value_loss(s_bins, fut) + 0.10 * F.smooth_l1_loss(
        s_val[:, 0] / SCORE_SCALE, fut / SCORE_SCALE,
    )
    ov_loss = 0.40 * two_hot_value_loss(ov_bins, fut) + 0.50 * (
        ov_val[:, 0] / SCORE_SCALE - fut / SCORE_SCALE
    ).square().mean()

    # 3) Action-Q 监督：教师软 Q + 无偏实际执行动作未来净分（严禁仅对 Ron=1 条件化回归导致 Q 偏怂！）
    q_teacher_loss = average_masked(
        F.smooth_l1_loss((s_q - b["sl_q"]) / 4.0, torch.zeros_like(s_q), reduction="none"),
        legal,
    )
    exec_q = s_q.gather(1, b["action"].clamp(0, 170)[:, None]).squeeze(1)
    q_mc_loss = F.smooth_l1_loss(exec_q / 4.0, fut / 4.0, beta=4.0)

    # 4) 8 项读牌与防守辅助头
    valid_disc = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0.5
    danger_loss = average_masked(F.binary_cross_entropy_with_logits(s_danger, b["risk"], reduction="none"), valid_disc)
    hand_loss = F.smooth_l1_loss(torch.sigmoid(s_hand), oracle[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(s_wait, oracle[:, 16:19], pos_weight=s_wait.new_tensor(8.0))
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_loss = F.binary_cross_entropy_with_logits(s_tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(s_threat), b["opp_threat"], beta=0.1)

    opp_ce = F.cross_entropy(s_opp.transpose(1, 2), b["opp"], ignore_index=-1, reduction="none")
    opp_loss = average_masked(opp_ce, (b["opp"] >= 0).float() * (1.0 + b["opp_post"]))
    chosen_plan = s_plan[torch.arange(len(b["action"]), device=x.device), (b["action"] - 162).clamp(0, 3)]
    plan_loss = average_masked(F.cross_entropy(chosen_plan, b["plan"], ignore_index=-1, reduction="none"), b["plan"] >= 0)

    l_pen = logit_excess_penalty(logits, mask)
    loss = (
        kl_pol
        + pub_val_loss
        + 0.14 * q_teacher_loss
        + 0.15 * q_mc_loss
        + 0.45 * danger_loss
        + 0.30 * hand_loss
        + 0.12 * wait_loss
        + 0.10 * tenpai_loss
        + 0.06 * threat_loss
        + 0.035 * opp_loss
        + 0.05 * plan_loss
        + 5.0e-4 * l_pen
        + 0.50 * ov_loss
    )
    top1 = average_masked((logits.argmax(1) == b["sl_logits"].argmax(1)).float(), free)
    return loss, dict(kl=kl_pol, acc=top1, q=q_teacher_loss, q_ron=q_mc_loss, ov=ov_loss, danger=danger_loss)


def compute_blind_q_loss(
    actor: Gen6ExIt,
    b_cf: dict,
    b_aux: dict,
    pair_weight: float = 1.60,
    prev_kl_weight: float = 0.65,
):
    """
    Gen 6.2 阶段 1（严格无偏解耦盲打 Q 拟合）：
    - 彻底移除仅对 Ron=1 (isfinite(dealin_future)) 条件化回归的 q_ron_loss/aux_q_ron（该项导致所有活牌 Q 系统性偏低 3~5 分、模型变怂流局）；
    - 用严格无偏的 CRN Pairwise ΔQ + 绝对 Q (beta=4.0 -> ±16分全二次 MSE 完整保留双大胡+2鸟期望) + aux 实际执行动作无偏 MC 回归拟合 action_q；
    - 放铳概率仍由 danger 头在全部合法切牌（含安全牌与炮牌）上无偏 BCE 监督；
    - 同时把 logits 锚定在上一代干净分布 prev_probs 上，保护主干和胡牌率不塌缩。
    """
    device = b_cf["obs"].device
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    # --- A. 反事实关键局面批次（严格无偏线性期望回归盲打 Q） ---
    x_c, m_c = b_cf["obs"], b_cf["mask"]
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        c_out = actor.all_heads(x_c, m_c)
    c_logits, _, _, c_bins, c_q, c_danger, _, _, _, _, _, _ = c_out

    cf_act = b_cf["cf_actions"]       # [B, K], -1 for pad
    cf_q = b_cf["cf_q"]               # [B, K], CRN counterfactual future net score (已按真实概率包含放铳失分与大胡收益)
    cf_w = b_cf["cf_weight"]          # [B]
    cf_valid = cf_act >= 0            # [B, K]
    safe_idx = cf_act.clamp(0, 170)
    pred_q_k = c_q.gather(1, safe_idx)

    # 1) Pairwise ΔQ 差价损失（beta=4.0 -> ±16 分内严格二次 MSE，绝不压扁长沙麻将大胡右尾期望）
    pred_diff = pred_q_k.unsqueeze(2) - pred_q_k.unsqueeze(1)
    tgt_diff = cf_q.unsqueeze(2) - cf_q.unsqueeze(1)
    k_dim = cf_act.shape[1]
    eye = torch.eye(k_dim, dtype=torch.bool, device=device).unsqueeze(0)
    pair_mask = (cf_valid.unsqueeze(2) & cf_valid.unsqueeze(1)) & (~eye)
    pair_err = F.smooth_l1_loss(pred_diff / 4.0, tgt_diff / 4.0, beta=4.0, reduction="none")
    pair_loss = average_masked(pair_err, pair_mask.float() * cf_w[:, None, None])

    # 2) 绝对反事实 Q 损失（严格无偏）
    abs_q_err = F.smooth_l1_loss(pred_q_k / 4.0, cf_q / 4.0, beta=4.0, reduction="none")
    abs_q_loss = average_masked(abs_q_err, cf_valid.float() * cf_w[:, None])

    valid_disc_c = torch.maximum(m_c[:, :27], m_c[:, 27:54]) > 0.5

    # 3) 阶段 1 策略头温柔锚定上一代干净分布 prev_probs（绝不被单局噪声翻盘破坏主干与胡牌率）
    prev_p = b_cf["prev_probs"].clamp_min(0.0)
    prev_p = prev_p / prev_p.sum(dim=1, keepdim=True).clamp_min(1e-8)
    s_logp, _ = masked_log_probs(c_logits, m_c)
    anc_ce = -(prev_p * s_logp.clamp_min(-30.0)).sum(dim=1)
    anc_ent = -(prev_p * prev_p.clamp_min(1e-8).log()).sum(dim=1)
    anc_kl = average_masked((anc_ce - anc_ent).clamp_min(0.0), cf_w)

    # 4) 无乐观偏差的价值校准：用上一代策略在 K 候选上的加权平均 Q（严禁取 max！）
    with torch.no_grad():
        prev_k = prev_p.gather(1, safe_idx) * cf_valid.float()
        prev_k_sum = prev_k.sum(dim=1, keepdim=True)
        prev_k_w = torch.where(
            prev_k_sum > 1e-5,
            prev_k / prev_k_sum.clamp_min(1e-5),
            cf_valid.float() / cf_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0),
        )
        v_unbiased = (prev_k_w * cf_q).sum(dim=1)
    cf_val_loss = 0.25 * two_hot_value_loss(c_bins, v_unbiased)
    cf_danger_loss = average_masked(F.binary_cross_entropy_with_logits(c_danger, b_cf["risk"], reduction="none"), valid_disc_c)

    # --- B. 全域自博弈辅助批次 ---
    x_a, m_a, o_a = b_aux["obs"], b_aux["mask"], b_aux["oracle"]
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        a_out = actor.all_heads(x_a, m_a)
    (
        a_logits, a_val, _, a_bins, a_q, a_danger, a_opp, a_plan,
        a_hand, a_wait, a_tenpai, a_threat,
    ) = a_out

    fut_a = b_aux["future_score"]
    aux_val_loss = 0.25 * two_hot_value_loss(a_bins, fut_a) + 0.08 * F.smooth_l1_loss(
        a_val[:, 0] / SCORE_SCALE, fut_a / SCORE_SCALE,
    )
    valid_disc_a = torch.maximum(m_a[:, :27], m_a[:, 27:54]) > 0.5
    aux_danger_loss = average_masked(F.binary_cross_entropy_with_logits(a_danger, b_aux["risk"], reduction="none"), valid_disc_a)
    hand_loss = F.smooth_l1_loss(torch.sigmoid(a_hand), o_a[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(a_wait, o_a[:, 16:19], pos_weight=a_wait.new_tensor(8.0))
    true_tenpai = (o_a[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_loss = F.binary_cross_entropy_with_logits(a_tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(a_threat), b_aux["opp_threat"], beta=0.1)

    opp_ce = F.cross_entropy(a_opp.transpose(1, 2), b_aux["opp"], ignore_index=-1, reduction="none")
    opp_loss = average_masked(opp_ce, (b_aux["opp"] >= 0).float() * (1.0 + b_aux["opp_post"]))
    chosen_plan = a_plan[torch.arange(len(b_aux["action"]), device=device), (b_aux["action"] - 162).clamp(0, 3)]
    plan_loss = average_masked(F.cross_entropy(chosen_plan, b_aux["plan"], ignore_index=-1, reduction="none"), b_aux["plan"] >= 0)

    # 全域实际执行动作的无偏 MC 回归（覆盖安全牌/进攻/吃碰/放铳全部自然分布，零幸存者偏差）
    exec_q_a = a_q.gather(1, b_aux["action"].clamp(0, 170)[:, None]).squeeze(1)
    aux_q_mc = F.smooth_l1_loss(exec_q_a / 4.0, fut_a / 4.0, beta=4.0)

    hu_mask = m_a[:, 167] > 0.5
    if hu_mask.any():
        hu_logp, _ = masked_log_probs(a_logits[hu_mask], m_a[hu_mask])
        hu_loss = -hu_logp[:, 167].clamp_min(-30.0).mean()
    else:
        hu_loss = pair_loss.new_zeros(())

    l_pen = 0.5 * (logit_excess_penalty(c_logits, m_c) + logit_excess_penalty(a_logits, m_a))

    total_loss = (
        pair_weight * pair_loss
        + 0.55 * abs_q_loss
        + 0.18 * aux_q_mc
        + prev_kl_weight * anc_kl
        + cf_val_loss
        + aux_val_loss
        + 0.40 * (0.5 * cf_danger_loss + 0.5 * aux_danger_loss)
        + 0.30 * hand_loss
        + 0.12 * wait_loss
        + 0.10 * tenpai_loss
        + 0.06 * threat_loss
        + 0.035 * opp_loss
        + 0.05 * plan_loss
        + 0.50 * hu_loss
        + 5.0e-4 * l_pen
    )
    return total_loss, dict(
        pair_q=pair_loss,
        abs_q=abs_q_loss,
        q_mc=aux_q_mc,
        anc_kl=anc_kl,
        danger=aux_danger_loss,
    )


def compute_policy_consolidation_loss(
    actor: Gen6ExIt,
    frozen_ref: Gen6ExIt,
    b_cf: dict,
    b_aux: dict,
    alpha_star: float,
    adv_clip: float = 6.0,
):
    """
    Gen 6.1 阶段 2（无噪声 Mirror-Descent 策略固化）：
    用阶段 1 训好的冻结盲打 Q 网络 frozen_ref，在全部关键态与全域自博弈态上计算无噪声优势：
      log π_new(a|o) ← log π_prev(a|o) + α* · clip(Q_blind(o, a) - V_blind(o), -6, +6)
    把经过留出验证集证实有真实正收益的改进稳健固化进 logits，同时锁住 Q 与读牌头不漂移。
    """
    device = b_cf["obs"].device
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    x_all = torch.cat([b_cf["obs"], b_aux["obs"]], dim=0)
    m_all = torch.cat([b_cf["mask"], b_aux["mask"]], dim=0)
    legal = m_all > 0.5
    free = (m_all.sum(dim=1) > 1.5) & (m_all[:, 167] < 0.5)

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            ref_out = frozen_ref.all_heads(x_all, m_all)
        ref_log = ref_out[0].float()
        ref_val = ref_out[1].float()
        ref_q = ref_out[4].float()
        ref_danger = torch.sigmoid(ref_out[5].float())
        ref_logp, ref_p = masked_log_probs(ref_log, m_all)
        v_exp = (ref_p * torch.where(legal, ref_q, torch.zeros_like(ref_q))).sum(dim=1, keepdim=True)
        adv = torch.where(legal, (ref_q - v_exp).clamp(-adv_clip, adv_clip), torch.zeros_like(ref_q))
        tgt_logits = torch.where(legal, ref_logp + alpha_star * adv, torch.full_like(ref_log, -1e9))
        _, tgt_p = masked_log_probs(tgt_logits, m_all)

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = actor.all_heads(x_all, m_all)
    logits, s_val, _, _, s_q, s_danger, _, _, _, _, _, _ = out

    s_logp, _ = masked_log_probs(logits, m_all)
    ce = -(tgt_p * s_logp.clamp_min(-30.0)).sum(dim=1)
    ent = -(tgt_p * tgt_p.clamp_min(1e-8).log()).sum(dim=1)
    pol_kl = average_masked((ce - ent).clamp_min(0.0), free.float())

    q_keep = average_masked(F.smooth_l1_loss((s_q - ref_q) / 4.0, torch.zeros_like(s_q), reduction="none"), legal)
    v_keep = F.smooth_l1_loss(s_val[:, 0] / SCORE_SCALE, ref_val[:, 0] / SCORE_SCALE)
    valid_disc = torch.maximum(m_all[:, :27], m_all[:, 27:54]) > 0.5
    d_keep = average_masked(F.binary_cross_entropy_with_logits(s_danger, ref_danger, reduction="none"), valid_disc)

    hu_mask = m_all[:, 167] > 0.5
    hu_loss = (-s_logp[hu_mask, 167].clamp_min(-30.0).mean()) if hu_mask.any() else pol_kl.new_zeros(())
    l_pen = logit_excess_penalty(logits, m_all)

    loss = pol_kl + 0.50 * q_keep + 0.25 * v_keep + 0.25 * d_keep + 0.50 * hu_loss + 5.0e-4 * l_pen
    return loss, dict(pol_kl=pol_kl, q_keep=q_keep)


@torch.no_grad()
def evaluate_val_true_gain(
    net: Gen6ExIt,
    cf_val: dict,
    device: torch.device,
    batch_size: int = 1024,
    alphas: tuple[float, ...] = (0.0, 0.10, 0.20, 0.35, 0.55, 0.80, 1.10),
    adv_clip: float = 6.0,
) -> tuple[float, float, float, float, dict]:
    """
    零乐观偏差黄金验证指标 (ValTrueGain)：
    在训练从未见过的留出反事实集 cf_val 上，仅凭盲打 log π_prev + α·A_blind 选招，
    再用独立的无偏反事实分 cf_q 计算真实步均净增 E[cf_q(chosen) - cf_q(prev_top1)]。
    """
    net.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    n = len(cf_val["obs"])

    pair_sum = 0.0
    pair_cnt = 0.0
    gains = {a: 0.0 for a in alphas}
    flips = {a: 0.0 for a in alphas}
    valid_states = 0.0

    for s0 in range(0, n, batch_size):
        sl = slice(s0, min(n, s0 + batch_size))
        bx = cf_val["obs"][sl].to(device, dtype=torch.float32)
        bm = cf_val["mask"][sl].to(device)
        b_prev_p = cf_val["prev_probs"][sl].to(device)
        b_act = cf_val["cf_actions"][sl].to(device)
        b_q = cf_val["cf_q"][sl].to(device)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = net.all_heads(bx, bm)
        pred_q = out[4].float()

        cf_valid = b_act >= 0
        safe_idx = b_act.clamp(0, 170)
        pred_q_k = pred_q.gather(1, safe_idx)

        # Pairwise ΔQ 验证损失
        p_diff = pred_q_k.unsqueeze(2) - pred_q_k.unsqueeze(1)
        t_diff = b_q.unsqueeze(2) - b_q.unsqueeze(1)
        k_dim = b_act.shape[1]
        eye = torch.eye(k_dim, dtype=torch.bool, device=device).unsqueeze(0)
        pm = (cf_valid.unsqueeze(2) & cf_valid.unsqueeze(1)) & (~eye)
        p_err = F.smooth_l1_loss(p_diff / 4.0, t_diff / 4.0, beta=4.0, reduction="none")
        pair_sum += float((p_err * pm.float()).sum().item())
        pair_cnt += float(pm.float().sum().item())

        # 上一代在该候选集上的盲打概率与基线动作
        prev_p_k = b_prev_p.gather(1, safe_idx).clamp_min(1e-7)
        prev_logp_k = prev_p_k.log().masked_fill(~cf_valid, -1e9)
        prev_top_pos = prev_logp_k.argmax(dim=1)
        base_q = b_q.gather(1, prev_top_pos[:, None]).squeeze(1)

        prev_k_norm = (prev_p_k * cf_valid.float())
        prev_k_norm = prev_k_norm / prev_k_norm.sum(dim=1, keepdim=True).clamp_min(1e-7)
        v_b = (prev_k_norm * pred_q_k).sum(dim=1, keepdim=True)
        adv_k = (pred_q_k - v_b).clamp(-adv_clip, adv_clip)

        bsz = float(len(bx))
        valid_states += bsz
        for a in alphas:
            sc_k = (prev_logp_k + a * adv_k).masked_fill(~cf_valid, -1e9)
            pick_pos = sc_k.argmax(dim=1)
            pick_q = b_q.gather(1, pick_pos[:, None]).squeeze(1)
            gains[a] += float((pick_q - base_q).sum().item())
            flips[a] += float((pick_pos != prev_top_pos).float().sum().item())

    val_pair_q = pair_sum / max(1.0, pair_cnt)
    denom = max(1.0, valid_states)
    table = {
        a: dict(gain=round(gains[a] / denom, 4), flip=round(flips[a] / denom, 4))
        for a in alphas
    }
    # 选出留出集无偏真实收益最高且改选率健康 (>0%) 的 α
    best_a = 0.0
    best_g = 0.0
    for a in alphas:
        if a > 0.0 and table[a]["gain"] > best_g:
            best_g = table[a]["gain"]
            best_a = a
    best_flip = table[best_a]["flip"]
    return best_a, best_g, best_flip, val_pair_q, table
