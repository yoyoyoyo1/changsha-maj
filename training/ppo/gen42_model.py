"""Gen 4.2 Hakugin 旗舰架构（纯空间平面 164ch + 3×9 花色等变 12 层 ResNet-SE + 4 层 27-Tile Attention + Suphx Oracle Guiding）。

设计哲学（吸收 2026 Hakugin V7/V8 / Mortal 精华 + 保留 Gen 5.1 核心精华 + 零训练内耗）：
1. 纯空间平面输入 `features [B, 164, 27]`：前 136ch 与 V5 逐位一致（可直接由 Gen 5.1 蒸馏 / 与 Gen 4.1 零拷贝混打），
   后 28ch 编码三家最近 6 巡精确舍牌槽位 + 手切/摸切指数衰减 + 副露直后舍牌 + 全局近 4 手，彻底告别 32 步事件流与信念回注瓶颈；
2. 严格 6× 花色置换等变：屏蔽绝对花色 one-hot (ch 9..11)，三门共享 9 阶 Residual-SE 深度塔（12 层，width=256），
   末尾接 4 层相对关系 27-Tile Self-Attention（heads=8）统筹跨门将将胡、清一色与全局攻守；
3. Suphx 原生输入层暗牌渐进 Dropout（Oracle Guiding）：
   - 训练期主干首层采用双旁路 `h0 = conv_pub(x_pub) + conv_ora(x_ora) * keep_mask`（`conv_ora` 零初始化）；
   - 前期允许按 `keep_prob` 渐进看到 19ch 真实三家暗手与听口，快速悟出上帝级进退与做大胡节奏；
   - 中后期平滑退火 `keep_prob -> 0.0` 并留足 45% 纯盲打收口，导出 ONNX 前**物理删除 `conv_ora`**（线上 0 额外参数、0 上帝）；
4. 极致干净 11 项公开输出：完整保留 4.1 九头 + 5.1 的 `opp_tenpai/opp_threat`，彻底砍掉 `world_q/qGate/search_meta`；
   FP16 仅 ~13 MB（3 小片）、纯 TS Wasm SIMD128 单步仅 ~25–30 ms。
"""
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gen5_model import (
    EquivariantTileAttnBlock,
    ORACLE_CHANNELS_V5,
    SCORE_SCALE,
    SUIT_PERMS,
    average,
    behavior,
    entropy_groups,
    logit_excess_penalty,
    permute_suit_batch,
)
from model import EMBEDDING, ResidualSE, V4_VALUE_BINS, V4_VALUE_MAX, V4_VALUE_MIN, two_hot_value_loss
from ppo_train import masked_log_probs

V6_CHANNELS = 164
G42_WIDTH = 256
G42_CONV_BLOCKS = 12
G42_ATTN_LAYERS = 4
G42_ATTN_HEADS = 8
ORACLE_CHANNELS_V6 = ORACLE_CHANNELS_V5  # 19 通道（三家暗手/对子/刻子/暗杠 + 余墙 + 三家精确听口）


class Gen42Hakugin(nn.Module):
    """Hakugin V7/V8 风格纯空间平面 + 3×9 花色等变深 ResNet-SE (12) + 末尾 27-Tile Attention (4) + Suphx Oracle Guiding。"""

    def __init__(
        self,
        in_channels: int = V6_CHANNELS,
        oracle_channels: int = ORACLE_CHANNELS_V6,
        width: int = G42_WIDTH,
        conv_blocks: int = G42_CONV_BLOCKS,
        attn_layers: int = G42_ATTN_LAYERS,
        heads: int = G42_ATTN_HEADS,
        value_bins: int = V4_VALUE_BINS,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.oracle_channels = oracle_channels
        self.width = width
        self.value_bins = value_bins

        # 严格屏蔽 V1 ch 9..11 绝对花色 one-hot，保证原生 6× 花色置换等变
        suit_mask = torch.ones(1, in_channels, 1)
        suit_mask[:, 9:12, :] = 0.0
        self.register_buffer('suit_neutral_mask', suit_mask)
        self.register_buffer(
            'val_bins',
            torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1),
        )

        # 首层公开卷积（3×9 三门共享）+ 训练期 Suphx Oracle Guiding 零初始化旁路（导出 ONNX 时物理剥离）
        self.stem_pub = nn.Conv1d(in_channels, width, 3, padding=1, bias=False)
        self.stem_ora = nn.Conv1d(oracle_channels, width, 3, padding=1, bias=False)
        nn.init.zeros_(self.stem_ora.weight)
        self.stem_norm = nn.BatchNorm1d(width)

        # 12 层深空间 3×9 花色共享 Residual-SE 塔
        self.res_blocks = nn.Sequential(*[ResidualSE(width) for _ in range(conv_blocks)])

        # 共享 9 阶牌序嵌入（严格花色等变）+ 末尾 4 层 27-Tile 相对关系 Self-Attention
        self.rank_embed = nn.Parameter(torch.zeros(1, 1, 9, width))
        nn.init.normal_(self.rank_embed, std=0.02)
        self.attn_tail = nn.Sequential(*[EquivariantTileAttnBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())

        # 核心策略与 21 档分布价值头
        self.tile = nn.Linear(width, 6)
        self.context = nn.Linear(EMBEDDING, 6 + 9)
        self.value = nn.Linear(EMBEDDING, value_bins)

        # 干净的 8 项旁路公开读牌与动作估值头（绝不回注污染 logits，兼容五档难度与复盘教练）
        self.q_tile = nn.Linear(width, 6)
        self.q_global = nn.Linear(EMBEDDING, 6 + 9)
        self.danger = nn.Linear(width, 1)
        self.opp = nn.Linear(width, 3)
        self.plan = nn.Linear(width, 4)
        self.aux_hand = nn.Linear(width, 3)
        self.aux_wait = nn.Linear(width, 3)
        self.opp_tenpai = nn.Linear(EMBEDDING, 3)
        self.opp_threat = nn.Linear(EMBEDDING, 3)
        nn.init.zeros_(self.q_tile.weight)
        nn.init.zeros_(self.q_tile.bias)
        nn.init.zeros_(self.q_global.weight)
        nn.init.zeros_(self.q_global.bias)
        nn.init.constant_(self.danger.bias, -4.0)
        nn.init.constant_(self.opp_tenpai.bias, -2.0)

    def _encode_trunk(
        self,
        features: torch.Tensor,
        oracle: torch.Tensor | None = None,
        oracle_keep: torch.Tensor | None = None,
    ):
        x = features * self.suit_neutral_mask
        suits = x.reshape(-1, self.in_channels, 3, 9).transpose(1, 2).reshape(-1, self.in_channels, 9)
        h = self.stem_pub(suits)
        if oracle is not None:
            o_suits = oracle.reshape(-1, self.oracle_channels, 3, 9).transpose(1, 2).reshape(-1, self.oracle_channels, 9)
            h_ora = self.stem_ora(o_suits)
            if oracle_keep is not None:
                # oracle_keep: [B] ∈ {0.0, 1.0}，展开到 3 门花色
                km = oracle_keep.to(h_ora.dtype).repeat_interleave(3).view(-1, 1, 1)
                h = h + h_ora * km
            else:
                h = h + h_ora
        h = F.silu(self.stem_norm(h))
        h = self.res_blocks(h)
        t_conv = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        pos = self.rank_embed.expand(1, 3, 9, self.width).reshape(1, 27, self.width)
        t = self.final_norm(self.attn_tail(t_conv + pos))
        emb = self.embed(t.mean(dim=1))
        return t, emb

    def all_heads(
        self,
        features: torch.Tensor,
        legal_action_mask: torch.Tensor,
        oracle: torch.Tensor | None = None,
        oracle_keep: torch.Tensor | None = None,
    ):
        t, emb = self._encode_trunk(features, oracle=oracle, oracle_keep=oracle_keep)

        val_logits = self.value(emb).float()
        val_probs = torch.softmax(val_logits, dim=-1)
        value = torch.matmul(val_probs, self.val_bins).float()  # [B, 1]

        ctx = self.context(emb)
        tile_logits = self.tile(t).transpose(1, 2) + ctx[:, :6, None]
        raw_logits = torch.cat([tile_logits.flatten(1), ctx[:, 6:]], dim=1).float()
        neg_inf = raw_logits * 0.0 - 1e9
        logits = torch.where(legal_action_mask < 0.5, neg_inf, raw_logits)

        qg = self.q_global(emb).float()
        qt = self.q_tile(t).float().transpose(1, 2) + qg[:, :6, None]
        action_q = value.detach() + torch.cat([qt.flatten(1), qg[:, 6:]], dim=1) * 4.0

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

    def forward(
        self,
        features: torch.Tensor,
        legal_action_mask: torch.Tensor,
        oracle: torch.Tensor | None = None,
        oracle_keep: torch.Tensor | None = None,
    ):
        out = self.all_heads(features, legal_action_mask, oracle=oracle, oracle_keep=oracle_keep)
        return out[0], out[1], out[2]


class ExportGen42(nn.Module):
    """纯公开 ONNX 导出壳：物理剥离训练期 stem_ora，仅接收 (features, legal_action_mask) 输出 11 项公开头。"""

    def __init__(self, net: Gen42Hakugin):
        super().__init__()
        self.net = net

    def forward(self, features: torch.Tensor, legal_action_mask: torch.Tensor):
        (
            logits, value, emb, _, action_q, danger_log, opp_log, plan_log,
            hand_log, wait_log, tenpai_log, threat_log,
        ) = self.net.all_heads(features, legal_action_mask, oracle=None, oracle_keep=None)
        return (
            logits,
            value,
            emb,
            action_q,
            torch.sigmoid(danger_log),
            torch.softmax(opp_log, dim=-1).flatten(1),
            torch.softmax(plan_log, dim=-1).flatten(1),
            torch.sigmoid(hand_log).flatten(1),
            torch.sigmoid(wait_log - 2.0794415416798357).flatten(1),  # log(8.0) 去正样本加权偏置
            torch.sigmoid(tenpai_log),
            torch.sigmoid(threat_log),
        )


class OracleCriticV6(nn.Module):
    """训练期非对称上帝裁判（164 公开 + 19 暗牌/听口，3×9 花色等变 6 层 ResNet + 2 层 Attention），导出 ONNX 时丢弃。"""

    def __init__(
        self,
        public_channels: int = V6_CHANNELS,
        oracle_channels: int = ORACLE_CHANNELS_V6,
        width: int = 256,
        blocks: int = 6,
        attn_layers: int = 2,
        heads: int = 8,
        value_bins: int = V4_VALUE_BINS,
    ):
        super().__init__()
        self.public_channels = public_channels
        self.oracle_channels = oracle_channels
        self.width = width
        suit_mask = torch.ones(1, public_channels, 1)
        suit_mask[:, 9:12, :] = 0.0
        self.register_buffer('suit_neutral_mask', suit_mask)
        self.register_buffer(
            'val_bins',
            torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1),
        )
        self.stem = nn.Sequential(
            nn.Conv1d(public_channels + oracle_channels, width, 3, padding=1, bias=False),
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


def optimize_sl_batch_v42(
    actor: Gen42Hakugin,
    critic: OracleCriticV6,
    b: dict,
    temperature: float = 1.05,
):
    """Stage 0 软蒸馏：用 Gen 5.1 (u106) 的高熵策略、Q 与读牌输出无损冷启动 Gen 4.2（纯盲打，stem_ora 关闭）。"""
    x, mask, oracle = b['obs'], b['mask'], b['oracle']
    use_amp = x.device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        outputs = actor.all_heads(x, mask, oracle=None, oracle_keep=None)
        c_val, c_bins = critic.forward_dist(x, oracle)

    (
        logits, s_val, _, s_bins, s_q, s_danger, s_opp, s_plan,
        s_hand, s_wait, s_tenpai, s_threat,
    ) = outputs
    # Stage 0 软蒸馏包含可胡步 (167)，确保从零初始化的 Gen 4.2 学会给胡牌动作打高分
    legal = mask > 0.5
    free = mask.sum(1) > 1.5

    # 1) 高温零均值软 KL 蒸馏：保留 Gen 5.1 (u106) 高熵结构（0.56 / 0.39）不压尖峰
    t_logp, t_p = masked_log_probs(b['sl_logits'] / temperature, mask)
    s_logp, _ = masked_log_probs(logits / temperature, mask)
    kl_pol = average(((t_logp - s_logp.clamp_min(-30.0)) * t_p).sum(1), free) * (temperature ** 2)

    # 2) 动作 Q 与真实去噪终局分协同校准
    score = b['score']
    pub_val_loss = 0.25 * two_hot_value_loss(s_bins, score) + 0.08 * F.smooth_l1_loss(
        s_val[:, 0] / SCORE_SCALE, score / SCORE_SCALE,
    )
    q_loss = average(F.smooth_l1_loss((s_q - b['sl_q']) / 4.0, torch.zeros_like(s_q), reduction='none'), legal)

    # 3) 读牌与防守辅助头（真实 Oracle 标签 + 5.1 教师软标双保险）
    valid_disc = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0.5
    danger_loss = average(F.binary_cross_entropy_with_logits(s_danger, b['risk'], reduction='none'), valid_disc)
    hand_loss = F.smooth_l1_loss(torch.sigmoid(s_hand), oracle[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(s_wait, oracle[:, 16:19], pos_weight=s_wait.new_tensor(8.0))
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_loss = F.binary_cross_entropy_with_logits(s_tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(s_threat), b['opp_threat'], beta=0.1)

    opp_ce = F.cross_entropy(s_opp.transpose(1, 2), b['opp'], ignore_index=-1, reduction='none')
    opp_loss = average(opp_ce, (b['opp'] >= 0).float() * (1.0 + b['opp_post']))
    chosen_plan = s_plan[torch.arange(len(b['action']), device=x.device), (b['action'] - 162).clamp(0, 3)]
    plan_ce = F.cross_entropy(chosen_plan, b['plan'], ignore_index=-1, reduction='none')
    plan_loss = average(plan_ce, b['plan'] >= 0)

    vf = 0.35 * two_hot_value_loss(c_bins, score) + 0.5 * (c_val[:, 0] / SCORE_SCALE - score / SCORE_SCALE).square().mean()
    l_pen = logit_excess_penalty(logits, mask, discard_thr=4.8, call_thr=3.8)

    loss = (
        kl_pol
        + pub_val_loss
        + 0.14 * q_loss
        + 0.40 * danger_loss
        + 0.30 * hand_loss
        + 0.12 * wait_loss
        + 0.10 * tenpai_loss
        + 0.06 * threat_loss
        + 0.035 * opp_loss
        + 0.05 * plan_loss
        + 6.0e-4 * l_pen
        + 0.5 * vf
    )
    top1_acc = average((logits.argmax(1) == b['sl_logits'].argmax(1)).float(), free)
    return loss, dict(
        kl=kl_pol, acc=top1_acc, q=q_loss, vf=vf, pub_val=pub_val_loss, danger=danger_loss,
    ), logits.detach()


def optimize_dup_ppo_batch_v42(
    actor: Gen42Hakugin,
    critic: OracleCriticV6,
    b: dict,
    temperature: float,
    anchor_kl_coef: float,
    ent_coef: float,
    logit_pen_coef: float,
    use_oracle_guiding: bool,
    warm: bool,
):
    """Stage 1 Suphx Oracle Guiding + 同牌复式 PPO 黄金稳态损失（严格对齐 Gen 4.1 比例，零内耗、零硬弹簧）。"""
    x, mask, oracle = b['obs'], b['mask'], b['oracle']
    use_amp = x.device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        c_val, c_bins = critic.forward_dist(x, oracle)
    vf = 0.35 * two_hot_value_loss(c_bins, b['ret'] * SCORE_SCALE)
    vf = vf + 0.5 * (c_val[:, 0] / SCORE_SCALE - b['ret']).square().mean()

    if warm:
        zero = vf.new_zeros(())
        return vf, dict(
            policy=zero, kl=zero, step_kl=zero, clip=zero, vf=vf,
            pub_val=zero, danger=zero, ent=zero,
        ), None

    ora_arg = oracle if use_oracle_guiding else None
    keep_arg = b['oracle_keep'] if use_oracle_guiding else None
    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        outputs = actor.all_heads(x, mask, oracle=ora_arg, oracle_keep=keep_arg)

    (
        logits, _, _, s_bins, s_q, s_danger, s_opp, s_plan,
        s_hand, s_wait, s_tenpai, s_threat,
    ) = outputs
    legal = mask > 0.5
    free = (mask.sum(1) > 1.5) & (mask[:, 167] < 0.5)

    # 1) 纯净同牌复式 PPO 窄裁剪目标（0.15，对齐 Gen 4.1 黄金稳态，且与 rollout oracle_keep 严格同策略零偏差）
    logp, _ = behavior(logits, mask, temperature)
    logratio = logp.gather(1, b['action'][:, None]).squeeze(1) - b['logp']
    ratio = logratio.clamp(-12.0, 12.0).exp()
    adv = b['adv']
    clipped = torch.minimum(ratio * adv, ratio.clamp(0.85, 1.15) * adv)
    policy_loss = -average(clipped, free.float())

    # 2) 按 (1 - 0.85 * oracle_keep) 解耦锚定 KL：天眼样本松锚允许大胆发现上帝级攻防，盲打样本强锚守住高熵基本功！
    reference = b['reference']
    ref_logp, ref_p = masked_log_probs(reference, mask)
    cur_logp, cur_p = masked_log_probs(logits, mask)
    if use_oracle_guiding and keep_arg is not None:
        kl_weight = free.float() * (1.0 - 0.85 * keep_arg.to(logits.dtype))
    else:
        kl_weight = free.float()
    anchor_kl = average(((ref_logp - cur_logp.clamp_min(-30.0)) * ref_p).sum(1), kl_weight)

    raw_ent = -(cur_p * cur_logp.clamp_min(-30.0) * legal.float()).sum(dim=1)
    disc_m, call_m = entropy_groups(mask)
    ent_bonus = average(raw_ent, disc_m) + 1.15 * average(raw_ent, call_m)
    l_pen = logit_excess_penalty(logits, mask, discard_thr=4.6, call_thr=3.6)

    # 3) 辅助头严格对齐 Gen 4.1 黄金轻比例（pub_val=0.10 绝不抢主干梯度！）
    score = b['score']
    pub_val_loss = 0.10 * two_hot_value_loss(s_bins, score)
    valid_disc = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0.5
    danger_loss = average(F.binary_cross_entropy_with_logits(s_danger, b['risk'], reduction='none'), valid_disc)
    hand_loss = F.smooth_l1_loss(torch.sigmoid(s_hand), oracle[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(s_wait, oracle[:, 16:19], pos_weight=s_wait.new_tensor(8.0))
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_loss = F.binary_cross_entropy_with_logits(s_tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(s_threat), b['opp_threat'], beta=0.1)

    obs_q = s_q.gather(1, b['action'][:, None]).squeeze(1)
    q_exec = F.smooth_l1_loss(obs_q / 4.0, score / 4.0)
    opp_ce = F.cross_entropy(s_opp.transpose(1, 2), b['opp'], ignore_index=-1, reduction='none')
    opp_loss = average(opp_ce, (b['opp'] >= 0).float() * (1.0 + b['opp_post']))
    chosen_plan = s_plan[torch.arange(len(b['action']), device=x.device), (b['action'] - 162).clamp(0, 3)]
    plan_ce = F.cross_entropy(chosen_plan, b['plan'], ignore_index=-1, reduction='none')
    plan_loss = average(plan_ce, b['plan'] >= 0)

    aux = (
        pub_val_loss
        + 0.25 * danger_loss
        + 0.15 * hand_loss
        + 0.08 * wait_loss
        + 0.05 * tenpai_loss
        + 0.03 * threat_loss
        + 0.04 * q_exec
        + 0.025 * opp_loss
        + 0.03 * plan_loss
    )

    loss = (
        policy_loss
        + anchor_kl_coef * anchor_kl
        - ent_coef * ent_bonus
        + logit_pen_coef * l_pen
        + aux
        + 0.5 * vf
    )
    step_kl = average(ratio - 1.0 - logratio, free)
    clip_frac = average(((ratio - 1.0).abs() > 0.15).float(), free)

    return loss, dict(
        policy=policy_loss, kl=anchor_kl, step_kl=step_kl, clip=clip_frac,
        vf=vf, pub_val=pub_val_loss, danger=danger_loss, ent=ent_bonus,
    ), logits.detach()
