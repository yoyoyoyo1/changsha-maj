"""Gen 5.0 旗舰架构 + 极强全能上帝教师 + 108 槽严格守恒 64 世界采样 + 阻尼 MPO 防坍缩。

核心设计保障：
1. 严格 6× 花色置换等变性：屏蔽 V1 ch 9..11 绝对花色 one-hot，共享三门 9 阶编码，
   Tile Attention 与 32 步事件 Cross-Attention 全部采用相对「同牌/同门/异门」偏置；
2. 100% 兼容纯 TS pureOnnx.ts 算子集：Actor 前向不使用 Tanh/GELU/Clip/ReduceSum/GatherElements；
3. 极强全能上帝 (OracleQTeacherV5)：
   - 修复跨花色串卷积（按 3×9 隔离花色卷积）；
   - 公开投影与上帝投影拆解，64 世界推理提速 ~40%；
   - 12 通道完整上帝视野（三家暗手、对子/刻子、余墙、听口、点炮开关、点炮轻重）；
   - Two-Hot 21 档 V_god + 策略加权 Dueling 基线 + 四合一损失（执行/精确放铳/1圈真分支/V分布）；
4. 防一选 100% 坍缩：阻尼先验 MPO (gamma=0.75, tau=6.0 -> 均衡等效温度 1.5 分) + 最终 Logit 超限惩罚 + 熵地板。
"""
import math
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

from model import (
    EMBEDDING,
    ResidualSE,
    SCORE_SCALE,
    V4_VALUE_BINS,
    V4_VALUE_MAX,
    V4_VALUE_MIN,
    two_hot_value_loss,
)
from ppo_train import masked_log_probs

V5_CHANNELS = 136
V5_SEQ_LEN = 32
V5_SEQ_DIM = 35
V5_WIDTH = 320
V5_CONV_BLOCKS = 6
V5_ATTN_PRE = 3
V5_ATTN_POST = 1
V5_ATTN_HEADS = 8
V5_SEQ_WIDTH = 128
V5_SEQ_HEADS = 4
V5_WORLD_SLOTS = 4
ORACLE_CHANNELS_V5 = 19
GOD_INPUT_CHANNELS = 12  # opp_hand(3) + opp_ge2(3) + wall_cnt(1) + opp_wait(3) + can_ron(1) + ron_loss_norm(1)

SUIT_PERMS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def _build_tile_rel_buffers():
    """构造 27×27 常量相对关系矩阵（同张、同花色、同牌阶），严格 6× 花色置换等变。"""
    idx = torch.arange(27)
    suits = idx // 9
    ranks = idx % 9
    same_tile = (idx[:, None] == idx[None, :]).float()
    same_suit = (suits[:, None] == suits[None, :]).float()
    same_rank = (ranks[:, None] == ranks[None, :]).float()
    return same_tile, same_suit, same_rank


class EquivariantTileAttnBlock(nn.Module):
    """严格 6× 花色等变 27 牌位自注意力（纯 MatMul/Softmax，100% 兼容 pureOnnx.ts）。"""

    def __init__(self, width=V5_WIDTH, heads=V5_ATTN_HEADS):
        super().__init__()
        if width % heads != 0:
            raise ValueError('width 必须整除 heads')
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
        self.register_buffer('same_tile_m', same_tile)
        self.register_buffer('same_suit_other_m', same_suit - same_tile)
        self.register_buffer('same_rank_other_m', same_rank - same_tile)
        self.bias_self = nn.Parameter(torch.zeros(heads, 1, 1))
        self.bias_suit = nn.Parameter(torch.zeros(heads, 1, 1))
        self.bias_rank = nn.Parameter(torch.zeros(heads, 1, 1))

    def forward(self, x):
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


class SeqSelfAttnBlock(nn.Module):
    """32 步公开弃牌事件序列自注意力（对填充步加 -1e4 键屏蔽并归零输出，步 0 零 NaN）。"""

    def __init__(self, width=V5_SEQ_WIDTH, heads=V5_SEQ_HEADS):
        super().__init__()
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

    def forward(self, x, valid_mask):
        # x: [B, 32, W], valid_mask: [B, 32, 1] in {0, 1}
        bsz, seq, width = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        pad_bias = (1.0 - valid_mask.transpose(1, 2)).unsqueeze(1) * (-1e4)  # [B, 1, 1, 32]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + pad_bias
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq, width)
        x = (x + self.proj(out)) * valid_mask
        return (x + self.ffn(self.norm2(x))) * valid_mask


class EquivariantEventCrossEncoder(nn.Module):
    """严格 6× 花色等变的 32 步读河序列编码器 + 27 牌位 Cross-Attention（纯 MatMul，无 GatherElements）。"""

    def __init__(self, tile_width=V5_WIDTH, seq_width=V5_SEQ_WIDTH, cross_heads=V5_ATTN_HEADS):
        super().__init__()
        self.tile_width = tile_width
        self.seq_width = seq_width
        self.cross_heads = cross_heads
        self.head_dim = tile_width // cross_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.tile_to_seq = nn.Linear(tile_width, seq_width)
        self.meta_to_seq = nn.Linear(V5_SEQ_DIM - 27, seq_width)
        self.seq_pos = nn.Parameter(torch.randn(1, V5_SEQ_LEN, seq_width) * 0.02)
        self.seq_blocks = nn.ModuleList([SeqSelfAttnBlock(seq_width, V5_SEQ_HEADS) for _ in range(2)])
        self.seq_norm = nn.LayerNorm(seq_width)

        self.q_norm = nn.LayerNorm(tile_width)
        self.q_proj = nn.Linear(tile_width, tile_width, bias=False)
        self.k_proj = nn.Linear(seq_width, tile_width, bias=False)
        self.v_proj = nn.Linear(seq_width, tile_width, bias=False)
        self.out_proj = nn.Linear(tile_width, tile_width)
        # 零初始化残差出口，保障 Stage 0 冷启动平滑收敛
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        _, same_suit, _ = _build_tile_rel_buffers()
        self.register_buffer('suit_adj', same_suit)  # [27, 27]
        self.bias_same_tile = nn.Parameter(torch.zeros(1, cross_heads, 1, 1))
        self.bias_same_suit = nn.Parameter(torch.zeros(1, cross_heads, 1, 1))
        self.bias_diff_suit = nn.Parameter(torch.zeros(1, cross_heads, 1, 1))

    def forward(self, t_conv, events):
        # t_conv: [B, 27, W], events: [B, 32, 35]
        bsz = t_conv.shape[0]
        ev_oh = events[:, :, :27]          # [B, 32, 27]
        ev_meta = events[:, :, 27:35]      # [B, 32, 8]
        ev_valid = events[:, :, 33:34]     # [B, 32, 1]

        # 通过 MatMul 直接汇聚每步弃牌对应的牌位卷积特征，完全等变且零 GatherElements
        ev_tile_feat = torch.matmul(ev_oh, t_conv)  # [B, 32, W]
        seq_h = (self.tile_to_seq(ev_tile_feat) + self.meta_to_seq(ev_meta) + self.seq_pos) * ev_valid
        for blk in self.seq_blocks:
            seq_h = blk(seq_h, ev_valid)
        seq_h = self.seq_norm(seq_h) * ev_valid

        q = self.q_proj(self.q_norm(t_conv)).reshape(bsz, 27, self.cross_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(seq_h).reshape(bsz, V5_SEQ_LEN, self.cross_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(seq_h).reshape(bsz, V5_SEQ_LEN, self.cross_heads, self.head_dim).transpose(1, 2)

        # 三态相对关系矩阵 [B, 27, 32]：同一张牌 / 同花色其他牌 / 异花色牌
        same_tile = ev_oh.transpose(1, 2)                           # [B, 27, 32]
        same_suit = torch.matmul(self.suit_adj, same_tile)          # [B, 27, 32]
        valid_t = ev_valid.transpose(1, 2)                          # [B, 1, 32]
        rel = (
            self.bias_same_tile * same_tile.unsqueeze(1)
            + self.bias_same_suit * (same_suit - same_tile).unsqueeze(1)
            + self.bias_diff_suit * (valid_t - same_suit).unsqueeze(1)
            + (1.0 - valid_t).unsqueeze(1) * (-1e4)
        )
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + rel, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, 27, self.tile_width)

        # 首巡河牌为空时乘以 has_events=0，确保无空河噪声（仅用 Mul/Add/Less/Where，零 ConstantOfShape）
        cnt_scaled = ev_valid.mean(dim=1, keepdim=True) * float(V5_SEQ_LEN)  # [B, 1, 1]
        ones_c = cnt_scaled * 0.0 + 1.0
        has_events = torch.where(cnt_scaled < 1.0, cnt_scaled, ones_c)
        return t_conv + self.out_proj(out) * has_events


class Gen5Flagship(nn.Module):
    """Gen 5.0 旗舰公开策略网络（~8.2M 参数，严格 6× 花色等变，内置 4 原型隐世界 + 信念级联 + 2-ply 吃碰回注）。"""

    def __init__(
        self,
        in_channels=V5_CHANNELS,
        width=V5_WIDTH,
        conv_blocks=V5_CONV_BLOCKS,
        attn_pre=V5_ATTN_PRE,
        attn_post=V5_ATTN_POST,
        heads=V5_ATTN_HEADS,
        world_slots=V5_WORLD_SLOTS,
        value_bins=V4_VALUE_BINS,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.world_slots = world_slots
        self.value_bins = value_bins

        # 屏蔽 V1 ch 9..11（万/条/筒绝对 one-hot），确保整网严格 6× 花色置换等变
        neutral_mask = torch.ones(1, in_channels, 1)
        neutral_mask[:, 9:12, :] = 0.0
        self.register_buffer('suit_neutral_mask', neutral_mask)
        self.register_buffer('val_bins', torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1))

        self.body = nn.Sequential(
            nn.Conv1d(in_channels, width, 1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            *[ResidualSE(width) for _ in range(conv_blocks)],
        )
        self.event_encoder = EquivariantEventCrossEncoder(width, V5_SEQ_WIDTH, heads)
        # 三门共享的 9 阶位置编码（完全花色对称）
        self.rank_embed = nn.Parameter(torch.randn(1, 1, 9, width) * 0.02)

        # Stage 1: 读河与牌型表征 -> 显式信念瓶颈
        self.attn_pre = nn.Sequential(*[EquivariantTileAttnBlock(width, heads) for _ in range(attn_pre)])
        self.norm_mid = nn.LayerNorm(width)
        self.embed_mid = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())

        self.aux_hand = nn.Linear(width, 3)
        self.aux_wait = nn.Linear(width, 3)
        self.danger = nn.Linear(width, 1)
        self.opp_tenpai = nn.Linear(EMBEDDING, 3)
        self.opp_threat = nn.Linear(EMBEDDING, 3)
        nn.init.constant_(self.danger.bias, -4.0)
        nn.init.constant_(self.opp_tenpai.bias, -2.0)

        # 信念回注门控（13 维：hand3 + wait3 + danger1 + tenpai3 + threat3），零初始化平滑过渡
        self.belief_proj = nn.Linear(13, width)
        nn.init.zeros_(self.belief_proj.weight)
        nn.init.zeros_(self.belief_proj.bias)

        # Stage 2: 吸收读牌信念后的最终决策层
        self.attn_post = nn.Sequential(*[EquivariantTileAttnBlock(width, heads) for _ in range(attn_post)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())

        # 基础策略与分布价值头
        self.tile = nn.Linear(width, 6)
        self.context = nn.Linear(EMBEDDING, 6 + 9)
        self.value = nn.Linear(EMBEDDING, value_bins)

        # 辅助读牌与 2-ply 吃碰计划头
        self.opp = nn.Linear(width, 3)
        self.plan = nn.Linear(width, 4)

        # K=4 语义原型隐世界动作价值头（0=顺风无听, 1=单家听牌, 2=多副露/大胡警戒, 3=极端下尾最差 20% CVaR）
        self.world_router = nn.Linear(EMBEDDING, world_slots)
        self.q_tile = nn.Linear(width, 6 * world_slots)
        self.q_global = nn.Linear(EMBEDDING, 15 * world_slots)
        for layer in (self.q_tile, self.q_global):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        # 2-ply 吃碰后预期打张风险/价值直接回注到吃碰动作 162..165（零初始化）
        self.plan_to_call = nn.Linear(2, 1)
        nn.init.zeros_(self.plan_to_call.weight)
        nn.init.zeros_(self.plan_to_call.bias)

        # 内化 Q 优势残差直连最终 logits 的有界标量门控（零初始化，训练中钳位至 [0, 1.5]）
        self.q_logit_scale = nn.Parameter(torch.zeros(1))

    def _encode_trunk(self, features, events):
        x = features * self.suit_neutral_mask
        suits = x.reshape(-1, self.in_channels, 3, 9).transpose(1, 2).reshape(-1, self.in_channels, 9)
        h = self.body(suits)
        t_conv = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        t_seq = self.event_encoder(t_conv, events)
        pos = self.rank_embed.expand(1, 3, 9, self.width).reshape(1, 27, self.width)
        t1 = self.norm_mid(self.attn_pre(t_seq + pos))
        e1 = self.embed_mid(t1.mean(dim=1))

        # 显式信念预测
        hand_log = self.aux_hand(t1).transpose(1, 2)      # [B, 3, 27]
        wait_log = self.aux_wait(t1).transpose(1, 2)      # [B, 3, 27]
        danger_log = self.danger(t1).squeeze(-1)          # [B, 27]
        tenpai_log = self.opp_tenpai(e1)                  # [B, 3]
        threat_log = self.opp_threat(e1)                  # [B, 3]

        # 信念回注（用广播加法替代动态 Expand，100% 原生 Add/Sigmoid，兼容 pureOnnx.ts）
        hand_p = torch.sigmoid(hand_log).transpose(1, 2)                         # [B, 27, 3]
        wait_p = torch.sigmoid(wait_log - math.log(8.0)).transpose(1, 2)         # [B, 27, 3]
        danger_p = torch.sigmoid(danger_log).unsqueeze(-1)                       # [B, 27, 1]
        zero_tile = danger_p * 0.0                                               # [B, 27, 1]
        tenpai_p = torch.sigmoid(tenpai_log).unsqueeze(1) + zero_tile            # [B, 27, 3]
        threat_p = torch.sigmoid(threat_log).unsqueeze(1) + zero_tile            # [B, 27, 3]
        belief_vec = torch.cat([hand_p, wait_p, danger_p, tenpai_p, threat_p], dim=-1)  # [B, 27, 13]

        t2 = self.final_norm(self.attn_post(t1 + self.belief_proj(belief_vec)))
        emb = self.embed(t2.mean(dim=1))
        return t2, emb, hand_log, wait_log, danger_log, tenpai_log, threat_log

    def all_heads(self, features, events, legal_action_mask):
        t2, emb, hand_log, wait_log, danger_log, tenpai_log, threat_log = self._encode_trunk(features, events)

        val_logits = self.value(emb).float()
        val_probs = torch.softmax(val_logits, dim=-1)
        value = torch.matmul(val_probs, self.val_bins).float()  # [B, 1]

        # 先验策略打分
        context = self.context(emb)
        tile_prior = self.tile(t2).transpose(1, 2) + context[:, :6, None]
        prior_logits = torch.cat([tile_prior.flatten(1), context[:, 6:]], dim=1).float()

        # K=4 语义原型隐世界 Q 积分（纯 MatMul，零 ReduceSum）
        world_logits = self.world_router(emb).float()
        world_w = torch.softmax(world_logits, dim=-1)  # [B, 4]
        w_global = self.q_global(emb).float().reshape(-1, self.world_slots, 15)  # [B, 4, 15]
        w_tile = (
            self.q_tile(t2).float().reshape(-1, 27, self.world_slots, 6).permute(0, 2, 3, 1)
            + w_global[:, :, :6, None]
        )  # [B, 4, 6, 27]
        w_res = torch.cat([w_tile.reshape(-1, self.world_slots, 162), w_global[:, :, 6:]], dim=2)  # [B, 4, 171]
        q_worlds = value.detach().unsqueeze(1) + w_res * 4.0                                       # [B, 4, 171]
        action_q = torch.matmul(world_w.unsqueeze(1), q_worlds).squeeze(1)                         # [B, 171]

        # 2-ply 吃碰计划风险与预期打张 Q 回注到动作 162..165（低吃/中吃/高吃/碰）
        opp_log = self.opp(t2).transpose(1, 2).float()
        plan_log = self.plan(t2).transpose(1, 2).float()
        plan_p = torch.softmax(plan_log, dim=-1)                                 # [B, 4, 27]
        danger_p = torch.sigmoid(danger_log.float()).unsqueeze(-1)               # [B, 27, 1]
        q_disc_norm = ((action_q[:, :27] - value.detach()) * 0.25).unsqueeze(-1) # [B, 27, 1]
        tile_rq = torch.cat([danger_p, q_disc_norm], dim=-1)                     # [B, 27, 2]
        call_rq = torch.matmul(plan_p, tile_rq)                                  # [B, 4, 2]
        call_bonus = self.plan_to_call(call_rq).squeeze(-1)                      # [B, 4]
        zeros_head = prior_logits[:, :162] * 0.0
        zeros_tail = prior_logits[:, 166:] * 0.0
        plan_delta = torch.cat([zeros_head, call_bonus, zeros_tail], dim=1)

        # 内化 Q 优势残差直连最终 logits（用 2*sigmoid(2u)-1 替代 tanh，零 ConstantOfShape）
        q_adv_bounded = 2.0 * torch.sigmoid((action_q - value.detach()) * 0.5) - 1.0
        raw_logits = prior_logits + plan_delta + self.q_logit_scale.float() * q_adv_bounded
        neg_inf = raw_logits * 0.0 - 1e9
        logits = torch.where(legal_action_mask < 0.5, neg_inf, raw_logits)

        return (
            logits,
            value,
            emb.float(),
            val_logits,
            hand_log.float(),
            wait_log.float(),
            action_q,
            danger_log.float(),
            opp_log,
            plan_log,
            tenpai_log.float(),
            threat_log.float(),
            world_logits,
            world_w,
            q_worlds,
        )

    def forward(self, features, events, legal_action_mask):
        out = self.all_heads(features, events, legal_action_mask)
        return out[0], out[1], out[2]


class ExportGen5(nn.Module):
    """导出 Gen 5.0 完整 13 项公开推理头（全部展平为二维 float32，100% 兼容 pureOnnx.ts）。"""

    def __init__(self, net: Gen5Flagship):
        super().__init__()
        self.net = net

    def forward(self, features, events, legal_action_mask):
        (
            logits, value, emb, _, hand, wait, action_q, risk, opp, plan,
            tenpai, threat, _, world_w, q_worlds,
        ) = self.net.all_heads(features, events, legal_action_mask)
        return (
            logits,
            value,
            emb,
            action_q,
            torch.sigmoid(risk),
            torch.softmax(opp, dim=-1).flatten(1),
            torch.softmax(plan, dim=-1).flatten(1),
            torch.sigmoid(hand).flatten(1),
            torch.sigmoid(wait).flatten(1),
            torch.sigmoid(tenpai),
            torch.sigmoid(threat),
            world_w,
            q_worlds.flatten(1),
        )


class OracleCriticV5(nn.Module):
    """V5 旗舰训练期非对称分布 Critic（136 公开 + 19 Oracle = 155 通道，W=320，严格花色等变 + 32 步读河）。"""

    def __init__(
        self,
        in_channels=V5_CHANNELS,
        oracle_channels=ORACLE_CHANNELS_V5,
        width=V5_WIDTH,
        conv_blocks=V5_CONV_BLOCKS,
        attn_layers=V5_ATTN_PRE + V5_ATTN_POST,
        heads=V5_ATTN_HEADS,
        value_bins=V4_VALUE_BINS,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.total_channels = in_channels + oracle_channels
        self.width = width
        neutral_mask = torch.ones(1, self.total_channels, 1)
        neutral_mask[:, 9:12, :] = 0.0
        self.register_buffer('suit_neutral_mask', neutral_mask)
        self.register_buffer('val_bins', torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1))

        self.body = nn.Sequential(
            nn.Conv1d(self.total_channels, width, 1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            *[ResidualSE(width) for _ in range(conv_blocks)],
        )
        self.event_encoder = EquivariantEventCrossEncoder(width, V5_SEQ_WIDTH, heads)
        self.rank_embed = nn.Parameter(torch.randn(1, 1, 9, width) * 0.02)
        self.transformer = nn.Sequential(*[EquivariantTileAttnBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())
        self.value = nn.Linear(EMBEDDING, value_bins)

    @torch.no_grad()
    def init_from_actor(self, actor: Gen5Flagship):
        """从已完成 Stage 0 蒸馏的 Gen5Flagship 热启动公开主干，新增 19 Oracle 通道零初始化。"""
        conv_dst = self.body[0].weight
        conv_src = actor.body[0].weight
        conv_dst.zero_()
        conv_dst[:, :self.in_channels, :].copy_(conv_src)
        for dst, src in zip(list(self.body)[1:], list(actor.body)[1:]):
            dst.load_state_dict(src.state_dict())
        self.event_encoder.load_state_dict(actor.event_encoder.state_dict())
        self.rank_embed.copy_(actor.rank_embed)
        src_blocks = list(actor.attn_pre) + list(actor.attn_post)
        for dst, src in zip(list(self.transformer), src_blocks):
            dst.load_state_dict(src.state_dict())
        self.final_norm.load_state_dict(actor.final_norm.state_dict())
        self.embed.load_state_dict(actor.embed.state_dict())
        self.value.load_state_dict(actor.value.state_dict())

    def forward_dist(self, features, events, oracle):
        combined = torch.cat((features, oracle), dim=1) * self.suit_neutral_mask
        suits = combined.reshape(-1, self.total_channels, 3, 9).transpose(1, 2).reshape(-1, self.total_channels, 9)
        h = self.body(suits)
        t_conv = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        t_seq = self.event_encoder(t_conv, events)
        pos = self.rank_embed.expand(1, 3, 9, self.width).reshape(1, 27, self.width)
        tokens = self.final_norm(self.transformer(t_seq + pos))
        emb = self.embed(tokens.mean(dim=1))
        val_logits = self.value(emb).float()
        expected = torch.matmul(torch.softmax(val_logits, dim=-1), self.val_bins).float()
        return expected, val_logits

    def forward(self, features, events, oracle):
        return self.forward_dist(features, events, oracle)[0]


class _SuitResBlock1D(nn.Module):
    """严格按 3×9 隔离花色的 1D 残差块（彻底修复旧版跨 9 万/1 条串卷积 Bug）。"""

    def __init__(self, width: int):
        super().__init__()
        g = 8 if width % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.GroupNorm(g, width),
            nn.SiLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, width),
            nn.SiLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        # x: [B*3, W, 9]
        return x + self.net(x)


class _EquivariantGodAttn(nn.Module):
    """带花色相对偏置的高速 FlashAttention 上帝自注意力模块（仅训练期 GPU 使用）。"""

    def __init__(self, width: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))
        same_tile, same_suit, same_rank = _build_tile_rel_buffers()
        self.register_buffer('same_tile_m', same_tile)
        self.register_buffer('same_suit_other_m', same_suit - same_tile)
        self.register_buffer('same_rank_other_m', same_rank - same_tile)
        self.b_self = nn.Parameter(torch.zeros(heads, 1, 1))
        self.b_suit = nn.Parameter(torch.zeros(heads, 1, 1))
        self.b_rank = nn.Parameter(torch.zeros(heads, 1, 1))

    def forward(self, x):
        b, n, w = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rel = (
            self.b_self * self.same_tile_m.unsqueeze(0)
            + self.b_suit * self.same_suit_other_m.unsqueeze(0)
            + self.b_rank * self.same_rank_other_m.unsqueeze(0)
        ).unsqueeze(0).to(q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=rel)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, w))
        return x + self.ffn(self.norm2(x))


class OracleQTeacherV5(nn.Module):
    """极强全能上帝 Q 教师（仅训练期存在，绝不进 ONNX）：
    - 独立公开编码器（热启动自 Gen5Flagship）+ 拆分 pub_to_god / god_only_stem（64 世界提速 ~40%）；
    - 12 通道全视野上帝输入 + 3×9 花色隔离卷积 + 花色等变 FlashAttention；
    - 21 档 Two-Hot V_god 独立分布估值 + 策略加权 Dueling 基线（杜绝打压炮牌抬高垃圾牌）。
    """

    def __init__(self, pub_width=V5_WIDTH, god_width=160, value_bins=V4_VALUE_BINS):
        super().__init__()
        self.pub_width = pub_width
        self.god_width = god_width
        g = 8 if god_width % 8 == 0 else 4
        self.register_buffer('val_bins', torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1))

        # 公开侧共享 Gen5Flagship 编码器骨架（不含多余头）
        neutral_mask = torch.ones(1, V5_CHANNELS, 1)
        neutral_mask[:, 9:12, :] = 0.0
        self.register_buffer('suit_neutral_mask', neutral_mask)
        self.body = nn.Sequential(
            nn.Conv1d(V5_CHANNELS, pub_width, 1, bias=False),
            nn.BatchNorm1d(pub_width),
            nn.SiLU(),
            *[ResidualSE(pub_width) for _ in range(V5_CONV_BLOCKS)],
        )
        self.event_encoder = EquivariantEventCrossEncoder(pub_width, V5_SEQ_WIDTH, V5_ATTN_HEADS)
        self.rank_embed = nn.Parameter(torch.randn(1, 1, 9, pub_width) * 0.02)
        self.transformer = nn.Sequential(*[EquivariantTileAttnBlock(pub_width, V5_ATTN_HEADS) for _ in range(V5_ATTN_PRE)])
        self.pub_norm = nn.LayerNorm(pub_width)
        self.pub_embed = nn.Sequential(nn.Linear(pub_width, EMBEDDING), nn.SiLU())

        # 拆解公开投影（只算 1 次）与上帝投影（展开 64 世界后仅算 12->160）
        self.pub_to_god = nn.Conv1d(pub_width, god_width, kernel_size=1)
        self.god_only_stem = nn.Conv1d(GOD_INPUT_CHANNELS, god_width, kernel_size=1, bias=False)
        self.god_blocks = nn.Sequential(_SuitResBlock1D(god_width), _SuitResBlock1D(god_width))
        self.god_norm = nn.GroupNorm(g, god_width)
        self.god_attn = _EquivariantGodAttn(god_width, heads=4)

        # 21 档 Two-Hot 上帝状态价值头
        self.v_head = nn.Linear(EMBEDDING + god_width, value_bins)

        # 公开侧预计算动作优势 + 上帝侧增量动作优势（展开前预计算 adv_pub，极大提速）
        self.adv_pub_tile = nn.Linear(pub_width, 6)
        self.adv_pub_global = nn.Linear(EMBEDDING, 15)
        self.adv_god_tile = nn.Linear(god_width, 6)
        self.adv_god_global = nn.Linear(god_width, 15)
        for layer in (self.adv_god_tile, self.adv_god_global):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @torch.no_grad()
    def init_from_actor(self, actor: Gen5Flagship):
        """从已完成 Stage 0 蒸馏的 Gen5Flagship 热启动公开侧，将 K=4 均分 Q 头搬运到公开优势分支。"""
        self.body.load_state_dict(actor.body.state_dict())
        self.event_encoder.load_state_dict(actor.event_encoder.state_dict())
        self.rank_embed.copy_(actor.rank_embed)
        self.transformer.load_state_dict(actor.attn_pre.state_dict())
        self.pub_norm.load_state_dict(actor.norm_mid.state_dict())
        self.pub_embed.load_state_dict(actor.embed_mid.state_dict())
        # 将 actor 4 个原型世界的 Q 权重取平均搬入公开侧，第 0 步即带强公开估分
        self.adv_pub_tile.weight.copy_(actor.q_tile.weight.reshape(actor.world_slots, 6, self.pub_width).mean(0))
        self.adv_pub_tile.bias.copy_(actor.q_tile.bias.reshape(actor.world_slots, 6).mean(0))
        self.adv_pub_global.weight.copy_(actor.q_global.weight.reshape(actor.world_slots, 15, EMBEDDING).mean(0))
        self.adv_pub_global.bias.copy_(actor.q_global.bias.reshape(actor.world_slots, 15).mean(0))

    def param_groups(self, base_lr: float):
        pub_prefixes = ('body.', 'event_encoder.', 'rank_embed', 'transformer.', 'pub_norm.', 'pub_embed.')
        old_p, new_p = [], []
        for name, p in self.named_parameters():
            if name.startswith(pub_prefixes):
                old_p.append(p)
            else:
                new_p.append(p)
        return [{'params': old_p, 'lr': base_lr * 0.2}, {'params': new_p, 'lr': base_lr}]

    def encode_public(self, features, events):
        """对一批公开状态仅执行 1 次：返回公开投影 [B, god_w, 27]、全局嵌入 [B, 128] 与预计算公开优势 [B, 171]。"""
        x = features * self.suit_neutral_mask
        suits = x.reshape(-1, V5_CHANNELS, 3, 9).transpose(1, 2).reshape(-1, V5_CHANNELS, 9)
        h = self.body(suits)
        t_conv = h.reshape(-1, 3, self.pub_width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.pub_width)
        t_seq = self.event_encoder(t_conv, events)
        pos = self.rank_embed.expand(1, 3, 9, self.pub_width).reshape(1, 27, self.pub_width)
        t_pub = self.pub_norm(self.transformer(t_seq + pos))
        e_pub = self.pub_embed(t_pub.mean(dim=1))

        pub_god = self.pub_to_god(t_pub.transpose(1, 2))  # [B, god_w, 27]
        g_pub = self.adv_pub_global(e_pub).float()
        a_pub = self.adv_pub_tile(t_pub).float().transpose(1, 2) + g_pub[:, :6, None]
        adv_pub = torch.cat([a_pub.flatten(1), g_pub[:, 6:]], dim=1) * 4.0  # [B, 171]
        return pub_god, e_pub, adv_pub

    def forward_from_public(self, pub_god, e_pub, adv_pub, god_in, mask, actor_p):
        """
        god_in: [N, 12, 27] = opp_hand(3) + opp_ge2(3) + wall_cnt(1) + opp_wait(3) + can_ron(1) + ron_loss_norm(1)
        actor_p: [N, 171] 合法动作策略分布，用于策略加权 Dueling 基线中心化。
        """
        h = pub_god + self.god_only_stem(god_in.to(pub_god.dtype))  # [N, god_w, 27]
        n = h.shape[0]
        # 严格按 3×9 隔离三门花色卷积，彻底消灭 9 万 ↔ 1 条串卷积
        h_suits = h.reshape(n, self.god_width, 3, 9).transpose(1, 2).reshape(n * 3, self.god_width, 9)
        h_suits = self.god_blocks(h_suits)
        h = h_suits.reshape(n, 3, self.god_width, 9).transpose(1, 2).reshape(n, self.god_width, 27)
        h = F.silu(self.god_norm(h)).transpose(1, 2)  # [N, 27, god_w]
        t_god = self.god_attn(h)                      # [N, 27, god_w]
        e_god = t_god.mean(dim=1)                     # [N, god_w]

        e_fused = torch.cat([e_pub.to(e_god.dtype), e_god], dim=1)
        v_bins = self.v_head(e_fused).float()
        v_god = torch.matmul(torch.softmax(v_bins, dim=-1), self.val_bins).float()  # [N, 1]

        g_god = self.adv_god_global(e_god).float()
        a_god = self.adv_god_tile(t_god).float().transpose(1, 2) + g_god[:, :6, None]
        adv_god = torch.cat([a_god.flatten(1), g_god[:, 6:]], dim=1) * 4.0
        adv = adv_pub.float() + adv_god

        legal = mask > 0.5
        # 策略加权 Dueling 基线：保证 E_pi[Q(s, h, a)] == V(s, h)，压低低概率炮牌绝不抬高垃圾牌
        p_safe = torch.where(legal, actor_p.float(), torch.zeros_like(adv))
        p_sum = p_safe.sum(dim=1, keepdim=True)
        uniform_p = legal.float() / legal.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        weights = torch.where(p_sum > 1e-4, p_safe / p_sum.clamp_min(1e-4), uniform_p)
        adv_safe = torch.where(legal, adv, torch.zeros_like(adv))
        adv_base = (adv_safe * weights).sum(dim=1, keepdim=True)
        q_all = v_god + torch.where(legal, adv_safe - adv_base, torch.zeros_like(adv))
        return q_all, v_god, v_bins

    def forward(self, features, events, god_in, mask, actor_p):
        pub_god, e_pub, adv_pub = self.encode_public(features, events)
        return self.forward_from_public(pub_god, e_pub, adv_pub, god_in, mask, actor_p)


def build_god_features_from_oracle(
    oracle: torch.Tensor,
    risk: torch.Tensor,
    dealin_target: torch.Tensor,
    past_qishou: torch.Tensor,
) -> torch.Tensor:
    """从真实训练 Oracle 构造 12 通道上帝输入（用 past_qishou - dealin_target 精确还原内在放铳失分，与未来输赢彻底解耦）。"""
    opp_hand = oracle[:, [0, 4, 8]]                              # [B, 3, 27] count/4
    opp_ge2 = oracle[:, [1, 5, 9]]                               # [B, 3, 27] >=2
    wall_cnt = oracle[:, 12:16].sum(dim=1, keepdim=True) * 0.25  # [B, 1, 27]
    opp_wait = oracle[:, 16:19]                                  # [B, 3, 27]
    can_ron = risk[:, None, :]                                   # [B, 1, 27]
    finite_dealin = torch.isfinite(dealin_target)
    raw_loss = torch.where(
        finite_dealin,
        (past_qishou[:, None] - dealin_target).clamp(0.0, 24.0),
        torch.zeros_like(dealin_target),
    )
    ron_loss_norm = (raw_loss / 12.0).clamp(0.0, 1.5)[:, None, :]
    return torch.cat([opp_hand, opp_ge2, wall_cnt, opp_wait, can_ron, ron_loss_norm], dim=1)


def permute_suit_batch(batch: dict, perm_idx: int) -> dict:
    """对完整训练批做第 perm_idx ∈ [0..5] 种花色置换（严格保持所有通道、事件、动作与标签同步）。"""
    if perm_idx == 0:
        return batch
    perm = SUIT_PERMS[perm_idx]
    device = batch['obs'].device
    # tile_map[new_tile] = old_tile（用于 Gather 27 牌位轴）
    tile_src = torch.tensor([s * 9 + r for s in perm for r in range(9)], device=device, dtype=torch.long)
    # inv_tile[old_tile] = new_tile（用于重映射离散动作与牌码标签）
    inv_suit = [0, 0, 0]
    for new_s, old_s in enumerate(perm):
        inv_suit[old_s] = new_s
    inv_tile = torch.tensor([inv_suit[t // 9] * 9 + (t % 9) for t in range(27)], device=device, dtype=torch.long)
    act_src = torch.cat([
        torch.tensor([g * 27 + s * 9 + r for g in range(6) for s in perm for r in range(9)], device=device, dtype=torch.long),
        torch.arange(162, 171, device=device, dtype=torch.long),
    ])
    inv_act = torch.cat([
        torch.tensor([g * 27 + inv_suit[t // 9] * 9 + (t % 9) for g in range(6) for t in range(27)], device=device, dtype=torch.long),
        torch.arange(162, 171, device=device, dtype=torch.long),
    ])

    out = dict(batch)
    obs = batch['obs'][:, :, tile_src].clone()
    # 同步置换 ch 9..11 花色 one-hot，确保与真实编码完全等价
    obs[:, 9:12, :] = obs[:, [9 + p for p in perm], :]
    out['obs'] = obs

    if 'events' in batch and batch['events'] is not None:
        ev = batch['events'].clone()
        ev[:, :, :27] = ev[:, :, tile_src]
        out['events'] = ev

    out['mask'] = batch['mask'][:, act_src]
    if 'oracle' in batch:
        out['oracle'] = batch['oracle'][:, :, tile_src]
    if 'risk' in batch:
        out['risk'] = batch['risk'][:, tile_src]
    if 'dealin_target' in batch:
        out['dealin_target'] = batch['dealin_target'][:, tile_src]
    if 'action' in batch:
        out['action'] = inv_act[batch['action']]
    if 'opp' in batch:
        opp = batch['opp']
        out['opp'] = torch.where(opp >= 0, inv_tile[opp.clamp_min(0)], opp)
    if 'plan' in batch:
        plan = batch['plan']
        out['plan'] = torch.where(plan >= 0, inv_tile[plan.clamp_min(0)], plan)
    for key in ('actor_p', 'teacher_q', 'teacher_p', 'reference', 'sl_logits', 'sl_q'):
        if key in batch and batch[key] is not None:
            out[key] = batch[key][:, act_src]
    if 'world_q_target' in batch and batch['world_q_target'] is not None:
        out['world_q_target'] = batch['world_q_target'][:, :, act_src]
    for key in ('sl_danger',):
        if key in batch and batch[key] is not None:
            out[key] = batch[key][:, tile_src]
    for key in ('sl_hand', 'sl_wait', 'sl_opp'):
        if key in batch and batch[key] is not None:
            out[key] = batch[key][:, :, tile_src]
    if 'sl_plan' in batch and batch['sl_plan'] is not None:
        out['sl_plan'] = batch['sl_plan'][:, :, tile_src]
    return out


def average(x, mask):
    weight = mask.float()
    return (x * weight).sum() / weight.sum().clamp_min(1.0)


def entropy_groups(mask):
    eligible = (mask.sum(1) > 1) & (mask[:, 167] == 0)
    return (
        eligible & (mask[:, :54].sum(1) >= 2),
        eligible & (mask[:, 162:166].sum(1) > 0) & (mask[:, 168] > 0),
    )


def behavior(logits, mask, temperature):
    discard, call = entropy_groups(mask)
    divisor = 1.0 + (temperature - 1.0) * (discard | call).float()
    return masked_log_probs(logits.float() / divisor[:, None], mask)


def logit_excess_penalty(logits, mask, discard_thr=4.0, call_thr=3.0):
    """作用在最终融合后的 logits 上，从几何上封死非强制决策 100% 坍缩。"""
    legal = mask > 0.5
    safe = torch.where(legal, logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    cnt = legal.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_l = safe.sum(dim=1, keepdim=True) / cnt
    centered = torch.where(legal, safe - mean_l, torch.zeros_like(safe))
    discard, call = entropy_groups(mask)
    pen = logits.new_zeros((), dtype=torch.float32)
    for rows, thr in ((discard, discard_thr), (call, call_thr)):
        if rows.any():
            excess = F.relu(centered[rows].abs() - thr)
            per_row = (excess.square() * legal[rows].float()).sum(dim=1) / cnt[rows, 0]
            pen = pen + per_row.mean()
    return pen


def entropy_loss_with_floor(
    logits,
    mask,
    reference,
    soften=1.0,
    discard_floor=0.18,
    call_floor=0.22,
    ref_margin=0.92,
):
    """逐局面保持参考锐度（确定性强的手牌绝不强行摊平），仅在整批均值低于底线时才兜底防 100% 尖峰坍缩。"""
    logp, p = masked_log_probs(logits, mask)
    scale = mask.sum(1).clamp_min(2).log()
    h = -(logp * p).sum(1) / scale
    ref_logp, ref_p = masked_log_probs(reference.detach() / max(float(soften), 1e-3), mask)
    ref_h = -(ref_logp * ref_p).sum(1) / scale
    ref_kl = ((ref_logp - logp.clamp_min(-30.0)) * ref_p).sum(1)
    losses, metrics = [], []
    for rows, floor in zip(entropy_groups(mask), (discard_floor, call_floor)):
        # 逐局面目标仅取 0.92 * ref_h，绝不对高确定性清晰手牌硬夹到 0.20！
        target = ref_h * ref_margin
        gap = (target - h).clamp_min(0.0)
        per_state_loss = average(gap.square() + gap.detach() * ref_kl, rows)
        # 批均值兜底地板：仅当全批平均熵掉破 floor (0.18 / 0.22) 时才生效
        h_mean = average(h, rows)
        floor_gap = (floor - h_mean).clamp_min(0.0)
        losses.append(per_state_loss + 2.0 * floor_gap.square())
        metrics.extend([h_mean, average(target, rows), average((p.amax(1) >= 0.995).float(), rows)])
    return sum(losses), metrics


@torch.no_grad()
def sample_conserved_worlds_gpu(
    obs_c: torch.Tensor,
    hand_p: torch.Tensor,
    wait_p: torch.Tensor,
    tenpai_p: torch.Tensor,
    threat_p: torch.Tensor,
    risk_p: torch.Tensor,
    worlds: int,
):
    """108 实体槽 GPU Gumbel-TopK 严格牌数守恒采样 + 两级层次听牌采样（全 FP32，零死牌幻觉）。

    返回:
    - god_in: [c, worlds, 12, 27]
    - bucket_id: [c, worlds] int64 ∈ {0,1,2,3} (0=无听顺风, 1=单家听牌, 2=多副露/大胡警戒, 3=CVaR 槽位占位)
    """
    device = obs_c.device
    c = obs_c.shape[0]

    # 1) 从 V5 obs 精确读取公开未现张数 rem[c, 27] ∈ {0..4} 与三家精确手牌数 opp_cnt[c, 3] ∈ {1..14}
    rem = (obs_c[:, 4, :] * 4.0).round().clamp(0, 4).long()                         # [c, 27]
    opp_cnt = (obs_c[:, [49, 53, 57], 0] * 14.0).round().clamp(0, 14).long()        # [c, 3]
    opp_locked = obs_c[:, [50, 54, 58], 0] > 0.5                                    # [c, 3]
    opp_melds = (obs_c[:, [51, 55, 59], 0] * 4.0).round()                           # [c, 3]

    # 展开成 108 个实体牌槽（27 种 × 4 份），已公开牌槽置为 False
    copy_idx = torch.arange(4, device=device)[None, None, :]                        # [1, 1, 4]
    avail_base = (copy_idx < rem[:, :, None]).reshape(c, 108)                       # [c, 108]
    avail = avail_base[:, None, :].expand(c, worlds, 108).clone()                   # [c, W, 108]

    hand_cnt = torch.zeros((c, worlds, 3, 27), device=device, dtype=torch.float32)
    rank_grid = torch.arange(108, device=device)[None, None, :]                     # [1, 1, 108]

    # 仅循环 3 家对手：每次按 log(hand_p) + Gumbel 对剩余可用实体槽取精确 opp_cnt 张
    for k in range(3):
        log_w = hand_p[:, k, :].clamp(1e-4, 0.999).log()                            # [c, 27]
        slot_log_w = log_w[:, None, :, None].expand(c, worlds, 27, 4).reshape(c, worlds, 108)
        u = torch.rand((c, worlds, 108), device=device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        scores = torch.where(avail, slot_log_w + gumbel, torch.full_like(gumbel, -1e9))
        # 按分数降序排列，取前 opp_cnt[:, k] 个槽位（严格无放回、严格守恒）
        order = scores.argsort(dim=-1, descending=True)                             # [c, W, 108]
        need = opp_cnt[:, k][:, None, None]                                         # [c, 1, 1]
        pick_in_sorted = (rank_grid < need).expand(c, worlds, 108)                  # [c, W, 108]
        picked = torch.zeros_like(avail)
        picked.scatter_(dim=-1, index=order, src=pick_in_sorted)
        picked = picked & avail
        avail = avail & (~picked)
        hand_cnt[:, :, k, :] = picked.reshape(c, worlds, 27, 4).float().sum(dim=-1)

    # 剩余未被三家抽走的槽位自动构成严格守恒的余墙 wall_w（总张数 === wallRemaining）
    wall_cnt = avail.reshape(c, worlds, 27, 4).float().sum(dim=-1)                  # [c, W, 27]
    opp_hand = hand_cnt * 0.25                                                      # [c, W, 3, 27]
    opp_ge2 = (hand_cnt >= 1.5).float()                                             # [c, W, 3, 27]

    # 2) 两级层次听牌采样：先采每家是否听牌（锁听恒为 1），听了再采条件听口，彻底消除孤立散点假听口
    tp = torch.where(opp_locked, torch.ones_like(tenpai_p), tenpai_p.clamp(0.002, 0.98))  # [c, 3]
    is_tenpai = (torch.rand((c, worlds, 3), device=device) < tp[:, None, :]).float()      # [c, W, 3]
    # 条件听口概率 P(wait_t | tenpai_k) ≈ min(0.95, wait_p / tp)
    cond_wait_p = (wait_p / tp[:, :, None].clamp_min(0.05)).clamp(0.002, 0.92)             # [c, 3, 27]
    wait_draw = (torch.rand((c, worlds, 3, 27), device=device) < cond_wait_p[:, None, :, :]).float()
    # 自洽约束：对手自己已拿 4 张的牌不可能是听口
    wait_w = wait_draw * is_tenpai[:, :, :, None] * (hand_cnt < 3.5).float()

    # 若听牌家所有牌都没抽中，补 1 张概率最高且未满 4 张的听口，保持“听牌必有听口”物理一致
    wait_sum = wait_w.sum(dim=-1, keepdim=True)                                           # [c, W, 3, 1]
    need_fix = (is_tenpai[:, :, :, None] > 0.5) & (wait_sum < 0.5)
    if need_fix.any():
        best_t = (cond_wait_p[:, None, :, :] * (hand_cnt < 3.5).float()).argmax(dim=-1)   # [c, W, 3]
        best_oh = F.one_hot(best_t, num_classes=27).float()
        wait_w = torch.where(need_fix, best_oh, wait_w)

    # 与 risk_p 做温和对齐：避免两级采样偏离全局放铳率，同时严格保持单张无双重计数
    can_ron = wait_w.amax(dim=2)                                                          # [c, W, 27]
    # 估算每张炮牌的归一化番数轻重（累加所有胡该牌的对手 threat_p）
    opp_mult_norm = threat_p.clamp(0.08, 1.0)[:, None, :, None]                           # [c, 1, 3, 1]
    ron_loss_norm = (wait_w * opp_mult_norm).sum(dim=2).clamp(0.0, 1.5)                   # [c, W, 27]

    god_in = torch.cat([
        opp_hand,
        opp_ge2,
        (wall_cnt * 0.25)[:, :, None, :],
        wait_w,
        can_ron[:, :, None, :],
        ron_loss_norm[:, :, None, :],
    ], dim=2)  # [c, W, 12, 27]

    # 3) 为 K=4 语义原型世界分配前 3 类真实情景桶（桶 3 在算出 Q_w 后动态按 CVaR 最差 20% 聚合）
    n_tenpai = is_tenpai.sum(dim=-1)                                                      # [c, W]
    high_threat = ((is_tenpai * threat_p[:, None, :]).amax(dim=-1) >= 0.40) | (
        (is_tenpai * (opp_melds >= 2).float()[:, None, :]).amax(dim=-1) > 0.5
    )
    bucket_id = torch.where(
        n_tenpai < 0.5,
        torch.zeros_like(n_tenpai, dtype=torch.long),
        torch.where(
            high_threat | (n_tenpai >= 2.0),
            torch.full_like(n_tenpai, 2, dtype=torch.long),
            torch.ones_like(n_tenpai, dtype=torch.long),
        ),
    )
    return god_in, bucket_id


class TeacherReplayBuffer:
    """CPU Pinned 近期回放池（保留最近 3~4 轮关键样本，防止上帝教师遗忘旧动作且不膨胀断点）。"""

    def __init__(self, max_rounds: int = 3, max_per_round: int = 24000):
        self.max_rounds = max_rounds
        self.max_per_round = max_per_round
        self.chunks: list[dict[str, torch.Tensor]] = []
        self.keys = ('obs', 'events', 'mask', 'oracle', 'risk', 'dealin_target', 'past_qishou', 'action', 'actor_p', 'y')

    def add(self, data: dict, actor_p: torch.Tensor, y: torch.Tensor):
        n = len(data['obs'])
        if n > self.max_per_round:
            # 优先保留吃碰、副露后首打和带放铳牌的局面
            important = (data['post'] > 0.5) | (data['mask'][:, 162:166].sum(1) > 0) | (data['risk'].sum(1) > 0)
            imp_idx = torch.nonzero(important, as_tuple=False).squeeze(1)
            oth_idx = torch.nonzero(~important, as_tuple=False).squeeze(1)
            take_imp = min(len(imp_idx), self.max_per_round // 2)
            take_oth = min(len(oth_idx), self.max_per_round - take_imp)
            sel = torch.cat([
                imp_idx[torch.randperm(len(imp_idx), device=imp_idx.device)[:take_imp]],
                oth_idx[torch.randperm(len(oth_idx), device=oth_idx.device)[:take_oth]],
            ])
        else:
            sel = torch.arange(n, device=data['obs'].device)
        pack = {
            'obs': data['obs'][sel].detach().cpu(),
            'events': data['events'][sel].detach().cpu(),
            'mask': data['mask'][sel].detach().cpu(),
            'oracle': data['oracle'][sel].detach().cpu(),
            'risk': data['risk'][sel].detach().cpu(),
            'dealin_target': data['dealin_target'][sel].detach().cpu(),
            'past_qishou': data['past_qishou'][sel].detach().cpu(),
            'action': data['action'][sel].detach().cpu(),
            'actor_p': actor_p[sel].detach().cpu(),
            'y': y[sel].detach().cpu(),
        }
        self.chunks.append(pack)
        if len(self.chunks) > self.max_rounds:
            self.chunks.pop(0)

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor] | None:
        if not self.chunks or n <= 0:
            return None
        total = sum(len(c['obs']) for c in self.chunks)
        if total == 0:
            return None
        per = max(1, n // len(self.chunks))
        out_lists = {k: [] for k in self.keys}
        for c in self.chunks:
            m = len(c['obs'])
            idx = torch.randint(0, m, (min(per, m),))
            for k in self.keys:
                out_lists[k].append(c[k][idx])
        return {k: torch.cat(out_lists[k], dim=0).to(device, non_blocking=True) for k in self.keys}


def train_oracle_teacher_v5(
    teacher: OracleQTeacherV5,
    teacher_opt,
    data: dict,
    actor_p: torch.Tensor,
    replay: TeacherReplayBuffer | None,
    branch_pack: dict | None = None,
    batch_size: int = 512,
    epochs: int = 1,
    cf_weight: float = 0.20,
    branch_weight: float = 0.35,
):
    """四合一黄金损失更新极强全能上帝：
    1) L_exec：实际执行动作对齐去噪 GAE/终局回报；
    2) L_cf_ron：所有未执行但必放铳的合法打牌，精确回归带起手胡基准的去噪点炮终局分（零方差！）；
    3) L_branch：1 圈 GPU 真分支推演的非放铳配对分差损失（专攻吃/碰/过与拆搭）；
    4) L_v_twohot：独立 21 档 Two-Hot 价值分布监督；
    全程叠加 6× 随机花色置换增广与近期回放池防遗忘。
    """
    teacher.train()
    device = data['obs'].device
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    y_cur = 0.65 * (data['ret'] * SCORE_SCALE) + 0.35 * data['score']

    # 与历史回放池按 2:1 混合，防遗忘旧探索动作
    hist = replay.sample(len(y_cur) // 2, device) if replay is not None else None
    cur_pack = {
        'obs': data['obs'],
        'events': data['events'],
        'mask': data['mask'],
        'oracle': data['oracle'],
        'risk': data['risk'],
        'dealin_target': data['dealin_target'],
        'past_qishou': data['past_qishou'],
        'action': data['action'],
        'actor_p': actor_p,
        'y': y_cur,
    }
    if hist is not None:
        pool = {k: torch.cat([cur_pack[k], hist[k]], dim=0) for k in cur_pack}
    else:
        pool = cur_pack
    if replay is not None:
        replay.add(data, actor_p, y_cur)

    size = len(pool['obs'])
    loss_sum, cf_sum, br_sum, count = 0.0, 0.0, 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(size, device=device)
        for s0 in range(0, size, batch_size):
            idx = perm[s0:s0 + batch_size]
            sub = {k: v[idx] for k, v in pool.items()}
            # 全链路 6× 随机花色置换增广（上帝严格花色等变）
            sub = permute_suit_batch(sub, int(torch.randint(0, 6, (1,)).item()))

            god_in = build_god_features_from_oracle(sub['oracle'], sub['risk'], sub['dealin_target'], sub['past_qishou'])
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                q_all, _, v_bins = teacher(sub['obs'], sub['events'], god_in, sub['mask'], sub['actor_p'])
            q_all = q_all.float()
            a = sub['action']
            y = sub['y']

            q_taken = q_all.gather(1, a[:, None]).squeeze(1)
            exec_loss = F.smooth_l1_loss(q_taken / 4.0, y / 4.0)
            v_loss = two_hot_value_loss(v_bins.float(), y)

            # 精确双边反事实放铳回归（含多响 + 大胡 + 期望鸟 + 已有起手胡分，彻底取代粗糙单边帽！）
            dealin_54 = torch.cat([sub['dealin_target'], sub['dealin_target']], dim=1)
            legal_54 = sub['mask'][:, :54] > 0.5
            taken_54 = F.one_hot(a.clamp(0, 53), num_classes=54).bool() & (a < 54)[:, None]
            cf_mask = legal_54 & torch.isfinite(dealin_54) & (~taken_54)
            if cf_mask.any():
                target_safe = dealin_54.nan_to_num(0.0)
                cf_elem = F.smooth_l1_loss(q_all[:, :54] / 4.0, target_safe / 4.0, reduction='none')
                cf_loss = (cf_elem * cf_mask.float()).sum() / cf_mask.float().sum().clamp_min(1.0)
            else:
                cf_loss = exec_loss.new_zeros(())

            loss = exec_loss + 0.15 * v_loss + cf_weight * cf_loss
            teacher_opt.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p for p in teacher.parameters() if p.grad is not None]
            if grads:
                nn.utils.clip_grad_norm_(grads, 1.0)
            teacher_opt.step()

            loss_sum += float(exec_loss.item()) * len(idx)
            cf_sum += float(cf_loss.item()) * len(idx)
            count += len(idx)

    # 额外对 1 圈真实分支推演样本做多轮配对反事实分差更新（专攻非放铳动作：吃/碰/过与拆搭，避免被 58 步 exec_loss 冲淡）
    if branch_pack is not None and len(branch_pack['obs']) >= 8:
        b_size = len(branch_pack['obs'])
        b_bs = min(256, batch_size)
        b_epochs = 3
        for _ in range(b_epochs):
            b_perm = torch.randperm(b_size, device=device)
            for s0 in range(0, b_size, b_bs):
                b_idx = b_perm[s0:s0 + b_bs]
                sub_b = {k: v[b_idx] for k, v in branch_pack.items()}
                p_idx = int(torch.randint(0, 6, (1,)).item())
                if p_idx != 0:
                    sub_b = permute_suit_batch(sub_b, p_idx)
                    # 同步置换 branch_q [N, 171]
                    perm = SUIT_PERMS[p_idx]
                    act_src = torch.cat([
                        torch.tensor([g * 27 + s * 9 + r for g in range(6) for s in perm for r in range(9)], device=device, dtype=torch.long),
                        torch.arange(162, 171, device=device, dtype=torch.long),
                    ])
                    sub_b['branch_q'] = sub_b['branch_q'][:, act_src]
                god_in = build_god_features_from_oracle(sub_b['oracle'], sub_b['risk'], sub_b['dealin_target'], sub_b['past_qishou'])
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    q_all, _, _ = teacher(sub_b['obs'], sub_b['events'], god_in, sub_b['mask'], sub_b['actor_p'])
                q_all = q_all.float()
                bq = sub_b['branch_q']
                valid_b = torch.isfinite(bq) & (sub_b['mask'] > 0.5)
                cnt_b = valid_b.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                bq_safe = bq.nan_to_num(0.0)
                diff = torch.where(valid_b, q_all - bq_safe, torch.zeros_like(q_all))
                diff = torch.where(valid_b, diff - diff.sum(dim=1, keepdim=True) / cnt_b, torch.zeros_like(diff))
                br_paired = (F.smooth_l1_loss(diff / 4.0, torch.zeros_like(diff), reduction='none') * valid_b.float()).sum() / valid_b.float().sum().clamp_min(1.0)
                br_abs = (F.smooth_l1_loss(q_all / 4.0, bq_safe / 4.0, reduction='none') * valid_b.float()).sum() / valid_b.float().sum().clamp_min(1.0)
                br_loss = branch_weight * (br_paired + 0.35 * br_abs)
                teacher_opt.zero_grad(set_to_none=True)
                br_loss.backward()
                grads = [p for p in teacher.parameters() if p.grad is not None]
                if grads:
                    nn.utils.clip_grad_norm_(grads, 1.0)
                teacher_opt.step()
                br_sum += float(br_paired.item()) * len(sub_b['obs']) / b_epochs

    return (
        loss_sum / max(1, count),
        cf_sum / max(1, count),
        br_sum / max(1, len(branch_pack['obs'])) if (branch_pack is not None and len(branch_pack['obs']) > 0) else 0.0,
    )


@torch.no_grad()
def generate_multiworld_targets_v5(
    actor: Gen5Flagship,
    teacher: OracleQTeacherV5,
    data: dict,
    max_states: int = 4096,
    worlds: int = 128,
    mpo_gamma: float = 1.0,
    mpo_tau: float = 4.0,
    pess_beta: float = 0.0,
    batch_size: int = 2048,
    precomputed: dict | None = None,
):
    """108 槽严格守恒 128 世界边际化 + 攻防平衡保锐度 MPO + 自适应 CVaR 4 语义情景桶蒸馏。"""
    actor.eval()
    teacher.eval()
    device = data['obs'].device
    size = len(data['obs'])
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    if precomputed is not None:
        actor_p_all = precomputed['actor_p']
        top1_p = actor_p_all.amax(dim=1)
        hand_p_all = precomputed['hand_p']
        wait_p_all = precomputed['wait_p']
        risk_p_all = precomputed['risk_p']
        tenpai_p_all = precomputed['tenpai_p']
        threat_p_all = precomputed['threat_p']
        legal_27_all = torch.maximum(data['mask'][:, :27], data['mask'][:, 27:54]) > 0.5
        max_hand_risk = torch.where(legal_27_all, risk_p_all, torch.zeros_like(risk_p_all)).amax(dim=1)
    else:
        actor_p_list, top1_list, max_risk_list = [], [], []
        hand_p_list, wait_p_list, risk_p_list, tenpai_p_list, threat_p_list = [], [], [], [], []

        for s0 in range(0, size, batch_size):
            sl = slice(s0, min(size, s0 + batch_size))
            bx, be, bm = data['obs'][sl], data['events'][sl], data['mask'][sl]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = actor.all_heads(bx, be, bm)
            logits, _, _, _, h_log, w_log, _, r_log, _, _, tp_log, th_log, _, _, _ = out
            _, p = masked_log_probs(logits.float(), bm)
            actor_p_list.append(p)
            top1_list.append(p.amax(dim=1))

            rp = r_log.float().sigmoid()
            legal_27 = torch.maximum(bm[:, :27], bm[:, 27:54]) > 0.5
            max_risk_list.append(torch.where(legal_27, rp, torch.zeros_like(rp)).amax(dim=1))

            hand_p_list.append(h_log.float().sigmoid())
            wait_p_list.append(torch.sigmoid(w_log.float() - math.log(8.0)))
            risk_p_list.append(rp)
            tenpai_p_list.append(tp_log.float().sigmoid())
            threat_p_list.append(th_log.float().sigmoid())

        actor_p_all = torch.cat(actor_p_list)
        top1_p = torch.cat(top1_list)
        max_hand_risk = torch.cat(max_risk_list)
        hand_p_all = torch.cat(hand_p_list)
        wait_p_all = torch.cat(wait_p_list)
        risk_p_all = torch.cat(risk_p_list)
        tenpai_p_all = torch.cat(tenpai_p_list)
        threat_p_all = torch.cat(threat_p_list)

    mask_all = data['mask']
    eligible = (mask_all.sum(1) > 1) & (mask_all[:, 167] == 0)
    is_call = eligible & (mask_all[:, 162:166].sum(1) > 0) & (mask_all[:, 168] > 0)
    need_def = (max_hand_risk >= 0.10) | (tenpai_p_all.amax(dim=1) >= 0.25)
    is_uncertain = top1_p < 0.88
    rand_keep = torch.rand(size, device=device) < 0.08
    triggered = eligible & (need_def | is_call | is_uncertain | rand_keep)
    idx = torch.nonzero(triggered, as_tuple=False).squeeze(1)

    if idx.numel() > max_states:
        # 攻防均衡挑题：兼顾早中巡牌效分歧、吃碰抢听提速与高危防守读牌，避免纯防守题挤占进攻牌效学习
        priority = (
            1.4 * max_hand_risk[idx]
            + 1.6 * (1.0 - top1_p[idx])
            + 1.3 * is_call[idx].float()
            + 0.6 * tenpai_p_all[idx].amax(dim=1)
        )
        idx = idx[torch.topk(priority, k=max_states, largest=True).indices]

    teacher_q = torch.zeros((size, 171), device=device, dtype=torch.float32)
    teacher_p = torch.zeros((size, 171), device=device, dtype=torch.float32)
    teacher_w = torch.zeros(size, device=device, dtype=torch.float32)
    teacher_valid = torch.zeros(size, device=device, dtype=torch.bool)
    world_w_target = torch.zeros((size, V5_WORLD_SLOTS), device=device, dtype=torch.float32)
    world_q_target = torch.zeros((size, V5_WORLD_SLOTS, 171), device=device, dtype=torch.float32)
    world_q_mask = torch.zeros((size, V5_WORLD_SLOTS), device=device, dtype=torch.bool)

    if idx.numel() == 0:
        data.update(
            teacher_q=teacher_q, teacher_p=teacher_p, teacher_w=teacher_w, teacher_valid=teacher_valid,
            world_w_target=world_w_target, world_q_target=world_q_target, world_q_mask=world_q_mask,
        )
        return 0, 0.0, actor_p_all

    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == 'cuda'
        else 0.0
    )
    pair_budget = 16384 if vram_gb >= 38.0 else 6144
    chunk_k = max(16, pair_budget // max(1, worlds))
    for s0 in range(0, idx.numel(), chunk_k):
        sub = idx[s0:s0 + chunk_k]
        c = sub.numel()
        obs_c = data['obs'][sub]
        ev_c = data['events'][sub]
        mask_c = mask_all[sub]
        ap_c = actor_p_all[sub]

        # 全 FP32 严格守恒 108 槽世界采样
        god_in, bucket_id = sample_conserved_worlds_gpu(
            obs_c, hand_p_all[sub], wait_p_all[sub], tenpai_p_all[sub],
            threat_p_all[sub], risk_p_all[sub], worlds=worlds,
        )

        # 公开投影只算 1 次，展开 128 世界仅过轻量的上帝侧
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pub_god, e_pub, adv_pub = teacher.encode_public(obs_c, ev_c)
            pg_rep = pub_god[:, None].expand(c, worlds, pub_god.shape[1], 27).reshape(c * worlds, pub_god.shape[1], 27)
            ep_rep = e_pub[:, None].expand(c, worlds, e_pub.shape[1]).reshape(c * worlds, e_pub.shape[1])
            ap_adv_rep = adv_pub[:, None].expand(c, worlds, 171).reshape(c * worlds, 171)
            mask_rep = mask_c[:, None].expand(c, worlds, 171).reshape(c * worlds, 171)
            ap_rep = ap_c[:, None].expand(c, worlds, 171).reshape(c * worlds, 171)
            q_w, _, _ = teacher.forward_from_public(
                pg_rep, ep_rep, ap_adv_rep,
                god_in.reshape(c * worlds, GOD_INPUT_CHANNELS, 27),
                mask_rep, ap_rep,
            )

        q_w = q_w.float().reshape(c, worlds, 171)
        q_bar = q_w.mean(dim=1)  # [c, 171]
        q_std = (q_w - q_bar[:, None, :]).square().mean(dim=1).clamp_min(0.0).sqrt()
        legal = mask_c > 0.5
        legal_f = legal.float()
        mean_std = (q_std * legal_f).sum(dim=1) / legal_f.sum(dim=1).clamp_min(1.0)
        trust = (1.0 / (1.0 + 0.16 * mean_std)).clamp(0.25, 1.0)

        # 零拉糊保锐度镜像下降 MPO：保留原先验 log_prior (gamma=1.0)，默认纯期望 q_bar (pess_beta=0) 不压制高方差快攻/大胡
        q_pess = (q_bar - pess_beta * q_std) if pess_beta > 0.0 else q_bar
        v_pi = (ap_c * q_pess).sum(dim=1, keepdim=True)
        adv_bar = (q_pess - v_pi).clamp(-5.0, 5.0)
        log_prior = ap_c.clamp_min(1e-7).log()
        adv_delta = (adv_bar / max(mpo_tau, 1.0)).clamp(-1.0, 1.0)
        mpo_logits = mpo_gamma * log_prior + adv_delta
        _, target_p = masked_log_probs(mpo_logits, mask_c)

        # 4 语义原型世界桶监督（桶 0/1/2 按真实情景发生占比，桶 3 为最差 20% CVaR 极端防守情景）
        w_cnt = torch.zeros((c, 4), device=device, dtype=torch.float32)
        w_q_t = torch.zeros((c, 4, 171), device=device, dtype=torch.float32)
        w_q_m = torch.zeros((c, 4), device=device, dtype=torch.bool)
        for b_id in range(3):
            bm = (bucket_id == b_id).float()  # [c, W]
            cnt_b = bm.sum(dim=1)             # [c]
            has_b = cnt_b >= 1.0
            w_cnt[:, b_id] = cnt_b
            w_q_m[:, b_id] = has_b
            w_q_t[:, b_id, :] = torch.where(
                has_b[:, None],
                (q_w * bm[:, :, None]).sum(dim=1) / cnt_b.clamp_min(1.0)[:, None],
                q_bar,
            )
        # 桶 3：CVaR 下尾 20% 最惨世界均值（按各世界在当前策略下的期望分排序）
        world_ev = (q_w * ap_c[:, None, :]).sum(dim=-1)  # [c, W]
        k_tail = max(2, worlds // 5)
        tail_idx = torch.topk(world_ev, k=k_tail, dim=1, largest=False).indices  # [c, k_tail]
        q_tail = q_w.gather(1, tail_idx[:, :, None].expand(c, k_tail, 171)).mean(dim=1)
        w_q_t[:, 3, :] = q_tail
        w_q_m[:, 3] = True
        # 自适应 CVaR 路由权重：安全/早中巡仅占 3%（action_q 专注纯期望牌效与冲大胡），高危防守局平滑升至 12%
        p_012 = w_cnt[:, :3] / w_cnt[:, :3].sum(dim=1, keepdim=True).clamp_min(1.0)
        cvar_w = (0.03 + 0.36 * max_hand_risk[sub]).clamp(0.03, 0.12).unsqueeze(1)
        w_target = torch.cat([p_012 * (1.0 - cvar_w), cvar_w], dim=1)

        teacher_q[sub] = q_bar
        teacher_p[sub] = target_p
        teacher_w[sub] = trust
        teacher_valid[sub] = True
        world_w_target[sub] = w_target
        world_q_target[sub] = w_q_t
        world_q_mask[sub] = w_q_m

    data.update(
        teacher_q=teacher_q, teacher_p=teacher_p, teacher_w=teacher_w, teacher_valid=teacher_valid,
        world_w_target=world_w_target, world_q_target=world_q_target, world_q_mask=world_q_mask,
    )
    return int(idx.numel()), float(teacher_w[idx].sum().item()), actor_p_all


def auxiliary_v5(outputs, b):
    """Gen 5.0 全部辅助头 + 4 原型世界桶监督 + 阻尼 MPO 蒸馏损失（零透视泄露）。"""
    (
        logits, _, _, bins, hand, wait, q, risk, opp, plan,
        tenpai, threat, world_logits, _, q_worlds,
    ) = outputs
    mask, action, oracle, score = b['mask'], b['action'], b['oracle'], b['score']

    observed = q.gather(1, action[:, None]).squeeze(1)
    q_loss = F.smooth_l1_loss(observed / 4.0, score / 4.0)
    valid = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0
    risk_loss = average(F.binary_cross_entropy_with_logits(risk, b['risk'], reduction='none'), valid)
    hand_loss = F.smooth_l1_loss(hand.sigmoid(), oracle[:, [0, 4, 8]], beta=0.1)

    # 两级听牌监督：opp_tenpai 监督是否听牌，wait 监督完整听口
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()  # [B, 3]
    tenpai_loss = F.binary_cross_entropy_with_logits(tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(threat.sigmoid(), b['opp_threat'], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(wait, oracle[:, 16:19], pos_weight=wait.new_tensor(8.0))

    opp_ce = F.cross_entropy(opp.transpose(1, 2), b['opp'], ignore_index=-1, reduction='none')
    opp_loss = average(opp_ce, (b['opp'] >= 0).float() * (1.0 + b['opp_post']))
    chosen_plan = plan[torch.arange(len(action), device=action.device), (action - 162).clamp(0, 3)]
    plan_ce = F.cross_entropy(chosen_plan, b['plan'], ignore_index=-1, reduction='none')
    plan_loss = average(plan_ce, b['plan'] >= 0)

    # 64 世界边际化蒸馏 + K=4 语义原型世界监督
    t_valid = b.get('teacher_valid', None)
    if t_valid is not None and t_valid.any():
        legal = mask > 0.5
        t_mask = t_valid[:, None] & legal
        q_bar = b['teacher_q']
        diff = torch.where(t_mask, q - q_bar, torch.zeros_like(q))
        t_cnt = t_mask.float().sum(1, keepdim=True).clamp_min(1.0)
        diff = torch.where(t_mask, diff - diff.sum(1, keepdim=True) / t_cnt, torch.zeros_like(diff))
        trust = b['teacher_w'].clamp(0.0, 1.0)
        paired = average(
            F.smooth_l1_loss(diff / 4.0, torch.zeros_like(diff), reduction='none') * trust[:, None],
            t_mask,
        )
        # 4 桶路由 KL + 各语义桶 Q 分差回归（防 MoE 坍缩）
        w_logp = F.log_softmax(world_logits, dim=-1)
        wt = b['world_w_target']
        router_kl = average(-(wt * w_logp).sum(dim=1), t_valid)
        w_q_mask = t_valid[:, None] & b['world_q_mask']  # [B, 4]
        w_elem_mask = w_q_mask[:, :, None] & legal[:, None, :]  # [B, 4, 171]
        if w_elem_mask.any():
            w_diff = torch.where(w_elem_mask, q_worlds - b['world_q_target'], torch.zeros_like(q_worlds))
            w_cnt_a = w_elem_mask.float().sum(dim=2, keepdim=True).clamp_min(1.0)
            w_diff = torch.where(w_elem_mask, w_diff - w_diff.sum(dim=2, keepdim=True) / w_cnt_a, torch.zeros_like(w_diff))
            world_q_loss = (F.smooth_l1_loss(w_diff / 4.0, torch.zeros_like(w_diff), reduction='none') * w_elem_mask.float()).sum() / w_elem_mask.float().sum().clamp_min(1.0)
        else:
            world_q_loss = logits.new_zeros(())

        student_logp, _ = masked_log_probs(logits, mask)
        tp = b['teacher_p']
        safe_tp = torch.where(legal, tp.clamp_min(1e-8), torch.ones_like(tp))
        kl_elem = torch.where(
            legal,
            tp * (torch.log(safe_tp) - student_logp.clamp_min(-30.0)),
            torch.zeros_like(tp),
        )
        kd = average(kl_elem.sum(1) * trust, t_valid)
    else:
        paired = logits.new_zeros((), dtype=torch.float32)
        kd = logits.new_zeros((), dtype=torch.float32)
        router_kl = logits.new_zeros((), dtype=torch.float32)
        world_q_loss = logits.new_zeros((), dtype=torch.float32)

    # 额外可选：1 圈真实世界分支给公开 Q 头的严格 L2/MSE 回归（无偏边际期望积分，不进 logits）
    b_q = b.get('branch_q', None)
    if b_q is not None:
        valid_bq = torch.isfinite(b_q) & (mask > 0.5)
        if valid_bq.any():
            bq_safe = b_q.nan_to_num(0.0)
            # 严格使用 MSE (L2) 保证跨局自动积分为无偏条件期望，不泄露单局底牌
            branch_l2 = (((q - bq_safe) / 4.0).clamp(-4.0, 4.0).square() * valid_bq.float()).sum() / valid_bq.float().sum().clamp_min(1.0)
        else:
            branch_l2 = logits.new_zeros(())
    else:
        branch_l2 = logits.new_zeros(())

    main = (
        0.14 * q_loss
        + 0.60 * risk_loss
        + 0.25 * tenpai_loss
        + 0.20 * threat_loss
        + 0.035 * opp_loss
        + 0.05 * plan_loss
        + 0.08 * paired
        + 0.04 * world_q_loss
        + 0.03 * router_kl
        + 0.06 * branch_l2
    )
    original = 0.12 * two_hot_value_loss(bins.float(), score) + 0.35 * hand_loss + 0.12 * wait_loss
    return main + original, kd, [q_loss, risk_loss, tenpai_loss, threat_loss, opp_loss, plan_loss, paired, kd, world_q_loss]


def optimize_sl_batch_v5(actor: Gen5Flagship, critic: OracleCriticV5, b: dict, logit_pen_coef: float = 1.5e-3):
    """Stage 0 冷启动蒸馏步：从 Gen 4.1 蒸馏全套策略/价值/辅助头 + 真实 Oracle 监督，极速追平 4.1。"""
    x, ev, mask = b['obs'], b['events'], b['mask']
    use_bf16 = x.device.type == 'cuda' and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
        outputs = actor.all_heads(x, ev, mask)
        c_val, c_bins = critic.forward_dist(x, ev, b['oracle'])

    logits = outputs[0].float()
    aux, _, extra = auxiliary_v5(outputs, b)

    # 蒸馏 Gen 4.1 策略（温度 1.25 软分布）+ 公开 Q + 价值
    free = mask.sum(1) > 1
    legal = mask > 0.5
    t_logp, t_p = masked_log_probs(b['sl_logits'] / 1.25, mask)
    s_logp, _ = masked_log_probs(logits / 1.25, mask)
    sl_kl = average(((t_logp - s_logp.clamp_min(-30.0)) * t_p).sum(1), free)

    # 同步蒸馏 Gen 4.1 辅助头（若可用）
    sl_q_loss = average(F.smooth_l1_loss((outputs[6] - b['sl_q']) / 4.0, torch.zeros_like(outputs[6]), reduction='none'), legal)
    l_pen = logit_excess_penalty(logits, mask)
    vf = 0.35 * two_hot_value_loss(c_bins.float(), b['score']) + 0.5 * (c_val[:, 0].float() / SCORE_SCALE - b['score'] / SCORE_SCALE).square().mean()

    loss = sl_kl + 0.15 * sl_q_loss + aux + logit_pen_coef * l_pen + 0.5 * vf
    return loss, [sl_kl, sl_q_loss, vf, l_pen] + extra[:4]


def optimize_ppo_batch_v5(
    actor: Gen5Flagship,
    critic: OracleCriticV5,
    b: dict,
    temperature: float,
    soften: float,
    anchor_kl_coef: float,
    distil_coef: float,
    logit_pen_coef: float,
    warm: bool,
):
    """Stage 1 联合优化：PPO + 阻尼 64 世界 MPO 蒸馏 + 4 语义世界监督 + 固定熵地板 + 最终 Logit 限幅。"""
    x, ev, mask = b['obs'], b['events'], b['mask']
    use_bf16 = x.device.type == 'cuda' and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
        outputs = actor.all_heads(x, ev, mask)
    logits = outputs[0].float()
    aux, kd, extra = auxiliary_v5(outputs, b)
    reference = b['reference'] if not warm else logits.detach()
    ent, ent_metrics = entropy_loss_with_floor(
        logits, mask, reference, soften, discard_floor=0.18, call_floor=0.22, ref_margin=0.92,
    )
    l_pen = logit_excess_penalty(logits, mask, discard_thr=4.0, call_thr=3.0)
    if warm:
        return aux + logit_pen_coef * l_pen, ent_metrics + extra + [logits.new_zeros(())] * 5 + [l_pen]

    free = mask.sum(1) > 1
    logp, _ = behavior(logits, mask, temperature)
    logratio = logp.gather(1, b['action'][:, None]).squeeze(1) - b['logp']
    ratio = logratio.clamp(-12.0, 12.0).exp()
    adv = b['adv']
    clipped = torch.minimum(ratio * adv, ratio.clamp(0.80, 1.20) * adv)
    important = (b['post'] > 0) | (mask[:, 162:166].sum(1) > 0)
    policy = -average(clipped, free.float() * (1.0 + 0.25 * important.float()))

    # 关键修复：锚点 KL 必须对齐原始清晰 reference（绝不除 soften），防止把好策略持续蒸馏成高温犹豫策略
    ref_raw, ref_p = masked_log_probs(reference, mask)
    current, _ = masked_log_probs(logits, mask)
    kl = average(((ref_raw - current.clamp_min(-30.0)) * ref_p).sum(1), free)

    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
        value, bins = critic.forward_dist(x, ev, b['oracle'])
    vf = 0.35 * two_hot_value_loss(bins.float(), b['ret'] * SCORE_SCALE)
    vf = vf + 0.5 * (value[:, 0].float() / SCORE_SCALE - b['ret']).square().mean()

    loss = (
        policy
        + anchor_kl_coef * kl
        + 0.08 * ent
        + logit_pen_coef * l_pen
        + distil_coef * kd
        + aux
        + 0.5 * vf
    )
    step_kl = average(ratio - 1.0 - logratio, free)
    clip_fraction = average(((ratio - 1.0).abs() > 0.20).float(), free)
    return loss, ent_metrics + extra + [policy, kl, vf, step_kl, clip_fraction, l_pen]
