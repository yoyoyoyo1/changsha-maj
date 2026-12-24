"""Gen 1 监督模型及 ONNX 导出。策略和收益共用本家可见信息。"""
import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from dataset import ORACLE_CHANNELS, ORACLE_CHANNELS_V4, read_shard, require


WIDTH = 128
BLOCKS = 10
V2_WIDTH = 192
V2_CONV_BLOCKS = 6
V2_ATTN_LAYERS = 3
V2_ATTN_HEADS = 6
V3_WIDTH = 256
V3_CONV_BLOCKS = 8
V3_ATTN_LAYERS = 4
V3_ATTN_HEADS = 8
V4_WIDTH = 256
V4_CONV_BLOCKS = 6
V4_ATTN_LAYERS = 3
V4_ATTN_HEADS = 8
V4_LITE_WIDTH = 192
V4_LITE_CONV_BLOCKS = 6
V4_LITE_ATTN_LAYERS = 3
V4_LITE_ATTN_HEADS = 6
V4_SMALL_WIDTH = 128
V4_SMALL_CONV_BLOCKS = 4
V4_SMALL_ATTN_LAYERS = 2
V4_SMALL_ATTN_HEADS = 4
V4_TINY_WIDTH = 96
V4_TINY_CONV_BLOCKS = 3
V4_TINY_ATTN_LAYERS = 1
V4_TINY_ATTN_HEADS = 4
V4_VALUE_BINS = 21
V4_VALUE_MIN = -40.0
V4_VALUE_MAX = 40.0
EMBEDDING = 128
SCORE_SCALE = 16.0


def two_hot_value_loss(val_logits: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
    """Two-Hot 分布价值交叉熵损失：严格保期望，对大胡/重鸟极端分值梯度更稳健。"""
    logits = val_logits.float()
    num_bins = logits.shape[-1]
    step = (V4_VALUE_MAX - V4_VALUE_MIN) / float(num_bins - 1)
    clamped = target_scores.float().clamp(V4_VALUE_MIN, V4_VALUE_MAX)
    pos = (clamped - V4_VALUE_MIN) / step
    lo = pos.floor().long().clamp(0, num_bins - 2)
    hi = lo + 1
    w_hi = (pos - lo.float()).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi
    target = torch.zeros_like(logits)
    target.scatter_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
    target.scatter_add_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


class ResidualSE(nn.Module):
    """每门花色共享卷积核，三门合并后计算通道注意力。"""

    def __init__(self, width=WIDTH):
        """卷积沿九个牌阶展开，不让九万与一条形成邻接。"""
        super().__init__()
        self.width = width
        self.local = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width), nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
        )
        self.gate = nn.Sequential(nn.Linear(width, max(16, width // 8)), nn.SiLU(), nn.Linear(max(16, width // 8), width), nn.Sigmoid())
        self.act = nn.SiLU()

    def forward(self, x):
        """聚合本局 27 种牌，再把门控系数应用到三门花色。"""
        z = self.local(x).reshape(-1, 3, self.width, 9)
        gate = self.gate(z.mean(dim=(1, 3)))
        return self.act(x + (z * gate[:, None, :, None]).reshape(-1, self.width, 9))


class TileAttentionBlock(nn.Module):
    """27 种牌位间的显式多头自注意力（ONNX opset 17 原生算子，捕捉跨花色大胡与攻防读河联动）。"""

    def __init__(self, width=V2_WIDTH, heads=V2_ATTN_HEADS):
        super().__init__()
        require(width % heads == 0, "Transformer 宽度须整除注意力头数")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width),
        )

    def forward(self, x):
        # x: [B, 27, W]
        bsz, seq, width = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq, width)
        x = x + self.proj(out)
        return x + self.ffn(self.norm2(x))


class MahjongNet(nn.Module):
    """输出 171 个合法动作分数、本局预计净分和 128 维局面向量。"""

    def __init__(self):
        """构造共享骨干、六组按牌种动作和九个特殊动作。"""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(64, WIDTH, 1, bias=False), nn.BatchNorm1d(WIDTH), nn.SiLU(),
            *[ResidualSE() for _ in range(BLOCKS)],
        )
        self.embed = nn.Sequential(nn.Linear(WIDTH, EMBEDDING), nn.SiLU())
        self.tile = nn.Conv1d(WIDTH, 6, 1)
        self.context = nn.Linear(EMBEDDING, 6 + 9)
        self.value = nn.Linear(EMBEDDING, 1)

    def forward(self, features, legal_action_mask):
        """恢复动作表规定的牌序，在 FP32 下屏蔽非法动作，收益按桌面原始分值返回。"""
        suits = features.reshape(-1, 64, 3, 9).transpose(1, 2).reshape(-1, 64, 9)
        h = self.body(suits)
        embedding = self.embed(h.reshape(-1, 3, WIDTH, 9).mean(dim=(1, 3)))
        context = self.context(embedding)
        tile = self.tile(h).reshape(-1, 3, 6, 9).transpose(1, 2).reshape(-1, 6, 27)
        tile = tile + context[:, :6, None]
        logits = torch.cat((tile.flatten(1), context[:, 6:]), dim=1).float()
        logits = logits.masked_fill(legal_action_mask < 0.5, -1e9)
        return logits, self.value(embedding).float() * SCORE_SCALE, embedding.float()


class OracleCriticNet(nn.Module):
    """训练期非对称价值网络（CTDE）：融合 64 公开通道与 16 Oracle 暗牌/牌墙通道，显著降低 PPO 方差。"""

    def __init__(self, blocks=BLOCKS):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(64 + ORACLE_CHANNELS, WIDTH, 1, bias=False), nn.BatchNorm1d(WIDTH), nn.SiLU(),
            *[ResidualSE() for _ in range(blocks)],
        )
        self.embed = nn.Sequential(nn.Linear(WIDTH, EMBEDDING), nn.SiLU())
        self.value = nn.Linear(EMBEDDING, 1)

    @torch.no_grad()
    def init_from_actor(self, actor: MahjongNet):
        """从监督预训练的 MahjongNet 热启动公开权重，新增 Oracle 通道零初始化以平滑过渡。"""
        conv_dst = self.body[0].weight
        conv_src = actor.body[0].weight
        conv_dst.zero_()
        conv_dst[:, :64, :].copy_(conv_src)
        for dst, src in zip(list(self.body)[1:], list(actor.body)[1:]):
            dst.load_state_dict(src.state_dict())
        self.embed.load_state_dict(actor.embed.state_dict())
        self.value.load_state_dict(actor.value.state_dict())

    def forward(self, features, oracle):
        """按花色共享 1D 残差块，返回与桌面原始分值对齐的净分期望 [B, 1]。"""
        combined = torch.cat((features, oracle), dim=1)
        suits = combined.reshape(-1, 64 + ORACLE_CHANNELS, 3, 9).transpose(1, 2).reshape(-1, 64 + ORACLE_CHANNELS, 9)
        h = self.body(suits)
        embedding = self.embed(h.reshape(-1, 3, WIDTH, 9).mean(dim=(1, 3)))
        return self.value(embedding).float() * SCORE_SCALE


class MahjongNetV2(nn.Module):
    """V2 终极骨干：花色共享 ResidualSE 卷积 + 27 牌位跨花色 Transformer，适配 80 通道 V2 特征。"""

    def __init__(self, in_channels=80, width=V2_WIDTH, conv_blocks=V2_CONV_BLOCKS,
                 attn_layers=V2_ATTN_LAYERS, heads=V2_ATTN_HEADS):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.body = nn.Sequential(
            nn.Conv1d(in_channels, width, 1, bias=False), nn.BatchNorm1d(width), nn.SiLU(),
            *[ResidualSE(width) for _ in range(conv_blocks)],
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 27, width) * 0.02)
        self.transformer = nn.Sequential(*[TileAttentionBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())
        self.tile = nn.Linear(width, 6)
        self.context = nn.Linear(EMBEDDING, 6 + 9)
        self.value = nn.Linear(EMBEDDING, 1)

    def forward(self, features, legal_action_mask):
        suits = features.reshape(-1, self.in_channels, 3, 9).transpose(1, 2).reshape(-1, self.in_channels, 9)
        h = self.body(suits)
        # 还原 27 种牌序列 [B, 27, W]，经 Transformer 做跨花色大胡/安全牌全局交互
        tokens = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        tokens = self.final_norm(self.transformer(tokens + self.pos_embed))
        embedding = self.embed(tokens.mean(dim=1))
        context = self.context(embedding)
        tile = self.tile(tokens).transpose(1, 2) + context[:, :6, None]
        logits = torch.cat((tile.flatten(1), context[:, 6:]), dim=1).float()
        logits = logits.masked_fill(legal_action_mask < 0.5, -1e9)
        return logits, self.value(embedding).float() * SCORE_SCALE, embedding.float()


class OracleCriticNetV2(nn.Module):
    """V2 训练期非对称 Conv+Transformer 价值网络（80 公开 + 16 Oracle = 96 通道）。"""

    def __init__(self, in_channels=80, width=V2_WIDTH, conv_blocks=V2_CONV_BLOCKS,
                 attn_layers=V2_ATTN_LAYERS, heads=V2_ATTN_HEADS):
        super().__init__()
        self.in_channels = in_channels
        self.total_channels = in_channels + ORACLE_CHANNELS
        self.width = width
        self.body = nn.Sequential(
            nn.Conv1d(self.total_channels, width, 1, bias=False), nn.BatchNorm1d(width), nn.SiLU(),
            *[ResidualSE(width) for _ in range(conv_blocks)],
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 27, width) * 0.02)
        self.transformer = nn.Sequential(*[TileAttentionBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())
        self.value = nn.Linear(EMBEDDING, 1)

    @torch.no_grad()
    def init_from_actor(self, actor: MahjongNetV2):
        conv_dst = self.body[0].weight
        conv_src = actor.body[0].weight
        conv_dst.zero_()
        conv_dst[:, :self.in_channels, :].copy_(conv_src)
        for dst, src in zip(list(self.body)[1:], list(actor.body)[1:]):
            dst.load_state_dict(src.state_dict())
        self.pos_embed.copy_(actor.pos_embed)
        self.transformer.load_state_dict(actor.transformer.state_dict())
        self.final_norm.load_state_dict(actor.final_norm.state_dict())
        self.embed.load_state_dict(actor.embed.state_dict())
        self.value.load_state_dict(actor.value.state_dict())

    def forward(self, features, oracle):
        combined = torch.cat((features, oracle), dim=1)
        suits = combined.reshape(-1, self.total_channels, 3, 9).transpose(1, 2).reshape(-1, self.total_channels, 9)
        h = self.body(suits)
        tokens = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        tokens = self.final_norm(self.transformer(tokens + self.pos_embed))
        embedding = self.embed(tokens.mean(dim=1))
        return self.value(embedding).float() * SCORE_SCALE


class MahjongNetV4(nn.Module):
    """
    V4 雀圣架构（108 通道 · ~4.1M 甜点骨干）：
    1. 采用 W=256（大宽度装下读河双辅助头防挤占）+ 6 层 ResidualSE + 3 层 8 头 Transformer（加速收敛与推理）；
    2. 分布价值头（21 档 Two-Hot Softmax @ val_bins -> 期望净分，ONNX 原生算子零额外依赖）；
    3. 训练期专属双辅助读河头（aux_hand 预测三家暗手张数、aux_wait 预测三家听口位图），
       仅在 forward_train 中执行，ONNX 导出走 forward 自动剥离，线上零延迟开销！
    """

    def __init__(self, in_channels=108, width=V4_WIDTH, conv_blocks=V4_CONV_BLOCKS,
                 attn_layers=V4_ATTN_LAYERS, heads=V4_ATTN_HEADS, value_bins=V4_VALUE_BINS):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.value_bins = value_bins
        self.body = nn.Sequential(
            nn.Conv1d(in_channels, width, 1, bias=False), nn.BatchNorm1d(width), nn.SiLU(),
            *[ResidualSE(width) for _ in range(conv_blocks)],
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 27, width) * 0.02)
        self.transformer = nn.Sequential(*[TileAttentionBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())
        self.tile = nn.Linear(width, 6)
        self.context = nn.Linear(EMBEDDING, 6 + 9)
        self.value = nn.Linear(EMBEDDING, value_bins)
        self.register_buffer("val_bins", torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1))
        # 仅训练期 forward_train 使用，不进入 ONNX 计算图
        self.aux_hand = nn.Linear(width, 3)
        self.aux_wait = nn.Linear(width, 3)

    def _encode_trunk(self, features):
        suits = features.reshape(-1, self.in_channels, 3, 9).transpose(1, 2).reshape(-1, self.in_channels, 9)
        h = self.body(suits)
        tokens = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        tokens = self.final_norm(self.transformer(tokens + self.pos_embed))
        embedding = self.embed(tokens.mean(dim=1))
        return tokens, embedding

    def _policy_and_value(self, tokens, embedding, legal_action_mask):
        context = self.context(embedding)
        tile = self.tile(tokens).transpose(1, 2) + context[:, :6, None]
        logits = torch.cat((tile.flatten(1), context[:, 6:]), dim=1).float()
        logits = logits.masked_fill(legal_action_mask < 0.5, -1e9)
        val_logits = self.value(embedding).float()
        val_probs = torch.softmax(val_logits, dim=-1)
        expected_value = torch.matmul(val_probs, self.val_bins).float()
        return logits, expected_value, embedding.float(), val_logits

    def forward(self, features, legal_action_mask):
        """推理与 ONNX 导出入口：自动剥离训练期辅助头，输出协议与 V1/V2/V3 完全兼容。"""
        tokens, embedding = self._encode_trunk(features)
        logits, expected_value, embed_f, _ = self._policy_and_value(tokens, embedding, legal_action_mask)
        return logits, expected_value, embed_f

    def forward_train(self, features, legal_action_mask):
        """训练期入口：同步输出分布价值 logits、三家暗手张数预测 [B, 3, 27] 与三家听口 logits [B, 3, 27]。"""
        tokens, embedding = self._encode_trunk(features)
        logits, expected_value, embed_f, val_logits = self._policy_and_value(tokens, embedding, legal_action_mask)
        aux_hand_pred = torch.sigmoid(self.aux_hand(tokens)).transpose(1, 2).float()
        aux_wait_logits = self.aux_wait(tokens).transpose(1, 2).float()
        return logits, expected_value, embed_f, val_logits, aux_hand_pred, aux_wait_logits


class OracleCriticNetV4(nn.Module):
    """V4 训练期非对称分布价值网络（108 公开 + 19 Oracle 含精确听口 = 127 通道，21 档分布价值）。"""

    def __init__(self, in_channels=108, oracle_channels=ORACLE_CHANNELS_V4, width=V4_WIDTH,
                 conv_blocks=V4_CONV_BLOCKS, attn_layers=V4_ATTN_LAYERS, heads=V4_ATTN_HEADS,
                 value_bins=V4_VALUE_BINS):
        super().__init__()
        self.in_channels = in_channels
        self.oracle_channels = oracle_channels
        self.total_channels = in_channels + oracle_channels
        self.width = width
        self.value_bins = value_bins
        self.body = nn.Sequential(
            nn.Conv1d(self.total_channels, width, 1, bias=False), nn.BatchNorm1d(width), nn.SiLU(),
            *[ResidualSE(width) for _ in range(conv_blocks)],
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 27, width) * 0.02)
        self.transformer = nn.Sequential(*[TileAttentionBlock(width, heads) for _ in range(attn_layers)])
        self.final_norm = nn.LayerNorm(width)
        self.embed = nn.Sequential(nn.Linear(width, EMBEDDING), nn.SiLU())
        self.value = nn.Linear(EMBEDDING, value_bins)
        self.register_buffer("val_bins", torch.linspace(V4_VALUE_MIN, V4_VALUE_MAX, value_bins).unsqueeze(1))

    @torch.no_grad()
    def init_from_actor(self, actor: MahjongNetV4):
        conv_dst = self.body[0].weight
        conv_src = actor.body[0].weight
        conv_dst.zero_()
        conv_dst[:, :self.in_channels, :].copy_(conv_src)
        for dst, src in zip(list(self.body)[1:], list(actor.body)[1:]):
            dst.load_state_dict(src.state_dict())
        self.pos_embed.copy_(actor.pos_embed)
        self.transformer.load_state_dict(actor.transformer.state_dict())
        self.final_norm.load_state_dict(actor.final_norm.state_dict())
        self.embed.load_state_dict(actor.embed.state_dict())
        self.value.load_state_dict(actor.value.state_dict())

    def forward_dist(self, features, oracle):
        combined = torch.cat((features, oracle), dim=1)
        suits = combined.reshape(-1, self.total_channels, 3, 9).transpose(1, 2).reshape(-1, self.total_channels, 9)
        h = self.body(suits)
        tokens = h.reshape(-1, 3, self.width, 9).permute(0, 1, 3, 2).reshape(-1, 27, self.width)
        tokens = self.final_norm(self.transformer(tokens + self.pos_embed))
        embedding = self.embed(tokens.mean(dim=1))
        val_logits = self.value(embedding).float()
        val_probs = torch.softmax(val_logits, dim=-1)
        expected_value = torch.matmul(val_probs, self.val_bins).float()
        return expected_value, val_logits

    def forward(self, features, oracle):
        return self.forward_dist(features, oracle)[0]


def build_actor(arch="v1", in_channels=None):
    """按协议版本构造 V1、V2、V3 Pro 或 V4 全梯队 (v4=4.1M / v4_lite=2.35M / v4_small=0.83M / v4_tiny=0.35M) 策略网络。"""
    if arch == "v4":
        return MahjongNetV4(in_channels=108 if in_channels is None else in_channels)
    if arch == "v4_lite":
        return MahjongNetV4(
            in_channels=108 if in_channels is None else in_channels,
            width=V4_LITE_WIDTH, conv_blocks=V4_LITE_CONV_BLOCKS,
            attn_layers=V4_LITE_ATTN_LAYERS, heads=V4_LITE_ATTN_HEADS,
        )
    if arch == "v4_small":
        return MahjongNetV4(
            in_channels=108 if in_channels is None else in_channels,
            width=V4_SMALL_WIDTH, conv_blocks=V4_SMALL_CONV_BLOCKS,
            attn_layers=V4_SMALL_ATTN_LAYERS, heads=V4_SMALL_ATTN_HEADS,
        )
    if arch == "v4_tiny":
        return MahjongNetV4(
            in_channels=108 if in_channels is None else in_channels,
            width=V4_TINY_WIDTH, conv_blocks=V4_TINY_CONV_BLOCKS,
            attn_layers=V4_TINY_ATTN_LAYERS, heads=V4_TINY_ATTN_HEADS,
        )
    if arch == "v3":
        return MahjongNetV2(
            in_channels=92 if in_channels is None else in_channels,
            width=V3_WIDTH, conv_blocks=V3_CONV_BLOCKS, attn_layers=V3_ATTN_LAYERS, heads=V3_ATTN_HEADS,
        )
    if arch == "v2":
        return MahjongNetV2(in_channels=80 if in_channels is None else in_channels)
    return MahjongNet()


def build_critic(arch="v1", in_channels=None):
    """按协议版本构造 V1、V2、V3 Pro 或 V4 非对称 Oracle Critic。"""
    if arch == "v4":
        return OracleCriticNetV4(in_channels=108 if in_channels is None else in_channels)
    if arch == "v4_lite":
        return OracleCriticNetV4(
            in_channels=108 if in_channels is None else in_channels,
            width=V4_LITE_WIDTH, conv_blocks=V4_LITE_CONV_BLOCKS,
            attn_layers=V4_LITE_ATTN_LAYERS, heads=V4_LITE_ATTN_HEADS,
        )
    if arch == "v4_small":
        return OracleCriticNetV4(
            in_channels=108 if in_channels is None else in_channels,
            width=V4_SMALL_WIDTH, conv_blocks=V4_SMALL_CONV_BLOCKS,
            attn_layers=V4_SMALL_ATTN_LAYERS, heads=V4_SMALL_ATTN_HEADS,
        )
    if arch == "v4_tiny":
        return OracleCriticNetV4(
            in_channels=108 if in_channels is None else in_channels,
            width=V4_TINY_WIDTH, conv_blocks=V4_TINY_CONV_BLOCKS,
            attn_layers=V4_TINY_ATTN_LAYERS, heads=V4_TINY_ATTN_HEADS,
        )
    if arch == "v3":
        return OracleCriticNetV2(
            in_channels=92 if in_channels is None else in_channels,
            width=V3_WIDTH, conv_blocks=V3_CONV_BLOCKS, attn_layers=V3_ATTN_LAYERS, heads=V3_ATTN_HEADS,
        )
    if arch == "v2":
        return OracleCriticNetV2(in_channels=80 if in_channels is None else in_channels)
    return OracleCriticNet()


def export_checked(model, root, meta, out, info, filename="Model_Weak.onnx", sample_x=None, sample_mask=None):
    """用验证集或给定样本检查单行与动态批量推理，通过后再发布模型与接口描述。"""
    import onnx
    import onnxruntime as ort

    if sample_x is None or sample_mask is None:
        part = next(item for item in meta["shards"] if item["split"] == "valid")
        from dataset import unpack
        rows = read_shard(part.get("_root", root), part, width=meta["rowBytes"], verify=True)
        x, mask, _, _ = unpack(rows[:16])
    else:
        x, mask = np.asarray(sample_x, dtype=np.float32), np.asarray(sample_mask, dtype=np.float32)
    inputs = ["features", "legal_action_mask"]
    outputs = ["logits", "value", "embedding"]
    model = model.cpu().eval()
    target = Path(out) / filename
    path = target.with_suffix(".tmp.onnx")
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    args = (torch.from_numpy(x), torch.from_numpy(mask))
    torch.onnx.export(model, args, str(path), opset_version=17, input_names=inputs, output_names=outputs,
                      dynamic_axes={name: {0: "batch"} for name in inputs + outputs}, **options)
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sizes = [1, len(x)]
    with torch.no_grad():
        for n in sizes:
            values = session.run(outputs, dict(zip(inputs, [x[:n], mask[:n]])))
            ref = model(args[0][:n], args[1][:n])
            for actual, expected, width in zip(values, ref, [171, 1, EMBEDDING]):
                require(actual.shape == (n, width) and np.isfinite(actual).all(), "ONNX 输出异常")
                np.testing.assert_allclose(actual, expected.numpy(), atol=2e-4, rtol=2e-4)
            require(mask[np.arange(n), values[0].argmax(1)].all(), "ONNX 选择了非法动作")

    # 校验器只向本地推理器提供公开接口，版本与训练集一起记录。
    spec = {k: meta[k] for k in ("featureVersion", "actionVersion", "channels", "tiles", "actionCount", "actionIds")}
    spec.update(info, embeddingSize=EMBEDDING, inputs=inputs, outputs=outputs, opset=17,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), verifiedBatchSizes=sizes)
    del session
    path.replace(target)
    temp = target.with_name("model.json.tmp")
    temp.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(target.with_name("model.json"))
    print("ONNX 结构、数值和合法动作验证通过", target, "批量", sizes)
