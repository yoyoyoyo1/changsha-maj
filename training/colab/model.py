"""Gen 1 监督模型及 ONNX 导出。策略和收益共用本家可见信息。"""
import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataset import ORACLE_CHANNELS, read_shard, require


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
EMBEDDING = 128
SCORE_SCALE = 16.0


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


def build_actor(arch="v1", in_channels=None):
    """按协议版本构造 V1 (1D ResNet)、V2 (2.3M Conv+Transformer) 或 V3 Pro (5.2M Conv+Transformer) 策略网络。"""
    if arch == "v3":
        return MahjongNetV2(
            in_channels=92 if in_channels is None else in_channels,
            width=V3_WIDTH, conv_blocks=V3_CONV_BLOCKS, attn_layers=V3_ATTN_LAYERS, heads=V3_ATTN_HEADS,
        )
    if arch == "v2":
        return MahjongNetV2(in_channels=80 if in_channels is None else in_channels)
    return MahjongNet()


def build_critic(arch="v1", in_channels=None):
    """按协议版本构造 V1、V2 或 V3 Pro 非对称 Oracle Critic。"""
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
        rows = read_shard(root, part, width=meta["rowBytes"], verify=True)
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
