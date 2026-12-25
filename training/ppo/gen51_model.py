"""Gen 5.1 端到端元认知旗舰模型：在 Gen 5.0 底座上零污染内化「自适应搜索门控」三头。

特性：
1. 100% 完整继承 Gen 5.0 全部主干与 13 项输出权重，仅新增 ~9,000 参数（~35 KB）的 `search_meta` 模块；
2. 全部元认知输入带 `.detach()` 梯度截断，训练门控时对 Gen 5.0 原牌技零干扰；
3. 输入 = [emb(128), EVPI, policy_q_gap, p_top1, entropy_norm, max_danger, max_opp_tenpai, max_opp_threat, world_entropy, q_world_std] (137 维)，
   全部使用 pureOnnx.ts 已有算子且严格 6× 花色置换不变；
4. 输出 3 个端到端元认知头（ONNX 总计 16 项二维输出）：
   - search_gain:      预测开在线搜索相对直觉的期望净分差（单位：真实分，可正可负）
   - search_flip_prob: 预测在线搜索会推翻当前一选的概率（0~1）
   - think_budget:     预测最佳动态思考深度/世界数比例（0~1，驱动世界数与 3D 猫猫长考节奏）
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

from gen5_model import Gen5Flagship

META_CONFLICT_DIM = 9
META_INPUT_DIM = 128 + META_CONFLICT_DIM

OUTPUTS_V51 = dict(
    logits=171,
    value=1,
    embedding=128,
    action_q=171,
    danger=27,
    opponent_discard=81,
    meld_plan=108,
    hand_estimate=81,
    wait_estimate=81,
    opp_tenpai=3,
    opp_threat=3,
    world_weights=4,
    world_q=684,
    search_gain=1,
    search_flip_prob=1,
    think_budget=1,
)


class Gen51Flagship(Gen5Flagship):
    """继承 Gen 5.0 全量权重，新增端到端元认知自适应搜索门控模块 `search_meta`。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_meta = nn.Sequential(
            nn.LayerNorm(META_INPUT_DIM),
            nn.Linear(META_INPUT_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        # 保守零初始化：默认初始 search_gain=0, flip_prob≈0.12, think_budget≈0.18
        nn.init.zeros_(self.search_meta[-1].weight)
        with torch.no_grad():
            self.search_meta[-1].bias.copy_(torch.tensor([0.0, -2.0, -1.5]))

    def inherit_gen5(self, state: dict):
        """严格校验并继承 Gen 5.0 权重，仅允许 `search_meta.*` 为新增未加载键。"""
        missing, extra = self.load_state_dict(state, strict=False)
        if extra or any(not k.startswith('search_meta.') for k in missing):
            raise ValueError(f'Gen 5.0 权重不兼容 Gen 5.1: missing={missing} extra={extra}')

    def meta_parameters(self):
        return list(self.search_meta.parameters())

    def compute_meta_heads(self, base_outputs, legal_action_mask):
        """从 Gen 5.0 内部 13 项输出无梯度提取 9 个花色不变认知冲突标量并预测 3 项元认知头。"""
        (
            logits, _value, emb, _val_logits, _hand, _wait, action_q, danger_log,
            _opp, _plan, tenpai_log, threat_log, _w_logits, world_w, q_worlds,
        ) = base_outputs

        # 全程 detach()：彻底阻止门控梯度反传污染 Gen 5.0 主干牌技
        l_d = logits.detach().float()
        e_d = emb.detach().float()
        q_d = action_q.detach().float()
        qw_d = q_worlds.detach().float()
        ww_d = world_w.detach().float()
        mask = legal_action_mask.float()
        legal = mask > 0.5

        p_pol = torch.softmax(l_d, dim=-1)                                   # [B, 171]
        p_top1 = p_pol.amax(dim=1, keepdim=True)                             # [B, 1]

        # 归一化策略熵 H / log(max(2, legal_cnt))
        legal_cnt = mask.sum(dim=1, keepdim=True)                            # [B, 1]
        legal_cnt_safe = torch.clamp(legal_cnt, min=2.0)
        ent = -(p_pol * torch.log(p_pol + 1e-7)).sum(dim=1, keepdim=True)
        ent_norm = ent / torch.log(legal_cnt_safe)                           # [B, 1]

        # 精确 4 原型世界期望信息价值 EVPI = E_k[max_a Q_k] - max_a E_k[Q_k] >= 0
        neg_big_w = qw_d * 0.0 - 1e4
        qw_masked = torch.where(legal.unsqueeze(1), qw_d, neg_big_w)         # [B, 4, 171]
        w_best = qw_masked.amax(dim=2)                                       # [B, 4]
        exp_w_best = (ww_d * w_best).sum(dim=1, keepdim=True)                # [B, 1]

        neg_big_q = q_d * 0.0 - 1e4
        q_masked = torch.where(legal, q_d, neg_big_q)
        overall_best = q_masked.amax(dim=1, keepdim=True)                    # [B, 1]
        evpi = torch.clamp(exp_w_best - overall_best, 0.0, 10.0) * 0.2       # [B, 1]

        # 直觉与内化 Q 的分歧幅度：max_a Q(a) - E_pi[Q(a)]
        v_pi = (p_pol * q_d).sum(dim=1, keepdim=True)
        policy_q_gap = torch.clamp(overall_best - v_pi, 0.0, 10.0) * 0.2     # [B, 1]

        # 当前策略在 4 个平行世界下的收益标准差（跨世界风险波动）
        q_pol_w = (p_pol.unsqueeze(1) * qw_d).sum(dim=2)                     # [B, 4]
        q_pol_mean = (ww_d * q_pol_w).sum(dim=1, keepdim=True)               # [B, 1]
        q_w_var = (ww_d * (q_pol_w - q_pol_mean) * (q_pol_w - q_pol_mean)).sum(dim=1, keepdim=True)
        q_w_std = torch.sqrt(q_w_var + 1e-5) * 0.2                           # [B, 1]

        # 手牌合法打张最高放铳风险 + 三家最高听牌/番数威胁 + 4 世界路由熵
        danger_p = torch.sigmoid(danger_log.detach().float())
        legal_disc_27 = (mask[:, :27] + mask[:, 27:54]) > 0.5
        zero_27 = danger_p * 0.0
        max_danger = torch.where(legal_disc_27, danger_p, zero_27).amax(dim=1, keepdim=True)
        max_tenpai = torch.sigmoid(tenpai_log.detach().float()).amax(dim=1, keepdim=True)
        max_threat = torch.sigmoid(threat_log.detach().float()).amax(dim=1, keepdim=True)
        world_ent = -(ww_d * torch.log(ww_d + 1e-7)).sum(dim=1, keepdim=True) / math.log(4.0)

        meta_in = torch.cat([
            e_d, evpi, policy_q_gap, p_top1, ent_norm,
            max_danger, max_tenpai, max_threat, world_ent, q_w_std,
        ], dim=1)  # [B, 137]

        raw = self.search_meta(meta_in).float()                              # [B, 3]
        # 强制单合法动作（无自由选择）的搜索收益恒为 0
        free_f = torch.where(legal_cnt > 1.5, legal_cnt * 0.0 + 1.0, legal_cnt * 0.0)
        search_gain = raw[:, 0:1] * free_f
        flip_logit = raw[:, 1:2]
        budget_logit = raw[:, 2:3]
        return search_gain, flip_logit, budget_logit, free_f

    def all_heads_v51(self, features, events, legal_action_mask):
        base = self.all_heads(features, events, legal_action_mask)
        search_gain, flip_logit, budget_logit, free_f = self.compute_meta_heads(base, legal_action_mask)
        return base, search_gain, flip_logit, budget_logit, free_f


class ExportGen51(nn.Module):
    """导出 Gen 5.1 完整 16 项公开输出（原 13 项 + 3 项端到端元认知搜索门控，100% 兼容 pureOnnx.ts）。"""

    def __init__(self, net: Gen51Flagship):
        super().__init__()
        self.net = net

    def forward(self, features, events, legal_action_mask):
        base, search_gain, flip_logit, budget_logit, free_f = self.net.all_heads_v51(
            features, events, legal_action_mask,
        )
        (
            logits, value, emb, _, hand, wait, action_q, risk, opp, plan,
            tenpai, threat, _, world_w, q_worlds,
        ) = base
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
            search_gain,
            torch.sigmoid(flip_logit) * free_f,
            torch.sigmoid(budget_logit) * free_f,
        )


def metacog_loss_v51(search_gain, flip_logit, budget_logit, free_f, y_gain, y_flip, y_budget):
    """三任务联合标定元认知门控头：净分增益回归 + 改选二分类 + 动态思考预算回归。"""
    w = free_f.squeeze(1)
    denom = w.sum().clamp_min(1.0)
    # 对发生搜索改选的样本加权（防止 85% y_gain=0 淹没真正需要开搜索的少数生死局）
    gain_w = w * (1.0 + 3.0 * y_flip)
    l_gain = (F.smooth_l1_loss(search_gain.squeeze(1), y_gain, beta=0.5, reduction='none') * gain_w).sum() / gain_w.sum().clamp_min(1.0)
    l_flip = (F.binary_cross_entropy_with_logits(flip_logit.squeeze(1), y_flip, reduction='none') * w).sum() / denom
    l_budget = (F.smooth_l1_loss(torch.sigmoid(budget_logit.squeeze(1)), y_budget, beta=0.2, reduction='none') * w).sum() / denom
    return l_gain + 0.35 * l_flip + 0.30 * l_budget, (l_gain, l_flip, l_budget)
