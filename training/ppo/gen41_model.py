"""Gen 4.1 公开策略、训练目标和完整推理输出。"""
import torch
from torch import nn
import torch.nn.functional as F

from ppo_train import masked_log_probs
from model import MahjongNetV4, two_hot_value_loss, SCORE_SCALE


class Gen41(MahjongNetV4):
    """保留 V4 主干，新增动作收益、放铳危险度、对手下一打和四种副露的出牌计划。"""

    def __init__(self):
        """新增层沿用每种牌的表征，不增加可见输入。"""
        super().__init__()
        self.q_tile = nn.Linear(self.width, 6)
        self.q_global = nn.Linear(128, 15)
        self.danger = nn.Linear(self.width, 1)
        self.opp = nn.Linear(self.width, 3)
        self.plan = nn.Linear(self.width, 4)
        for layer in (self.q_tile, self.q_global):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.danger.bias, -4.0)

    def inherit(self, state):
        """校验旧模型全部键和形状，仅允许四类新头留空。"""
        missing, extra = self.load_state_dict(state, strict=False)
        allowed = {name + suffix for name in ('q_tile', 'q_global', 'danger', 'opp', 'plan')
                   for suffix in ('.weight', '.bias')}
        if extra or set(missing) != allowed:
            raise ValueError(f'Gen 4 权重不匹配 {missing} {extra}')

    def all_heads(self, x, mask):
        """对手顺序为下家、对家、上家。副露计划按低吃、中吃、高吃、碰排列。"""
        t, e = self._encode_trunk(x)
        logits, value, emb, bins = self._policy_and_value(t, e, mask)
        global_q = self.q_global(e)
        q = self.q_tile(t).transpose(1, 2) + global_q[:, :6, None]
        residual = torch.cat([q.flatten(1), global_q[:, 6:]], dim=1).float()
        q_score = value.detach() + residual * 4.0
        return (logits, value, emb, bins, self.aux_hand(t).transpose(1, 2).float(),
                self.aux_wait(t).transpose(1, 2).float(), q_score, self.danger(t).flatten(1).float(),
                self.opp(t).transpose(1, 2).float(), self.plan(t).transpose(1, 2).float())


class Export41(nn.Module):
    """保留旧输出和所有辅助头。危险度指该牌打出后至少一家有权胡牌的预测值。"""

    def __init__(self, net):
        """只包装公开网络，训练用 Critic 不进入推理图。"""
        super().__init__()
        self.net = net

    def forward(self, features, legal_action_mask):
        """所有扩展输出都展平为二维，便于本地批量校验。"""
        logits, value, emb, _, hand, wait, q, risk, opp, plan = self.net.all_heads(features, legal_action_mask)
        return (logits, value, emb, q, risk.sigmoid(), opp.softmax(-1).flatten(1),
                plan.softmax(-1).flatten(1), hand.sigmoid().flatten(1), wait.sigmoid().flatten(1))


def average(x, mask):
    """按有效样本求平均，缺少该类样本时返回零。"""
    weight = mask.float()
    return (x * weight).sum() / weight.sum().clamp_min(1)


def entropy_groups(mask):
    """只在可自由选择的出牌和吃碰响应上增加探索，保留特殊阶段原策略。"""
    eligible = (mask.sum(1) > 1) & (mask[:, 167] == 0)
    return (eligible & (mask[:, :54].sum(1) >= 2),
            eligible & (mask[:, 162:166].sum(1) > 0) & (mask[:, 168] > 0))


def behavior(logits, mask, temperature):
    """采样与 PPO 新旧似然使用同一个温度，其他局面保持单位温度。"""
    discard, call = entropy_groups(mask)
    divisor = 1.0 + (temperature - 1.0) * (discard | call).float()
    return masked_log_probs(logits.float() / divisor[:, None], mask)


def entropy_loss(logits, mask, reference, soften):
    """在同一公开局面上用略升温的 Gen 4 定探索目标。确定性强的手牌不强行摊平。"""
    logp, p = masked_log_probs(logits, mask)
    scale = mask.sum(1).clamp_min(2).log()
    h = -(logp * p).sum(1) / scale
    ref_logp, ref_p = masked_log_probs(reference.detach() / soften, mask)
    target = -(ref_logp * ref_p).sum(1) / scale
    # 当前分布已坍缩时，普通熵梯度很小。参考分布提供有方向的梯度。
    ref_kl = ((ref_logp - logp) * ref_p).sum(1)
    gap = (target - h).clamp_min(0)
    losses, metrics = [], []
    for rows in entropy_groups(mask):
        losses.append(average(gap.square() + gap.detach() * ref_kl, rows))
        metrics.extend([average(h, rows), average(target, rows), average((p.amax(1) >= 0.995).float(), rows)])
    return sum(losses), metrics


def auxiliary(outputs, b):
    """只回归已执行或推演过的动作，未来信息只在这里作为监督目标。"""
    logits, _, _, bins, hand, wait, q, risk, opp, plan = outputs
    mask, action, oracle, score = b['mask'], b['action'], b['oracle'], b['score']
    observed = q.gather(1, action[:, None]).squeeze(1)
    q_loss = F.smooth_l1_loss(observed / 4, score / 4)
    valid = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0
    risk_loss = average(F.binary_cross_entropy_with_logits(risk, b['risk'], reduction='none'), valid)
    hand_loss = F.smooth_l1_loss(hand.sigmoid(), oracle[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(wait, oracle[:, 16:19], pos_weight=wait.new_tensor(8.0))

    # 预测三家各自下一次公开打张，副露后打张获得额外权重。
    opp_ce = F.cross_entropy(opp.transpose(1, 2), b['opp'], ignore_index=-1, reduction='none')
    opp_loss = average(opp_ce, (b['opp'] >= 0).float() * (1 + b['opp_post']))
    chosen_plan = plan[torch.arange(len(action), device=action.device), (action - 162).clamp(0, 3)]
    plan_ce = F.cross_entropy(chosen_plan, b['plan'], ignore_index=-1, reduction='none')
    plan_loss = average(plan_ce, b['plan'] >= 0)

    # 同一组世界估计相对优势，消除不同局面平均得分的偏移。只在已评估集合内蒸馏。
    valid_mc = torch.isfinite(b['mc']) & (mask > 0)
    rows = valid_mc.sum(1) >= 2
    mc = b['mc'].nan_to_num()
    diff = (q - mc) * valid_mc
    diff = diff - diff.sum(1, keepdim=True) / valid_mc.sum(1, keepdim=True).clamp_min(1)
    # 分母保留全部已测分支，避免仅有的低可信样本被重新归一化到满权重。
    trust = b['reliability'].clamp(0, 1)
    paired = average(F.smooth_l1_loss(diff / 4, torch.zeros_like(diff), reduction='none') * trust[:, None], valid_mc)
    _, teacher = masked_log_probs(mc / 3, valid_mc.float())
    student, _ = masked_log_probs(logits / 2, valid_mc.float())
    kd = average(-(teacher * student).sum(1) * trust, rows)
    main = 0.14 * q_loss + 0.6 * risk_loss + 0.035 * opp_loss + 0.05 * plan_loss + 0.07 * paired
    original = 0.1 * two_hot_value_loss(bins, score) + 0.40 * hand_loss + 0.12 * wait_loss
    return main + original, kd, [q_loss, risk_loss, opp_loss, plan_loss, paired, kd]


def optimize_batch(net, critic, b, temperature, soften, warm):
    """联合优化收益、危险度、分支蒸馏和 PPO。冷启动教师轨迹不参与 PPO。"""
    x, mask = b['obs'], b['mask']
    outputs = net.all_heads(x, mask)
    logits = outputs[0]
    aux, kd, extra = auxiliary(outputs, b)
    reference = b['reference'] if not warm else logits.detach()
    ent, metrics = entropy_loss(logits, mask, reference, soften)
    if warm:
        return aux, metrics + extra + [logits.new_zeros(())] * 5

    # 策略用同温度比率。参考策略约束使用原始分布，防止为提高熵而失去已有打法。
    free = mask.sum(1) > 1
    logp, _ = behavior(logits, mask, temperature)
    logratio = logp.gather(1, b['action'][:, None]).squeeze(1) - b['logp']
    ratio = logratio.clamp(-12, 12).exp()
    adv = b['adv']
    clipped = torch.minimum(ratio * adv, ratio.clamp(0.85, 1.15) * adv)
    important = (b['post'] > 0) | (mask[:, 162:166].sum(1) > 0)
    policy = -average(clipped, free.float() * (1 + 0.25 * important.float()))
    ref, ref_p = masked_log_probs(reference, mask)
    current, _ = masked_log_probs(logits, mask)
    kl = average(((ref - current) * ref_p).sum(1), free)
    value, bins = critic.forward_dist(x, b['oracle'])
    vf = 0.35 * two_hot_value_loss(bins, b['ret'] * SCORE_SCALE)
    vf = vf + 0.5 * (value[:, 0].float() / SCORE_SCALE - b['ret']).square().mean()
    loss = policy + 0.04 * kl + 0.10 * ent + aux + 0.012 * kd + 0.5 * vf
    # 单轮策略漂移和长期偏离锚点是两件事，分开监控。
    step_kl = average(ratio - 1 - logratio, free)
    clip_fraction = average(((ratio - 1).abs() > 0.15).float(), free)
    return loss, metrics + extra + [policy, kl, vf, step_kl, clip_fraction]
