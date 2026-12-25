"""Gen 4.1 从第 32 轮 Gen 4 续训，按完整对局更新，支持 Colab 断点恢复。"""
import argparse
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ppo_train import MultiProcessVecEnv, build_actor, build_critic, evaluate_mirror, save_atomic, SCORE_SCALE
from gen41_model import Gen41, behavior, optimize_batch
from gen41_export import export_best

ROOT = Path(__file__).resolve().parents[2]
# 按正式轮次轮换历史对手，断点恢复后接着同一顺序训练。
HISTORY_POOL = ('gen3', 'gen35', 'gen4')
METRICS = ['出牌熵', '出牌参考熵', '出牌尖峰率', '吃碰熵', '吃碰参考熵', '吃碰尖峰率', '收益损失', '危险度损失',
           '对手预测损失', '副露计划损失', '分支收益损失', '分支蒸馏损失', '策略损失', '锚点KL', '估值损失',
           '本轮KL', '裁剪率']


def load_seed(path, device):
    """只载入张量和基础类型，严格校验模型结构。"""
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = build_actor(state['arch'], in_channels=state['channels'])
    net.load_state_dict(state['model'])
    return net.to(device).eval().requires_grad_(False), state


def roles_for(n, warm, update):
    """预热用两代混桌，正式训练保留自博弈并轮换历史对手和座位。"""
    modes = []
    for i in range(n):
        k = (i * 7 + update) % 10
        count = ([0] * 6 + [2, 2, 1, 3])[k] if warm else (3 if k < 3 else 0)
        offset = (i // 10 + update) % 4
        seats = [(offset + j * (2 if count == 2 and i % 2 else 1)) % 4 for j in range(count)]
        modes.append([int(s in seats) for s in range(4)])
    return modes


def finish_game(events, scores, warm, samples):
    """倒序回填本座 GAE、对手下次打张与成功吃碰后的真实首打。终局或抢碰不会串标。"""
    future = [-1] * 4
    after = [0] * 4
    following = [None] * 4
    next_val, gae = [0.] * 4, [0.] * 4
    for st in reversed(events):
        seat, act = st['seat'], st['action']
        if st['learn'] or warm:
            rel = [(seat + i) % 4 for i in (1, 2, 3)]
            st['opp'] = [future[s] for s in rel]
            st['opp_post'] = [after[s] for s in rel]
            st['plan'] = -1
            nxt = following[seat]
            if 162 <= act <= 165 and nxt is not None and nxt['post'] and nxt['action'] < 54:
                st['plan'] = nxt['action'] % 27

            st['score'] = float(scores[seat])
            reward = st['score'] / SCORE_SCALE if nxt is None else 0.
            delta = reward + 0.995 * next_val[seat] - st['value']
            gae[seat] = delta + 0.995 * 0.95 * gae[seat]
            st['adv'] = gae[seat]
            st['ret'] = st['adv'] + st['value']
            next_val[seat] = st['value']
            samples.append(st)
        if act < 54:
            future[seat] = act % 27
            after[seat] = st['post']
        following[seat] = st


@torch.no_grad()
def rollout(env, net, critic, old, device, n, seed, warm, temperature, index):
    """一批打完整局再更新，避免切换策略后沿用旧局的行为概率。"""
    rng = np.random.default_rng(seed)
    modes = roles_for(n, warm, index)
    order = rng.permutation(n)
    step = env.reset(n, feature_version=4, bird_counts=[2], auto_reset=False, modes=modes,
                     seeds=list(range(seed, seed + n)), dealers=(order % 4).tolist(),
                     kamo_modes=(order % 8 < 4).tolist())
    games, samples = [[] for _ in range(n)], []
    count = 0
    while len(step.meta):
        x = torch.from_numpy(step.features).to(device)
        mask = torch.from_numpy(step.masks).to(device)
        vals = torch.zeros(len(x), device=device)
        acts = torch.empty(len(x), dtype=torch.long, device=device)
        logs = torch.zeros_like(vals)
        for role, player in enumerate((net, old)):
            rows = np.flatnonzero(step.meta[:, 2] == role)
            if not len(rows):
                continue
            idx = torch.as_tensor(rows, device=device)
            obs = x[idx, :player.body[0].weight.shape[1]]
            logits = player(obs, mask[idx])[0]
            if role == 1 or warm:
                acts[idx] = logits.argmax(1)
            else:
                logp, probs = behavior(logits, mask[idx], temperature)
                picks = torch.multinomial(probs, 1)
                acts[idx] = picks[:, 0]
                logs[idx] = logp.gather(1, picks)[:, 0]
                oracle = torch.from_numpy(step.oracle[rows]).to(device)
                vals[idx] = critic(obs, oracle)[:, 0].float() / SCORE_SCALE

        actions, log_np, val_np = acts.cpu().numpy(), logs.cpu().numpy(), vals.cpu().numpy()
        for j, (eid, seat, role, _) in enumerate(step.meta):
            label = step.labels41[j]
            item = dict(seat=int(seat), action=int(actions[j]), learn=role == 0, post=float(label[0]))
            if role == 0 or warm:
                item.update(obs=step.features[j], mask=step.masks[j], oracle=step.oracle[j],
                            risk=label[1:28], mc=label[28:-1], reliability=label[-1],
                            logp=float(log_np[j]), value=float(val_np[j]))
            games[eid].append(item)
        step = env.step(actions)
        for row in step.finished:
            finish_game(games[row[0]], row[11:15] / 1000., warm, samples)
            count += 1
    if count != n or not samples:
        raise RuntimeError('训练批次不完整')
    keys = ('obs', 'mask', 'oracle', 'risk', 'mc', 'reliability', 'logp', 'action', 'opp', 'opp_post',
            'plan', 'ret', 'adv', 'score', 'post')
    batch = {}
    for key in keys:
        dtype = np.int64 if key in ('action', 'opp', 'plan') else np.float32
        batch[key] = torch.from_numpy(np.asarray([s[key] for s in samples], dtype=dtype)).to(device)
    free = batch['mask'].sum(1) > 1
    std, mean = torch.std_mean(batch['adv'][free], unbiased=False)
    batch['adv'] = ((batch['adv'] - mean) / std.clamp_min(1e-5)).clamp(-5, 5)
    return batch


def train_step(actor, critic, anchor, optim, data, args, temp, soften, warm):
    """缓存同局面 Gen 4 预测，用梯度累积限制显存，并对本轮行为策略设置漂移保护。"""
    device = data['obs'].device
    size = len(data['obs'])
    totals = torch.zeros(len(METRICS), device=device)
    if not warm:
        with torch.no_grad():
            refs = []
            for start in range(0, size, args.batch):
                sl = slice(start, start + args.batch)
                refs.append(anchor(data['obs'][sl], data['mask'][sl])[0])
            data['reference'] = torch.cat(refs)
    steps, seen, stopped = 0, 0, False
    # 预热只更新新增头。正式训练把相邻微批合并为一次更新，均分余数。
    batches = math.ceil(size / (args.batch if warm else args.effective_batch))
    for _ in range(1 if warm else args.epochs):
        for ids in torch.tensor_split(torch.randperm(size, device=device), batches):
            optim.zero_grad(set_to_none=True)
            stats = torch.zeros_like(totals)
            for part in torch.tensor_split(ids, math.ceil(len(ids) / args.batch)):
                batch = {key: value[part] for key, value in data.items()}
                loss, values = optimize_batch(actor, critic, batch, temp, soften, warm)
                (loss * (len(part) / len(ids))).backward()
                stats += torch.stack(values).detach() * len(part)
            totals += stats
            seen += len(ids)
            if not warm and steps > 0 and float(stats[-2] / len(ids)) > args.max_step_kl:
                # 丢弃超限批次的梯度，下轮用新策略重新采样。
                optim.zero_grad(set_to_none=True)
                stopped = True
                break
            torch.nn.utils.clip_grad_norm_([p for g in optim.param_groups for p in g['params']],
                                           1.0, error_if_nonfinite=True)
            optim.step()
            steps += 1
        if stopped:
            break
    metrics = {k: round(v, 5) for k, v in zip(METRICS, (totals / seen).tolist())}
    metrics.update(samples=size, optimizerSteps=steps, klStopped=stopped,
                   mcWeight=round(float(data['reliability'].sum()), 2), plans=int((data['plan'] >= 0).sum()),
                   mc=int(torch.isfinite(data['mc']).any(1).sum()), risks=int(data['risk'].sum()))
    return metrics


def evaluate(env, net, foes, device, deals):
    """同种子换座，1 对 3 与 3 对 1 都按每席真实两鸟净分计。"""
    results = {}
    for name, opponent in foes.items():
        for seats in (1, 3):
            result, _, _ = evaluate_mirror(env, net, opponent, device, 4, deals, 810000000,
                                           seats, [2], batch_envs=128)
            results[f'{name}_{seats}'] = result
    # 保持原选优标准，Gen 3 镜像对战用来单独观察旧打法下的退化。
    score = sum(weight * results[f'{name}_{seats}']['meanNet']
                for name, weight in [('gen4', 0.4), ('gen35', 0.1)] for seats in (1, 3))
    return results, score


def confirm_best(env, net, anchor, device, best, out, deals):
    """锁定候选后才使用独立种子。报告结果，不回流训练和候选选择。"""
    state = torch.load(best, map_location='cpu', weights_only=True)
    net.load_state_dict(state['model'])
    # 同一张牌墙下的换座与镜像结果相关，八局先合并为一个独立观测。
    first = 910000000
    paired = np.empty((2, deals), dtype=np.float64)
    directions = {}
    for idx, seats in enumerate((1, 3)):
        result, _, _ = evaluate_mirror(env, net, anchor, device, 4, deals, first, seats,
                                       [2], batch_envs=128, per_deal_out=paired[idx])
        directions[str(seats)] = result
    means = paired.mean(axis=0)
    center = float(means.mean())
    half = 1.96 * float(means.std(ddof=1)) / math.sqrt(deals)
    status = '冒烟验证' if state['smoke'] else (
        '净分显著领先' if center > half else '净分显著落后' if center < -half else '尚无显著差异')
    report = dict(opponent='Gen 4 u32', update=state['update'], smoke=state['smoke'], birdCount=2,
                  search=False, seedStart=first, seeds=deals, games=deals * 8, meanNet=center,
                  ci95=[center - half, center + half], directions=directions, conclusion=status)
    print('独立复验', report, flush=True)
    report['netBySeed'] = means.tolist()
    tmp = out / 'holdout.tmp'
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(out / 'holdout.json')


def run(args):
    """预热新增头、联合自博弈、定期镜像评测和原子存档。"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not args.smoke and device.type != 'cuda':
        raise RuntimeError('正式训练请使用 Colab GPU 运行时')
    torch.set_num_threads(4)
    torch.manual_seed(41001)
    torch.set_float32_matmul_precision('high' if device.type == 'cuda' else 'highest')
    anchor, seed4 = load_seed(args.gen4, device)
    gen35, seed35 = load_seed(args.gen35, device)
    gen3, seed3 = load_seed(args.gen3, device)
    if (seed3['arch'], seed3['featureVersion'], seed3['channels'], seed3.get('smoke')) != ('v2', 2, 80, False):
        raise ValueError('Gen 3 历史权重必须是正式的 V2 80 通道策略')
    foes = {'gen4': anchor, 'gen35': gen35, 'gen3': gen3}
    if (seed4['update'], seed4['arch'], seed4['channels'], seed35['channels']) != (32, 'v4', 108, 92):
        raise ValueError('检查点版本与 Gen 4.1 训练包不一致')
    actor = Gen41().to(device).eval()
    actor.inherit(seed4['model'])
    critic = build_critic('v4', 108).to(device).eval()
    critic.load_state_dict(seed4['critic'])
    del seed4, seed35, seed3
    new, base = [], []
    for name, param in actor.named_parameters():
        (base if name in anchor.state_dict() else new).append(param)
    optim = torch.optim.AdamW([{'params': base}, {'params': new}, {'params': critic.parameters()}],
                              lr=1e-5, weight_decay=1e-4)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    last, best = out / 'last_ppo.pt', out / 'best_ppo.pt'
    signature = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    signature['historyPool'] = HISTORY_POOL
    start, record, history = 0, -float('inf'), []
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['config'] != signature:
            raise ValueError('训练配置有变化，请换用新的输出目录')
        actor.load_state_dict(saved['model'])
        critic.load_state_dict(saved['critic'])
        optim.load_state_dict(saved['optimizer'])
        start, record, history = saved['update'], saved['best'], saved['history']
        del saved
    goal = args.updates * args.envs
    print(f'Gen 4.1 | {device} | 继承 Gen 4 u32 | 已完成正式 PPO {max(0, start - args.warm) * args.envs:,}/{goal:,} 局', flush=True)
    os.environ.update(MAJ_GEN41_LABELS='1', MAJ_GEN41_STRIDE=str(args.stride), MAJ_GEN41_WORLDS=str(args.worlds))
    train = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN41_LABELS')
    total = args.warm + args.updates
    try:
        with MultiProcessVecEnv(ROOT, min(args.workers, 2)) as ev:
            for i in range(start, total):
                tick = monotonic()
                warm = i < args.warm
                torch.manual_seed(41002 + i)
                for param in base:
                    param.requires_grad_(not warm)
                ratio = max(0, i - args.warm) / max(1, args.updates - 1)
                # 随训练进度逐步回归原始温度，前期鼓励探索，后期减少采样偏移。
                decay = 0.5 * (1 + math.cos(math.pi * ratio))
                temp = 1 + 0.35 * decay
                soften = 1.10 + 0.20 * decay
                rates = (1.5e-5, 5e-4 if warm else 1.8e-4, 4e-5)
                for g, lr in zip(optim.param_groups, rates):
                    g['lr'] = lr * (0.25 + 0.75 * decay)
                # 预热保留原有双模型混桌，PPO 的历史桌每轮只使用一个固定版本。
                opponent = 'gen35' if warm else HISTORY_POOL[(i - args.warm) % len(HISTORY_POOL)]
                old = foes[opponent]
                data = rollout(train, anchor if warm else actor, critic, old, device, args.envs,
                               410000000 + i * args.envs, warm, temp, i)
                if i == 0:
                    # 原模型初始策略必须完全对齐，新头不会影响第一步决策。
                    with torch.no_grad():
                        x, m = data['obs'][:16], data['mask'][:16]
                        for a, b in zip(actor(x, m), anchor(x, m)):
                            torch.testing.assert_close(a, b)
                metrics = train_step(actor, critic, anchor, optim, data, args, temp, soften, warm)
                done = max(0, i + 1 - args.warm) * args.envs
                progress = f'预热 {i+1}/{args.warm}' if warm else f'PPO {done:,}/{goal:,} 局 ({done / goal:.2%})'
                print(f'{progress} | 对手 {opponent} | 本轮 {monotonic()-tick:.1f} 秒 | {metrics}', flush=True)
                entry = dict(update=i+1, ppoGames=done, targetGames=goal, opponent=opponent,
                             warm=warm, temperature=temp, referenceTemp=soften, rates=[g['lr'] for g in optim.param_groups],
                             seconds=round(monotonic()-tick, 2), **metrics)
                del data
                check = not warm and ((i + 1 - args.warm) % args.eval_every == 0 or i + 1 == total)
                if check:
                    results, score = evaluate(ev, actor, foes, device, args.deals)
                    entry.update(evaluation=results, selectionScore=score)
                    print('双向镜像评测', score, results, flush=True)
                    if score > record:
                        record = score
                        save_atomic(best, dict(model=actor.state_dict(), critic=critic.state_dict(),
                                               update=i+1, arch='gen41', channels=108, featureVersion=4,
                                               evaluation=results, smoke=args.smoke))
                history.append(entry)
                if check or i + 1 == args.warm or (not warm and (i + 1 - args.warm) % args.save_every == 0):
                    save_atomic(last, dict(model=actor.state_dict(), critic=critic.state_dict(), history=history,
                                           update=i+1, best=record, optimizer=optim.state_dict(), config=signature))
                    (out / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf8')
                if check and i + 1 < total:
                    export_best(best, out, ev)
            # 最后一次存档已经写好，断线后可跳过训练直接重做独立复验。
            confirm_best(ev, actor, anchor, device, best, out, args.holdout_deals)
            export_best(best, out, ev, confirmed=True)
    finally:
        train.close()


def main():
    """正式训练默认 4000 局预热和 120 万局 PPO，冒烟使用独立目录。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen4', type=Path, default=ROOT / 'weights/gen4.pt')
    parser.add_argument('--gen35', type=Path, default=ROOT / 'weights/gen35.pt')
    parser.add_argument('--gen3', type=Path, default=ROOT / 'weights/gen3.pt')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--max-step-kl', type=float, default=0.015)
    for key, value in dict(envs=1000, workers=4, warm=4, updates=1200, epochs=2, batch=1024,
                           effective_batch=4096, stride=192, worlds=6, eval_every=40, deals=128,
                           holdout_deals=1250, save_every=10).items():
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=value)
    args = parser.parse_args()
    if args.smoke:
        args.envs, args.workers, args.warm, args.updates = 12, 2, 1, 1
        args.epochs, args.batch, args.stride, args.worlds, args.deals = 1, 128, 8, 2, 2
        args.effective_batch, args.holdout_deals = 256, 3
    if any(v <= 0 for v in vars(args).values() if type(v) is int) or min(args.worlds, args.holdout_deals) < 2:
        parser.error('训练规模必须为正数，推演世界和独立复验种子均至少为 2')
    if not 0 < args.max_step_kl < 1 or 410000000 + args.envs * (args.warm + args.updates) > 810000000:
        parser.error('请检查 KL 阈值，训练种子不得与评测种子重叠')
    run(args)


if __name__ == '__main__':
    main()
