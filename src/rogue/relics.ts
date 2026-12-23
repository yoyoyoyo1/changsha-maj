import { countTiles, is258 } from '../shared/mahjongRules.ts';
import { RULES } from './config.ts';
import type { BirdState, RogueTile, RunState } from './types.ts';

interface HookEvents {
  onDeal: { run: RunState; names: string[]; repeat: boolean };
  onDraw: { run: RunState; tile: RogueTile; replacement: boolean };
  onDiscard: { run: RunState; tile: RogueTile };
  onScore:
    | { run: RunState; phase: 'chance'; bonus: number }
    | { run: RunState; phase: 'fail'; fine: number; drawCost: number }
    | { run: RunState; phase: 'win'; bluff: boolean; addition: number; factor: number }
    | { run: RunState; phase: 'pass' };
  onBirdDraw:
    | { run: RunState; phase: 'init'; bird: BirdState; small: boolean; free: number }
    | { run: RunState; phase: 'mine'; bird: BirdState; saved: boolean };
}

type Hooks = {
  [K in keyof HookEvents]?: (event: HookEvents[K]) => void;
};
type Relic = { price: number; effect: string } & Hooks;

/** 计算不能组成顺子、刻子或对子的最少散牌数，赖子可以补缺。 */
export function looseTiles(hand: RogueTile[]): number {
  const codes = hand.filter(t => !t.isWild).map(t => t.code);
  const counts = countTiles(codes);
  const memo = new Map<string, number>();

  /** 从最小牌分别尝试单张、对子、刻子及同色顺子，回溯时恢复张数。 */
  function search(wilds: number): number {
    const first = counts.findIndex(n => n > 0);
    if (first < 0) return wilds === 1 ? 1 : 0;
    const key = counts.join('') + wilds;
    const cached = memo.get(key);
    if (cached !== undefined) return cached;

    counts[first]--;
    let best = 1 + search(wilds);
    const patterns = [[first], [first, first]];
    const base = Math.floor(first / 9) * 9;
    for (let start = Math.max(first - 2, base); start <= Math.min(first, base + 6); start++) {
      patterns.push([start, start + 1, start + 2].filter(t => t !== first));
    }
    for (const pattern of patterns) {
      if (!best) break;
      let missing = 0;
      const taken: number[] = [];
      for (const code of pattern) {
        if (counts[code]) {
          counts[code]--;
          taken.push(code);
        } else missing++;
      }
      if (missing <= wilds) best = Math.min(best, search(wilds - missing));
      for (const code of taken) counts[code]++;
    }
    counts[first]++;
    memo.set(key, best);
    return best;
  }
  return search(hand.length - codes.length);
}

/** 每个遗物独立修改当前事件，计分加法与乘法分开聚合，避免购买顺序影响结果。 */
export const RELICS = {
  防弹背心: {
    price: 25, effect: '每关首次踩雷保留分数并收手',
    /** 按关记录护盾使用状态。 */
    onBirdDraw(e) {
      if (e.phase === 'mine' && !e.run.protectedOnce) {
        e.saved = true;
        e.run.protectedOnce = true;
      }
    },
  },
  多塞一只鸟: {
    price: 15, effect: '每次扎鸟多一只安全鸟',
    /** 在当前首领的基础鸟池上加一只。 */
    onBirdDraw(e) { if (e.phase === 'init') e.bird.birds++; },
  },
  贪婪翻倍: {
    price: 30, effect: '每中一鸟改为 ×3',
    /** 覆盖单鸟倍率。 */
    onBirdDraw(e) { if (e.phase === 'init') e.bird.factor = 3; },
  },
  小胡直通车: {
    price: 20, effect: '平胡免费必中一鸟，不消耗鸟池',
    /** 开池后统一处理免费翻牌。 */
    onBirdDraw(e) { if (e.phase === 'init' && e.small) e.free++; },
  },
  盲人裁判墨镜: {
    price: 30, effect: '诈胡成功时，每张无法组成顺子、刻子或对子的散牌 ×1.5，墨镜最高 ×' + RULES.glassesMaxMultiplier,
    /** 只限制墨镜自身的倍率，其他遗物仍可独立叠加。 */
    onScore(e) {
      if (e.phase !== 'win' || !e.bluff) return;
      const bonus = 1.5 ** looseTiles(e.run.hand);
      e.factor *= Math.min(bonus, RULES.glassesMaxMultiplier);
    },
  },
  批发货源: {
    price: 15, effect: '过关赠一瓶涂改液',
    /** 槽位满时在商店保留待领赠品。 */
    onScore(e) {
      if (e.phase !== 'pass') return;
      if (e.run.consumables.length < RULES.maxItems) e.run.consumables.push('wild');
      else e.run.giftPending = true;
    },
  },
  老千惯犯: {
    price: 20, effect: '诈胡成功率提高 15%',
    /** 在成功率限制前叠加。 */
    onScore(e) { if (e.phase === 'chance') e.bonus += 15; },
  },
  死猪不怕开水烫: {
    price: 15, effect: '诈胡失败改扣 3 摸，保留金币',
    /** 只替换罚款，锁牌仍然生效。 */
    onScore(e) {
      if (e.phase === 'fail') {
        e.fine = 0;
        e.drawCost = 3;
      }
    },
  },
  躁郁洗牌机: {
    price: 25, effect: '起手胡自动重发，本关倍率 +1，最多五次',
    /** 跨手累计重发次数。 */
    onDeal(e) {
      if (e.names.length && e.run.redeals < RULES.maxRedeals) {
        e.run.redeals++;
        e.repeat = true;
      }
    },
    /** 起手奖励独立入账，累计倍率用于本关之后的胡牌和成功诈胡。 */
    onScore(e) { if (e.phase === 'win') e.factor *= 1 + e.run.redeals; },
  },
  铁将令: {
    price: 20, effect: '每张二、五、八使胡牌基础分 +30',
    /** 以实际牌面统计将牌。 */
    onScore(e) { if (e.phase === 'win') e.addition += e.run.hand.filter(t => is258(t.code)).length * 30; },
  },
  极简压缩: {
    price: 15, effect: '每次进入商店免费删两张指定牌',
    /** 只发本次商店的免费次数。 */
    onScore(e) { if (e.phase === 'pass') e.run.freeDeletes += 2; },
  },
  海底捞月: {
    price: 25, effect: '剩余摸牌不超过 3 次时胡牌基础分 ×3',
    /** 与原版海底事件独立结算。 */
    onScore(e) { if (e.phase === 'win' && e.run.drawsLeft <= 3) e.factor *= 3; },
  },
} satisfies Record<string, Relic>;

export type RelicId = keyof typeof RELICS;

/** 只调用已持有遗物注册的回调，返回处理后的事件。 */
export function runHooks<K extends keyof HookEvents>(hook: K, event: HookEvents[K]): HookEvents[K] {
  for (const id of event.run.relics) {
    const relic: Hooks = RELICS[id];
    relic[hook]?.(event);
  }
  return event;
}
