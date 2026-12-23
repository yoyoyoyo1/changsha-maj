import { RULES } from './config.ts';
import { runHooks } from './relics.ts';
import type { Rng, RunState } from './types.ts';

/** 页面预览和实际验牌使用同一成功率。 */
export function bluffChance(shanten: number, wilds: number, bonus = 0) {
  return Math.min(95, Math.max(5, 85 - shanten * 25 + wilds * 15 + bonus));
}

/** 先叠加首领与遗物加成，最后统一限制概率。 */
export function previewChance(run: RunState, shanten: number, wilds: number) {
  const event = { run, phase: 'chance' as const, bonus: run.boss?.chance ?? 0 };
  runHooks('onScore', event);
  return bluffChance(shanten, wilds, event.bonus);
}

/** 每次摸牌仅能尝试一次，大红包优先于失败处罚。 */
export function tryBluff(run: RunState, chance: number, rng: Rng) {
  run.bluffUsed = true;
  let label = '诈胡成功';
  if (rng() * 100 >= chance) {
    const envelope = run.consumables.indexOf('envelope');
    if (envelope < 0) {
      const fine = Math.min(run.gold, Math.max(RULES.minFine, Math.ceil(run.gold / 2)));
      const penalty = { run, phase: 'fail' as const, fine, drawCost: 0 };
      runHooks('onScore', penalty);
      run.gold -= penalty.fine;
      const lostDraws = Math.min(run.drawsLeft, penalty.drawCost);
      run.drawsLeft -= lostDraws;
      const candidates = run.hand.filter(t => !t.isLocked);
      const tile = candidates[Math.floor(rng() * candidates.length)];
      if (tile) {
        tile.isLocked = true;
        run.lockedIds.push(tile.id);
      }
      const cost = penalty.drawCost ? lostDraws + ' 摸' : penalty.fine + ' 金币';
      run.message = '诈胡失败 · 扣 ' + cost + ' · 锁定一张牌';
      return false;
    }

    run.consumables.splice(envelope, 1);
    run.gold = Math.max(0, run.gold - RULES.envelopeFee);
    label = '大红包逆转';
  }
  run.gold += RULES.bluffReward;
  run.message = label + ' · +' + RULES.bluffReward + ' 金币';
  return true;
}
