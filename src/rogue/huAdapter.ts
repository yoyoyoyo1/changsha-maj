import { countTiles, evaluateHu, getSelfGangOptions, TOTAL_TILE_TYPES } from '../shared/mahjongRules.ts';
import { HandDistance } from '../shared/handDistance.ts';
import { RULES } from './config.ts';
import type { RunState } from './types.ts';

/** 按非降序枚举替代牌，同种组合只验一次，同时计算最佳向听与最高合法番型。 */
export function analyzeHand(run: RunState) {
  const codes = run.hand.filter(t => !t.isWild).map(t => t.code);
  const wilds = run.hand.length - codes.length;
  const context = { isSelfDraw: true, kamoMode: false };
  const distance = new HandDistance(run.melds);
  const counts = countTiles(codes);
  const exposed = countTiles(run.melds.flatMap(m => m.tiles));
  let hu = evaluateHu([], run.melds, context);
  let shanten = 99;

  /** 共享本次计数表与候选牌数组，递归返回后恢复现场。 */
  function search(start: number, left: number): void {
    if (left === 0) {
      if (shanten > -1) shanten = Math.min(shanten, distance.evaluate(counts).shanten);
      if (codes.length + run.melds.length * 3 === 14) {
        const result = evaluateHu(codes, run.melds, context);
        if (result.multiplier > hu.multiplier) hu = result;
      }
      return;
    }
    for (let code = start; code < TOTAL_TILE_TYPES; code++) {
      if (counts[code] + exposed[code] >= 4) continue;
      counts[code]++;
      codes.push(code);
      search(code, left - 1);
      codes.pop();
      counts[code]--;
    }
  }

  if (wilds <= RULES.maxWild) search(0, wilds);
  return { hu, shanten: hu.canHu ? -1 : Math.max(0, shanten), wilds };
}

/** 只展示单人模式支持的暗杠。 */
export function gangOptions(run: RunState) {
  if (run.phase !== 'play' || !run.pile.length) return [];
  const codes = run.hand.filter(t => !t.isLocked && !t.isWild).map(t => t.code);
  return getSelfGangOptions(codes, run.melds).anGang.filter(code => run.hand.filter(t => t.code === code).length === 4);
}
