import { tileRank } from '../shared/mahjongRules.ts';
import { ITEMS, RULES } from './config.ts';
import type { Item, RogueTile, RunState } from './types.ts';

/** 按牌面和实体张数同时校验，拒绝跨花色、第五张同牌和第四张赖子。 */
export function canUse(run: RunState, item: Item, tile?: RogueTile, change?: number) {
  if (!tile || tile.isWild || (run.phase !== 'play' && run.phase !== 'draw')) return false;
  if (item === 'wild') return run.hand.filter(t => t.isWild).length < RULES.maxWild;
  if (item !== 'marker' || (change !== -1 && change !== 1)) return false;
  const rank = tileRank(tile.code) + change;
  const target = tile.code + change;
  return rank >= 1 && rank <= 9 && run.hand.filter(t => t.code === target).length < 4 &&
    !run.melds.some(m => m.tiles[0] === target);
}

/** 只改动本手副本，保留锁定状态及实体编号。 */
export function useItem(run: RunState, slot: number, id: number, change?: number): boolean {
  const item = run.consumables[slot];
  const tile = run.hand.find(t => t.id === id);
  if (!tile || !canUse(run, item, tile, change)) return false;
  if (item === 'wild') tile.isWild = true;
  else tile.code += change!;
  run.consumables.splice(slot, 1);
  run.message = '已使用' + ITEMS[item].name;
  return true;
}
