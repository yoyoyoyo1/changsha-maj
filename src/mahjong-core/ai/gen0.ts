import { countTiles, is258, sortTiles } from '../../shared/mahjongRules.ts';
import { evaluateTileDanger, getCatAIProfile, type AIObservation } from '../../shared/mahjongAI.ts';
import type { CatBreedId, Meld } from '../../shared/types.ts';
import { ACTION_ID, type RuleAdapter } from '../engine/RuleAdapter.ts';
import { countEffective, FastHand, type Efficiency } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

type View = ReturnType<RuleAdapter['getPublicState']>;
const breeds: CatBreedId[] = ['orange', 'ragdoll', 'siamese', 'american_shorthair', 'sphynx'];

/** 已知实体牌只计一次。本家手牌含新摸牌，副露和已被吃碰的牌不能再扣一遍。 */
export function knownTiles(view: View): number[] {
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  for (const p of view.players) {
    for (const tile of p.discards) counts[tile]++;
    for (const tile of p.gangRevealTiles) counts[tile]++;
    for (const meld of p.melds) for (const tile of meld.tiles) counts[tile]++;
  }
  return counts;
}

/** 一向听的二阶好形率。每个有效摸牌再试所有打张，按能否听到两种且至少六张加权。 */
function goodShapeRate(fast: FastHand, counts: number[], known: number[], mask: number): number {
  let total = 0, good = 0;
  while (mask) {
    const tile = 31 - Math.clz32(mask);
    mask ^= 1 << tile;
    const remaining = 4 - known[tile];
    if (!remaining) continue;
    total += remaining;
    counts[tile]++;
    known[tile]++;
    for (let t = 0; t < 27; t++) {
      if (!counts[t] || t === tile) continue;
      counts[t]--;
      const next = fast.evaluate(counts);
      counts[t]++;
      if (next.shanten !== 0) continue;
      const waits = countEffective(next.mask, known);
      if (waits.types >= 2 && waits.total >= 6) {
        good += remaining;
        break;
      }
    }
    known[tile]--;
    counts[tile]--;
  }
  return total ? good / total : 0;
}

/** 规则专家使用公开视角与固定编号。先处理特殊阶段，再比较副露、牌效、打点和放铳风险。 */
export function chooseGen0(view: View, table: SuitTable, style = 0): number {
  const { legalActions: actions, legalActionIds: ids, legal_action_mask: legal } = view;
  if (!actions.length) throw new Error('当前座位没有行动权');
  if (actions.length === 1) return ids[0];
  if (legal[ACTION_ID.hu]) return ACTION_ID.hu;
  if (legal[ACTION_ID.qishou_hu]) return ACTION_ID.qishou_hu;
  if (legal[ACTION_ID.haidi]) return ACTION_ID.haidi;
  for (let i = 0; i < actions.length; i++) if (actions[i].type === 'midway_sixi') return ids[i];

  const me = view.players[view.seatIndex];
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const fast = new FastHand(table, me.melds);
  const profile = getCatAIProfile(breeds[style % breeds.length]);
  const known = knownTiles(view);

  if (view.myReaction) {
    const before = fast.evaluate(counts);
    const tile = view.myReaction.discardedTile;
    const pairs = counts.reduce((sum, n) => sum + (n >> 1), 0);
    if (!me.melds.length && pairs >= 5 && before.shanten <= 1) return ACTION_ID.pass;
    if (view.myReaction.canKaiShai) return ACTION_ID.kai_shai + tile;
    let best = 0, pick: number = ACTION_ID.pass;
    for (let i = 0; i < actions.length; i++) {
      const action = actions[i];
      if (action.type !== 'peng' && action.type !== 'chi' && action.type !== 'gang') continue;
      const gang = action.type === 'gang';
      const used = action.type === 'chi' ? action.chiPair : gang ? [tile,tile,tile] : [tile,tile];
      const meld: Meld = { type: action.type === 'gang' ? 'ming_gang' : action.type, tiles: sortTiles([...used, tile]) };
      for (const t of used) counts[t]--;
      const next = new FastHand(table, [...me.melds, meld]).evaluate(counts);
      for (const t of used) counts[t]++;
      const gain = 100 * (before.shanten - next.shanten) +
        10 * (Math.min(4, before.big) - Math.min(4, next.big)) * profile.bigHuWeight +
        (gang ? 12 : -12 + 6 * profile.meldEagerness);
      if (gain > best) {
        best = gain;
        pick = ids[i];
      }
    }
    return pick;
  }

  // 杠后仍听可开骰，普通暗杠要防止拆坏七对和顺子，加杠时考虑锁听对手。
  let bestScore = -Infinity, secondScore = -Infinity;
  let best = -1, second = -1;
  const options: Efficiency[] = [];
  const opponents = view.players.filter(p => p.seatIndex !== view.seatIndex);
  const obs: AIObservation = {
    seatIndex: view.seatIndex, hand: view.hand, drawnTile: view.drawnTile, melds: me.melds, discards: me.discards,
    opponents, wallRemaining: view.wallRemaining, kamoMode: view.settings.kamoMode,
  };
  for (let i = 0; i < actions.length; i++) {
    const action = actions[i];
    if (action.type === 'kai_shai') return ids[i];
    if (action.type === 'an_gang' || action.type === 'bu_gang') {
      if (action.type === 'bu_gang') {
        if (!opponents.some(p => p.isKaiShaiLocked)) return ids[i];
      } else if (counts.reduce((sum, n) => sum + (n >> 1), 0) < 5) {
        const tile = action.tile;
        const before = fast.evaluate(counts);
        counts[tile] -= 4;
        const after = new FastHand(table, [...me.melds, { type: 'an_gang', tiles: Array(4).fill(tile) }]).evaluate(counts);
        counts[tile] += 4;
        if (after.shanten <= before.shanten) return ids[i];
      }
      continue;
    }
    if (action.type !== 'discard') continue;
    const tile = action.tile;
    counts[tile]--;
    const next = fast.evaluate(counts);
    counts[tile]++;
    options[i] = next;
    const useful = countEffective(next.mask, known);
    const big = next.big === next.shanten ? countEffective(next.bigMask, known).total : 0;
    const danger = evaluateTileDanger(tile, obs, known, EMPTY, next.shanten, profile);
    const value = (Math.max(0, 4 - next.big) * 32 + big * (view.settings.kamoMode ? 22 : 13)) * profile.bigHuWeight;
    const speed = (useful.total * 20 + useful.types * 6) * profile.speedWeight;
    const score = -next.shanten * 1200 + speed + value - danger - (is258(tile) ? 1 : 0) +
      (tile % 9 === 0 || tile % 9 === 8 ? 2 : 0) - (!useful.total ? 1300 : 0);
    if (score > bestScore) {
      second = best;
      secondScore = bestScore;
      best = i;
      bestScore = score;
    } else if (score > secondScore) {
      second = i;
      secondScore = score;
    }
  }
  if (best < 0) throw new Error('未找到可用打张');

  // 二阶奖励最多 80 分，仅在能改变前两名顺序时展开。
  if (second >= 0 && bestScore - secondScore < 80 && options[best].shanten === 1 && options[second].shanten === 1) {
    const scores = [bestScore, secondScore];
    for (const [index, choice] of [best, second].entries()) {
      const tile = ids[choice] % 27;
      counts[tile]--;
      scores[index] += 80 * goodShapeRate(fast, counts, known, options[choice].mask);
      counts[tile]++;
    }
    if (scores[1] > scores[0]) best = second;
  }
  return ids[best];
}

// 风险函数接收两份互斥计数。known 已汇总所有已知牌，第二份保持为空。
const EMPTY = Array<number>(27).fill(0);
