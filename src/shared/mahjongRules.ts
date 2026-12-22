import type { Meld, Suit, TileCode, TingCandidate } from './types.ts';

export const TOTAL_TILE_TYPES = 27; // 0-8 万, 9-17 条, 18-26 筒
export const TOTAL_TILES = 108; // 27 * 4

export function tileSuit(code: TileCode): Suit {
  if (code < 9) return 'wan';
  if (code < 18) return 'tiao';
  return 'tong';
}

export function tileRank(code: TileCode): number {
  return (code % 9) + 1;
}

export function is258(code: TileCode): boolean {
  const r = tileRank(code);
  return r === 2 || r === 5 || r === 8;
}

export function is159(code: TileCode): boolean {
  const r = tileRank(code);
  return r === 1 || r === 5 || r === 9;
}

const CN_NUMS = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];

export function tileLabel(code: TileCode): string {
  const r = tileRank(code);
  const s = tileSuit(code);
  const suitCn = s === 'wan' ? '万' : s === 'tiao' ? '条' : '筒';
  return `${CN_NUMS[r - 1]}${suitCn}`;
}

export function createShuffledDeck(rng: () => number = Math.random): TileCode[] {
  const deck: TileCode[] = [];
  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    for (let copy = 0; copy < 4; copy++) {
      deck.push(code);
    }
  }
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = deck[i];
    deck[i] = deck[j];
    deck[j] = tmp;
  }
  return deck;
}

export function sortTiles(tiles: TileCode[]): TileCode[] {
  return [...tiles].sort((a, b) => a - b);
}

export function countTiles(tiles: TileCode[]): number[] {
  const counts = new Array<number>(TOTAL_TILE_TYPES).fill(0);
  for (const t of tiles) {
    if (t >= 0 && t < TOTAL_TILE_TYPES) counts[t]++;
  }
  return counts;
}

/**
 * Evaluate Changsha Qishou Hu (起手胡) on initial 13/14 tiles.
 */
export function evaluateQishouHu(hand: TileCode[]): string[] {
  const counts = countTiles(hand);
  const types: string[] = [];

  // 1. 大四喜: 4 of the same tile in opening hand
  if (counts.some((c) => c === 4)) {
    types.push('大四喜');
  }

  // 2. 板板胡: no 2, 5, 8 tiles in opening hand
  if (hand.length > 0 && hand.every((t) => !is258(t))) {
    types.push('板板胡');
  }

  // 3. 缺一色: missing at least one suit (wan, tiao, tong)
  const suits = new Set(hand.map(tileSuit));
  if (suits.size < 3) {
    types.push('缺一色');
  }

  // 4. 六六顺: at least 2 triplets (3+ of a tile) in opening hand
  const tripletCount = counts.filter((c) => c >= 3).length;
  if (tripletCount >= 2) {
    types.push('六六顺');
  }

  return types;
}

export interface StandardDecomposition {
  pair: TileCode;
  allTriplets: boolean;
}

function canFormMelds(counts: number[], remaining: number, allowSequences: boolean): boolean {
  if (remaining === 0) return true;
  let first = -1;
  for (let i = 0; i < TOTAL_TILE_TYPES; i++) {
    if (counts[i] > 0) {
      first = i;
      break;
    }
  }
  if (first === -1) return true;

  // Try triplet
  if (counts[first] >= 3) {
    counts[first] -= 3;
    if (canFormMelds(counts, remaining - 3, allowSequences)) {
      counts[first] += 3;
      return true;
    }
    counts[first] += 3;
  }

  // Try sequence within the same suit
  if (allowSequences) {
    const suitBase = Math.floor(first / 9) * 9;
    const rankIdx = first - suitBase;
    if (rankIdx <= 6 && counts[first + 1] > 0 && counts[first + 2] > 0) {
      counts[first]--;
      counts[first + 1]--;
      counts[first + 2]--;
      if (canFormMelds(counts, remaining - 3, allowSequences)) {
        counts[first]++;
        counts[first + 1]++;
        counts[first + 2]++;
        return true;
      }
      counts[first]++;
      counts[first + 1]++;
      counts[first + 2]++;
    }
  }

  return false;
}

/**
 * Find all valid standard (4 melds + 1 pair) decompositions of concealed tiles.
 */
export function findStandardDecompositions(hand: TileCode[]): StandardDecomposition[] {
  if (hand.length % 3 !== 2) return [];
  const counts = countTiles(hand);
  const results: StandardDecomposition[] = [];
  const remainingMelds = hand.length - 2;

  for (let pair = 0; pair < TOTAL_TILE_TYPES; pair++) {
    if (counts[pair] >= 2) {
      counts[pair] -= 2;
      const allTriplets = canFormMelds(counts, remainingMelds, false);
      const anyStandard = allTriplets || canFormMelds(counts, remainingMelds, true);
      counts[pair] += 2;

      if (anyStandard) {
        results.push({ pair, allTriplets });
      }
    }
  }
  return results;
}

export interface HuContext {
  isSelfDraw: boolean;
  kamoMode: boolean;
  isHaiDi?: boolean; // 海底捞月
  isGangShangKaiHua?: boolean; // 杠上开花
  isGangShangPao?: boolean; // 杠上炮（开杠补张打出点炮）
  isQiangGangHu?: boolean; // 抢杠胡
  isTianHu?: boolean; // 天胡
  isDiHu?: boolean; // 地胡
}

export interface HuResult {
  canHu: boolean;
  isDaHu: boolean;
  fanNames: string[];
  multiplier: number; // score multiplier (1 for XiaoHu, 6+ for DaHu)
  blockedByKaMo: boolean;
}

export function hasJiangJiangHu(hand: TileCode[], melds: Meld[]): boolean {
  const totalTileCount = hand.length + melds.length * 3;
  if (totalTileCount !== 14 || hand.length % 3 !== 2) return false;
  if (hand.length === 0) return false;
  for (const t of hand) {
    if (!is258(t)) return false;
  }
  for (const m of melds) {
    for (const t of m.tiles) {
      if (!is258(t)) return false;
    }
  }
  return true;
}

/**
 * Authentic Changsha Mahjong Hu evaluation with KaMo mode support.
 *
 * Rules:
 * - 平胡 (Xiao-Hu): standard 4 melds + 1 pair, pair MUST be 2/5/8.
 * - 大胡 (Da-Hu): NO 2/5/8 pair requirement! Includes:
 *   将将胡 (all 2/5/8 tiles, no shape needed),
 *   七小对 / 豪华七小对 (7 pairs, 14 concealed tiles),
 *   清一色 (single suit across hand + melds),
 *   碰碰胡 (all triplets/kongs + pair),
 *   海底捞月, 杠上开花, 抢杠胡, 天胡, 地胡, 全球人.
 * - 卡摸模式 (kamoMode):
 *   If !isSelfDraw (抓炮), pure 平胡 (isDaHu === false) is FORBIDDEN!
 *   Any 大胡 or 抢杠胡 can still be caught on discard.
 */
export function evaluateHu(hand: TileCode[], melds: Meld[], ctx: HuContext): HuResult {
  const totalTileCount = hand.length + melds.length * 3;
  if (totalTileCount !== 14 || hand.length % 3 !== 2) {
    return { canHu: false, isDaHu: false, fanNames: [], multiplier: 0, blockedByKaMo: false };
  }

  const allTiles: TileCode[] = [...hand];
  for (const m of melds) {
    allTiles.push(...m.tiles);
  }

  const counts = countTiles(hand);
  const fanNames: string[] = [];

  // 1. Check 将将胡 (every tile in hand and melds is 2, 5, or 8 - no standard shape required in Changsha!)
  const isJiangJiangHu = allTiles.length > 0 && allTiles.every(is258);

  // 2. Check 七小对 / 豪华七小对 (no melds, 7 pairs)
  let isQiDui = false;
  let fourCount = 0;
  if (melds.length === 0 && hand.length === 14) {
    let pairCount = 0;
    let validPairs = true;
    for (let i = 0; i < TOTAL_TILE_TYPES; i++) {
      if (counts[i] === 0) continue;
      if (counts[i] === 2) pairCount += 1;
      else if (counts[i] === 4) {
        pairCount += 2;
        fourCount += 1;
      } else {
        validPairs = false;
        break;
      }
    }
    if (validPairs && pairCount === 7) {
      isQiDui = true;
    }
  }

  // 3. Check standard decompositions
  const decomps = findStandardDecompositions(hand);
  const hasStandardShape = decomps.length > 0;
  const has258Pair = decomps.some((d) => is258(d.pair));

  // If neither standard shape, nor QiDui, nor JiangJiangHu -> cannot Hu
  if (!hasStandardShape && !isQiDui && !isJiangJiangHu) {
    return { canHu: false, isDaHu: false, fanNames: [], multiplier: 0, blockedByKaMo: false };
  }

  // Check suit uniformity (清一色)
  const suits = new Set(allTiles.map(tileSuit));
  const isQingYiSe = suits.size === 1;

  // Check 碰碰胡 (all exposed melds are peng/gang + concealed hand decomposes into triplets)
  const exposedNoChi = melds.every((m) => m.type !== 'chi');
  const isPengPengHu = exposedNoChi && decomps.some((d) => d.allTriplets);

  // Check 全球人 (all 4 melds exposed, single tile wait -> 大胡无需2/5/8作将!)
  const isQuanQiuRen = melds.length === 4 && hand.length === 2 && hand[0] === hand[1];

  if (isJiangJiangHu) fanNames.push('将将胡');
  if (isQiDui) {
    fanNames.push(fourCount > 0 ? '豪华七小对' : '七小对');
  }
  if (isQingYiSe) fanNames.push('清一色');
  if (isPengPengHu) fanNames.push('碰碰胡');
  if (isQuanQiuRen) fanNames.push('全球人');
  if (ctx.isHaiDi) fanNames.push('海底捞月');
  if (ctx.isGangShangKaiHua) fanNames.push('杠上开花');
  if (ctx.isGangShangPao) fanNames.push('杠上炮');
  if (ctx.isQiangGangHu) fanNames.push('抢杠胡');
  if (ctx.isTianHu) fanNames.push('天胡');
  if (ctx.isDiHu) fanNames.push('地胡');

  const isDaHu = fanNames.length > 0;

  // If not Da-Hu, must have standard shape WITH a 2/5/8 pair!
  if (!isDaHu) {
    if (!hasStandardShape || !has258Pair) {
      return { canHu: false, isDaHu: false, fanNames: [], multiplier: 0, blockedByKaMo: false };
    }
    // KaMo Mode check: Xiao-Hu cannot catch a discard (抓炮)!
    if (ctx.kamoMode && !ctx.isSelfDraw) {
      return { canHu: false, isDaHu: false, fanNames: ['平胡(卡摸禁抓炮)'], multiplier: 0, blockedByKaMo: true };
    }
    return {
      canHu: true,
      isDaHu: false,
      fanNames: ['平胡'],
      multiplier: ctx.isSelfDraw ? 2 : 1,
      blockedByKaMo: false,
    };
  }

  // Da-Hu scoring: each Da-Hu fan stacks! Base 6 points per Da-Hu fan (豪华七小对 counts as double)
  const daHuUnits = fanNames.reduce((acc, f) => acc + (f === '豪华七小对' ? 2 : 1), 0);
  const multiplier = daHuUnits * 6;

  return {
    canHu: true,
    isDaHu: true,
    fanNames,
    multiplier,
    blockedByKaMo: false,
  };
}

/**
 * Compute all Ting-Pai (waiting tiles) for a 3n+1 concealed hand.
 */
export function calculateTingInfo(
  hand: TileCode[],
  melds: Meld[],
  visibleTiles: TileCode[],
  kamoMode: boolean,
): TingCandidate[] {
  if (hand.length % 3 !== 1) return [];

  const ownTiles: TileCode[] = [...hand];
  for (const m of melds) ownTiles.push(...m.tiles);
  const ownCounts = countTiles(ownTiles);
  const visibleCounts = countTiles([...hand, ...visibleTiles]);
  const candidates: TingCandidate[] = [];

  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    // A player cannot physically hold a 5th copy of any tile
    if (ownCounts[code] >= 4) continue;
    const testHand = [...hand, code];
    const selfRes = evaluateHu(testHand, melds, { isSelfDraw: true, kamoMode });
    if (!selfRes.canHu) continue;

    const catchRes = evaluateHu(testHand, melds, { isSelfDraw: false, kamoMode });
    const remaining = Math.max(0, 4 - visibleCounts[code]);

    let modeTag: TingCandidate['modeTag'] = 'any';
    if (kamoMode) {
      modeTag = catchRes.canHu ? 'dahu_can_catch' : 'self_draw_only';
    }

    candidates.push({
      tile: code,
      remaining,
      isDaHu: selfRes.isDaHu,
      fanNames: selfRes.fanNames,
      modeTag,
    });
  }

  return candidates;
}

/**
 * Return valid Chi combinations from concealed hand for a discarded tile (from upper seat only).
 */
export function getChiOptions(hand: TileCode[], discarded: TileCode): [TileCode, TileCode][] {
  const counts = countTiles(hand);
  const suitBase = Math.floor(discarded / 9) * 9;
  const rankIdx = discarded - suitBase; // 0..8
  const options: [TileCode, TileCode][] = [];

  // (d-2, d-1, d)
  if (rankIdx >= 2 && counts[discarded - 2] > 0 && counts[discarded - 1] > 0) {
    options.push([discarded - 2, discarded - 1]);
  }
  // (d-1, d, d+1)
  if (rankIdx >= 1 && rankIdx <= 7 && counts[discarded - 1] > 0 && counts[discarded + 1] > 0) {
    options.push([discarded - 1, discarded + 1]);
  }
  // (d, d+1, d+2)
  if (rankIdx <= 6 && counts[discarded + 1] > 0 && counts[discarded + 2] > 0) {
    options.push([discarded + 1, discarded + 2]);
  }
  return options;
}

export function canPeng(hand: TileCode[], discarded: TileCode): boolean {
  let c = 0;
  for (const t of hand) if (t === discarded) c++;
  return c >= 2;
}

export function canMingGang(hand: TileCode[], discarded: TileCode): boolean {
  let c = 0;
  for (const t of hand) if (t === discarded) c++;
  return c >= 3;
}

export function getSelfGangOptions(
  hand: TileCode[],
  melds: Meld[],
): { anGang: TileCode[]; buGang: TileCode[] } {
  const counts = countTiles(hand);
  const anGang: TileCode[] = [];
  const buGang: TileCode[] = [];

  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    if (counts[code] === 4) anGang.push(code);
  }

  for (const m of melds) {
    if (m.type === 'peng' && counts[m.tiles[0]] >= 1) {
      buGang.push(m.tiles[0]);
    }
  }

  return { anGang, buGang };
}

export interface GangReplacementDrawResult {
  tile: TileCode;
  remainingWall: TileCode[];
  rolledDice: [number, number] | null;
  pickedIndex: number;
}

export interface GangMultiDrawResult {
  tiles: TileCode[];
  remainingWall: TileCode[];
  rolledDice: [number, number] | null;
  pickedIndices: number[];
}

/**
 * 长沙麻将「听牌才能掷骰 + 开杠掷骰摸 4 张」纯函数：
 * - 始终保留牌墙末尾最后 1 张作为海底牌（若 wall.length <= 1 则无法开杠补张，返回 null）。
 * - 未听牌 (isTing = false)：禁止掷骰 (rolledDice = null)，固定从非海底牌墙末尾补 1 张。
 * - 已听牌 (isTing = true)：掷两枚骰子，按点数之和从非海底牌墙末尾倒数连续摸取最多 4 张补张牌（同样保留最后 1 张海底牌）。
 */
export function drawGangReplacementTiles(
  wall: TileCode[],
  isTing: boolean,
  diceRoll?: [number, number],
  tingDrawCount = 4,
): GangMultiDrawResult | null {
  if (wall.length <= 1) return null;

  // Preserve wall[wall.length - 1] as the final HaiDi (海底) tile
  const drawableCount = wall.length - 1;
  const remainingWall = wall.slice();

  if (!isTing) {
    const pickedIndex = drawableCount - 1;
    const [tile] = remainingWall.splice(pickedIndex, 1);
    return {
      tiles: [tile],
      remainingWall,
      rolledDice: null,
      pickedIndices: [pickedIndex],
    };
  }

  const d1 = Math.max(1, Math.min(6, Math.floor(diceRoll?.[0] ?? 1)));
  const d2 = Math.max(1, Math.min(6, Math.floor(diceRoll?.[1] ?? 1)));
  const rolledDice: [number, number] = [d1, d2];
  const diceSum = d1 + d2;
  const countToDraw = Math.min(Math.max(1, tingDrawCount), drawableCount);
  const tiles: TileCode[] = [];
  const pickedIndices: number[] = [];

  for (let i = 0; i < countToDraw; i++) {
    const currentDrawable = remainingWall.length - 1; // keep final HaiDi untouched!
    if (currentDrawable <= 0) break;
    const offsetFromTail = (diceSum - 1) % currentDrawable;
    const pickIdx = currentDrawable - 1 - offsetFromTail;
    const [tile] = remainingWall.splice(pickIdx, 1);
    tiles.push(tile);
    pickedIndices.push(pickIdx);
  }

  return {
    tiles,
    remainingWall,
    rolledDice,
    pickedIndices,
  };
}

/**
 * Single-tile convenience wrapper (preserved for backwards compatibility).
 */
export function drawGangReplacementTile(
  wall: TileCode[],
  isTing: boolean,
  diceRoll?: [number, number],
): GangReplacementDrawResult | null {
  const res = drawGangReplacementTiles(wall, isTing, diceRoll, 1);
  if (!res || res.tiles.length === 0) return null;
  return {
    tile: res.tiles[0],
    remainingWall: res.remainingWall,
    rolledDice: res.rolledDice,
    pickedIndex: res.pickedIndices[0],
  };
}

/**
 * 108-tile conservation audit: verifies total tile count === 108 and NO tile code (0..26) exceeds 4 copies!
 */
export function validateTileConservation(allTileGroups: TileCode[][]): {
  valid: boolean;
  total: number;
  violations: { tile: TileCode; count: number }[];
} {
  const counts = new Array<number>(TOTAL_TILE_TYPES).fill(0);
  let total = 0;
  for (const group of allTileGroups) {
    for (const t of group) {
      total += 1;
      if (t >= 0 && t < TOTAL_TILE_TYPES) {
        counts[t] += 1;
      }
    }
  }
  const violations: { tile: TileCode; count: number }[] = [];
  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    if (counts[code] !== 4) {
      violations.push({ tile: code, count: counts[code] });
    }
  }
  return {
    valid: total === TOTAL_TILES && violations.length === 0,
    total,
    violations,
  };
}

/**
 * Zha-Niao (扎鸟): draw N tiles from wall, 1/5/9 count as hits.
 */
export function evaluateZhaNiao(
  wall: TileCode[],
  birdCount: 0 | 2 | 4 | 6,
): { birds: { tile: TileCode; isHit: boolean }[]; hits: number } {
  const drawCount = Math.min(birdCount, wall.length);
  const birds: { tile: TileCode; isHit: boolean }[] = [];
  let hits = 0;
  for (let i = 0; i < drawCount; i++) {
    const tile = wall[i];
    const hit = is159(tile);
    if (hit) hits++;
    birds.push({ tile, isHit: hit });
  }
  return { birds, hits };
}

/**
 * Evaluate hand quality score for AI discard choice.
 * Prefers keeping 2/5/8 pairs, triplets, sequences, and chasing Ting-Pai.
 */
function scoreHand13(hand: TileCode[], melds: Meld[], visible: TileCode[], kamoMode: boolean): number {
  const ting = calculateTingInfo(hand, melds, visible, kamoMode);
  if (ting.length > 0) {
    const totalRem = ting.reduce((s, t) => s + t.remaining, 0);
    const hasDaHu = ting.some((t) => t.isDaHu);
    return 1000 + totalRem * 40 + (hasDaHu ? 250 : 0);
  }

  const counts = countTiles(hand);
  let score = 0;
  let pair258Bonus = 0;

  for (let i = 0; i < TOTAL_TILE_TYPES; i++) {
    const c = counts[i];
    if (c === 0) continue;
    if (c >= 3) score += 60;
    else if (c === 2) {
      score += 28;
      if (is258(i)) pair258Bonus = Math.max(pair258Bonus, 32);
    }

    // Adjacency synergy within suit
    const suitBase = Math.floor(i / 9) * 9;
    const rank = i - suitBase;
    if (rank <= 7 && counts[i + 1] > 0) score += 16;
    if (rank <= 6 && counts[i + 2] > 0) score += 8;
  }

  // Qingyise affinity
  const suitCounts = [0, 0, 0];
  for (const t of hand) suitCounts[Math.floor(t / 9)]++;
  for (const m of melds) suitCounts[Math.floor(m.tiles[0] / 9)] += 3;
  const maxSuit = Math.max(...suitCounts);
  if (maxSuit >= 9) score += (maxSuit - 8) * 28;

  // Jiang-Jiang Hu (all 2/5/8) affinity: encourage preserving 2/5/8 tiles when close to all-2/5/8
  const meldsAll258 = melds.every((m) => m.tiles.every(is258));
  if (meldsAll258) {
    let count258 = melds.length * 3;
    for (const t of hand) {
      if (is258(t)) count258++;
    }
    if (count258 >= 9) {
      score += (count258 - 8) * 42;
    }
  }

  return score + pair258Bonus;
}

export function chooseAIDiscard(
  hand14: TileCode[],
  melds: Meld[],
  visible: TileCode[],
  kamoMode: boolean,
): TileCode {
  if (hand14.length === 0) return 0;
  let bestTile = hand14[hand14.length - 1];
  let bestScore = -Infinity;
  const tried = new Set<TileCode>();

  for (let i = 0; i < hand14.length; i++) {
    const candidate = hand14[i];
    if (tried.has(candidate)) continue;
    tried.add(candidate);

    const remaining = hand14.slice(0, i).concat(hand14.slice(i + 1));
    const s = scoreHand13(remaining, melds, visible, kamoMode);
    // Slight preference to discard edge isolated tiles (1 or 9) on ties
    const r = tileRank(candidate);
    const edgeTieBreak = r === 1 || r === 9 ? 1.5 : 0;
    if (s + edgeTieBreak > bestScore) {
      bestScore = s + edgeTieBreak;
      bestTile = candidate;
    }
  }
  return bestTile;
}
