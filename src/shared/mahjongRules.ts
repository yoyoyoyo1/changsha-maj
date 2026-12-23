import type { Bird, Meld, Suit, TileCode, TingCandidate } from './types.ts';

export const TOTAL_TILE_TYPES = 27; // 0-8 万, 9-17 条, 18-26 筒
export const TOTAL_TILES = 108; // 27 * 4

/** 按牌码所在区间取得花色。 */
export function tileSuit(code: TileCode): Suit {
  if (code < 9) return 'wan';
  if (code < 18) return 'tiao';
  return 'tong';
}

/** 返回一至九的牌面点数。 */
export function tileRank(code: TileCode): number {
  return (code % 9) + 1;
}

/** 判断能否作为平胡将牌。 */
export function is258(code: TileCode): boolean {
  const r = tileRank(code);
  return r === 2 || r === 5 || r === 8;
}

/** 判断是否命中赢家本位。 */
export function is159(code: TileCode): boolean {
  const r = tileRank(code);
  return r === 1 || r === 5 || r === 9;
}

const CN_NUMS = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];

/** 生成中文牌名。 */
export function tileLabel(code: TileCode): string {
  const r = tileRank(code);
  const s = tileSuit(code);
  const suitCn = s === 'wan' ? '万' : s === 'tiao' ? '条' : '筒';
  return `${CN_NUMS[r - 1]}${suitCn}`;
}

/** 每种四张，原地洗匀新牌。 */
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

/** 复制并按花色、点数理牌。 */
export function sortTiles(tiles: TileCode[]): TileCode[] {
  return [...tiles].sort((a, b) => a - b);
}

/** 按牌码计数，跳过暗牌占位符。 */
export function countTiles(tiles: TileCode[]): number[] {
  const counts = new Array<number>(TOTAL_TILE_TYPES).fill(0);
  for (const t of tiles) {
    if (Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES) counts[t]++;
  }
  return counts;
}

/** 同时核验暗手、副露形状及实体牌张数。杠有四张实体牌，只按一组面子拆解。 */
function validPhysicalHand(hand: TileCode[], melds: Meld[]): boolean {
  const counts = new Uint8Array(TOTAL_TILE_TYPES);
  for (const t of hand) {
    if (!Number.isInteger(t) || t < 0 || t >= TOTAL_TILE_TYPES || ++counts[t] > 4) return false;
  }
  for (const { type, tiles } of melds) {
    for (const t of tiles) {
      if (!Number.isInteger(t) || t < 0 || t >= TOTAL_TILE_TYPES || ++counts[t] > 4) return false;
    }
    if (type === 'chi') {
      const [a,b,c] = sortTiles(tiles);
      if (tiles.length !== 3 || tileSuit(a) !== tileSuit(c) || b !== a + 1 || c !== b + 1) return false;
    } else {
      if (type !== 'peng' && type !== 'an_gang' && type !== 'ming_gang' && type !== 'bu_gang') return false;
      if (tiles.length !== (type === 'peng' ? 3 : 4) || tiles.some(t => t !== tiles[0])) return false;
    }
  }
  return true;
}

/** 庄家十四张、闲家十三张才能申报起手奖励。 */
export function evaluateQishouHu(hand: TileCode[]): string[] {
  if ((hand.length !== 13 && hand.length !== 14) || !validPhysicalHand(hand, [])) return [];
  const counts = countTiles(hand);
  const types: string[] = [];

  // 大四喜与六六顺分别计奖。
  if (counts.some((c) => c === 4)) {
    types.push('大四喜');
  }

  if (hand.every((t) => !is258(t))) {
    types.push('板板胡');
  }

  const suits = new Set(hand.map(tileSuit));
  if (suits.size < 3) {
    types.push('缺一色');
  }

  const tripletCount = counts.filter((c) => c >= 3).length;
  if (tripletCount >= 2) {
    types.push('六六顺');
  }

  return types;
}

/**
 * 提取起手胡或中途四喜中真正参与成型的牌（用于亮牌一回合）：
 * - 板板胡 / 缺一色：全手牌均参与校验，整手亮出；
 * - 大四喜 / 中途四喜：仅亮出对应的 4 张同牌（双四喜则 8 张）；
 * - 六六顺：仅亮出所有参与的刻子（每个刻子 3 张）；
 * - 复合牌型（如大四喜 + 六六顺）：按牌码取所需张数最大值合并。
 */
export function getQishouRevealTiles(
  hand: TileCode[],
  types: string[],
  sixiTile?: TileCode,
): TileCode[] {
  if (types.includes('板板胡') || types.includes('缺一色')) {
    return sortTiles(hand);
  }
  const counts = countTiles(hand);
  const need = new Array<number>(TOTAL_TILE_TYPES).fill(0);

  if (sixiTile !== undefined && sixiTile >= 0 && sixiTile < TOTAL_TILE_TYPES && counts[sixiTile] >= 4) {
    need[sixiTile] = Math.max(need[sixiTile], 4);
  }
  if (types.includes('大四喜') || (types.includes('中途四喜') && sixiTile === undefined)) {
    for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
      if (counts[code] >= 4) need[code] = Math.max(need[code], 4);
    }
  }
  if (types.includes('六六顺')) {
    for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
      if (counts[code] >= 3) need[code] = Math.max(need[code], 3);
    }
  }

  const revealed: TileCode[] = [];
  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    const qty = Math.min(counts[code], need[code]);
    for (let k = 0; k < qty; k++) revealed.push(code);
  }
  return revealed;
}

/** 合并同回合内新旧亮牌并按当前暗手张数上限裁剪，保证亮牌始终是暗手的真实子集。 */
export function mergeRevealTiles(
  existing: TileCode[],
  added: TileCode[],
  currentHand: TileCode[],
): TileCode[] {
  const handCounts = countTiles(currentHand);
  const prevCounts = countTiles(existing);
  const addCounts = countTiles(added);
  const merged: TileCode[] = [];
  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    const qty = Math.min(handCounts[code], Math.max(prevCounts[code], addCounts[code]));
    for (let k = 0; k < qty; k++) merged.push(code);
  }
  return merged;
}

/** 从亮牌列表中扣除已打出或已副露的对应牌张，并按剩余暗手张数裁剪。 */
export function consumeRevealTiles(
  reveal: TileCode[],
  removed: TileCode[],
  remainingHand?: TileCode[],
): TileCode[] {
  if (reveal.length === 0) return [];
  const next = [...reveal];
  for (const tile of removed) {
    const idx = next.indexOf(tile);
    if (idx !== -1) next.splice(idx, 1);
  }
  if (!remainingHand) return sortTiles(next);
  const handCounts = countTiles(remainingHand);
  const revealCounts = countTiles(next);
  const clamped: TileCode[] = [];
  for (let code = 0; code < TOTAL_TILE_TYPES; code++) {
    const qty = Math.min(handCounts[code], revealCounts[code]);
    for (let k = 0; k < qty; k++) clamped.push(code);
  }
  return clamped;
}

export interface StandardDecomposition {
  pair: TileCode;
  allTriplets: boolean;
}

/** 按最小剩余牌回溯拆刻子及同花色顺子，返回前恢复计数。 */
function canFormMelds(counts: number[], remaining: number, allowSequences: boolean): boolean {
  if (remaining === 0) return true;
  let first = -1;
  for (let i = 0; i < TOTAL_TILE_TYPES; i++) {
    if (counts[i] > 0) {
      first = i;
      break;
    }
  }
  if (first === -1) return false;

  // 优先拆刻子。
  if (counts[first] >= 3) {
    counts[first] -= 3;
    if (canFormMelds(counts, remaining - 3, allowSequences)) {
      counts[first] += 3;
      return true;
    }
    counts[first] += 3;
  }

  // 顺子不能跨花色。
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

/** 枚举所有可能的对子及剩余牌的拆法。 */
export function findStandardDecompositions(hand: TileCode[]): StandardDecomposition[] {
  if (hand.length > 14 || hand.length % 3 !== 2) return [];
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
  multiplier: number; // score multiplier (1 for XiaoHu, 4+ for DaHu)
  blockedByKaMo: boolean;
}

/** 将将胡只限制所有实体牌均为二五八，不要求标准面子。 */
export function hasJiangJiangHu(hand: TileCode[], melds: Meld[]): boolean {
  const totalTileCount = hand.length + melds.length * 3;
  if (totalTileCount !== 14 || hand.length % 3 !== 2) return false;
  if (!validPhysicalHand(hand, melds)) return false;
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

/** 验证胡牌。平胡须二五八作将，卡摸只限制平胡抓炮，大胡不受这两项限制。 */
export function evaluateHu(hand: TileCode[], melds: Meld[], ctx: HuContext): HuResult {
  const totalTileCount = hand.length + melds.length * 3;
  if (totalTileCount !== 14 || hand.length % 3 !== 2 || !validPhysicalHand(hand, melds)) {
    return { canHu: false, isDaHu: false, fanNames: [], multiplier: 0, blockedByKaMo: false };
  }

  const allTiles: TileCode[] = [...hand];
  for (const m of melds) {
    allTiles.push(...m.tiles);
  }

  const counts = countTiles(hand);
  const fanNames: string[] = [];

  // 将将胡和七小对独立于四面子一将的拆法。
  const isJiangJiangHu = allTiles.length > 0 && allTiles.every(is258);

  // 七小对只允许门清，四张相同牌按两对计算。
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

  // 同一副牌可能有多种将牌，不能只检查第一种。
  const decomps = findStandardDecompositions(hand);
  const hasStandardShape = decomps.length > 0;
  const has258Pair = decomps.some((d) => is258(d.pair));

  if (!hasStandardShape && !isQiDui && !isJiangJiangHu) {
    return { canHu: false, isDaHu: false, fanNames: [], multiplier: 0, blockedByKaMo: false };
  }

  // 清一色与碰碰胡都要计入副露。
  const suits = new Set(allTiles.map(tileSuit));
  const isQingYiSe = suits.size === 1;

  const exposedNoChi = melds.every((m) => m.type !== 'chi');
  const isPengPengHu = exposedNoChi && decomps.some((d) => d.allTriplets);

  // 沿用项目口径，四组副露包含暗杠。
  const isQuanQiuRen = melds.length === 4 && hand.length === 2 && hand[0] === hand[1];

  if (isJiangJiangHu) fanNames.push('将将胡');
  if (isQiDui) {
    fanNames.push(fourCount > 0 ? '豪华七小对' : '七小对');
  }
  if (isQingYiSe) fanNames.push('清一色');
  if (isPengPengHu) fanNames.push('碰碰胡');
  if (isQuanQiuRen) fanNames.push('全球人');
  if (ctx.isHaiDi) fanNames.push(ctx.isSelfDraw ? '海底捞月' : '海底炮');
  if (ctx.isGangShangKaiHua) fanNames.push('杠上开花');
  if (ctx.isGangShangPao) fanNames.push('杠上炮');
  if (ctx.isQiangGangHu) fanNames.push('抢杠胡');
  if (ctx.isTianHu) fanNames.push('天胡');
  if (ctx.isDiHu) fanNames.push('地胡');

  const isDaHu = fanNames.length > 0;

  // 平胡须二五八作将。
  if (!isDaHu) {
    if (!hasStandardShape || !has258Pair) {
      return { canHu: false, isDaHu: false, fanNames: [], multiplier: 0, blockedByKaMo: false };
    }
    if (ctx.kamoMode && !ctx.isSelfDraw) {
      return { canHu: false, isDaHu: false, fanNames: ['平胡(卡摸禁抓炮)'], multiplier: 0, blockedByKaMo: true };
    }
    return {
      canHu: true,
      isDaHu: false,
      fanNames: ['平胡'],
      multiplier: 1,
      blockedByKaMo: false,
    };
  }

  // 豪华七小对按两项大胡计算，每项大胡基础 4 分。
  const daHuUnits = fanNames.reduce((acc, f) => acc + (f === '豪华七小对' ? 2 : 1), 0);
  const multiplier = daHuUnits * 4;

  return {
    canHu: true,
    isDaHu: true,
    fanNames,
    multiplier,
    blockedByKaMo: false,
  };
}

/** 枚举听口，公开牌只影响剩余张数，不改变听牌资格。 */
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
    // 自己已占满四张时不存在第五张。
    if (ownCounts[code] >= 4) continue;
    const testHand = [...hand, code];
    const selfRes = evaluateHu(testHand, melds, { isSelfDraw: true, kamoMode });
    if (!selfRes.canHu) continue;

    // 同一牌型在卡摸模式下只有大胡可抓炮，无须再次拆牌。
    const remaining = Math.max(0, 4 - visibleCounts[code]);

    let modeTag: TingCandidate['modeTag'] = 'any';
    if (kamoMode) {
      modeTag = selfRes.isDaHu ? 'dahu_can_catch' : 'self_draw_only';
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

export interface DiscardTingOption {
  discardTile: TileCode;
  waits: TingCandidate[];
  totalRemaining: number;
  hasDaHu: boolean;
}

/** 14 张出牌阶段枚举所有打出后即可听牌的候选打张与听口，按总余张与大胡优先排序。 */
export function calculateDiscardTingOptions(
  fullHand: TileCode[],
  melds: Meld[],
  visibleTiles: TileCode[],
  kamoMode: boolean,
): DiscardTingOption[] {
  if (fullHand.length % 3 !== 2 || fullHand.length + melds.length * 3 !== 14) return [];

  const seen = new Set<TileCode>();
  const options: DiscardTingOption[] = [];

  for (let i = 0; i < fullHand.length; i++) {
    const discardTile = fullHand[i];
    if (seen.has(discardTile)) continue;
    seen.add(discardTile);

    const nextHand = fullHand.slice();
    nextHand.splice(i, 1);
    const waits = calculateTingInfo(nextHand, melds, [...visibleTiles, discardTile], kamoMode);
    if (waits.length === 0) continue;

    const totalRemaining = waits.reduce((sum, w) => sum + w.remaining, 0);
    const hasDaHu = waits.some((w) => w.isDaHu);
    options.push({ discardTile, waits, totalRemaining, hasDaHu });
  }

  options.sort(
    (a, b) =>
      b.totalRemaining - a.totalRemaining ||
      Number(b.hasDaHu) - Number(a.hasDaHu) ||
      b.waits.length - a.waits.length ||
      a.discardTile - b.discardTile,
  );
  return options;
}

/** 枚举上家弃牌可吃的全部组合。 */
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

/** 判断暗手是否能碰。 */
export function canPeng(hand: TileCode[], discarded: TileCode): boolean {
  let c = 0;
  for (const t of hand) if (t === discarded) c++;
  return c >= 2;
}

/** 判断暗手能否与弃牌组成明杠。 */
export function canMingGang(hand: TileCode[], discarded: TileCode): boolean {
  let c = 0;
  for (const t of hand) if (t === discarded) c++;
  return c === 3;
}

/** 按完整暗手枚举暗杠与加杠，可识别暂缓到后续回合的杠牌。 */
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

/** 只判断是否听牌，命中第一张即返回，排除自己已占满四张的牌。 */
export function isTing(hand: TileCode[], melds: Meld[]): boolean {
  if (hand.length + melds.length * 3 !== 13) return false;
  const counts = countTiles(hand);
  for (const meld of melds) for (const t of meld.tiles) counts[t]++;
  for (let t = 0; t < TOTAL_TILE_TYPES; t++) {
    if (counts[t] < 4 && evaluateHu([...hand, t], melds, { isSelfDraw: true, kamoMode: false }).canHu) return true;
  }
  return false;
}

/** 验证开杠（排除开杠牌并落成杠副露）后处于听牌状态，模拟副露时不修改实际手牌。 */
export function canKaiShai(
  hand: TileCode[], drawn: TileCode | null, melds: Meld[], tile: TileCode,
  type: 'an_gang' | 'ming_gang' | 'bu_gang',
): boolean {
  if (type !== 'an_gang' && type !== 'ming_gang' && type !== 'bu_gang') return false;
  if (type === 'ming_gang' && drawn !== null) return false;
  const after = drawn === null ? [...hand] : [...hand, drawn];
  const expectedBefore = type === 'ming_gang' ? 13 : 14;
  if (after.length + melds.length * 3 !== expectedBefore) return false;
  const needed = type === 'an_gang' ? 4 : type === 'ming_gang' ? 3 : 1;
  for (let i = 0; i < needed; i++) {
    const index = after.indexOf(tile);
    if (index < 0) return false;
    after.splice(index, 1);
  }
  const next = [...melds];
  const gang: Meld = { type, tiles: [tile, tile, tile, tile] };
  if (type === 'bu_gang') {
    const index = next.findIndex(m => m.type === 'peng' && m.tiles[0] === tile);
    if (index < 0) return false;
    next[index] = gang;
  } else next.push(gang);
  return isTing(after, next);
}

/** 核验实体牌总数与二十七种牌各四张的约束。 */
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
      if (Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES) {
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

/** 从赢家视角定位鸟牌。海底只有一张实体鸟，计两次命中。 */
export function evaluateZhaNiao(
  wall: TileCode[], birdCount: number, winner: number, seaTile?: TileCode,
): Bird[] {
  const tiles = seaTile === undefined ? wall.slice(0, birdCount) : [seaTile];
  return tiles.map(tile => ({
    tile,
    targetSeat: (winner + tileRank(tile) - 1) % 4,
    times: seaTile === undefined ? 1 : 2,
  }));
}

/** 自摸逐家计算，点炮仅放炮者付款，命中赢家的鸟作用于所有付款者。 */
export function scoreBirds(base: number, winner: number, loser: number | null, birds: Bird[]) {
  const deltas: [number, number, number, number] = [0, 0, 0, 0];
  for (let seat = 0; seat < 4; seat++) {
    if (seat === winner || (loser !== null && loser !== seat)) continue;
    let hits = 0;
    for (const bird of birds) {
      if (bird.targetSeat === winner || bird.targetSeat === seat) hits += bird.times;
    }
    deltas[seat] = -base * 2 ** hits;
    deltas[winner] -= deltas[seat];
  }
  return deltas;
}

/** 起手胡/四喜摇两粒骰子按小胡基础分（每项 1 分）与抓鸟方位规则计分。 */
export function scoreQishouDice(
  winner: number,
  dice: [number, number],
  baseUnits = 1,
): { targetSeats: [number, number]; deltas: [number, number, number, number] } {
  const birds: Bird[] = dice.map((d) => ({
    tile: d - 1,
    targetSeat: (winner + d - 1) % 4,
    times: 1,
  }));
  return {
    targetSeats: [birds[0].targetSeat, birds[1].targetSeat],
    deltas: scoreBirds(Math.max(1, baseUnits), winner, null, birds),
  };
}

/** 四喜摇两粒骰子按小胡基础分（1分）与抓鸟方位规则计分。 */
export function scoreSiXiDice(
  winner: number,
  dice: [number, number],
): { targetSeats: [number, number]; deltas: [number, number, number, number] } {
  return scoreQishouDice(winner, dice, 1);
}

export { chooseAIDiscard } from './mahjongAI.ts';
