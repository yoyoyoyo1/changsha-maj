import type { Meld } from './types.ts';

// 单色表三个区域依次表示不带将、带 258 将、带任意将。每区下标是面子数 0~4。
const JIANG = 5;
const ANY_PAIR = 10;
const END = new Uint8Array(15).fill(99);
END[0] = 0;
const suitCache = new Map<number, Uint8Array>();
let installedCosts: Uint8Array | undefined;

/** 离线线程可注册只读的五进制单色表。网页和房间默认沿用按需计算。 */
export function installSuitCosts(table: Uint8Array): void {
  if (table.length !== 5 ** 9 * 15) throw new RangeError('单色表尺寸错误');
  installedCosts = table;
}

/** 保留原始动态规划作为独立校验基准，不经过预计算表。 */
export function referenceSuitCosts(key: number): Uint8Array {
  return suitCosts(key);
}

/** 读取一门花色的 15 项目标距离，离线模拟只做定长查表。 */
function lookupCosts(key: number): Uint8Array {
  return installedCosts ? installedCosts.subarray(key * 15, key * 15 + 15) : suitCosts(key);
}

/**
 * 从一到九枚举目标牌型，求各类目标最少需要再摸几张。多余手牌可舍弃。
 * 五进制的每一位表示对应牌的张数。前两位起的顺子对本位和下一位还有占用，
 * 连同新顺子、刻子、对子一起计数，每种牌最多用四张，避免把四张拆作五张。
 */
function suitCosts(key: number, rank = 0, used = 0, next = 0): Uint8Array {
  if (rank === 9) return END;
  const cacheKey = key * 256 + rank * 25 + used * 5 + next;
  const cached = suitCache.get(cacheKey);
  if (cached) return cached;

  const costs = new Uint8Array(15).fill(99);
  const count = key % 5;
  const maxRuns = rank < 7 ? 4 - used : 0;
  for (let runs = 0; runs <= maxRuns; runs++) {
    const rest = suitCosts(Math.floor(key / 5), rank + 1, next + runs, runs);
    const needed = used + runs;
    for (let groups = runs; groups <= 4; groups++) {
      const left = groups - runs;
      const missing = Math.max(0, needed - count);
      // 本位只有顺子，或在此取一对作将。
      costs[groups] = Math.min(costs[groups], missing + rest[left]);
      costs[JIANG + groups] = Math.min(costs[JIANG + groups], missing + rest[JIANG + left]);
      costs[ANY_PAIR + groups] = Math.min(costs[ANY_PAIR + groups], missing + rest[ANY_PAIR + left]);
      if (needed <= 2) {
        const pairCost = Math.max(0, needed + 2 - count) + rest[left];
        if (rank % 3 === 1) costs[JIANG + groups] = Math.min(costs[JIANG + groups], pairCost);
        costs[ANY_PAIR + groups] = Math.min(costs[ANY_PAIR + groups], pairCost);
      }

      // 本位另取一个刻子，将必须交给后面的位数。
      if (needed <= 1 && left > 0) {
        const tripletCost = Math.max(0, needed + 3 - count);
        costs[groups] = Math.min(costs[groups], tripletCost + rest[left - 1]);
        costs[JIANG + groups] = Math.min(costs[JIANG + groups], tripletCost + rest[JIANG + left - 1]);
        costs[ANY_PAIR + groups] = Math.min(costs[ANY_PAIR + groups], tripletCost + rest[ANY_PAIR + left - 1]);
      }
    }
  }

  // 只缓存与对局无关的单色牌型，限制常驻服务进程的内存。
  if (suitCache.size >= 65536) suitCache.clear();
  suitCache.set(cacheKey, costs);
  return costs;
}

export interface HandDistanceDetail {
  shanten: number;
  big: number;
  normal: number;
  qiDui: number;
  jiangJiang: number;
  qingYiSe: number;
  qingYiSeSuit: number;
  pengPeng: number;
}

/** 固定副露后反复试打、试摸。向听数为还需进张数减一，听牌为 0，已胡为 -1。 */
export class HandDistance {
  private readonly groups: number;
  private readonly canTriplets: boolean;
  private readonly canJiang: boolean;
  private readonly pureSuit: number;

  /** 副露锁定了花色、能否做碰碰胡、能否做将将胡。暗杠也算一组。 */
  constructor(melds: Meld[]) {
    this.groups = 4 - melds.length;
    this.canTriplets = melds.every(m => m.type !== 'chi');
    this.canJiang = melds.every(m => m.tiles.every(t => t % 3 === 1));
    const suit = melds.length ? Math.floor(melds[0].tiles[0] / 9) : -1;
    this.pureSuit = melds.every(m => Math.floor(m.tiles[0] / 9) === suit) ? suit : -2;
  }

  /** 计算普通摸打的结构向听与各大胡路线距离。公开耗尽的牌在进张统计时剔除。 */
  evaluateDetailed(counts: number[]): HandDistanceDetail {
    let singles = 0, doubles = 0, triples = 0, pairs = 0, jiang = 0;
    let wan = 0, tiao = 0, tong = 0;
    for (let i = 8; i >= 0; i--) {
      wan = wan * 5 + counts[i];
      tiao = tiao * 5 + counts[i + 9];
      tong = tong * 5 + counts[i + 18];
    }
    for (let i = 0; i < 27; i++) {
      const n = counts[i];
      if (!n) continue;
      if (i % 3 === 1) jiang += n;
      pairs += n >> 1; // 豪华七小对的四张按两对。
      if (n >= 3) triples++;
      else if (n === 2) doubles++;
      else singles++;
    }

    const a = lookupCosts(wan), b = lookupCosts(tiao), c = lookupCosts(tong);
    const groups = this.groups;
    let normal = 99;
    // 枚举三门各出几个面子，平胡须由其中一门提供 258 将。
    for (let i = 0; i <= groups; i++) {
      for (let j = 0; i + j <= groups; j++) {
        const k = groups - i - j;
        normal = Math.min(normal,
          a[JIANG + i] + b[j] + c[k],
          a[i] + b[JIANG + j] + c[k],
          a[i] + b[j] + c[JIANG + k]);
      }
    }

    // 大胡不限将。全求人只需凑齐任意一对，清一色的面子与将必须来自同一门。
    const qiDui = groups === 4 ? 7 - pairs : 99;
    const jiangJiang = this.canJiang ? 3 * groups + 2 - jiang : 99;

    let qingYiSe = 99;
    let qingYiSeSuit = -1;
    if (groups === 0 || this.pureSuit === -1) {
      const costs = [a[ANY_PAIR + groups], b[ANY_PAIR + groups], c[ANY_PAIR + groups]];
      for (let s = 0; s < 3; s++) {
        if (costs[s] < qingYiSe) {
          qingYiSe = costs[s];
          qingYiSeSuit = s;
        }
      }
    } else if (this.pureSuit >= 0) {
      const pure = this.pureSuit === 0 ? a : this.pureSuit === 1 ? b : c;
      qingYiSe = pure[ANY_PAIR + groups];
      qingYiSeSuit = this.pureSuit;
    }

    let pengPeng = 99;
    if (this.canTriplets) {
      // 先留整刻。剩余的对子和单张占用面子或将时，分别都能省两张、一张。
      const kept = Math.min(triples, groups);
      const slots = groups - kept + 1;
      const keptPairs = Math.min(slots, doubles + triples - kept);
      const overlap = 3 * kept + 2 * keptPairs + Math.min(slots - keptPairs, singles);
      pengPeng = 3 * groups + 2 - overlap;
    }

    const big = Math.min(qiDui, jiangJiang, qingYiSe, pengPeng);
    return {
      shanten: Math.min(normal, big) - 1,
      big: big - 1,
      normal: normal - 1,
      qiDui: qiDui - 1,
      jiangJiang: jiangJiang - 1,
      qingYiSe: qingYiSe - 1,
      qingYiSeSuit,
      pengPeng: pengPeng - 1,
    };
  }

  /** 计算普通摸打的结构向听。公开耗尽的牌在进张统计时剔除，事件大胡由服务端判定。 */
  evaluate(counts: number[]): { shanten: number; big: number } {
    const d = this.evaluateDetailed(counts);
    return { shanten: d.shanten, big: d.big };
  }
}
