import type { Meld } from '../../shared/types.ts';
import type { SuitTable } from './suitTable.ts';

export interface Efficiency {
  shanten: number;
  big: number;
  normal: number;
  mask: number;
  bigMask: number;
  qingYiSe: number;
  jiangJiang: number;
  qiDui: number;
  pengPeng: number;
}

/** 固定本人的副露后，反复检查舍牌方案。位图第 t 位表示牌码 t 能让结构向听下降。 */
export class FastHand {
  private readonly table: SuitTable;
  private readonly groups: number;
  private readonly triplets: boolean;
  private readonly jiang: boolean;
  private readonly pure: number;

  /** 副露限制碰碰胡、将将胡和清一色。四组副露后全球人接受任意将。 */
  constructor(table: SuitTable, melds: Meld[]) {
    this.table = table;
    this.groups = 4 - melds.length;
    this.triplets = melds.every(m => m.type !== 'chi');
    this.jiang = melds.every(m => m.tiles.every(t => t % 3 === 1));
    const suit = melds.length ? Math.floor(melds[0].tiles[0] / 9) : -1;
    this.pure = !this.groups || !melds.length ? -1 :
      melds.every(m => Math.floor(m.tiles[0] / 9) === suit) ? suit : -2;
  }

  /** 一张摸牌至多降低一向听，所以只需合并当前所有最优拆法的进张位图。 */
  evaluate(counts: number[]): Efficiency {
    const { costs, draws } = this.table;
    const groups = this.groups;
    let a = 0, b = 0, c = 0;
    for (let r = 8; r >= 0; r--) {
      a = a * 5 + counts[r];
      b = b * 5 + counts[r + 9];
      c = c * 5 + counts[r + 18];
    }
    a *= 15;
    b *= 15;
    c *= 15;

    // 平胡由其中一门提供二五八将，三门面子数之和固定。
    let normal = 99, normalMask = 0;
    for (let i = 0; i <= groups; i++) {
      for (let j = 0; i + j <= groups; j++) {
        const x = a + i, y = b + j, z = c + groups - i - j;
        const wan = costs[x + 5] + costs[y] + costs[z];
        const tiao = costs[x] + costs[y + 5] + costs[z];
        const tong = costs[x] + costs[y] + costs[z + 5];
        const best = Math.min(wan, tiao, tong);
        if (best > normal) continue;
        if (best < normal) {
          normal = best;
          normalMask = 0;
        }
        if (wan === best) normalMask |= draws[x + 5] | (draws[y] << 9) | (draws[z] << 18);
        if (tiao === best) normalMask |= draws[x] | (draws[y + 5] << 9) | (draws[z] << 18);
        if (tong === best) normalMask |= draws[x] | (draws[y] << 9) | (draws[z + 5] << 18);
      }
    }

    let jiang = 0, pairs = 0, single = 0, double = 0, triple = 0;
    let one = 0, two = 0, three = 0, four = 0;
    for (let t = 0; t < 27; t++) {
      const n = counts[t];
      if (!n) continue;
      if (t % 3 === 1) jiang += n;
      pairs += n >> 1;
      if (n === 1) { single++; one |= 1 << t; }
      else if (n === 2) { double++; two |= 1 << t; }
      else {
        triple++;
        if (n === 3) three |= 1 << t;
        else four |= 1 << t;
      }
    }

    // 七小对摸奇数张的同牌有效，豪华七对按两对计。将将胡只需要二五八。
    const qiDui = groups === 4 ? 7 - pairs : 99;
    const jiangJiang = this.jiang ? 3 * groups + 2 - jiang : 99;
    const pureA = this.pure === -1 || this.pure === 0 ? costs[a + 10 + groups] : 99;
    const pureB = this.pure === -1 || this.pure === 1 ? costs[b + 10 + groups] : 99;
    const pureC = this.pure === -1 || this.pure === 2 ? costs[c + 10 + groups] : 99;

    // 碰碰胡优先保留整刻，再放入对子和单张。只在仍有相应位置时接受新对子或刻子。
    const kept = Math.min(triple, groups);
    const slots = groups + 1 - kept;
    const keptPairs = Math.min(slots, double + triple - kept);
    const peng = this.triplets ? 3 * groups + 2 - 3 * kept - 2 * keptPairs - Math.min(slots - keptPairs, single) : 99;
    const big = Math.min(qiDui, jiangJiang, pureA, pureB, pureC, peng);
    let bigMask = 0;
    if (big < 99) {
      if (big === qiDui) bigMask |= one | three;
      if (big === jiangJiang) bigMask |= 0b010010010010010010010010010;
      if (big === pureA) bigMask |= draws[a + 10 + groups];
      if (big === pureB) bigMask |= draws[b + 10 + groups] << 9;
      if (big === pureC) bigMask |= draws[c + 10 + groups] << 18;
      if (big === peng) {
        if (triple < groups) bigMask |= two;
        if (keptPairs < slots) bigMask |= one;
        if (single + keptPairs < slots) bigMask |= 0x7ffffff & ~(one | two | three | four);
      }
    }
    bigMask &= ~four;
    const mask = (normal <= big ? normalMask : 0) | (big <= normal ? bigMask : 0);
    return {
      normal: normal - 1,
      big: big - 1,
      shanten: Math.min(normal, big) - 1,
      mask,
      bigMask,
      qingYiSe: Math.min(pureA, pureB, pureC) - 1,
      jiangJiang: jiangJiang - 1,
      qiDui: qiDui - 1,
      pengPeng: peng - 1,
    };
  }
}

/** 只计仍有未见张数的牌。known 已含本人完整手牌、本人副露、可见的他家副露及牌河。 */
export function countEffective(mask: number, known: number[]) {
  let total = 0, types = 0;
  while (mask) {
    const bit = mask & -mask;
    const tile = 31 - Math.clz32(bit);
    mask ^= bit;
    if (known[tile] >= 4) continue;
    types++;
    total += 4 - known[tile];
  }
  return { total, types };
}
