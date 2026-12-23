import { referenceSuitCosts } from '../../shared/handDistance.ts';

const KEYS = 5 ** 9;
const WIDTH = 15;
const powers = Array.from({ length: 9 }, (_, i) => 5 ** i);
const DRAW_OFFSET = KEYS * WIDTH + 1; // 进张表的起始地址需按两字节对齐。
export const TABLE_BYTES = DRAW_OFFSET + KEYS * WIDTH * 2;

/** 前三分之一按字节存距离，后段每项用九位标记可改善该距离的牌。 */
export class SuitTable {
  readonly costs: Uint8Array;
  readonly draws: Uint16Array;

  /** 两个视图共用同一块内存，所有模拟线程只读。 */
  constructor(buffer: SharedArrayBuffer) {
    if (buffer.byteLength !== TABLE_BYTES) throw new RangeError('查表文件尺寸不符');
    this.costs = new Uint8Array(buffer, 0, KEYS * WIDTH);
    this.draws = new Uint16Array(buffer, DRAW_OFFSET);
  }
}

/** 过滤单门超过十四张的编码。 */
function validSize(key: number): boolean {
  let sum = 0;
  for (; key; key = Math.floor(key / 5)) sum += key % 5;
  return sum <= 14;
}

/** 从空牌开始叠加合法刻子、顺子和对子，枚举恰好完成的零距离目标。 */
function seedTargets(costs: Uint8Array) {
  let layer = new Set([0]);
  for (let g = 0; g <= 4; g++) {
    const next = new Set<number>();
    for (const key of layer) {
      costs[key * WIDTH + g] = 0;
      for (let i = 0; i < 9; i++) {
        const power = powers[i];
        const digits = Math.floor(key / power);
        const n = digits % 5;
        if (n <= 2) {
          const pair = (key + 2 * power) * WIDTH;
          if (i % 3 === 1) costs[pair + 5 + g] = 0;
          costs[pair + 10 + g] = 0;
        }
        if (g === 4) continue;
        if (n <= 1) next.add(key + 3 * power);
        if (i < 7 && n < 4 && Math.floor(digits / 5) % 5 < 4 && Math.floor(digits / 25) % 5 < 4) {
          next.add(key + 31 * power);
        }
      }
    }
    layer = next;
  }
}

/** 离线两遍传播最小缺牌数。先从目标减牌，每减一张距离加一，再允许多余手牌免费舍弃。 */
export function buildSuitTable(): SuitTable {
  const table = new SuitTable(new SharedArrayBuffer(TABLE_BYTES));
  const { costs, draws } = table;
  costs.fill(99);
  seedTargets(costs);

  // 固定一个数位，从四向零、从零向四传播。中间状态可超过十四张，只读取有效输入。
  for (const power of powers) {
    const step = power * WIDTH;
    for (let base = 0; base < costs.length; base += 5 * step) {
      for (let i = base + 4 * step - 1; i >= base; i--) {
        if (costs[i] > costs[i + step] + 1) costs[i] = costs[i + step] + 1;
      }
      for (let i = base + step; i < base + 5 * step; i++) {
        if (costs[i] > costs[i - step]) costs[i] = costs[i - step];
      }
    }
  }

  // 每一位对应摸入一种点数。一次装入即可得到某条目标路线的全部有效进张。
  for (let key = 0; key < KEYS; key++) {
    if (!validSize(key)) continue;
    const base = key * WIDTH;
    for (let i = 0; i < 9; i++) {
      if (Math.floor(key / powers[i]) % 5 === 4) continue;
      const next = base + powers[i] * WIDTH;
      for (let j = 0; j < WIDTH; j++) {
        if (costs[next + j] < costs[base + j]) draws[base + j] |= 1 << i;
      }
    }
  }
  return table;
}

/** 逐项对照项目的递归动态规划及九种单步转移，任意一项不符即退出。 */
export function verifySuitTable({ costs, draws }: SuitTable) {
  let checked = 0;
  for (let key = 0; key < KEYS; key++) {
    if (!validSize(key)) continue;
    const expected = referenceSuitCosts(key);
    for (let j = 0; j < WIDTH; j++) {
      const index = key * WIDTH + j;
      if (expected[j] !== costs[index]) throw new Error('距离不符 ' + key + '/' + j);
      for (let i = 0; i < 9; i++) {
        const valid = Math.floor(key / powers[i]) % 5 < 4;
        const improves = valid && costs[index + powers[i] * WIDTH] < expected[j];
        if (!!(draws[index] & (1 << i)) !== improves) throw new Error('进张不符 ' + key + '/' + j + '/' + i);
      }
    }
    checked++;
  }
  if (checked !== 405350) throw new Error('单色有效编码数量错误');
  return checked;
}
