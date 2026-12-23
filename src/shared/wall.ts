import type { TileCode } from './types.ts';

// 从东家右端沿顺时针排列，东西各十四墩，南北各十三墩。同墩偶数为上层。
export const WALL_SIDES = [0, 3, 2, 1];
export const STACK_COUNTS = [14, 13, 14, 13];

/** 槽号沿开门方向严格递增，可跨零、可跳过已取的牌，不得回头或重用槽位。 */
export function validWallSlots(slots: number[], remaining: number): boolean {
  if (slots.length !== remaining || remaining > 108) return false;
  let previous = -1;
  for (const slot of slots) {
    if (!Number.isInteger(slot) || slot < 0 || slot >= 108) return false;
    const offset = (slot - slots[0] + 108) % 108;
    if (offset <= previous) return false;
    previous = offset;
  }
  return true;
}

/** 按庄家和骰子确定开门边与切口，后续只移除槽号，绝不重新编号。 */
export function openWall(dealer: number, dice: [number, number]): number[] {
  if (!Number.isInteger(dealer) || dealer < 0 || dealer > 3 || dice.length !== 2 ||
      dice.some(d => !Number.isInteger(d) || d < 1 || d > 6)) throw new RangeError('无效的开门庄位或骰子');
  const sum = dice[0] + dice[1];
  const side = (dealer + sum - 1) % 4;
  const before = STACK_COUNTS.slice(0, WALL_SIDES.indexOf(side)).reduce((a, b) => a + b, 0);
  const start = 2 * (before + sum);
  return Array.from({ length: 108 }, (_, i) => (start + i) % 108);
}

/** 庄家起逆时针每人每轮四张，三轮后庄家跳抓，闲家各抓一张。 */
export function dealOpening(deck: TileCode[], dealer: number) {
  if (deck.length !== 108 || !Number.isInteger(dealer) || dealer < 0 || dealer > 3) {
    throw new RangeError('发牌须使用完整牌墙及合法庄位');
  }
  const hands: TileCode[][] = [[], [], [], []];
  for (let i = 0; i < 12; i++) {
    hands[(dealer + i) % 4].push(...deck.slice(i * 4, i * 4 + 4));
  }
  for (let i = 0; i < 4; i++) hands[(dealer + i) % 4].push(deck[48 + i]);
  return { hands, drawnTile: deck[52], wall: deck.slice(53) };
}

/** 从尾墩逆向数实际仍有牌的墩。定位后先上后下向墙头取，不足四张不绕回。 */
export function drawGangReplacementTiles(
  wall: TileCode[],
  kaiShai: boolean,
  dice?: [number, number],
  slots = wall.map((_, i) => i),
) {
  // 最后一张留给海底轮询，极短墙允许开出零到三张。
  if (wall.length < 2 || !validWallSlots(slots, wall.length)) return null;
  const stacks: number[][] = [];
  for (let i = 0; i < slots.length; i++) {
    if (!i || (slots[i] >> 1) !== (slots[i - 1] >> 1)) stacks.push([]);
    stacks[stacks.length - 1].push(i);
  }
  let distance = 1;
  if (kaiShai) {
    if (!dice || dice.length !== 2 || dice.some(d => !Number.isInteger(d) || d < 1 || d > 6)) return null;
    const sum = dice[0] + dice[1];
    // 连小点数也数不到时，起点为负，本次不取牌。
    distance = sum <= stacks.length ? sum : Math.min(...dice);
  }

  const start = stacks.length - distance;
  const count = kaiShai ? Math.min(4, wall.length - 1) : 1;
  const indices: number[] = [];
  for (let i = start; i >= 0 && indices.length < count; i--) indices.push(...stacks[i]);
  const pickedIndices = indices.slice(0, count);
  const taken = new Set(pickedIndices);
  return {
    tiles: pickedIndices.map(i => wall[i]),
    pickedSlots: pickedIndices.map(i => slots[i]),
    remainingWall: wall.filter((_, i) => !taken.has(i)),
    remainingSlots: slots.filter((_, i) => !taken.has(i)),
    pickedIndices,
    distance,
    rolledDice: kaiShai ? dice : undefined,
  };
}
