import {
  createShuffledDeck, evaluateQishouHu, scoreQishouDice, sortTiles, tileRank, validateTileConservation,
} from '../../shared/mahjongRules.ts';
import type {
  PendingReaction, QishouHuClaim, RoomStateSnapshot, SettlementWinSource, TileCode, WinDetail,
} from '../../shared/types.ts';
import { dealOpening, openWall, validWallSlots } from '../../shared/wall.ts';
import { fullHand, type RuleContext, type RuleSeat } from './roundRules.ts';

export type Scores = WinDetail['scoreDeltas'];
export type Dice = [number, number];
export type RoundOptions = Partial<RuleContext['settings']> & { dealerSeat?: number; scores?: Scores };

export type Action = { seat: number } & (
  | { type: 'hu' | 'pass' | 'peng' | 'gang' | 'haidi' | 'qishou_hu' }
  | { type: 'discard' | 'an_gang' | 'bu_gang' | 'kai_shai' | 'midway_sixi'; tile: TileCode }
  | { type: 'chi'; chiPair: [TileCode, TileCode] }
);

export interface RoundResult {
  winSource: SettlementWinSource;
  wins: WinDetail[];
  loserSeat: number | null;
  scoreDeltas: Scores;
  bonusScoreDeltas: Scores;
  winScoreDeltas: Scores;
  nextDealerSeat: number;
}

export interface DiscardHistoryEntry {
  seat: number;
  tile: TileCode;
  tedashi: boolean;
  /** true 表示紧跟在吃/碰副露之后当巡打出的第一张舍牌，用于捕捉鸣牌节奏与听口指向。 */
  afterMeld: boolean;
}

/** 汇总某座位通过起手胡/中途四喜公开亮出过的牌（同牌码跨多次亮牌按最大张数合并，最多 4 张）。 */
export function collectSeatRevealedTiles(records: readonly QishouHuClaim[], seatIndex: number): TileCode[] {
  const maxCounts = new Uint8Array(27);
  let any = false;
  for (const rec of records) {
    if (rec.seat !== seatIndex || !rec.tiles.length) continue;
    const cur = new Uint8Array(27);
    for (const t of rec.tiles) {
      if (t >= 0 && t < 27 && cur[t] < 4) cur[t]++;
    }
    for (let t = 0; t < 27; t++) {
      if (cur[t] > maxCounts[t]) {
        maxCounts[t] = cur[t];
        any = true;
      }
    }
  }
  if (!any) return [];
  const out: TileCode[] = [];
  for (let t = 0; t < 27; t++) {
    for (let n = 0; n < maxCounts[t]; n++) out.push(t);
  }
  return out;
}

export interface SeatState extends RuleSeat {
  score: number;
  qishouDeclared: string[];
  /** 与 discards 等长，true 表示手切（含吃碰后打牌），false 表示摸切或开骰亮牌落河。 */
  discardTedashi: boolean[];
}

/** 可克隆的完整状态，包括未提交的询问和随机数位置。仅用于复盘、校验或训练。 */
export interface OracleState extends RuleContext {
  rng: number;
  seats: SeatState[];
  startScores: Scores;
  dice: Dice;
  wallSlots: number[];
  turnPhase: RoomStateSnapshot['turnPhase'];
  currentTurnSeat: number;
  qishouQueue: { seat: number; types: string[] }[];
  qishouRecords: QishouHuClaim[];
  /** 全局跨家弃牌时序（按落河先后记录，即使被吃碰杠也保留历史顺序以供读河）。 */
  discardHistory: DiscardHistoryEntry[];
  seaQueue: number[];
  lastDiscard: { seat: number; tile: number; tiles: number[]; dice?: Dice } | null;
  pendingBuGang: { seat: number; tile: number; kaiShai: boolean } | null;
  pendingReactions: Map<number, PendingReaction>;
  submittedReactions: Map<number, Action>;
  result: RoundResult | null;
}

/** 局内独立的 Mulberry32 随机流。克隆、并发和重置均不依赖全局随机数。 */
export function nextRandom(state: { rng: number }): number {
  state.rng = (state.rng + 0x6d2b79f5) >>> 0;
  let n = Math.imul(state.rng ^ (state.rng >>> 15), state.rng | 1);
  n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
  return ((n ^ (n >>> 14)) >>> 0) / 4294967296;
}

/** 与房间开门顺序一致，先取两个骰子再洗牌。 */
export function rollDice(state: { rng: number }): Dice {
  return [1 + Math.floor(nextRandom(state) * 6), 1 + Math.floor(nextRandom(state) * 6)];
}

/** 生成一局完整初始状态，庄家跳抓单独放入摸牌槽。 */
export function openRound(seed: number, options: RoundOptions): OracleState {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError('种子须为无符号 32 位整数');
  const dealerSeat = options.dealerSeat ?? 0;
  const settings = { birdCount: options.birdCount ?? 4, kamoMode: options.kamoMode ?? true };
  const startScores: Scores = options.scores ? [...options.scores] : [100, 100, 100, 100];
  if (![0, 2, 4, 6].includes(settings.birdCount) || typeof settings.kamoMode !== 'boolean' ||
      startScores.length !== 4 || !startScores.every(Number.isSafeInteger)) throw new RangeError('无效的规则或初始分数');
  const random = { rng: seed };
  const dice = rollDice(random);
  const wallSlots = openWall(dealerSeat, dice).slice(53);
  const deck = createShuffledDeck(() => nextRandom(random));
  const deal = dealOpening(deck, dealerSeat);
  const seats: SeatState[] = deal.hands.map((hand, seatIndex) => ({
    seatIndex, hand: sortTiles(hand), drawnTile: seatIndex === dealerSeat ? deal.drawnTile : null,
    melds: [], discards: [], discardTedashi: [], hadFirstTurn: false, isKaiShaiLocked: false, gangRevealTiles: [],
    qishouDeclared: [], sixiDeclaredTiles: [], score: startScores[seatIndex],
  }));

  // 起手胡只排队询问，必须主动选择胡才计奖。
  const qishouQueue: OracleState['qishouQueue'] = [];
  for (let offset = 0; offset < 4; offset++) {
    const seat = (dealerSeat + offset) % 4;
    const types = evaluateQishouHu(fullHand(seats[seat]));
    if (types.length) qishouQueue.push({ seat, types });
  }
  return {
    rng: random.rng, settings, dealerSeat, dice, startScores, seats, wall: deal.wall, wallSlots,
    turnPhase: qishouQueue.length ? 'qishou' : 'discard', currentTurnSeat: qishouQueue[0]?.seat ?? dealerSeat,
    qishouQueue, qishouRecords: [], discardHistory: [], seaQueue: [], passedSelfHu: false, lastDiscard: null, pendingBuGang: null,
    pendingReactions: new Map(), submittedReactions: new Map(), result: null,
  };
}

/** 校验实体牌归属、槽位和四家分数。胡牌快照和鸟牌都不新增实体牌。 */
export function auditState(state: OracleState): void {
  const groups: number[][] = [state.wall];
  if (state.result?.winSource === 'rob') groups.push([state.result.wins[0].winningTile]);
  let balance = 0;
  // 杠的四张实体牌只占一组面子。待抢杠时第四张仍属于加杠者。
  for (const [index, seat] of state.seats.entries()) {
    let extra = false;
    if (state.result) {
      const self = state.result.winSource === 'self' || state.result.winSource === 'haidi_self';
      extra = self && state.result.wins[0]?.winnerSeat === index;
    } else if (state.turnPhase === 'qishou') {
      extra = state.dealerSeat === index;
    } else if (state.turnPhase === 'discard') {
      extra = state.currentTurnSeat === index && !seat.gangRevealTiles.length;
    } else if (state.turnPhase === 'react') {
      extra = state.pendingBuGang?.seat === index;
    }
    const length = seat.hand.length + Number(seat.drawnTile !== null) + 3 * seat.melds.length;
    if (seat.seatIndex !== index || length !== 13 + Number(extra)) throw new Error('手牌张数或座位异常 ' + index);
    groups.push(fullHand(seat), seat.discards, seat.gangRevealTiles);
    for (const meld of seat.melds) groups.push(meld.tiles);
    balance += seat.score - state.startScores[seat.seatIndex];
  }
  if (state.seats.length !== 4 || !validateTileConservation(groups).valid ||
      !validWallSlots(state.wallSlots, state.wall.length) || balance !== 0) {
    throw new Error('牌数、牌墙槽位或分数不守恒');
  }
}

/** 精确计算从 N 张余墙（含 H 张命中牌）中无放回抓 k 张鸟时的期望倍率 E[2^hits]。 */
export function expectedBirdMultiplier(n: number, h: number, k: number): number {
  if (k <= 0 || n <= 0) return 1;
  const draws = Math.min(k, n);
  let dist = [1];
  for (let step = 0; step < draws; step++) {
    const next = new Array<number>(dist.length + 1).fill(0);
    const remN = n - step;
    for (let hits = 0; hits < dist.length; hits++) {
      const p = dist[hits];
      if (!p) continue;
      const remH = h - hits;
      const hitProb = remH > 0 ? remH / remN : 0;
      next[hits] += p * (1 - hitProb);
      next[hits + 1] += p * hitProb;
    }
    dist = next;
  }
  let expected = 0;
  for (let hits = 0; hits < dist.length; hits++) expected += dist[hits] * (1 << hits);
  return expected;
}

/** 起手胡/中途四喜 36 种双骰组合的精确解析期望（按相对庄家的偏移 0..3，严格零和无偏）。 */
const EXPECTED_QISHOU_BY_OFFSET: readonly [number, number, number, number] = (() => {
  const sums = [0, 0, 0, 0];
  for (let d1 = 1; d1 <= 6; d1++) {
    for (let d2 = 1; d2 <= 6; d2++) {
      const { deltas } = scoreQishouDice(0, [d1, d2], 1);
      for (let i = 0; i < 4; i++) sums[i] += deltas[i];
    }
  }
  return [sums[0] / 36, sums[1] / 36, sums[2] / 36, sums[3] / 36];
})();

/** 仅计算本局已结算的起手胡/中途四喜去噪即时分（不含胡牌分，用于剥离沉没运气分只预测未来期望收益）。 */
export function computePastQishouDenoised(state: Pick<OracleState, 'qishouRecords'>): [number, number, number, number] {
  const out: [number, number, number, number] = [0, 0, 0, 0];
  for (const rec of state.qishouRecords) {
    const units = Math.max(1, rec.types.length);
    for (let s = 0; s < 4; s++) {
      out[s] += units * EXPECTED_QISHOU_BY_OFFSET[(s - rec.seat + 4) % 4];
    }
  }
  return out;
}

/**
 * Rao-Blackwell 期望抓鸟 + 骰子去噪净分（严格无偏且保持零和）：
 * - 起手胡 / 中途四喜即时奖将随机骰子替换为 36 组合精确解析期望；
 * - 海底胡鸟牌已确定，沿用实际分；
 * - 普通胡牌将随机抓鸟倍率替换为余墙超几何期望倍率，大幅压低 MC 推演与评测方差。
 */
export function computeDenoisedScoreDeltas(end: OracleState): [number, number, number, number] {
  const res = end.result!;
  const out = computePastQishouDenoised(end);
  if (res.wins.length === 0 || end.seaTile !== undefined) {
    for (let s = 0; s < 4; s++) out[s] += res.winScoreDeltas[s];
    return out;
  }
  const wall = end.wall;
  const birdCount = end.settings.birdCount;
  for (const w of res.wins) {
    for (let seat = 0; seat < 4; seat++) {
      if (seat === w.winnerSeat || (res.loserSeat !== null && res.loserSeat !== seat)) continue;
      let hitTiles = 0;
      for (const tile of wall) {
        const target = (w.winnerSeat + tileRank(tile) - 1) % 4;
        if (target === w.winnerSeat || target === seat) hitTiles++;
      }
      const mult = expectedBirdMultiplier(wall.length, hitTiles, birdCount);
      const loss = w.basePoints * mult;
      out[seat] -= loss;
      out[w.winnerSeat] += loss;
    }
  }
  return out;
}
