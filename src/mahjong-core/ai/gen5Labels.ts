import { evaluateHu, scoreQishouDice, tileRank } from '../../shared/mahjongRules.ts';
import { collectReactions } from '../engine/roundRules.ts';
import type { RuleAdapter } from '../engine/RuleAdapter.ts';
import type { OracleState } from '../engine/state.ts';
import type { PlayerView } from '../features/encoder.ts';
import { FastHand } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

/**
 * Gen 5.0 极简高精度上帝训练标签（共 59 float32，比旧 4.1 200 float 减少 70% IPC）：
 * - [0]:      post (0/1 是否为吃/碰副露后首打)
 * - [1..27]:  risk[27] (0/1 该合法打牌是否立即放铳)
 * - [28..54]: dealin_target[27] (放铳精确去噪终局净分 = 本局已结算起手胡去噪分 + 精确点炮多响含抓鸟净损；非炮牌为 NaN)
 * - [55..57]: opp_threat[3] (下/对/上家当前听牌最大番型倍数 / 12，未听牌为 0)
 * - [58]:     snapshot_id (若该局面被存入 1 圈分支推演快照池则为非负整数索引，否则为 -1)
 * - [59]:     past_qishou (本局已结算起手胡/中途四喜去噪净分，用于精确还原内在放铳失分 ronLoss = past_qishou - dealin_target)
 */
export const LABEL5_WIDTH = 1 + 27 + 27 + 3 + 1 + 1;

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

/** 与 ppoBridge.computeDenoisedScoreDeltas 严格同源的本局已发生起手胡/中途四喜去噪净分。 */
export function pastQishouDenoisedForSeat(state: OracleState, seat: number): number {
  let sum = 0;
  for (const rec of state.qishouRecords) {
    const units = Math.max(1, rec.types.length);
    sum += units * EXPECTED_QISHOU_BY_OFFSET[(seat - rec.seat + 4) % 4];
  }
  return sum;
}

const THREAT_SCRATCH = new Array<number>(27).fill(0);

/**
 * 计算 Gen 5.0 单步上帝监督标签：
 * 1) 零偏移精确放铳终局净分（含一炮多响 + 大胡倍数 + 余墙超几何期望抓鸟 + 已结算起手胡分）；
 * 2) 三家分座听牌最大番数威胁（同时驱动 64 世界采样与拟人猫猫盯防情绪）；
 * 3) 记录可选的 1 圈分支快照 ID。
 */
export function labelGen5(
  row: Float32Array,
  game: RuleAdapter,
  view: PlayerView,
  table: SuitTable,
  expectedBirdMult: (n: number, h: number, k: number) => number,
  snapshotId = -1,
): void {
  const seat = view.seatIndex;
  const state = game.peekOracleState();
  const meld = view.players[seat].melds.at(-1);
  const post =
    view.turnPhase === 'discard' &&
    view.drawnTile === null &&
    !view.players[seat].gangRevealTiles.length &&
    (meld?.type === 'chi' || meld?.type === 'peng');

  row.fill(0);
  row[0] = Number(post);
  row.fill(NaN, 28, 55); // 非炮牌填 NaN，避免误入反事实放铳回归损失
  row[58] = snapshotId;

  const wall = state.wall;
  const birdCount = state.settings.birdCount;
  const kamoMode = state.settings.kamoMode;
  const isSea = state.seaTile !== undefined;
  const pastQishou = pastQishouDenoisedForSeat(state, seat);
  row[59] = pastQishou;

  // 1) 对每张合法打牌计算是否点炮及精确去噪点炮终局净分（一炮多响精确累加）
  if (view.turnPhase === 'discard') {
    for (const act of view.legalActions) {
      if (act.type !== 'discard') continue;
      const tile = act.tile;
      const reactions = collectReactions(state, seat, 'discard', [tile]);
      let anyHu = false;
      let ronLoss = 0;
      for (const [oppSeat, r] of reactions) {
        if (!r.canHu) continue;
        anyHu = true;
        const opp = state.seats[oppSeat];
        const hu = evaluateHu([...opp.hand, tile], opp.melds, {
          isSelfDraw: false,
          kamoMode,
          isHaiDi: isSea,
          isDiHu: !opp.hadFirstTurn && !opp.melds.length && wall.length >= 52,
        });
        const basePoints = Math.max(1, hu.multiplier);
        let mult = 1;
        if (!isSea && birdCount > 0 && wall.length > 0) {
          let hitTiles = 0;
          for (let i = 0; i < wall.length; i++) {
            const target = (oppSeat + tileRank(wall[i]) - 1) % 4;
            if (target === oppSeat || target === seat) hitTiles++;
          }
          mult = expectedBirdMult(wall.length, hitTiles, birdCount);
        } else if (isSea && state.seaTile !== undefined) {
          const target = (oppSeat + tileRank(state.seaTile) - 1) % 4;
          mult = target === oppSeat || target === seat ? 2 : 1;
        }
        ronLoss += basePoints * mult;
      }
      if (anyHu) {
        row[1 + tile] = 1;
        // 严格对齐 finish_game 终局去噪总净分基准：已得起手胡分 - 本手点炮失分
        row[28 + tile] = pastQishou - ronLoss;
      }
    }
  }

  // 2) 计算三家对手当前听牌最大威胁番数（未听牌=0，平胡=1/12，单大胡=6/12，双大胡=12/12）
  for (let rel = 1; rel <= 3; rel++) {
    const oppSeat = (seat + rel) % 4;
    const p = state.seats[oppSeat];
    const handLen = p.hand.length + (p.drawnTile !== null ? 1 : 0);
    if (handLen % 3 !== 1) continue;
    THREAT_SCRATCH.fill(0);
    for (const t of p.hand) THREAT_SCRATCH[t]++;
    if (p.drawnTile !== null) THREAT_SCRATCH[p.drawnTile]++;
    const ev = new FastHand(table, p.melds).evaluate(THREAT_SCRATCH);
    if (ev.shanten !== 0) continue;
    let bigCount = 0;
    if (p.melds.length === 4) bigCount++;
    if (ev.qingYiSe === 0) bigCount++;
    if (ev.jiangJiang === 0) bigCount++;
    if (ev.qiDui === 0) {
      bigCount++;
      for (let t = 0; t < 27; t++) if (THREAT_SCRATCH[t] === 4) { bigCount++; break; }
    }
    if (ev.pengPeng === 0) bigCount++;
    const mult = bigCount === 0 ? 1 : Math.min(12, bigCount * 6);
    row[54 + rel] = mult / 12;
  }
}
