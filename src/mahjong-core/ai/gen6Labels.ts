import { countTiles, evaluateHu, tileRank } from '../../shared/mahjongRules.ts';
import { evaluateTileDanger, getCatAIProfile, type AIObservation } from '../../shared/mahjongAI.ts';
import { collectReactions } from '../engine/roundRules.ts';
import { ACTION_ID, type RuleAdapter } from '../engine/RuleAdapter.ts';
import { computePastQishouDenoised } from '../engine/state.ts';
import type { PlayerView } from '../features/encoder.ts';
import { countEffective, FastHand } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { knownTiles } from './gen0.ts';

/**
 * Gen 6 ExIt 零 PPO 反事实训练标签（共 64 float32）：
 * - [0]:      post (0/1 是否为吃/碰副露后首打)
 * - [1..27]:  risk[27] (0/1 合法打牌是否立即放铳)
 * - [28..54]: dealin_future[27] (立即放铳的纯未来去噪失分 = -ronLoss，非炮牌为 NaN；已剥离起手胡沉没分)
 * - [55..57]: opp_threat[3] (下/对/上家当前听牌最大番型倍数 / 12，未听牌为 0)
 * - [58]:     snapshot_id (若已入快照池供 CRN 反事实分支推演则为非负整数，否则 -1)
 * - [59]:     past_qishou (本决策前已结算的起手胡/中途四喜去噪净分，用于计算纯未来终局分 end_denoised - past_qishou)
 * - [60..63]: math_cands[4] (精确数学提案动作 ID：[0]=最高牌效/二阶好形切牌, [1]=最快大胡切牌, [2]=最安全防守切牌, [3]=合法开骰/杠或次优切牌；无则 -1)
 */
export const LABEL6_WIDTH = 64;

const EMPTY_27 = new Array<number>(27).fill(0);
const THREAT_SCRATCH = new Array<number>(27).fill(0);

/**
 * 为关键决策生成最多 4 个精确数学候选动作（打破神经网低熵局部最优）：
 * - [0]: 最高牌效切牌（一向听优先二阶有效进张，其它优先最小向听+最大一阶进张）
 * - [1]: 最快大胡进度切牌（最小 big 向听 + 最大大胡进张）
 * - [2]: 最安全防守切牌（最低启发式放铳危险度 / 现物安全牌）
 * - [3]: 首个合法开骰/暗杠/加杠动作，否则为牌效次优切牌
 */
export function computeMathCandidates(view: PlayerView, table: SuitTable): [number, number, number, number] {
  const out: [number, number, number, number] = [-1, -1, -1, -1];
  if (view.turnPhase !== 'discard' || view.legalActions.length <= 1) return out;

  const seat = view.seatIndex;
  const me = view.players[seat];
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const known = knownTiles(view);
  const fast = new FastHand(table, me.melds);
  const profile = getCatAIProfile();
  const obs: AIObservation = {
    seatIndex: seat,
    hand: view.hand,
    drawnTile: view.drawnTile,
    discards: me.discards,
    melds: me.melds,
    opponents: view.players.filter((p) => p.seatIndex !== seat),
    wallRemaining: view.wallRemaining,
    kamoMode: view.settings.kamoMode,
  };

  let bestEffId = -1;
  let bestEffKey = -Infinity;
  let secondEffId = -1;
  let secondEffKey = -Infinity;
  let bestBigId = -1;
  let bestBigKey = -Infinity;
  let bestSafeId = -1;
  let bestSafeKey = -Infinity;
  let specialId = -1;

  for (let i = 0; i < view.legalActions.length; i++) {
    const act = view.legalActions[i];
    const id = view.legalActionIds[i];
    if (act.type === 'kai_shai' || act.type === 'an_gang' || act.type === 'bu_gang') {
      if (specialId < 0 || act.type === 'kai_shai') specialId = id;
      continue;
    }
    if (act.type !== 'discard') continue;
    const t = act.tile;
    counts[t]--;
    const ev = fast.evaluate(counts);
    const eff = countEffective(ev.mask, known).total;
    let twoStep = 0;
    if (ev.shanten === 1) {
      let mask = ev.mask;
      while (mask) {
        const u = 31 - Math.clz32(mask);
        mask ^= 1 << u;
        const rem = 4 - known[u];
        if (rem <= 0) continue;
        counts[u]++;
        known[u]++;
        let bestW2 = 0;
        for (let d = 0; d < 27; d++) {
          if (!counts[d] || d === u) continue;
          counts[d]--;
          const ev2 = fast.evaluate(counts);
          counts[d]++;
          if (ev2.shanten === 0) {
            const w2 = countEffective(ev2.mask, known).total;
            if (w2 > bestW2) bestW2 = w2;
          }
        }
        known[u]--;
        counts[u]--;
        twoStep += rem * bestW2;
      }
    }
    counts[t]++;

    const effKey = -ev.shanten * 10000 + eff * 60 + twoStep * 2;
    if (effKey > bestEffKey) {
      secondEffKey = bestEffKey;
      secondEffId = bestEffId;
      bestEffKey = effKey;
      bestEffId = id;
    } else if (effKey > secondEffKey) {
      secondEffKey = effKey;
      secondEffId = id;
    }

    const bigEff = ev.big < 98 ? countEffective(ev.bigMask, known).total : 0;
    const bigKey = -ev.big * 10000 + bigEff * 50 - ev.shanten * 120;
    if (bigKey > bestBigKey) {
      bestBigKey = bigKey;
      bestBigId = id;
    }

    const danger = evaluateTileDanger(t, obs, known, EMPTY_27, ev.shanten, profile);
    const safeKey = -danger * 100 - ev.shanten * 15 + eff * 0.5;
    if (safeKey > bestSafeKey) {
      bestSafeKey = safeKey;
      bestSafeId = id;
    }
  }

  out[0] = bestEffId;
  out[1] = bestBigId;
  out[2] = bestSafeId;
  out[3] = specialId >= 0 ? specialId : secondEffId;
  return out;
}

/** 计算 Gen 6 ExIt 单步精确上帝监督标签（纯未来去噪点炮失分 + 三家威胁 + 数学候选提案）。 */
export function labelGen6(
  row: Float32Array,
  game: RuleAdapter,
  view: PlayerView,
  table: SuitTable,
  expectedBirdMult: (n: number, h: number, k: number) => number,
  snapshotId = -1,
  includeMathCands = false,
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
  row.fill(NaN, 28, 55);
  row[58] = snapshotId;
  row[59] = computePastQishouDenoised(state)[seat];
  row[60] = -1;
  row[61] = -1;
  row[62] = -1;
  row[63] = -1;

  const wall = state.wall;
  const birdCount = state.settings.birdCount;
  const kamoMode = state.settings.kamoMode;
  const isSea = state.seaTile !== undefined;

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
        // 纯未来去噪点炮净分：彻底剥离已发生的起手胡沉没运气分
        row[28 + tile] = -ronLoss;
      }
    }
    if (includeMathCands) {
      const cands = computeMathCandidates(view, table);
      row[60] = cands[0];
      row[61] = cands[1];
      row[62] = cands[2];
      row[63] = cands[3];
    }
  }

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
