import {
  calculateTingInfo,
  is258,
  isTing,
  sortTiles,
  tileLabel,
  tileSuit,
} from '../../shared/mahjongRules.ts';
import type {
  HandTileRiskEntry,
  Meld,
  OpponentRadarEntry,
  TileCode,
  TileReadingRadar,
} from '../../shared/types.ts';
import { ACTION_ID, RuleAdapter, decodeAction } from '../engine/RuleAdapter.ts';
import { collectReactions } from '../engine/roundRules.ts';
import { nextRandom, type OracleState, type Scores, type SeatState } from '../engine/state.ts';
import type { PlayerView } from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { chooseGen0, knownTiles } from './gen0.ts';

export interface SearchPolicyLike {
  predict(
    views: PlayerView[],
  ): Promise<
    Array<{
      id: number;
      value: number;
      logits?: Float32Array;
      actionQ?: Float32Array;
      danger?: Float32Array;
      handEstimate?: Float32Array;
      waitEstimate?: Float32Array;
    }>
  >;
}

export interface MonteCarloCandidateInput {
  id: number;
  prob: number;
  logit: number;
  actionQ?: number;
  danger?: number;
}

export interface MonteCarloCandidateStats {
  id: number;
  mcValue: number;
  /** 跨暗牌世界加权平均期望收益（含先验平滑与可选防守偏置）。 */
  expectedReturn: number;
  mcDealInRate: number;
  mcWinRate: number;
  combinedScore: number;
  samples: number;
}

export interface MonteCarloSearchResult {
  used: boolean;
  bestId: number;
  expectedValue: number;
  simulations: number;
  searchMs: number;
  timedOut?: boolean;
  stats: Map<number, MonteCarloCandidateStats>;
  radar?: TileReadingRadar;
}

export interface MonteCarloOptions {
  /** 采样多少组未知暗牌世界（默认 8；雀圣可配 10）。 */
  worlds?: number;
  /** 仅重排前 K 个高竞争力候选动作（默认 3，雀圣支持 3~4）。 */
  topK?: number;
  /** 搜索均值相对原神经网络 logits 的融合强度（仅在 combined 模式下使用）。 */
  valueWeight?: number;
  /** 选优模式：combined 兼容玩家提示重排；expected_value 严格按跨世界平均期望收益择优。 */
  selectionMode?: 'combined' | 'expected_value';
  /** 将 Gen 4.1 的 action_q 作为贝叶斯先验等效世界权重（默认 0；雀圣推荐 4.5）。 */
  priorWeight?: number;
  /** 防守偏置（正数进一步降低高危牌期望收益，匹配雀圣 defBias）。 */
  defBias?: number;
  /** danger 概率映射到分数惩罚的倍率（默认 6.0）。 */
  dangerScoreScale?: number;
  /** 单步搜索时间预算上限（ms），超预算时优雅回退。 */
  maxBudgetMs?: number;
  /** Gen 4.1 辅助输出：放铳风险 [27]、对手手牌估计 [81]、听口估计 [81]、动作 Q 值 [171]。 */
  danger?: Float32Array;
  handEstimate?: Float32Array;
  waitEstimate?: Float32Array;
  actionQ?: Float32Array;
  /** 是否构建读牌雷达（房间 AI 实战可关闭以省 CPU，玩家提示默认开启）。 */
  includeRadar?: boolean;
  /** 可选确定性随机种子（测试与评测用）。 */
  seed?: number;
}

export interface Gen41TriggerOptions {
  dangerTrigger?: number;
  top1SkipProb?: number;
  top1SplitProb?: number;
}

/** 仅在关键分歧步自动触发房间 AI 长考（保留兼容旧测试的轻量触发规则）。 */
export function shouldTriggerMonteCarlo(
  view: PlayerView,
  candidates: readonly MonteCarloCandidateInput[],
): boolean {
  if (candidates.length < 2) return false;
  if (view.legal_action_mask[ACTION_ID.hu] > 0.5) return false;
  if (view.turnPhase === 'qishou') return false;
  if (view.turnPhase === 'react' && !view.lastDiscard) return false;
  if (view.turnPhase === 'haidi') return true;
  const top1 = candidates[0];
  if (top1.actionQ !== undefined && ((top1.danger ?? 0) >= 0.12 ||
      candidates.some(c => c.actionQ !== undefined && c.actionQ > top1.actionQ! + 0.7))) return true;
  if (view.turnPhase === 'react') return top1.prob < 0.85;
  return top1.prob < 0.72;
}

/** 计算当前手牌（含刚摸起的牌）在 Gen 4.1 danger 输出中的最高放铳风险。 */
export function computeMaxHandDanger(view: PlayerView, danger?: Float32Array): number {
  if (!danger || danger.length < 27) return 0;
  let maxD = 0;
  for (const t of view.hand) {
    if (t >= 0 && t < 27 && danger[t] > maxD) maxD = danger[t];
  }
  if (view.drawnTile !== null && view.drawnTile >= 0 && view.drawnTile < 27) {
    if (danger[view.drawnTile] > maxD) maxD = danger[view.drawnTile];
  }
  return maxD;
}

/**
 * Gen 4.1 雀圣智能触发器（偏向防守高危 & 关键抉择）：
 * - 跳过强制动作、可胡局面、以及明显必打局面（首选概率 > 0.95 且手牌最高 danger < 0.12 且非吃碰抉择）；
 * - 在中后巡高危防守（手牌存在 danger >= 0.12）、吃碰抉择、海底抉择或策略有分歧（Top-1 < 0.88）时触发。
 */
export function shouldTriggerGen41MonteCarlo(
  view: PlayerView,
  candidates: readonly MonteCarloCandidateInput[],
  danger?: Float32Array,
  options: Gen41TriggerOptions = {},
): boolean {
  if (candidates.length < 2 || view.legalActionIds.length <= 1) return false;
  if (view.legal_action_mask[ACTION_ID.hu] > 0.5) return false;
  if (view.turnPhase === 'qishou') return false;
  if (view.turnPhase === 'react' && !view.lastDiscard) return false;
  if (view.turnPhase === 'haidi') return true;

  const dangerTrigger = options.dangerTrigger ?? 0.12;
  const top1SkipProb = options.top1SkipProb ?? 0.95;
  const top1SplitProb = options.top1SplitProb ?? 0.88;

  const isCallDecision =
    view.turnPhase === 'react' &&
    (view.legal_action_mask[ACTION_ID.chi_low] > 0.5 ||
      view.legal_action_mask[ACTION_ID.chi_middle] > 0.5 ||
      view.legal_action_mask[ACTION_ID.chi_high] > 0.5 ||
      view.legal_action_mask[ACTION_ID.peng] > 0.5 ||
      view.legal_action_mask[ACTION_ID.gang] > 0.5);

  if (isCallDecision) return true;

  const top1Prob = candidates[0]?.prob ?? 1;
  const maxHandDanger = computeMaxHandDanger(view, danger);

  if (top1Prob > top1SkipProb && maxHandDanger < dangerTrigger) {
    return false;
  }
  if (maxHandDanger >= dangerTrigger) {
    return true;
  }
  return top1Prob < top1SplitProb;
}

function shuffleInPlace(arr: number[], rng: { rng: number }): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(nextRandom(rng) * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

/**
 * 利用 Gen 4.1 的 hand_estimate[81] 引导未知牌在三家对手与牌墙之间的 100% 公平采样：
 * - 严格只消费公开视角与模型预测的 hand_estimate，零透视；
 * - 牌数守恒由逐张容量约束严格保证，不会出现超张或少张。
 */
function sampleGuidedBuckets(
  pool: number[],
  needs: [number, number, number, number], // [rel1Need, rel2Need, rel3Need, wallNeed]
  handEstimate: Float32Array,
  rng: { rng: number },
): [number[], number[], number[], number[]] {
  const buckets: [number[], number[], number[], number[]] = [[], [], [], []];
  const remCap = [needs[0], needs[1], needs[2], needs[3]];
  const totalStart = Math.max(1, remCap[0] + remCap[1] + remCap[2] + remCap[3]);
  const wallBaseRate = Math.max(0.08, remCap[3] / totalStart);

  // 先打乱未知牌处理顺序，避免牌码编号靠前的牌系统性占满容量
  const order = pool.slice();
  shuffleInPlace(order, rng);

  for (const tile of order) {
    let w0 = 0;
    let w1 = 0;
    let w2 = 0;
    let w3 = 0;
    if (remCap[0] > 0) w0 = remCap[0] * (0.04 + Math.max(0, handEstimate[tile]));
    if (remCap[1] > 0) w1 = remCap[1] * (0.04 + Math.max(0, handEstimate[27 + tile]));
    if (remCap[2] > 0) w2 = remCap[2] * (0.04 + Math.max(0, handEstimate[54 + tile]));
    if (remCap[3] > 0) w3 = remCap[3] * (0.04 + wallBaseRate * 0.25);

    const sum = w0 + w1 + w2 + w3;
    let pick = 3;
    if (sum > 0) {
      let r = nextRandom(rng) * sum;
      if ((r -= w0) < 0) pick = 0;
      else if ((r -= w1) < 0) pick = 1;
      else if ((r -= w2) < 0) pick = 2;
      else pick = 3;
    } else {
      for (let b = 0; b < 4; b++) {
        if (remCap[b] > 0) {
          pick = b;
          break;
        }
      }
    }
    buckets[pick].push(tile);
    remCap[pick]--;
  }

  return buckets;
}

/**
 * 使用 Gen 4.1 的 hand_estimate[81] 与 wait_estimate[81] 为每个公平采样世界打一致性权重：
 * - 与模型读河猜牌分布和对手听口估计更契合的世界获得更高权重；
 * - 权重平滑限幅在 [0.4, 2.5]，防止单世界垄断导致有效样本数坍塌。
 */
function scoreWorldConsistency(
  world: RuleAdapter,
  viewer: number,
  kamoMode: boolean,
  handEstimate?: Float32Array,
  waitEstimate?: Float32Array,
): number {
  if (!handEstimate && !waitEstimate) return 1.0;
  const st = world.getOracleState();
  let logScore = 0;

  for (let rel = 1; rel <= 3; rel++) {
    const seatIdx = (viewer + rel) % 4;
    const seat = st.seats[seatIdx];
    const base = (rel - 1) * 27;

    if (handEstimate && handEstimate.length >= 81 && seat.hand.length > 0) {
      let sumP = 0;
      for (const t of seat.hand) {
        sumP += Math.max(0.01, handEstimate[base + t]);
      }
      const avgP = sumP / seat.hand.length;
      // 相对均匀基线 (~0.07) 的温和对数加权
      logScore += Math.log(avgP / 0.07) * 0.35;
    }

    if (waitEstimate && waitEstimate.length >= 81 && seat.hand.length % 3 === 1) {
      let maxWaitEst = 0;
      for (let t = 0; t < 27; t++) {
        const w = waitEstimate[base + t];
        if (w > maxWaitEst) maxWaitEst = w;
      }
      // 仅当模型认为该对手有一定听牌可能时计算听口匹配度，节省无听牌早巡开销
      if (maxWaitEst >= 0.03) {
        const waits = calculateTingInfo(seat.hand, seat.melds, [], kamoMode);
        if (waits.length > 0) {
          let matched = 0;
          for (const wt of waits) {
            matched += Math.max(0, waitEstimate[base + wt.tile]);
          }
          logScore += Math.min(0.8, matched * 1.4);
        } else if (maxWaitEst >= 0.25) {
          logScore -= 0.2;
        }
      }
    }
  }

  return Math.max(0.4, Math.min(2.5, Math.exp(logScore)));
}

/**
 * 100% 公平无透视的公开视角世界采样器：
 * - 仅使用 viewer 自己可见的手牌、副露、河牌、余墙张数与起手胡/四喜公开亮牌；
 * - 可选传入 Gen 4.1 的 handEstimate（同样仅由公开视角算出）引导采样分布；
 * - 绝不读取对手真实暗手或真实牌墙顺序；
 * - 返回通过 auditState 牌数守恒校验的独立 RuleAdapter 沙盘。
 */
export function determinizeFromView(
  view: PlayerView,
  table: SuitTable,
  seed: number,
  handEstimate?: Float32Array,
): RuleAdapter | null {
  if (view.turnPhase !== 'discard' && view.turnPhase !== 'react' && view.turnPhase !== 'haidi') {
    return null;
  }
  if (view.turnPhase === 'react' && !view.lastDiscard) {
    // 抢杠胡只有胡/过且原牌归属特殊，不做无意义推演
    return null;
  }

  const rng = { rng: (seed >>> 0) || 1 };
  const viewer = view.seatIndex;
  const known = knownTiles(view);
  const rem = new Int8Array(27);
  for (let t = 0; t < 27; t++) rem[t] = Math.max(0, 4 - known[t]);

  // 1) 为对手的暗杠（公开视图中 tiles=[]）从尚余 4 张的牌码中采样合法暗杠牌
  const resolvedMelds: Meld[][] = view.players.map((p) =>
    p.melds.map((m) => ({ ...m, tiles: m.tiles.slice() })),
  );
  for (let s = 0; s < 4; s++) {
    if (s === viewer) continue;
    for (const m of resolvedMelds[s]) {
      if (m.type === 'an_gang' && m.tiles.length === 0) {
        const fourCands: number[] = [];
        for (let t = 0; t < 27; t++) if (rem[t] === 4) fourCands.push(t);
        if (fourCands.length === 0) return null;
        const picked = fourCands[Math.floor(nextRandom(rng) * fourCands.length)];
        m.tiles = [picked, picked, picked, picked];
        rem[picked] = 0;
      }
    }
  }

  // 2) 优先将对手通过起手胡/四喜公开亮出且未消耗的牌预分配给该对手
  const preAssigned: number[][] = [[], [], [], []];
  for (let s = 0; s < 4; s++) {
    if (s === viewer) continue;
    const p = view.players[s];
    const rev = p.revealedTiles;
    if (!rev || rev.length === 0) continue;
    const revRem = new Int8Array(27);
    for (const t of rev) if (t >= 0 && t < 27 && revRem[t] < 4) revRem[t]++;
    if (view.discardHistory && view.discardHistory.length > 0) {
      for (const e of view.discardHistory) {
        if (e.seat === s && e.tedashi && revRem[e.tile] > 0) revRem[e.tile]--;
      }
    } else {
      for (let j = 0; j < p.discards.length; j++) {
        if (p.discardTedashi && !p.discardTedashi[j]) continue;
        const d = p.discards[j];
        if (revRem[d] > 0) revRem[d]--;
      }
    }
    for (const m of resolvedMelds[s]) {
      if (!m.tiles.length) continue;
      if (m.type === 'peng') revRem[m.tiles[0]] -= 2;
      else if (m.type === 'ming_gang' || m.type === 'bu_gang') revRem[m.tiles[0]] -= 3;
      else if (m.type === 'an_gang') revRem[m.tiles[0]] -= 4;
    }
    for (let t = 0; t < 27; t++) {
      while (revRem[t] > 0 && rem[t] > 0 && preAssigned[s].length < p.handCount) {
        preAssigned[s].push(t);
        revRem[t]--;
        rem[t]--;
      }
    }
  }

  // 3) 将其余全部未知牌分配给三家对手暗手与余墙（若有 handEstimate 则按读牌后验引导分配）
  const pool: number[] = [];
  for (let t = 0; t < 27; t++) {
    for (let c = 0; c < rem[t]; c++) pool.push(t);
  }

  const relSeats: [number, number, number] = [
    (viewer + 1) % 4,
    (viewer + 2) % 4,
    (viewer + 3) % 4,
  ];
  const relNeeds: [number, number, number] = [
    view.players[relSeats[0]].handCount - preAssigned[relSeats[0]].length,
    view.players[relSeats[1]].handCount - preAssigned[relSeats[1]].length,
    view.players[relSeats[2]].handCount - preAssigned[relSeats[2]].length,
  ];
  if (
    relNeeds[0] < 0 ||
    relNeeds[1] < 0 ||
    relNeeds[2] < 0 ||
    relNeeds[0] + relNeeds[1] + relNeeds[2] + view.wallRemaining !== pool.length
  ) {
    return null;
  }

  const oppDrawn: [number[], number[], number[]] = [[], [], []];
  let wall: number[];
  if (handEstimate && handEstimate.length >= 81) {
    const [b0, b1, b2, bWall] = sampleGuidedBuckets(
      pool,
      [relNeeds[0], relNeeds[1], relNeeds[2], view.wallRemaining],
      handEstimate,
      rng,
    );
    oppDrawn[0] = b0;
    oppDrawn[1] = b1;
    oppDrawn[2] = b2;
    shuffleInPlace(bWall, rng);
    wall = bWall;
  } else {
    shuffleInPlace(pool, rng);
    let cursor = 0;
    for (let r = 0; r < 3; r++) {
      oppDrawn[r] = pool.slice(cursor, cursor + relNeeds[r]);
      cursor += relNeeds[r];
    }
    wall = pool.slice(cursor);
  }

  if (wall.length !== view.wallRemaining) return null;

  const seats: SeatState[] = view.players.map((p, idx) => {
    let hand: TileCode[];
    let drawnTile: TileCode | null = null;
    if (idx === viewer) {
      hand = view.hand.slice();
      drawnTile = view.drawnTile;
    } else {
      const rel = (idx - viewer + 4) % 4;
      hand = sortTiles([...preAssigned[idx], ...oppDrawn[rel - 1]]);
    }
    return {
      seatIndex: idx,
      score: p.score,
      hand,
      drawnTile,
      melds: resolvedMelds[idx],
      discards: p.discards.slice(),
      discardTedashi: p.discardTedashi.slice(),
      hadFirstTurn: p.discards.length > 0 || p.melds.length > 0,
      isKaiShaiLocked: p.isKaiShaiLocked,
      gangRevealTiles: p.gangRevealTiles.slice(),
      qishouDeclared: p.qishouDeclared.slice(),
      sixiDeclaredTiles: [],
    };
  });

  const startScores: Scores = [
    seats[0].score,
    seats[1].score,
    seats[2].score,
    seats[3].score,
  ];
  const last = view.lastDiscard
    ? {
        seat: view.lastDiscard.seat,
        tile: view.lastDiscard.tile,
        tiles: view.lastDiscard.tiles.slice(),
        ...(view.lastDiscard.dice
          ? { dice: [view.lastDiscard.dice[0], view.lastDiscard.dice[1]] as [number, number] }
          : {}),
      }
    : null;

  const state: OracleState = {
    rng: (rng.rng + 0x9e3779b9) >>> 0,
    settings: { ...view.settings },
    dealerSeat: view.dealerSeat,
    dice: [view.dice[0] ?? 1, view.dice[1] ?? 1],
    startScores,
    seats,
    wall,
    wallSlots: Array.from({ length: wall.length }, (_, i) => i),
    turnPhase: view.turnPhase,
    currentTurnSeat: view.currentTurnSeat,
    qishouQueue: [],
    qishouRecords: [],
    discardHistory: view.discardHistory ? view.discardHistory.map((e) => ({ ...e })) : [],
    seaQueue: [],
    seaTile: view.seaTile,
    passedSelfHu: false,
    lastDiscard: last,
    pendingBuGang: null,
    pendingReactions: new Map(),
    submittedReactions: new Map(),
    result: null,
  };

  if (state.turnPhase === 'react' && last) {
    state.pendingReactions = collectReactions(
      state,
      last.seat,
      last.dice ? 'gang_pao' : 'discard',
      last.tiles,
    );
    if (!state.pendingReactions.has(viewer)) return null;
  } else if (state.turnPhase === 'haidi') {
    const queue: number[] = [viewer];
    for (let offset = 1; offset < 4; offset++) {
      const sIdx = (viewer + offset) % 4;
      if (isTing(seats[sIdx].hand, seats[sIdx].melds)) queue.push(sIdx);
    }
    state.seaQueue = queue;
    state.currentTurnSeat = viewer;
  }

  try {
    return new RuleAdapter(state, {}, table);
  } catch {
    return null;
  }
}

/**
 * 神经网络引导的蒙特卡洛搜索（1 圈安全推演 + 单次批量神经网络估值截断）：
 * - 对 Top-K（3~4）候选在 W 个无透视可能世界里推演到「本局终局」或「本人下一次行动」；
 * - 支持结合 Gen 4.1 的 hand_estimate / wait_estimate 引导暗牌世界采样与一致性加权；
 * - 严格先对多个暗牌世界的期望收益求加权平均，再选平均期望收益最高的动作（绝不对各世界动作概率平均）；
 * - 内置延迟保护预算，超时优雅回退到当前已算出的最优候选或基线动作。
 */
export async function runMonteCarloSearch(
  policy: SearchPolicyLike,
  view: PlayerView,
  table: SuitTable,
  candidates: readonly MonteCarloCandidateInput[],
  baseExpectedValue: number,
  options: MonteCarloOptions = {},
): Promise<MonteCarloSearchResult> {
  const t0 = performance.now();
  const topK = Math.max(2, Math.min(4, options.topK ?? 3, candidates.length));
  const targetWorlds = Math.max(4, Math.min(24, options.worlds ?? 8));
  const valueWeight = options.valueWeight ?? 0.25;
  const selectionMode = options.selectionMode ?? 'combined';
  const priorWeight = Math.max(0, options.priorWeight ?? 0);
  const defBias = options.defBias ?? 0;
  const dangerScoreScale = options.dangerScoreScale ?? 6.0;
  const maxBudgetMs = options.maxBudgetMs ?? 0;
  const includeRadar = options.includeRadar ?? true;

  // 始终保留前 2 名；后续候选若先验概率 >= 3% 或 actionQ 明显具有竞争力则纳入展开
  const top0Q = candidates[0]?.actionQ ?? options.actionQ?.[candidates[0]?.id ?? 0];
  const activeCands = candidates.slice(0, topK).filter((c, idx) => {
    if (idx < 2) return true;
    if (c.prob >= 0.03) return true;
    const cq = c.actionQ ?? options.actionQ?.[c.id];
    if (top0Q !== undefined && cq !== undefined && cq >= top0Q - 0.6) return true;
    return false;
  });

  if (
    activeCands.length < 2 ||
    view.turnPhase === 'qishou' ||
    (view.turnPhase === 'react' && !view.lastDiscard)
  ) {
    return {
      used: false,
      bestId: candidates[0]?.id ?? -1,
      expectedValue: baseExpectedValue,
      simulations: 0,
      searchMs: Math.round(performance.now() - t0),
      stats: new Map(),
    };
  }

  const baseSeed =
    options.seed ??
    (((view.wallRemaining * 2654435761) ^
      ((view.hand[0] ?? 7) * 2246822519) ^
      ((view.discardHistory?.length ?? 0) * 3266489917) ^
      (Date.now() & 0xffffffff)) >>>
      0);

  // 先构建 W 个共享世界（Common Random Numbers 降方差：同一世界里公平对比所有候选）
  const baseWorlds: RuleAdapter[] = [];
  const worldWeights: number[] = [];
  let timedOut = false;

  for (let attempt = 0; attempt < targetWorlds * 3 && baseWorlds.length < targetWorlds; attempt++) {
    if (maxBudgetMs > 0 && baseWorlds.length >= 2 && performance.now() - t0 > maxBudgetMs * 0.35) {
      timedOut = true;
      break;
    }
    const sim = determinizeFromView(
      view,
      table,
      (baseSeed + attempt * 1000003) >>> 0,
      options.handEstimate,
    );
    if (sim) {
      baseWorlds.push(sim);
      worldWeights.push(
        scoreWorldConsistency(
          sim,
          view.seatIndex,
          view.settings.kamoMode,
          options.handEstimate,
          options.waitEstimate,
        ),
      );
    }
  }

  if (baseWorlds.length === 0) {
    return {
      used: false,
      bestId: candidates[0].id,
      expectedValue: baseExpectedValue,
      simulations: 0,
      searchMs: Math.round(performance.now() - t0),
      stats: new Map(),
    };
  }

  const viewer = view.seatIndex;
  const leafViews: PlayerView[] = [];
  const leafMeta: Array<{ candIdx: number; weight: number }> = [];

  const sumWeightedVal = new Float64Array(activeCands.length);
  const sumWeights = new Float64Array(activeCands.length);
  const cntSamples = new Int32Array(activeCands.length);
  const cntWins = new Int32Array(activeCands.length);
  const cntDealIns = new Int32Array(activeCands.length);

  let completedWorlds = 0;
  for (let w = 0; w < baseWorlds.length; w++) {
    if (maxBudgetMs > 0 && completedWorlds >= 2 && performance.now() - t0 > maxBudgetMs * 0.68) {
      timedOut = true;
      break;
    }
    const worldW = worldWeights[w];
    for (let c = 0; c < activeCands.length; c++) {
      const sim = baseWorlds[w].clone();
      const candId = activeCands[c].id;
      try {
        const action = decodeAction(view, candId);
        sim.step(action);
      } catch {
        continue;
      }

      // 向前推进直到终局或回到本家下一次自主决策（最多 16 步，约 1~2 圈）
      let steps = 0;
      const maxSteps = 16;
      while (!sim.isTerminal() && steps < maxSteps) {
        const seat = sim.getDecisionSeat();
        if (seat === viewer) {
          const nextView = sim.getPublicState(viewer);
          if (nextView.legalActions.length > 0) {
            leafViews.push(nextView);
            leafMeta.push({ candIdx: c, weight: worldW });
            break;
          }
        }
        const curView = sim.getPublicState(seat);
        const oppId = chooseGen0(curView, table, (w + seat) % 5);
        sim.step(decodeAction(curView, oppId));
        steps++;
      }

      if (sim.isTerminal()) {
        const res = sim.getResult()!;
        const delta = res.scoreDeltas[viewer];
        sumWeightedVal[c] += delta * worldW;
        sumWeights[c] += worldW;
        cntSamples[c]++;
        if (res.wins.some((win) => win.winnerSeat === viewer)) cntWins[c]++;
        if (res.loserSeat === viewer) cntDealIns[c]++;
      } else if (steps >= maxSteps) {
        sumWeightedVal[c] += baseExpectedValue * worldW;
        sumWeights[c] += worldW;
        cntSamples[c]++;
      }
    }
    completedWorlds++;
  }

  // 所有非终局叶子打包成 1 次批量神经网络推理；若已严重超预算则跳过叶子评估并回退
  if (leafViews.length > 0) {
    if (maxBudgetMs > 0 && performance.now() - t0 > maxBudgetMs * 1.15) {
      timedOut = true;
      return {
        used: false,
        bestId: candidates[0].id,
        expectedValue: baseExpectedValue,
        simulations: completedWorlds * activeCands.length,
        searchMs: Math.max(1, Math.round(performance.now() - t0)),
        timedOut: true,
        stats: new Map(),
      };
    }
    const leafPreds = await policy.predict(leafViews);
    for (let i = 0; i < leafViews.length; i++) {
      const { candIdx: c, weight: worldW } = leafMeta[i];
      const v = leafPreds[i].value;
      sumWeightedVal[c] += v * worldW;
      sumWeights[c] += worldW;
      cntSamples[c]++;
      if (v > 2.5) cntWins[c]++;
    }
  }

  // 严格先对多个暗牌世界的期望收益求加权平均，再根据平均期望收益选最优动作
  const mcRawMeans = activeCands.map((_, c) =>
    sumWeights[c] > 0 ? sumWeightedVal[c] / sumWeights[c] : baseExpectedValue,
  );
  const expectedReturns = activeCands.map((cand, c) => {
    const rawMean = mcRawMeans[c];
    const priorQ = cand.actionQ ?? options.actionQ?.[cand.id];
    const blended =
      priorWeight > 0 && priorQ !== undefined && Number.isFinite(priorQ)
        ? (priorQ * priorWeight + sumWeightedVal[c]) / (priorWeight + sumWeights[c])
        : rawMean;
    const tileDanger =
      cand.id >= 0 && cand.id < 54
        ? (cand.danger ?? options.danger?.[cand.id % 27] ?? 0)
        : 0;
    const defPenalty = defBias !== 0 && tileDanger > 0 ? defBias * tileDanger * dangerScoreScale : 0;
    return blended - defPenalty;
  });

  const refVal = mcRawMeans[0];
  const stats = new Map<number, MonteCarloCandidateStats>();
  let bestId = activeCands[0].id;
  let bestObjective = -Infinity;
  let bestExpectedValue = expectedReturns[0];

  for (let c = 0; c < activeCands.length; c++) {
    const cand = activeCands[c];
    const n = Math.max(1, cntSamples[c]);
    const mcVal = Number(mcRawMeans[c].toFixed(3));
    const expRet = Number(expectedReturns[c].toFixed(3));
    const dealInRate = Number((cntDealIns[c] / n).toFixed(4));
    const winRate = Number((cntWins[c] / n).toFixed(4));
    const deltaBonus = Math.max(-1.5, Math.min(1.5, (mcVal - refVal) * valueWeight));
    let combinedScore = Number((cand.logit + deltaBonus).toFixed(4));
    const first = activeCands[0];
    if (first.actionQ !== undefined && cand.actionQ !== undefined && c > 0) {
      // 4.1 用分数比较收益。强偏好仅在共享世界足够、推演确有优势时允许翻盘。
      const priorCost = 1.2 * Math.tanh(Math.max(0, first.logit - cand.logit) / 4);
      const qGain = Math.max(-2, Math.min(2, cand.actionQ - first.actionQ));
      const safer = first.danger !== undefined && cand.danger !== undefined
        ? Math.max(-0.25, Math.min(0.25, first.danger - cand.danger)) : 0;
      const gain = mcRawMeans[c] - refVal;
      const reliable = cntSamples[c] === completedWorlds && cntSamples[0] === completedWorlds &&
        completedWorlds >= 4 && gain > 0;
      const margin = 0.75 * gain + 0.25 * qGain + safer - priorCost;
      combinedScore = Number((first.logit + (reliable ? margin : Math.min(-0.01, margin))).toFixed(4));
    }

    stats.set(cand.id, {
      id: cand.id,
      mcValue: mcVal,
      expectedReturn: expRet,
      mcDealInRate: dealInRate,
      mcWinRate: winRate,
      combinedScore,
      samples: cntSamples[c],
    });

    const objective = selectionMode === 'expected_value' ? expRet : combinedScore;
    if (objective > bestObjective) {
      bestObjective = objective;
      bestId = cand.id;
      bestExpectedValue = selectionMode === 'expected_value' ? expRet : mcVal;
    }
  }

  const relLabels: Record<1 | 2 | 3, '下家' | '对家' | '上家'> = {
    1: '下家',
    2: '对家',
    3: '上家',
  };

  const radar = includeRadar
    ? buildTileReadingRadarFromWorlds(view, baseWorlds.slice(0, completedWorlds), relLabels, t0)
    : undefined;

  return {
    used: true,
    bestId,
    expectedValue: Number(bestExpectedValue.toFixed(2)),
    simulations: completedWorlds * activeCands.length,
    searchMs: Math.max(1, Math.round(performance.now() - t0)),
    timedOut,
    stats,
    radar,
  };
}

function inferOpponentStyleTag(opp: PlayerView['players'][number]): string {
  if (opp.isKaiShaiLocked) return '开骰锁听';
  if (opp.melds.length >= 3) return '全求人警戒';
  const pubTiles = opp.melds.filter((m) => m.type !== 'an_gang').flatMap((m) => m.tiles);
  if (opp.melds.length >= 2 && pubTiles.length >= 6) {
    const suits = new Set(pubTiles.map(tileSuit));
    if (suits.size === 1) return '清一色倾向';
    if (pubTiles.every(is258)) return '将将胡倾向';
    if (opp.melds.every((m) => m.type !== 'chi')) return '碰碰胡倾向';
  }
  if (opp.melds.length === 0 && opp.discards.length >= 5) return '门清/七对';
  if (opp.qishouDeclared.length > 0) return `起手${opp.qishouDeclared[0]}`;
  return opp.melds.length > 0 ? `${opp.melds.length}副露推进` : '常规推进';
}

function buildTileReadingRadarFromWorlds(
  view: PlayerView,
  worlds: readonly RuleAdapter[],
  relLabels: Record<1 | 2 | 3, '下家' | '对家' | '上家'>,
  startTimeMs: number,
  turnId = 0,
): TileReadingRadar {
  const viewer = view.seatIndex;
  const kamoMode = view.settings.kamoMode;
  const numWorlds = Math.max(1, worlds.length);
  const overallTileRisk = new Float64Array(27);
  const opponents: OpponentRadarEntry[] = [];

  for (const rel of [1, 2, 3] as const) {
    const seatIndex = (viewer + rel) % 4;
    const oppPublic = view.players[seatIndex];
    const discardSet = new Set(oppPublic.discards);
    const styleTag = inferOpponentStyleTag(oppPublic);
    const waitScore = new Float64Array(27);
    const waitDaHu = new Uint8Array(27);
    let tenpaiWorlds = 0;

    for (const w of worlds) {
      const st = w.getOracleState().seats[seatIndex];
      if (!st || st.hand.length % 3 !== 1) continue;
      const waits = calculateTingInfo(st.hand, st.melds, [], kamoMode);
      if (waits.length === 0) continue;
      tenpaiWorlds++;
      const perWaitNorm = 1 / Math.max(1, Math.min(4, waits.length));
      for (const wt of waits) {
        const isGenbutsu = discardSet.has(wt.tile);
        const catchFactor = wt.modeTag === 'self_draw_only' ? 0.2 : wt.isDaHu ? 1.25 : 1.0;
        const genFactor = isGenbutsu ? 0.12 : 1.0;
        const weight = perWaitNorm * catchFactor * genFactor;
        waitScore[wt.tile] += weight;
        if (wt.isDaHu) waitDaHu[wt.tile] = 1;
      }
    }

    const tenpaiProb = oppPublic.isKaiShaiLocked
      ? 1
      : Number((tenpaiWorlds / numWorlds).toFixed(3));
    const topWaits = Array.from({ length: 27 }, (_, tile) => ({
      tile,
      score: waitScore[tile],
    }))
      .filter((x) => x.score > 0.02)
      .sort((a, b) => b.score - a.score || a.tile - b.tile)
      .slice(0, 4)
      .map((x) => ({
        tile: x.tile,
        label: tileLabel(x.tile),
        prob: Number(Math.min(0.99, x.score / numWorlds).toFixed(3)),
        isDaHu: waitDaHu[x.tile] === 1,
      }));

    // 累加该家对各牌码的放铳风险（再叠加上副露/锁听威胁系数）
    const oppThreatMult = oppPublic.isKaiShaiLocked
      ? 1.5
      : 1 + oppPublic.melds.length * 0.22;
    for (let t = 0; t < 27; t++) {
      if (waitScore[t] > 0) {
        overallTileRisk[t] += (waitScore[t] / numWorlds) * oppThreatMult;
      }
    }

    const threatLevel: OpponentRadarEntry['threatLevel'] =
      oppPublic.isKaiShaiLocked || oppPublic.melds.length >= 3 || tenpaiProb >= 0.45
        ? 'high'
        : oppPublic.melds.length >= 2 || tenpaiProb >= 0.18
          ? 'medium'
          : 'low';

    opponents.push({
      seatIndex,
      relSeat: rel,
      relLabel: relLabels[rel],
      handCount: oppPublic.handCount,
      meldCount: oppPublic.melds.length,
      isKaiShaiLocked: oppPublic.isKaiShaiLocked,
      styleTag,
      tenpaiProb,
      threatLevel,
      topWaits,
    });
  }

  // 对我方当前手牌（含刚摸起的牌）做放铳风险排序，标出最需警戒的牌
  const ownUniqueTiles = Array.from(
    new Set([
      ...view.hand,
      ...(view.drawnTile !== null ? [view.drawnTile] : []),
    ]),
  );
  const dangerHandTiles: HandTileRiskEntry[] = ownUniqueTiles
    .map((tile) => {
      const raw = Math.min(0.99, overallTileRisk[tile]);
      const risk = Number(raw.toFixed(3));
      const level: HandTileRiskEntry['level'] =
        risk >= 0.28 ? 'danger' : risk >= 0.12 ? 'warn' : 'safe';
      return { tile, label: tileLabel(tile), risk, level };
    })
    .filter((x) => x.risk >= 0.04)
    .sort((a, b) => b.risk - a.risk || a.tile - b.tile)
    .slice(0, 4);

  return {
    turnId,
    worlds: worlds.length,
    radarMs: Math.max(1, Math.round(performance.now() - startTimeMs)),
    opponents,
    dangerHandTiles,
  };
}

/**
 * 100% 公平无透视的「读牌雷达」：
 * - 仅从 PlayerView 采样 W 组守恒世界，统计三家听牌率、牌型倾向与高危听口；
 * - 全程纯 TS ~3-12ms 完成，无需神经网络也可运行。
 */
export function buildTileReadingRadar(
  view: PlayerView,
  table: SuitTable,
  options: { worlds?: number; seed?: number; turnId?: number } = {},
): TileReadingRadar | null {
  const t0 = performance.now();
  const targetWorlds = Math.max(4, Math.min(24, options.worlds ?? 16));
  const baseSeed =
    options.seed ??
    (((view.wallRemaining * 2654435761) ^
      ((view.hand[0] ?? 7) * 2246822519) ^
      ((view.discardHistory?.length ?? 0) * 3266489917) ^
      (Date.now() & 0xffffffff)) >>>
      0);
  const worlds: RuleAdapter[] = [];
  for (let attempt = 0; attempt < targetWorlds * 3 && worlds.length < targetWorlds; attempt++) {
    const sim = determinizeFromView(view, table, (baseSeed + attempt * 1000003) >>> 0);
    if (sim) worlds.push(sim);
  }
  if (worlds.length === 0) return null;
  return buildTileReadingRadarFromWorlds(
    view,
    worlds,
    { 1: '下家', 2: '对家', 3: '上家' },
    t0,
    options.turnId ?? 0,
  );
}
