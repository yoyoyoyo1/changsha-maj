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
import { RuleAdapter, decodeAction } from '../engine/RuleAdapter.ts';
import { collectReactions } from '../engine/roundRules.ts';
import { nextRandom, type OracleState, type Scores, type SeatState } from '../engine/state.ts';
import type { PlayerView } from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { chooseGen0, knownTiles } from './gen0.ts';

export interface SearchPolicyLike {
  predict(views: PlayerView[]): Promise<Array<{ id: number; value: number; logits?: Float32Array }>>;
}

export interface MonteCarloCandidateInput {
  id: number;
  prob: number;
  logit: number;
}

export interface MonteCarloCandidateStats {
  id: number;
  mcValue: number;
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
  stats: Map<number, MonteCarloCandidateStats>;
  radar?: TileReadingRadar;
}

export interface MonteCarloOptions {
  /** 采样多少组未知暗牌世界（默认 8；玩家深度提示可用 10）。 */
  worlds?: number;
  /** 仅重排前 K 个高概率候选动作（默认 3）。 */
  topK?: number;
  /** 搜索均值相对原神经网络 logits 的融合强度，受限于 [-1.5, +1.5] 防乱翻盘。 */
  valueWeight?: number;
  /** 可选确定性随机种子（测试用）。 */
  seed?: number;
}

/** 仅在关键分歧步自动触发房间 AI 长考（常规巡目保持 ~25ms 秒出）。 */
export function shouldTriggerMonteCarlo(
  view: PlayerView,
  candidates: readonly MonteCarloCandidateInput[],
): boolean {
  if (candidates.length < 2) return false;
  if (view.turnPhase === 'qishou') return false;
  if (view.turnPhase === 'react' && !view.lastDiscard) return false;
  if (view.turnPhase === 'haidi') return true;
  const top1 = candidates[0];
  if (view.turnPhase === 'react') return top1.prob < 0.85;
  return top1.prob < 0.72;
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
 * 100% 公平无透视的公开视角世界采样器：
 * - 仅使用 viewer 自己可见的手牌、副露、河牌、余墙张数与起手胡/四喜公开亮牌；
 * - 绝不读取对手真实暗手或真实牌墙顺序；
 * - 返回通过 auditState 牌数守恒校验的独立 RuleAdapter 沙盘。
 */
export function determinizeFromView(
  view: PlayerView,
  table: SuitTable,
  seed: number,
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

  // 3) 将其余全部未知牌打乱，依次发给三家对手暗手与余墙
  const pool: number[] = [];
  for (let t = 0; t < 27; t++) {
    for (let c = 0; c < rem[t]; c++) pool.push(t);
  }
  shuffleInPlace(pool, rng);

  let cursor = 0;
  const seats: SeatState[] = view.players.map((p, idx) => {
    let hand: TileCode[];
    let drawnTile: TileCode | null = null;
    if (idx === viewer) {
      hand = view.hand.slice();
      drawnTile = view.drawnTile;
    } else {
      const need = p.handCount - preAssigned[idx].length;
      if (need < 0 || cursor + need > pool.length) {
        hand = [];
      } else {
        hand = sortTiles([...preAssigned[idx], ...pool.slice(cursor, cursor + need)]);
        cursor += need;
      }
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

  const wall = pool.slice(cursor);
  if (wall.length !== view.wallRemaining) return null;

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
        ...(view.lastDiscard.dice ? { dice: [view.lastDiscard.dice[0], view.lastDiscard.dice[1]] as [number, number] } : {}),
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
 * 神经网络引导的浅层蒙特卡洛思考器（1 圈安全推演 + 单次批量神经网络估值截断）：
 * - 对 Top-K 候选在 W 个无透视可能世界里推演到「本局终局」或「本人下一次行动」；
 * - 立刻捕获直接放炮 / 被吃碰杠 / 摸牌进张变化，所有非终局叶子打包成 1 次批量 NN 推理估值；
 * - 避免弱规则打完整局带来的风格污染，同时将单次思考严格控制在 ~0.2–0.6 秒内。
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
  const topK = Math.max(2, Math.min(3, options.topK ?? 3, candidates.length));
  const targetWorlds = Math.max(4, Math.min(16, options.worlds ?? 8));
  const valueWeight = options.valueWeight ?? 0.25;
  // 始终保留前 2 名；第 3 名仅在先验概率 >= 5% 时纳入推演，避免在 <1% 极弱候选上白耗 33% CPU 算力
  const activeCands = candidates
    .slice(0, topK)
    .filter((c, idx) => idx < 2 || c.prob >= 0.05);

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

  // 先构建 W 个共享世界（Common Random Numbers 降方差：同一世界里公平对比 Top-3 候选！）
  const baseWorlds: RuleAdapter[] = [];
  for (let attempt = 0; attempt < targetWorlds * 3 && baseWorlds.length < targetWorlds; attempt++) {
    const sim = determinizeFromView(view, table, (baseSeed + attempt * 1000003) >>> 0);
    if (sim) baseWorlds.push(sim);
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
  const leafMeta: Array<{ candIdx: number }> = [];

  const sumVal = new Float64Array(activeCands.length);
  const cntSamples = new Int32Array(activeCands.length);
  const cntWins = new Int32Array(activeCands.length);
  const cntDealIns = new Int32Array(activeCands.length);

  for (let w = 0; w < baseWorlds.length; w++) {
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
            leafMeta.push({ candIdx: c });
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
        sumVal[c] += delta;
        cntSamples[c]++;
        if (res.wins.some((win) => win.winnerSeat === viewer)) cntWins[c]++;
        if (res.loserSeat === viewer) cntDealIns[c]++;
      } else if (steps >= maxSteps) {
        // 超过步数上限尚未回到本家，用基线估值兜底
        sumVal[c] += baseExpectedValue;
        cntSamples[c]++;
      }
    }
  }

  // 所有非终局叶子打包成 1 次批量神经网络推理，兼顾速度与高段位估值准确度
  if (leafViews.length > 0) {
    const leafPreds = await policy.predict(leafViews);
    for (let i = 0; i < leafViews.length; i++) {
      const c = leafMeta[i].candIdx;
      const v = leafPreds[i].value;
      sumVal[c] += v;
      cntSamples[c]++;
      if (v > 2.5) cntWins[c]++;
    }
  }

  const mcValues = activeCands.map((_, c) =>
    cntSamples[c] > 0 ? sumVal[c] / cntSamples[c] : baseExpectedValue,
  );
  const refVal = mcValues[0];

  const stats = new Map<number, MonteCarloCandidateStats>();
  let bestId = activeCands[0].id;
  let bestCombined = -Infinity;
  let bestMcValue = mcValues[0];

  for (let c = 0; c < activeCands.length; c++) {
    const cand = activeCands[c];
    const n = Math.max(1, cntSamples[c]);
    const mcVal = Number(mcValues[c].toFixed(2));
    const dealInRate = Number((cntDealIns[c] / n).toFixed(4));
    const winRate = Number((cntWins[c] / n).toFixed(4));
    // 保守融合：MC 相对第一候选的净分差按 valueWeight 换算为 logit 修正，限幅 [-1.5, +1.5]
    const deltaBonus = Math.max(-1.5, Math.min(1.5, (mcVal - refVal) * valueWeight));
    const combinedScore = Number((cand.logit + deltaBonus).toFixed(4));

    stats.set(cand.id, {
      id: cand.id,
      mcValue: mcVal,
      mcDealInRate: dealInRate,
      mcWinRate: winRate,
      combinedScore,
      samples: cntSamples[c],
    });
    if (combinedScore > bestCombined) {
      bestCombined = combinedScore;
      bestId = cand.id;
      bestMcValue = mcVal;
    }
  }

  const relLabels: Record<1 | 2 | 3, '下家' | '对家' | '上家'> = {
    1: '下家',
    2: '对家',
    3: '上家',
  };

  const radar = buildTileReadingRadarFromWorlds(view, baseWorlds, relLabels, t0);

  return {
    used: true,
    bestId,
    expectedValue: Number(bestMcValue.toFixed(2)),
    simulations: baseWorlds.length * activeCands.length,
    searchMs: Math.max(1, Math.round(performance.now() - t0)),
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
