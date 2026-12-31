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
import { RuleAdapter } from '../engine/RuleAdapter.ts';
import { collectReactions } from '../engine/roundRules.ts';
import { nextRandom, type OracleState, type Scores, type SeatState } from '../engine/state.ts';
import type { PlayerView } from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { knownTiles } from './gen0.ts';

function shuffleInPlace(arr: number[], rng: { rng: number }): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(nextRandom(rng) * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

/**
 * 利用读牌后验 hand_estimate[81] 引导未知牌在三家对手与牌墙之间的 100% 公平采样：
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
    if (remCap[0] > 0) w0 = remCap[0] * (0.02 + Math.pow(Math.max(0, handEstimate[tile]), 1.15));
    if (remCap[1] > 0) w1 = remCap[1] * (0.02 + Math.pow(Math.max(0, handEstimate[27 + tile]), 1.15));
    if (remCap[2] > 0) w2 = remCap[2] * (0.02 + Math.pow(Math.max(0, handEstimate[54 + tile]), 1.15));
    if (remCap[3] > 0) w3 = remCap[3] * (0.02 + wallBaseRate * 0.22);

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
 * 100% 公平无透视的公开视角世界采样器：
 * - 仅使用 viewer 自己可见的手牌、副露、河牌、余墙张数与起手胡/四喜公开亮牌；
 * - 可选传入 handEstimate（同样仅由公开视角算出）引导采样分布；
 * - 绝不读取对手真实暗手或真实牌墙顺序；
 * - 返回通过 auditState 牌数守恒校验的独立 RuleAdapter 沙盘（供读牌雷达与离线标注复用）。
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
  oppTenpai?: Float32Array,
  oppThreat?: Float32Array,
  nnDanger?: Float32Array,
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

    const mcTenpai = tenpaiWorlds / numWorlds;
    const nnTenpai = oppTenpai && oppTenpai.length >= 3 ? oppTenpai[rel - 1] : undefined;
    const nnThreat = oppThreat && oppThreat.length >= 3 ? oppThreat[rel - 1] : 0;
    const tenpaiProb = oppPublic.isKaiShaiLocked
      ? 1
      : Number(
          (nnTenpai !== undefined ? 0.65 * nnTenpai + 0.35 * mcTenpai : mcTenpai).toFixed(3),
        );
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
      oppPublic.isKaiShaiLocked || oppPublic.melds.length >= 3 || tenpaiProb >= 0.45 || (tenpaiProb >= 0.25 && nnThreat >= 0.4)
        ? 'high'
        : oppPublic.melds.length >= 2 || tenpaiProb >= 0.18 || nnThreat >= 0.35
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

  // 对我方当前手牌（含刚摸起的牌）做放铳风险排序，融合神经网 danger 头与多世界采样
  const ownUniqueTiles = Array.from(
    new Set([
      ...view.hand,
      ...(view.drawnTile !== null ? [view.drawnTile] : []),
    ]),
  );
  const hasNNDanger = Boolean(nnDanger && nnDanger.length >= 27);
  const dangerHandTiles: HandTileRiskEntry[] = ownUniqueTiles
    .map((tile) => {
      const mcRisk = Math.min(0.99, overallTileRisk[tile]);
      const nnRisk = hasNNDanger
        ? Math.max(0, Math.min(0.99, Number(nnDanger![tile]) || 0))
        : undefined;
      const blended =
        nnRisk !== undefined ? Math.min(0.99, Math.max(nnRisk, 0.7 * nnRisk + 0.3 * mcRisk)) : mcRisk;
      const risk = Number(blended.toFixed(3));
      const level: HandTileRiskEntry['level'] =
        risk >= 0.16 ? 'danger' : risk >= 0.08 ? 'warn' : 'safe';
      return { tile, label: tileLabel(tile), risk, level };
    })
    .filter((x) => x.risk >= 0.08)
    .sort((a, b) => b.risk - a.risk || a.tile - b.tile)
    .slice(0, 6);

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
 * - 若传入同回合神经网络预测，融合模型 danger / oppTenpai / oppThreat 提升危险张准确度。
 */
export function buildTileReadingRadar(
  view: PlayerView,
  table: SuitTable,
  options: {
    worlds?: number;
    seed?: number;
    turnId?: number;
    nnDanger?: Float32Array;
    oppTenpai?: Float32Array;
    oppThreat?: Float32Array;
  } = {},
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
    options.oppTenpai,
    options.oppThreat,
    options.nnDanger,
  );
}
