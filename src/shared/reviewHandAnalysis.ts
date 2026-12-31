import { HandDistance } from './handDistance.ts';
import {
  TOTAL_TILE_TYPES,
  calculateTingInfo,
  countTiles,
  sortTiles,
  tileLabel,
} from './mahjongRules.ts';
import type {
  AIActionCandidate,
  AIReviewGrade,
  AIReviewPhaseStat,
  HandTileRiskEntry,
  Meld,
  PaipuAIDecisionReview,
  PaipuAIReviewSummary,
  PaipuListSummary,
  PaipuRecord,
  ReviewRouteShanten,
  ReviewUkeireSummary,
  ReviewUkeireTile,
  TileCode,
} from './types.ts';

export interface ReviewPlayerPublicSnapshot {
  discards: readonly TileCode[];
  melds: readonly Meld[];
  gangRevealTiles?: readonly TileCode[];
}

export interface EvaluateActionUkeireInput {
  hand: readonly TileCode[];
  drawnTile: TileCode | null;
  offeredTile?: TileCode;
  melds: readonly Meld[];
  knownCounts: readonly number[];
  kamoMode: boolean;
  actionType: AIActionCandidate['actionType'];
  tile?: TileCode;
  chiPair?: readonly [TileCode, TileCode];
}

export interface ResolvedDecisionHandContext {
  hand: TileCode[];
  drawnTile: TileCode | null;
  offeredTile?: TileCode;
  melds: Meld[];
  playerUkeire?: ReviewUkeireSummary;
  top1Ukeire?: ReviewUkeireSummary;
  isReconstructed: boolean;
}

/** 汇总本家公开视角下所有已知牌张数（暗手 + 刚摸牌 + 自身全部副露 + 场上弃牌与可见副露）。 */
export function collectKnownCounts(
  hand: readonly TileCode[],
  drawnTile: TileCode | null,
  players: readonly ReviewPlayerPublicSnapshot[],
): number[] {
  const counts = countTiles([...hand]);
  if (drawnTile !== null && drawnTile >= 0 && drawnTile < TOTAL_TILE_TYPES) {
    counts[drawnTile]++;
  }
  for (const p of players) {
    for (const tile of p.discards) {
      if (tile >= 0 && tile < TOTAL_TILE_TYPES) counts[tile]++;
    }
    if (p.gangRevealTiles) {
      for (const tile of p.gangRevealTiles) {
        if (tile >= 0 && tile < TOTAL_TILE_TYPES) counts[tile]++;
      }
    }
    for (const meld of p.melds) {
      for (const tile of meld.tiles) {
        if (tile >= 0 && tile < TOTAL_TILE_TYPES) counts[tile]++;
      }
    }
  }
  return counts;
}

function removeOneTile(tiles: readonly TileCode[], target: TileCode): TileCode[] | null {
  const idx = tiles.indexOf(target);
  if (idx < 0) return null;
  const next = tiles.slice();
  next.splice(idx, 1);
  return next;
}

/** 计算 1 向听手牌的二阶好形听牌率（进张后可听 >=2 门且总余张 >=6 张的加权比例，0~1）。 */
function computeGoodShapeRate(
  dist: HandDistance,
  counts: number[],
  knownCounts: readonly number[],
  improvingTiles: readonly ReviewUkeireTile[],
  melds: readonly Meld[],
  kamoMode: boolean,
): number | undefined {
  let totalWeight = 0;
  let goodWeight = 0;
  const known = Array.from(knownCounts);

  for (const item of improvingTiles) {
    const rem = item.remaining;
    if (rem <= 0) continue;
    totalWeight += rem;
    counts[item.tile]++;
    known[item.tile] = Math.min(4, (known[item.tile] ?? 0) + 1);

    let hasGoodTenpai = false;
    for (let d = 0; d < TOTAL_TILE_TYPES; d++) {
      if (counts[d] <= 0 || d === item.tile) continue;
      counts[d]--;
      const next = dist.evaluateDetailed(counts);
      if (next.shanten === 0) {
        // 检查听牌后的有效听口门数与剩余张数
        const handAfter: TileCode[] = [];
        for (let t = 0; t < TOTAL_TILE_TYPES; t++) {
          for (let c = 0; c < counts[t]; c++) handAfter.push(t);
        }
        const ting = calculateTingInfo(handAfter, melds as Meld[], [], kamoMode);
        let types = 0;
        let total = 0;
        for (const w of ting) {
          const left = Math.max(0, 4 - (known[w.tile] ?? 0));
          if (left > 0) {
            types++;
            total += left;
          }
        }
        if (types >= 2 && total >= 6) {
          hasGoodTenpai = true;
        }
      }
      counts[d]++;
      if (hasGoodTenpai) break;
    }

    if (hasGoodTenpai) goodWeight += rem;
    known[item.tile] = knownCounts[item.tile] ?? 0;
    counts[item.tile]--;
  }

  if (totalWeight <= 0) return undefined;
  return Number((goodWeight / totalWeight).toFixed(3));
}

/** 计算 3g+1 暗手在给定副露与已知牌数下的精确向听、五路线距离、有效进张与 1 向听好形率。 */
export function computeHandUkeire(
  hand: readonly TileCode[],
  melds: readonly Meld[],
  knownCounts: readonly number[],
  kamoMode: boolean,
): ReviewUkeireSummary | undefined {
  if (hand.length % 3 !== 1) return undefined;
  const sortedHand = sortTiles([...hand]);
  const counts = countTiles(sortedHand);
  const meldList = melds.map((m) => ({ ...m, tiles: [...m.tiles] }));
  const dist = new HandDistance(meldList);
  const detail = dist.evaluateDetailed(counts);
  const routes: ReviewRouteShanten = {
    normal: detail.normal,
    qiDui: detail.qiDui,
    jiangJiang: detail.jiangJiang,
    qingYiSe: detail.qingYiSe,
    qingYiSeSuit: detail.qingYiSeSuit,
    pengPeng: detail.pengPeng,
  };

  if (detail.shanten === 0) {
    const ting = calculateTingInfo(sortedHand, meldList, [], kamoMode);
    if (ting.length > 0) {
      const tiles: ReviewUkeireTile[] = ting.map((item) => ({
        tile: item.tile,
        remaining: Math.max(0, 4 - (knownCounts[item.tile] ?? 0)),
        ...(item.isDaHu ? { isDaHu: true } : {}),
      }));
      let types = 0;
      let totalCount = 0;
      for (const t of tiles) {
        if (t.remaining > 0) {
          types++;
          totalCount += t.remaining;
        }
      }
      return {
        shanten: 0,
        types,
        totalCount,
        tiles,
        routes,
      };
    }
    return {
      shanten: 1,
      types: 0,
      totalCount: 0,
      tiles: [],
      routes,
    };
  }

  const tiles: ReviewUkeireTile[] = [];
  let totalCount = 0;
  for (let t = 0; t < TOTAL_TILE_TYPES; t++) {
    const rem = Math.max(0, 4 - (knownCounts[t] ?? 0));
    if (rem <= 0 || counts[t] >= 4) continue;
    counts[t]++;
    const next = dist.evaluateDetailed(counts);
    counts[t]--;
    if (next.shanten < detail.shanten) {
      tiles.push({
        tile: t,
        remaining: rem,
        ...(next.big < detail.shanten ? { isDaHu: true } : {}),
      });
      totalCount += rem;
    }
  }

  const goodShapeRate =
    detail.shanten === 1 && tiles.length > 0
      ? computeGoodShapeRate(dist, counts, knownCounts, tiles, meldList, kamoMode)
      : undefined;

  return {
    shanten: detail.shanten,
    types: tiles.length,
    totalCount,
    tiles,
    routes,
    ...(goodShapeRate !== undefined ? { goodShapeRate } : {}),
  };
}

function isBetterUkeire(a: ReviewUkeireSummary, b: ReviewUkeireSummary): boolean {
  if (a.shanten !== b.shanten) return a.shanten < b.shanten;
  if (a.totalCount !== b.totalCount) return a.totalCount > b.totalCount;
  return a.types > b.types;
}

function pickBestPostCallDiscard(
  handAfterMeld: readonly TileCode[],
  nextMelds: readonly Meld[],
  knownCounts: readonly number[],
  kamoMode: boolean,
): ReviewUkeireSummary | undefined {
  if (handAfterMeld.length % 3 !== 2) return undefined;
  const seen = new Set<TileCode>();
  let best: ReviewUkeireSummary | undefined;

  for (const discardTile of sortTiles([...handAfterMeld])) {
    if (seen.has(discardTile)) continue;
    seen.add(discardTile);
    const nextHand = removeOneTile(handAfterMeld, discardTile);
    if (!nextHand) continue;
    const summary = computeHandUkeire(nextHand, nextMelds, knownCounts, kamoMode);
    if (!summary) continue;
    const candidate: ReviewUkeireSummary = { ...summary, followupDiscard: discardTile };
    if (!best || isBetterUkeire(candidate, best)) {
      best = candidate;
    }
  }
  return best;
}

/** 计算执行指定动作（出牌 / 过 / 吃 / 碰）后的向听与有效进张。 */
export function evaluateActionUkeire(
  input: EvaluateActionUkeireInput,
): ReviewUkeireSummary | undefined {
  const { hand, drawnTile, offeredTile, melds, knownCounts, kamoMode, actionType, tile, chiPair } =
    input;

  if (actionType === 'discard') {
    if (tile === undefined) return undefined;
    const full = drawnTile !== null ? [...hand, drawnTile] : [...hand];
    const afterHand = removeOneTile(full, tile);
    if (!afterHand) return undefined;
    return computeHandUkeire(afterHand, melds, knownCounts, kamoMode);
  }

  if (actionType === 'pass') {
    if (hand.length % 3 !== 1) return undefined;
    return computeHandUkeire(hand, melds, knownCounts, kamoMode);
  }

  if (actionType === 'chi') {
    if (!chiPair || offeredTile === undefined) return undefined;
    const step1 = removeOneTile(hand, chiPair[0]);
    if (!step1) return undefined;
    const step2 = removeOneTile(step1, chiPair[1]);
    if (!step2) return undefined;
    const nextMelds: Meld[] = [
      ...melds,
      { type: 'chi', tiles: sortTiles([chiPair[0], chiPair[1], offeredTile]) },
    ];
    return pickBestPostCallDiscard(step2, nextMelds, knownCounts, kamoMode);
  }

  if (actionType === 'peng') {
    if (offeredTile === undefined) return undefined;
    const step1 = removeOneTile(hand, offeredTile);
    if (!step1) return undefined;
    const step2 = removeOneTile(step1, offeredTile);
    if (!step2) return undefined;
    const nextMelds: Meld[] = [
      ...melds,
      { type: 'peng', tiles: [offeredTile, offeredTile, offeredTile] },
    ];
    return pickBestPostCallDiscard(step2, nextMelds, knownCounts, kamoMode);
  }

  if (actionType === 'an_gang') {
    if (tile === undefined) return undefined;
    const full = drawnTile !== null ? [...hand, drawnTile] : [...hand];
    let cur: TileCode[] | null = full;
    for (let i = 0; i < 4; i++) {
      cur = cur ? removeOneTile(cur, tile) : null;
    }
    if (!cur) return undefined;
    const nextMelds: Meld[] = [
      ...melds,
      { type: 'an_gang', tiles: [tile, tile, tile, tile], actionTag: 'bu_zhang' },
    ];
    return computeHandUkeire(cur, nextMelds, knownCounts, kamoMode);
  }

  if (actionType === 'bu_gang') {
    if (tile === undefined) return undefined;
    const full = drawnTile !== null ? [...hand, drawnTile] : [...hand];
    const after = removeOneTile(full, tile);
    if (!after) return undefined;
    let upgraded = false;
    const nextMelds: Meld[] = melds.map((m) => {
      if (!upgraded && m.type === 'peng' && m.tiles[0] === tile) {
        upgraded = true;
        return { ...m, type: 'bu_gang', tiles: [tile, tile, tile, tile], actionTag: 'bu_zhang' };
      }
      return { ...m, tiles: [...m.tiles] };
    });
    if (!upgraded) return undefined;
    return computeHandUkeire(after, nextMelds, knownCounts, kamoMode);
  }

  if (actionType === 'gang') {
    if (offeredTile === undefined) return undefined;
    let cur: TileCode[] | null = [...hand];
    for (let i = 0; i < 3; i++) {
      cur = cur ? removeOneTile(cur, offeredTile) : null;
    }
    if (!cur) return undefined;
    const nextMelds: Meld[] = [
      ...melds,
      { type: 'ming_gang', tiles: [offeredTile, offeredTile, offeredTile, offeredTile], actionTag: 'bu_zhang' },
    ];
    return computeHandUkeire(cur, nextMelds, knownCounts, kamoMode);
  }

  if (actionType === 'kai_shai') {
    const target = tile ?? offeredTile;
    if (target === undefined) return undefined;
    if (offeredTile !== undefined && hand.length % 3 === 1) {
      let cur: TileCode[] | null = [...hand];
      for (let i = 0; i < 3; i++) {
        cur = cur ? removeOneTile(cur, target) : null;
      }
      if (!cur) return undefined;
      const nextMelds: Meld[] = [
        ...melds,
        { type: 'ming_gang', tiles: [target, target, target, target], actionTag: 'kai_shai' },
      ];
      return computeHandUkeire(cur, nextMelds, knownCounts, kamoMode);
    }
    const full = drawnTile !== null ? [...hand, drawnTile] : [...hand];
    const hasPeng = melds.some((m) => m.type === 'peng' && m.tiles[0] === target);
    if (hasPeng) {
      const after = removeOneTile(full, target);
      if (!after) return undefined;
      let upgraded = false;
      const nextMelds: Meld[] = melds.map((m) => {
        if (!upgraded && m.type === 'peng' && m.tiles[0] === target) {
          upgraded = true;
          return { ...m, type: 'bu_gang', tiles: [target, target, target, target], actionTag: 'kai_shai' };
        }
        return { ...m, tiles: [...m.tiles] };
      });
      return computeHandUkeire(after, nextMelds, knownCounts, kamoMode);
    }
    let cur: TileCode[] | null = full;
    for (let i = 0; i < 4; i++) {
      cur = cur ? removeOneTile(cur, target) : null;
    }
    if (!cur) return undefined;
    const nextMelds: Meld[] = [
      ...melds,
      { type: 'an_gang', tiles: [target, target, target, target], actionTag: 'kai_shai' },
    ];
    return computeHandUkeire(cur, nextMelds, knownCounts, kamoMode);
  }

  return undefined;
}

/** 批量计算当前手牌中每一种不同牌打出后的精确向听、进张与五路线距离（用于交互式 What-If 探索）。 */
export function computeAllDiscardUkeire(
  hand: readonly TileCode[],
  drawnTile: TileCode | null,
  melds: readonly Meld[],
  knownCounts: readonly number[],
  kamoMode: boolean,
): Map<TileCode, ReviewUkeireSummary> {
  const map = new Map<TileCode, ReviewUkeireSummary>();
  const full = drawnTile !== null ? [...hand, drawnTile] : [...hand];
  if (full.length % 3 !== 2) return map;
  for (const tile of new Set(full)) {
    const summary = evaluateActionUkeire({
      hand,
      drawnTile,
      melds,
      knownCounts,
      kamoMode,
      actionType: 'discard',
      tile,
    });
    if (summary) map.set(tile, summary);
  }
  return map;
}

/** 格式化 5 路线大胡距离中最有潜力的 1~2 条大胡路线，供 UI 与教练展示。 */
export function describePromisingRoutes(
  routes?: ReviewRouteShanten,
): { label: string; shanten: number }[] {
  if (!routes) return [];
  const suitNames = ['万', '条', '筒'];
  const items: { label: string; shanten: number }[] = [
    {
      label:
        routes.qingYiSeSuit >= 0 && routes.qingYiSeSuit < 3
          ? `${suitNames[routes.qingYiSeSuit]}清一色`
          : '清一色',
      shanten: routes.qingYiSe,
    },
    { label: '将将胡', shanten: routes.jiangJiang },
    { label: '七小对', shanten: routes.qiDui },
    { label: '碰碰胡', shanten: routes.pengPeng },
  ];
  return items
    .filter((x) => x.shanten >= 0 && x.shanten <= 2)
    .sort((a, b) => a.shanten - b.shanten)
    .slice(0, 2);
}

/** 从完整 PaipuRecord 构建轻量列表摘要（保留跨局技术画像所需的聚合指标，剔除逐手大数组）。 */
export function buildPaipuListSummary(rec: PaipuRecord): PaipuListSummary {
  const mySnap = rec.playerSnapshots?.[rec.mySeat];
  const myDaHu = Boolean(mySnap && mySnap.winningTile !== null && mySnap.basePoints > 1);
  let aiReviewSummary: PaipuAIReviewSummary | undefined;
  if (rec.aiReview) {
    const r = rec.aiReview;
    const tagLosses: Record<string, { count: number; totalQLoss: number }> = {};
    let totalQLoss = r.totalQLoss ?? 0;
    const computedLoss = r.totalQLoss === undefined;
    for (const d of r.decisions) {
      const loss = d.qLoss ?? 0;
      if (computedLoss && d.rating !== 'match') totalQLoss += loss;
      if (d.rating === 'blunder' || d.rating === 'inaccuracy') {
        for (const tag of d.coachTags ?? []) {
          if (tag === '关键胜负手') continue;
          const prev = tagLosses[tag] ?? { count: 0, totalQLoss: 0 };
          prev.count += 1;
          prev.totalQLoss = Number((prev.totalQLoss + loss).toFixed(2));
          tagLosses[tag] = prev;
        }
      }
    }
    const avgQLoss =
      r.avgQLoss ??
      (r.totalDecisions > 0 ? Number((totalQLoss / r.totalDecisions).toFixed(3)) : 0);
    aiReviewSummary = {
      modelName: r.modelName,
      totalDecisions: r.totalDecisions,
      top1Matches: r.top1Matches,
      top3Matches: r.top3Matches,
      agreementRate: r.agreementRate,
      top3Rate: r.top3Rate,
      blunderCount: r.blunderCount,
      inaccuracyCount: r.inaccuracyCount,
      goodCount: r.goodCount,
      totalQLoss: Number(totalQLoss.toFixed(2)),
      avgQLoss,
      grade: r.grade ?? computeGradeFromMetrics(avgQLoss, r.agreementRate, r.blunderCount, r.totalDecisions),
      phaseStats: r.phaseStats ?? computePhaseStatsFromDecisions(r.decisions),
      tagLosses,
      coachSummary: r.coachSummary,
      keyTurningStep: r.keyTurningStep,
    };
  }
  return {
    id: rec.id,
    userId: rec.userId,
    playedAt: rec.playedAt,
    roomCode: rec.roomCode,
    isSinglePlayer: rec.isSinglePlayer,
    roundNumber: rec.roundNumber,
    totalRounds: rec.totalRounds,
    mySeat: rec.mySeat,
    dealerSeat: rec.dealerSeat,
    settings: { ...rec.settings },
    winSource: rec.winSource,
    winnerSeats: [...rec.winnerSeats],
    loserSeat: rec.loserSeat,
    fanNames: [...rec.fanNames],
    myScoreDelta: rec.myScoreDelta,
    myFinalScore: rec.myFinalScore,
    myOutcome: rec.myOutcome,
    myDaHu,
    actionCount: rec.actions?.length ?? 0,
    ...(aiReviewSummary ? { aiReviewSummary } : {}),
  };
}

export function computeGradeFromMetrics(
  avgQLoss: number,
  agreementRate: number,
  blunderCount: number,
  totalDecisions: number,
): AIReviewGrade {
  const blunderRate = totalDecisions > 0 ? blunderCount / totalDecisions : 0;
  if (avgQLoss <= 0.12 && agreementRate >= 0.78 && blunderCount === 0) return 'S+';
  if (avgQLoss <= 0.25 && agreementRate >= 0.65 && blunderRate <= 0.06) return 'S';
  if (avgQLoss <= 0.48 && agreementRate >= 0.5 && blunderRate <= 0.12) return 'A';
  if (avgQLoss <= 0.85 && blunderRate <= 0.22) return 'B';
  return 'C';
}

export function computePhaseStatsFromDecisions(
  decisions: readonly PaipuAIDecisionReview[],
): AIReviewPhaseStat[] {
  const buckets: Record<'discard' | 'react' | 'special', AIReviewPhaseStat> = {
    discard: { phase: 'discard', label: '常规出牌', total: 0, matches: 0, blunders: 0, totalQLoss: 0 },
    react: { phase: 'react', label: '吃碰副露', total: 0, matches: 0, blunders: 0, totalQLoss: 0 },
    special: { phase: 'special', label: '开骰·杠·海底·起手', total: 0, matches: 0, blunders: 0, totalQLoss: 0 },
  };
  for (const d of decisions) {
    const isSpecialAction =
      d.turnPhase === 'qishou' ||
      d.turnPhase === 'haidi' ||
      d.top1.actionType === 'kai_shai' ||
      d.top1.actionType === 'an_gang' ||
      d.top1.actionType === 'bu_gang' ||
      d.top1.actionType === 'gang' ||
      d.top1.actionType === 'midway_sixi';
    const key = isSpecialAction ? 'special' : d.turnPhase === 'react' ? 'react' : 'discard';
    const b = buckets[key];
    b.total += 1;
    if (d.rating === 'match') b.matches += 1;
    if (d.rating === 'blunder') b.blunders += 1;
    if (d.rating !== 'match' && d.qLoss !== undefined) {
      b.totalQLoss = Number((b.totalQLoss + d.qLoss).toFixed(2));
    }
  }
  return (['discard', 'react', 'special'] as const)
    .map((k) => buckets[k])
    .filter((b) => b.total > 0);
}

export interface AggregatedReviewProfile {
  reviewedRounds: number;
  totalDecisions: number;
  overallAgreement: number;
  overallTop3: number;
  overallAvgQLoss: number;
  overallGrade: AIReviewGrade;
  totalBlunders: number;
  totalInaccuracies: number;
  phaseStats: AIReviewPhaseStat[];
  topWeaknesses: { tag: string; count: number; totalQLoss: number }[];
  trend: {
    id: string;
    playedAt: string;
    agreementRate: number;
    avgQLoss: number;
    grade: AIReviewGrade;
    blunderCount: number;
    myScoreDelta: number;
  }[];
}

/** 聚合多局牌谱摘要或完整牌谱，生成跨局「个人麻将技术画像」。 */
export function aggregateReviewProfile(
  items: readonly (PaipuListSummary | PaipuRecord)[],
): AggregatedReviewProfile | null {
  const summaries: {
    id: string;
    playedAt: string;
    myScoreDelta: number;
    rev: PaipuAIReviewSummary;
  }[] = [];

  for (const item of items) {
    if ('aiReviewSummary' in item && item.aiReviewSummary) {
      summaries.push({
        id: item.id,
        playedAt: item.playedAt,
        myScoreDelta: item.myScoreDelta,
        rev: item.aiReviewSummary,
      });
    } else if ('aiReview' in item && item.aiReview) {
      const s = buildPaipuListSummary(item as PaipuRecord);
      if (s.aiReviewSummary) {
        summaries.push({
          id: s.id,
          playedAt: s.playedAt,
          myScoreDelta: s.myScoreDelta,
          rev: s.aiReviewSummary,
        });
      }
    }
  }

  if (summaries.length === 0) return null;

  let totalDecisions = 0;
  let totalMatches = 0;
  let totalTop3 = 0;
  let totalBlunders = 0;
  let totalInaccuracies = 0;
  let totalQLoss = 0;

  const phaseMap: Record<'discard' | 'react' | 'special', AIReviewPhaseStat> = {
    discard: { phase: 'discard', label: '常规出牌', total: 0, matches: 0, blunders: 0, totalQLoss: 0 },
    react: { phase: 'react', label: '吃碰副露', total: 0, matches: 0, blunders: 0, totalQLoss: 0 },
    special: { phase: 'special', label: '开骰·杠·海底·起手', total: 0, matches: 0, blunders: 0, totalQLoss: 0 },
  };
  const tagMap = new Map<string, { count: number; totalQLoss: number }>();

  for (const { rev } of summaries) {
    totalDecisions += rev.totalDecisions;
    totalMatches += rev.top1Matches;
    totalTop3 += rev.top3Matches;
    totalBlunders += rev.blunderCount;
    totalInaccuracies += rev.inaccuracyCount;
    totalQLoss += rev.totalQLoss ?? (rev.avgQLoss ?? 0) * rev.totalDecisions;

    for (const ps of rev.phaseStats ?? []) {
      const dst = phaseMap[ps.phase];
      dst.total += ps.total;
      dst.matches += ps.matches;
      dst.blunders += ps.blunders;
      dst.totalQLoss = Number((dst.totalQLoss + ps.totalQLoss).toFixed(2));
    }
    for (const [tag, stat] of Object.entries(rev.tagLosses ?? {})) {
      const cur = tagMap.get(tag) ?? { count: 0, totalQLoss: 0 };
      cur.count += stat.count;
      cur.totalQLoss = Number((cur.totalQLoss + stat.totalQLoss).toFixed(2));
      tagMap.set(tag, cur);
    }
  }

  const overallAgreement = totalDecisions > 0 ? totalMatches / totalDecisions : 0;
  const overallTop3 = totalDecisions > 0 ? totalTop3 / totalDecisions : 0;
  const overallAvgQLoss = totalDecisions > 0 ? Number((totalQLoss / totalDecisions).toFixed(3)) : 0;
  const overallGrade = computeGradeFromMetrics(
    overallAvgQLoss,
    overallAgreement,
    totalBlunders,
    totalDecisions,
  );

  const topWeaknesses = Array.from(tagMap.entries())
    .map(([tag, s]) => ({ tag, count: s.count, totalQLoss: s.totalQLoss }))
    .sort((a, b) => b.totalQLoss - a.totalQLoss || b.count - a.count)
    .slice(0, 6);

  // 按时间正序取最近 20 局作为趋势曲线
  const trend = summaries
    .slice(0, 20)
    .reverse()
    .map(({ id, playedAt, myScoreDelta, rev }) => ({
      id,
      playedAt,
      agreementRate: rev.agreementRate,
      avgQLoss: rev.avgQLoss ?? 0,
      grade:
        rev.grade ??
        computeGradeFromMetrics(
          rev.avgQLoss ?? 0,
          rev.agreementRate,
          rev.blunderCount,
          rev.totalDecisions,
        ),
      blunderCount: rev.blunderCount,
      myScoreDelta,
    }));

  return {
    reviewedRounds: summaries.length,
    totalDecisions,
    overallAgreement,
    overallTop3,
    overallAvgQLoss,
    overallGrade,
    totalBlunders,
    totalInaccuracies,
    phaseStats: (['discard', 'react', 'special'] as const)
      .map((k) => phaseMap[k])
      .filter((p) => p.total > 0),
    topWeaknesses,
    trend,
  };
}

export function formatShantenText(shanten: number): string {
  if (shanten <= 0) return '听牌';
  return `${shanten}向听`;
}

export const HAND_DANGER_WARN_THRESHOLD = 0.08;
export const HAND_DANGER_HIGH_THRESHOLD = 0.16;

export function classifyTileDangerLevel(risk: number): HandTileRiskEntry['level'] {
  if (risk >= HAND_DANGER_HIGH_THRESHOLD) return 'danger';
  if (risk >= HAND_DANGER_WARN_THRESHOLD) return 'warn';
  return 'safe';
}

/**
 * 基于神经网络 27 维 danger 头（点炮概率 0~1），筛选当前手牌中达到警戒/高危阈值的危险张，
 * 按放铳风险从高到低排序（同分按牌码升序）。
 */
export function buildHandDangerEntries(
  hand: readonly TileCode[],
  drawnTile: TileCode | null,
  nnDanger?: Float32Array | readonly number[],
  minRisk = HAND_DANGER_WARN_THRESHOLD,
): HandTileRiskEntry[] {
  if (!nnDanger || nnDanger.length < TOTAL_TILE_TYPES) return [];
  const seen = new Set<TileCode>();
  const uniqueTiles: TileCode[] = [];
  for (const tile of hand) {
    if (tile >= 0 && tile < TOTAL_TILE_TYPES && !seen.has(tile)) {
      seen.add(tile);
      uniqueTiles.push(tile);
    }
  }
  if (drawnTile !== null && drawnTile >= 0 && drawnTile < TOTAL_TILE_TYPES && !seen.has(drawnTile)) {
    seen.add(drawnTile);
    uniqueTiles.push(drawnTile);
  }

  const entries: HandTileRiskEntry[] = [];
  for (const tile of uniqueTiles) {
    const raw = Number(nnDanger[tile]);
    if (!Number.isFinite(raw)) continue;
    const clamped = Math.max(0, Math.min(0.99, raw));
    if (clamped < minRisk) continue;
    const risk = Number(clamped.toFixed(3));
    entries.push({
      tile,
      label: tileLabel(tile),
      risk,
      level: classifyTileDangerLevel(risk),
    });
  }
  entries.sort((a, b) => b.risk - a.risk || a.tile - b.tile);
  return entries;
}

/**
 * 读取单手复盘的危险张列表：
 * - 新牌谱直接返回模型落盘的整手 `dangerTiles`；
 * - 历史牌谱若已记录 `playerDanger` / `top1Danger`，自动补全对应牌的风险条目供界面标示。
 */
export function resolveDecisionDangerEntries(
  decision: PaipuAIDecisionReview,
): HandTileRiskEntry[] {
  if (decision.turnPhase !== 'discard') return [];
  if (Array.isArray(decision.dangerTiles) && decision.dangerTiles.length > 0) {
    return decision.dangerTiles;
  }
  const byTile = new Map<TileCode, HandTileRiskEntry>();
  const addIfRisky = (tile: TileCode | undefined, rawRisk: number | undefined) => {
    if (tile === undefined || rawRisk === undefined || !Number.isFinite(rawRisk)) return;
    if (tile < 0 || tile >= TOTAL_TILE_TYPES) return;
    const clamped = Math.max(0, Math.min(0.99, rawRisk));
    if (clamped < HAND_DANGER_WARN_THRESHOLD) return;
    const risk = Number(clamped.toFixed(3));
    const prev = byTile.get(tile);
    if (!prev || risk > prev.risk) {
      byTile.set(tile, {
        tile,
        label: tileLabel(tile),
        risk,
        level: classifyTileDangerLevel(risk),
      });
    }
  };
  addIfRisky(decision.playerTile, decision.playerDanger);
  if (decision.top1.actionType === 'discard') {
    addIfRisky(decision.top1.tile, decision.top1Danger);
  }
  return Array.from(byTile.values()).sort((a, b) => b.risk - a.risk || a.tile - b.tile);
}

function inferActionTypeFromDecision(
  decision: PaipuAIDecisionReview,
): AIActionCandidate['actionType'] {
  const matched = decision.candidates.find((c) => c.id === decision.playerActionId);
  if (matched) return matched.actionType;
  if (decision.playerActionLabel.startsWith('打 ')) return 'discard';
  if (decision.playerActionLabel === '过') return 'pass';
  if (decision.playerActionLabel.startsWith('吃 ')) return 'chi';
  if (decision.playerActionLabel.startsWith('碰')) return 'peng';
  if (decision.playerActionLabel === '胡牌') return 'hu';
  if (decision.playerActionLabel === '起手胡') return 'qishou_hu';
  if (decision.playerActionLabel === '摸海底') return 'haidi';
  return 'discard';
}

/**
 * 读取单手复盘的当时手牌、摸牌与进张对比：
 * - 新牌谱直接返回落盘的精确快照与进张；
 * - 早期未保存手牌快照的旧牌谱，对可 100% 精确反推的局面（起手、庄家首巡、局末最后一打）自动还原并现算进张。
 */
export function resolveDecisionHandContext(
  record: PaipuRecord,
  decision: PaipuAIDecisionReview,
): ResolvedDecisionHandContext | null {
  if (Array.isArray(decision.hand)) {
    return {
      hand: decision.hand,
      drawnTile: decision.drawnTile ?? null,
      offeredTile: decision.offeredTile,
      melds: decision.melds ?? [],
      playerUkeire: decision.playerUkeire,
      top1Ukeire: decision.top1Ukeire,
      isReconstructed: false,
    };
  }

  const opening = record.openingHands?.[record.mySeat];
  const kamoMode = Boolean(record.settings?.kamoMode);

  // 1) 起手胡阶段：手牌即为本人起手暗牌
  if (decision.turnPhase === 'qishou' && opening && opening.length > 0) {
    return {
      hand: sortTiles(opening),
      drawnTile: null,
      melds: [],
      isReconstructed: true,
    };
  }

  // 2) 庄家首巡第一打（牌墙仍为 55 张，尚未发生任何摸打）：手牌即起手 14 张，可直接精确算出双方进张
  if (
    decision.turnPhase === 'discard' &&
    record.mySeat === record.dealerSeat &&
    decision.wallRemaining === 55 &&
    opening &&
    opening.length === 14
  ) {
    const sorted = sortTiles(opening);
    const knownCounts = countTiles(sorted);
    const playerType = inferActionTypeFromDecision(decision);
    const playerUkeire = evaluateActionUkeire({
      hand: sorted,
      drawnTile: null,
      melds: [],
      knownCounts,
      kamoMode,
      actionType: playerType,
      tile: decision.playerTile,
    });
    const top1Ukeire =
      decision.rating === 'match'
        ? playerUkeire
        : evaluateActionUkeire({
            hand: sorted,
            drawnTile: null,
            melds: [],
            knownCounts,
            kamoMode,
            actionType: decision.top1.actionType,
            tile: decision.top1.tile,
            chiPair: decision.top1.chiPair,
          });
    return {
      hand: sorted,
      drawnTile: null,
      melds: [],
      playerUkeire,
      top1Ukeire,
      isReconstructed: true,
    };
  }

  // 3) 局末最后一手出牌：若该手即本人行牌流水的最后一次出牌，且之后本人未再摸牌/副露，可由终局暗手精确反推
  const mySnap = record.playerSnapshots?.[record.mySeat];
  const allDecisions = record.aiReview?.decisions ?? [];
  const lastDiscardDecision = [...allDecisions]
    .reverse()
    .find((d) => d.turnPhase === 'discard');

  if (
    decision.turnPhase === 'discard' &&
    lastDiscardDecision?.step === decision.step &&
    decision.playerTile !== undefined &&
    mySnap &&
    mySnap.concealedHand.length % 3 === 1 &&
    (mySnap.finalDrawnTile === null || mySnap.finalDrawnTile === undefined)
  ) {
    let lastMyActionIdx = -1;
    for (let i = record.actions.length - 1; i >= 0; i--) {
      if (record.actions[i].seat === record.mySeat) {
        lastMyActionIdx = i;
        break;
      }
    }
    const lastMyAction = lastMyActionIdx >= 0 ? record.actions[lastMyActionIdx] : undefined;
    // 确保终局前本人最后一次动作就是该张出牌，且此后只剩极少数他人动作（不曾再次轮回本人摸牌）
    const laterDiscardsByOthers =
      lastMyActionIdx >= 0
        ? record.actions
            .slice(lastMyActionIdx + 1)
            .filter((a) => a.type === 'discard' && a.seat !== record.mySeat).length
        : 99;
    if (
      lastMyAction &&
      lastMyAction.type === 'discard' &&
      lastMyAction.tile === decision.playerTile &&
      laterDiscardsByOthers <= 3
    ) {
      const fullHand = sortTiles([...mySnap.concealedHand, decision.playerTile]);
      const knownCounts = countTiles(fullHand);
      for (const m of mySnap.melds) {
        for (const t of m.tiles) {
          if (t >= 0 && t < TOTAL_TILE_TYPES) knownCounts[t]++;
        }
      }
      // 仅统计该次出牌之前的场上公开牌（弃牌及他家非暗杠副露）
      for (let i = 0; i < lastMyActionIdx; i++) {
        const act = record.actions[i];
        if (act.type === 'discard' && act.tile !== undefined && act.tile >= 0 && act.tile < TOTAL_TILE_TYPES) {
          knownCounts[act.tile]++;
        } else if (
          act.seat !== record.mySeat &&
          (act.type === 'chi' || act.type === 'peng' || act.type === 'ming_gang' || act.type === 'bu_gang') &&
          act.tiles
        ) {
          // 吃/碰/明杠中来自他家弃牌的那张已计入 discard，仅补计入从手牌亮出的部分
          const revealFromHand =
            act.type === 'bu_gang'
              ? act.tiles.slice(0, 1)
              : act.tiles.slice(0, Math.max(0, act.tiles.length - 1));
          for (const t of revealFromHand) {
            if (t >= 0 && t < TOTAL_TILE_TYPES) knownCounts[t]++;
          }
        }
      }
      for (let t = 0; t < TOTAL_TILE_TYPES; t++) {
        if (knownCounts[t] > 4) knownCounts[t] = 4;
      }

      const playerType = inferActionTypeFromDecision(decision);
      const playerUkeire = evaluateActionUkeire({
        hand: fullHand,
        drawnTile: null,
        melds: mySnap.melds,
        knownCounts,
        kamoMode,
        actionType: playerType,
        tile: decision.playerTile,
      });
      const top1Ukeire =
        decision.rating === 'match'
          ? playerUkeire
          : evaluateActionUkeire({
              hand: fullHand,
              drawnTile: null,
              melds: mySnap.melds,
              knownCounts,
              kamoMode,
              actionType: decision.top1.actionType,
              tile: decision.top1.tile,
              chiPair: decision.top1.chiPair,
            });
      return {
        hand: fullHand,
        drawnTile: null,
        melds: mySnap.melds,
        playerUkeire,
        top1Ukeire,
        isReconstructed: true,
      };
    }
  }

  return null;
}
