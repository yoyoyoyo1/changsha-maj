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
  HandTileRiskEntry,
  Meld,
  PaipuAIDecisionReview,
  PaipuRecord,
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

/** 计算 3g+1 暗手在给定副露与已知牌数下的精确向听与有效进张明细。 */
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
      };
    }
    return {
      shanten: 1,
      types: 0,
      totalCount: 0,
      tiles: [],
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

  return {
    shanten: detail.shanten,
    types: tiles.length,
    totalCount,
    tiles,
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

  return undefined;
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
