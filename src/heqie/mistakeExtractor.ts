import { sortTiles, tileLabel } from '../shared/mahjongRules.ts';
import {
  collectKnownCounts,
  computeAllDiscardUkeire,
  evaluateActionUkeire,
  resolveDecisionDangerEntries,
  resolveDecisionHandContext,
} from '../shared/reviewHandAnalysis.ts';
import type {
  AIDecisionRating,
  HeqieActionOption,
  HeqieQuestionItem,
  PaipuAIDecisionReview,
  PaipuRecord,
  TileCode,
} from '../shared/types.ts';

export function buildMistakeKey(paipuId: string, step: number): string {
  return `${paipuId}::${step}`;
}

function classifyTrapTag(
  opt: HeqieActionOption,
  best: HeqieActionOption,
  decision: PaipuAIDecisionReview,
): string | undefined {
  if (opt.id === best.id) return undefined;
  if (opt.id === decision.playerActionId && decision.coachTags && decision.coachTags.length > 0) {
    const picked = decision.coachTags.find((t) => t !== '关键胜负手');
    if (picked) return picked;
  }
  if (
    opt.danger !== undefined &&
    opt.danger >= 0.16 &&
    opt.danger - (best.danger ?? 0) >= 0.08
  ) {
    return `放铳高危(${Math.round(opt.danger * 100)}%)`;
  }
  if (
    opt.ukeire &&
    best.ukeire &&
    opt.ukeire.shanten <= best.ukeire.shanten &&
    opt.ukeire.totalCount > best.ukeire.totalCount &&
    (opt.qLoss ?? 0) >= 0.8
  ) {
    return '牌效陷阱';
  }
  return undefined;
}

/** 将牌谱中的单手 AI 复盘记录转为一道可直接作答的何切实战题（支持新旧牌谱）。 */
export function buildHeqieFromPaipuDecision(
  record: PaipuRecord,
  decision: PaipuAIDecisionReview,
): HeqieQuestionItem | null {
  const ctx = resolveDecisionHandContext(record, decision);
  if (!ctx) return null;

  const hand = sortTiles(ctx.hand);
  const melds = ctx.melds;
  const kamoMode = Boolean(record.settings.kamoMode);
  const opponents = decision.tableContext?.opponents ?? [];
  const known = collectKnownCounts(hand, ctx.drawnTile, [
    { discards: [], melds },
    ...opponents.map((o) => ({ discards: o.discards, melds: o.melds })),
  ]);
  const dangerMap = new Map<TileCode, number>();
  for (const d of resolveDecisionDangerEntries(decision)) {
    dangerMap.set(d.tile, d.risk);
  }

  const optionsMap = new Map<number, HeqieActionOption>();

  const upsert = (opt: HeqieActionOption) => {
    const prev = optionsMap.get(opt.id);
    if (!prev || opt.prob > prev.prob) {
      optionsMap.set(opt.id, opt);
    }
  };

  // 1) 优先消费落盘的全量合法动作 allActions
  if (decision.allActions && decision.allActions.length > 0) {
    for (const a of decision.allActions) {
      const ukeire = evaluateActionUkeire({
        hand,
        drawnTile: ctx.drawnTile,
        offeredTile: ctx.offeredTile,
        melds,
        knownCounts: known,
        kamoMode,
        actionType: a.actionType,
        tile: a.tile,
        chiPair: a.chiPair,
      });
      const qLoss = a.qLoss ?? (a.id === decision.top1.id ? 0 : undefined);
      const rating: AIDecisionRating =
        a.id === decision.top1.id
          ? 'match'
          : a.id === decision.playerActionId
            ? decision.rating
            : qLoss !== undefined
              ? qLoss <= 0.45
                ? 'good'
                : qLoss >= 1.6
                  ? 'blunder'
                  : 'inaccuracy'
              : a.prob >= 0.16
                ? 'good'
                : a.prob < 0.05
                  ? 'blunder'
                  : 'inaccuracy';
      upsert({
        id: a.id,
        actionType: a.actionType,
        label: a.label,
        tile: a.tile,
        chiPair: a.chiPair,
        isTing: a.isTing,
        prob: a.prob,
        qValue: a.qValue,
        qLoss,
        danger: a.danger ?? (a.tile !== undefined ? dangerMap.get(a.tile) : undefined),
        ...(ukeire ? { ukeire } : {}),
        rating,
      });
    }
  } else {
    // 2) 兼容早期牌谱：由 candidates + playerAction + 全手切牌进张合成完整可选项
    for (const c of decision.candidates) {
      const ukeire =
        c.id === decision.top1.id
          ? ctx.top1Ukeire
          : evaluateActionUkeire({
              hand,
              drawnTile: ctx.drawnTile,
              offeredTile: ctx.offeredTile,
              melds,
              knownCounts: known,
              kamoMode,
              actionType: c.actionType,
              tile: c.tile,
              chiPair: c.chiPair,
            });
      upsert({
        id: c.id,
        actionType: c.actionType,
        label: c.label,
        tile: c.tile,
        chiPair: c.chiPair,
        isTing: c.isTing,
        prob: c.prob,
        qValue: c.qValue,
        qLoss: c.qLoss ?? (c.id === decision.top1.id ? 0 : undefined),
        danger: c.danger ?? (c.tile !== undefined ? dangerMap.get(c.tile) : undefined),
        ...(ukeire ? { ukeire } : {}),
        rating: c.id === decision.top1.id ? 'match' : c.prob >= 0.16 ? 'good' : 'inaccuracy',
      });
    }

    if (!optionsMap.has(decision.playerActionId)) {
      const actType =
        decision.turnPhase === 'discard'
          ? 'discard'
          : decision.playerActionLabel === '过'
            ? 'pass'
            : decision.playerActionLabel.startsWith('吃')
              ? 'chi'
              : decision.playerActionLabel.startsWith('碰')
                ? 'peng'
                : 'discard';
      upsert({
        id: decision.playerActionId,
        actionType: actType,
        label: decision.playerActionLabel,
        tile: decision.playerTile,
        prob: decision.playerProb,
        qLoss: decision.qLoss,
        danger: decision.playerDanger,
        ...(ctx.playerUkeire ? { ukeire: ctx.playerUkeire } : {}),
        rating: decision.rating,
      });
    }

    // 若为出牌阶段，补齐手牌里其余所有不同牌的候选（让玩家可点任意手牌答题）
    if (decision.turnPhase === 'discard') {
      const allUk = computeAllDiscardUkeire(hand, ctx.drawnTile, melds, known, kamoMode);
      const existingTiles = new Set<TileCode>();
      for (const opt of optionsMap.values()) {
        if (opt.actionType === 'discard' && opt.tile !== undefined) existingTiles.add(opt.tile);
      }
      for (const [tile, uk] of allUk.entries()) {
        if (existingTiles.has(tile)) continue;
        const isTing = uk.shanten === 0;
        const id = isTing ? 27 + tile : tile;
        upsert({
          id,
          actionType: 'discard',
          label: `打 ${tileLabel(tile)}${isTing ? '(听)' : ''}`,
          tile,
          isTing,
          prob: 0.01,
          danger: dangerMap.get(tile),
          ukeire: uk,
          rating: 'inaccuracy',
        });
      }
    }
  }

  const options = Array.from(optionsMap.values()).sort(
    (a, b) =>
      (a.id === decision.top1.id ? -1 : b.id === decision.top1.id ? 1 : 0) ||
      b.prob - a.prob ||
      (a.qLoss ?? 99) - (b.qLoss ?? 99),
  );
  if (options.length < 2) return null;

  const best = options[0];
  for (const opt of options) {
    const trap = classifyTrapTag(opt, best, decision);
    if (trap) opt.trapTag = trap;
  }

  const phaseText =
    decision.turnPhase === 'react'
      ? '吃碰响应'
      : decision.turnPhase === 'haidi'
        ? '海底抉择'
        : decision.turnPhase === 'qishou'
          ? '起手胡'
          : '实战切牌';

  const mistakeKey = buildMistakeKey(record.id, decision.step);
  const difficulty =
    decision.rating === 'blunder'
      ? '挑战'
      : (decision.qLoss ?? 0) >= 0.8
        ? '进阶'
        : '入门';

  return {
    id: `mistake_${mistakeKey}`,
    source: 'mistake',
    category: 'mistake',
    categoryLabel: '牌谱错题本',
    difficulty,
    title: `实战错题 · 第${decision.step}手（${phaseText}）`,
    prompt: `来自你 ${record.playedAt.slice(5, 16).replace('T', ' ')} 的真实对局（${kamoMode ? '卡摸' : '常规'} · 余 ${decision.wallRemaining} 张）。当时这手你下出了「${decision.rating === 'blunder' ? '恶手' : '疑问手'}」，再给你一次机会怎么选？`,
    turnPhase: decision.turnPhase,
    settings: {
      kamoMode,
      birdCount: record.settings.birdCount,
    },
    wallRemaining: decision.wallRemaining,
    mySeat: record.mySeat,
    dealerSeat: decision.tableContext?.dealerSeat ?? record.dealerSeat,
    hand,
    drawnTile: ctx.drawnTile,
    ...(ctx.offeredTile !== undefined ? { offeredTile: ctx.offeredTile } : {}),
    melds,
    ...(decision.tableContext ? { tableContext: decision.tableContext } : {}),
    options,
    bestActionId: decision.top1.id,
    expectedValue: decision.expectedValue,
    coachSummary:
      decision.coachComment ??
      `AI 更推荐「${decision.top1.label}」（当时你选了「${decision.playerActionLabel}」）。`,
    mistakeMeta: {
      paipuId: record.id,
      step: decision.step,
      playedAt: record.playedAt,
      originalActionId: decision.playerActionId,
      originalActionLabel: decision.playerActionLabel,
      originalRating: decision.rating,
      originalQLoss: decision.qLoss,
    },
    sandboxSeed: ((decision.step * 2654435761) ^ (decision.wallRemaining * 2246822519)) >>> 0,
  };
}

/** 从玩家历史牌谱中自动抽取所有「恶手 / 疑问手」生成个人实战错题本（默认优先展示未掌握的高亏分恶手）。 */
export function extractMistakeQuestionsFromPaipu(
  records: readonly PaipuRecord[],
  masteredKeys: ReadonlySet<string> = new Set(),
  includeMastered = false,
): HeqieQuestionItem[] {
  const items: { q: HeqieQuestionItem; mastered: boolean; severity: number }[] = [];

  for (const rec of records) {
    const decisions = rec.aiReview?.decisions ?? [];
    for (const d of decisions) {
      if (d.rating !== 'blunder' && d.rating !== 'inaccuracy') continue;
      const key = buildMistakeKey(rec.id, d.step);
      const mastered = masteredKeys.has(key);
      if (mastered && !includeMastered) continue;
      const q = buildHeqieFromPaipuDecision(rec, d);
      if (!q) continue;
      const severity = (d.rating === 'blunder' ? 5 : 1) + (d.qLoss ?? 0) * 1.5 + d.logitGap * 0.4;
      items.push({ q, mastered, severity });
    }
  }

  items.sort((a, b) => Number(a.mastered) - Number(b.mastered) || b.severity - a.severity);
  return items.map((x) => x.q);
}
