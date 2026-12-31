import crypto from 'node:crypto';
import {
  ACTION_COUNT,
  ACTION_ID,
  RuleAdapter,
  decodeAction,
  type Action,
} from '../src/mahjong-core/engine/RuleAdapter.ts';
import { buildActionSpace } from '../src/mahjong-core/engine/actionSpace.ts';
import type { PlayerView } from '../src/mahjong-core/features/encoder.ts';
import { chooseGen0 } from '../src/mahjong-core/ai/gen0.ts';
import { determinizeFromView } from '../src/mahjong-core/ai/monteCarlo.ts';
import { buildDecisionCoach } from '../src/mahjong-core/ai/reviewCoach.ts';
import { loadOrBuildSuitTable } from '../src/mahjong-core/inference/nodePolicy.ts';
import type { SuitTable } from '../src/mahjong-core/lookup/suitTable.ts';
import { sortTiles, tileLabel, TOTAL_TILE_TYPES } from '../src/shared/mahjongRules.ts';
import {
  collectKnownCounts,
  describePromisingRoutes,
  evaluateActionUkeire,
} from '../src/shared/reviewHandAnalysis.ts';
import type {
  AIDecisionRating,
  HeqieActionOption,
  HeqieCategory,
  HeqieDailyBundle,
  HeqieDifficulty,
  HeqieQuestionItem,
  HeqieSandboxState,
  Meld,
  ReviewTableContext,
  TileCode,
} from '../src/shared/types.ts';
import { HEQIE_CATEGORY_LABELS } from '../src/heqie/curatedBank.ts';
import {
  buildTableContextSnapshot,
  extractTopCandidates,
  formatActionLabel,
  type GameAIPolicy,
  type GameAIPrediction,
} from './aiPolicy.ts';
import type { teahouseStore } from './store.ts';

export type LiveHeqieTopic = 'all' | 'discard' | 'calls' | 'defense' | 'dahu' | 'kamo';

export interface CustomHandAnalyzeInput {
  hand: TileCode[];
  drawnTile: TileCode | null;
  melds?: Meld[];
  visibleDiscards?: TileCode[];
  kamoMode: boolean;
  birdCount: 0 | 2 | 4 | 6;
  wallRemaining: number;
  oppMeldCounts?: [number, number, number];
  oppLocked?: [boolean, boolean, boolean];
}

interface ActiveSandboxSession {
  id: string;
  userId: string;
  game: RuleAdapter;
  mySeat: number;
  mode: 'player' | 'ai';
  initialActionLabel: string;
  stepsPlayed: number;
  recentEvents: string[];
  updatedAt: number;
}

const DAILY_CACHE = new Map<string, HeqieQuestionItem[]>();
const SANDBOX_SESSIONS = new Map<string, ActiveSandboxSession>();
const SANDBOX_TTL_MS = 20 * 60 * 1000;
const MAX_SANDBOX_SESSIONS = 64;

function hashString32(str: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 1;
}

/** 返回上海时区 YYYY-MM-DD 日期键，保证全服牌友每日零点同步刷新同一组题。 */
export function getTodayDateKey(now = new Date()): string {
  const shanghaiMs = now.getTime() + 8 * 3600 * 1000;
  const d = new Date(shanghaiMs);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

/** 无神经网络兜底（如单元测试或 MAHJONG_AI_MODE=rule 时）：用 Gen0 规则启发式构造兼容预测对象。 */
function buildRuleFallbackPrediction(view: PlayerView, table: SuitTable): GameAIPrediction {
  const bestId = chooseGen0(view, table, 0);
  const logits = new Float32Array(ACTION_COUNT).fill(-6);
  const actionQ = new Float32Array(ACTION_COUNT).fill(-2);
  const danger = new Float32Array(27).fill(0.03);
  const known = collectKnownCounts(view.hand, view.drawnTile, view.players);
  const myMelds = view.players[view.seatIndex]?.melds ?? [];
  const offered = view.myReaction?.discardedTile;

  for (const id of view.legalActionIds) {
    const act = decodeAction(view, id);
    const uk = evaluateActionUkeire({
      hand: view.hand,
      drawnTile: view.drawnTile,
      offeredTile: offered,
      melds: myMelds,
      knownCounts: known,
      kamoMode: view.settings.kamoMode,
      actionType: act.type,
      tile: 'tile' in act ? act.tile : offered,
      chiPair: act.type === 'chi' ? act.chiPair : undefined,
    });
    const baseScore = uk ? -uk.shanten * 1.8 + uk.totalCount * 0.12 : 0;
    const bonus = id === bestId ? 1.8 : 0;
    logits[id] = baseScore + bonus;
    actionQ[id] = Number((baseScore + bonus * 0.5).toFixed(2));
  }

  return {
    id: bestId,
    action: decodeAction(view, bestId),
    value: Number(actionQ[bestId].toFixed(2)),
    logits,
    actionQ,
    danger,
  };
}

/** 将任意 PlayerView 通过常驻神经网络（或规则兜底）评估为完整何切题对象。 */
export async function evaluateViewToHeqieQuestion(
  view: PlayerView,
  policy: GameAIPolicy | null,
  meta: {
    id: string;
    source: HeqieQuestionItem['source'];
    category: HeqieCategory;
    difficulty: HeqieDifficulty;
    title: string;
    prompt: string;
    sandboxSeed?: number;
  },
  existingPred?: GameAIPrediction,
): Promise<HeqieQuestionItem> {
  const table = policy?.table ?? loadOrBuildSuitTable();
  const pred =
    existingPred ??
    (policy ? (await policy.predict([view]))[0] : buildRuleFallbackPrediction(view, table));

  const { candidates, probs } = extractTopCandidates(
    view,
    pred.logits,
    pred.id,
    Math.max(3, view.legalActionIds.length),
    1.6,
    pred.actionQ,
    pred.danger,
  );
  const top1 = candidates[0];
  const offered = view.myReaction?.discardedTile;
  const sortedHand = sortTiles(view.hand);
  const myMelds = (view.players[view.seatIndex]?.melds ?? []).map((m) => ({
    ...m,
    tiles: [...m.tiles],
  }));
  const known = collectKnownCounts(sortedHand, view.drawnTile, view.players);
  const kamoMode = Boolean(view.settings.kamoMode);
  const hasQ = Boolean(pred.actionQ && pred.actionQ.length >= ACTION_COUNT);
  const top1Q = hasQ && Number.isFinite(pred.actionQ![top1.id]) ? pred.actionQ![top1.id] : undefined;
  const hasDanger = Boolean(pred.danger && pred.danger.length >= 27);

  const options: HeqieActionOption[] = candidates.map((c) => {
    const ukeire = evaluateActionUkeire({
      hand: sortedHand,
      drawnTile: view.drawnTile,
      offeredTile: offered,
      melds: myMelds,
      knownCounts: known,
      kamoMode,
      actionType: c.actionType,
      tile: c.tile,
      chiPair: c.chiPair,
    });
    const qLoss =
      c.qLoss ??
      (top1Q !== undefined && hasQ && Number.isFinite(pred.actionQ![c.id])
        ? Number(Math.max(0, top1Q - pred.actionQ![c.id]).toFixed(2))
        : undefined);
    const logitGap = Math.max(0, top1.logit - c.logit);
    let rating: AIDecisionRating;
    if (c.id === top1.id) {
      rating = 'match';
    } else if (qLoss !== undefined) {
      if ((qLoss >= 1.5 && logitGap >= 0.8) || (logitGap >= 3.0 && c.prob < 0.06 && qLoss >= 0.35)) {
        rating = 'blunder';
      } else if (qLoss < 0.65 && (c.prob >= 0.16 || logitGap <= 1.2 || qLoss <= 0.25)) {
        rating = 'good';
      } else {
        rating = 'inaccuracy';
      }
    } else {
      rating = c.prob >= 0.16 || logitGap <= 1.2 ? 'good' : logitGap >= 3.0 ? 'blunder' : 'inaccuracy';
    }

    const danger =
      c.danger ??
      (hasDanger && c.id < 54
        ? Number(Math.max(0, Math.min(0.99, pred.danger![c.id % 27])).toFixed(3))
        : undefined);

    return {
      id: c.id,
      actionType: c.actionType,
      label: c.label,
      tile: c.tile,
      chiPair: c.chiPair,
      isTing: c.isTing,
      prob: c.prob,
      qValue: c.qValue,
      qLoss,
      danger,
      ...(ukeire ? { ukeire } : {}),
      rating,
    };
  });

  // 标注典型陷阱选项（牌效陷阱 / 放铳陷阱 / 退向听）
  const bestOpt = options[0];
  for (let i = 1; i < options.length; i++) {
    const opt = options[i];
    if (
      opt.danger !== undefined &&
      opt.danger >= 0.16 &&
      opt.danger - (bestOpt.danger ?? 0) >= 0.08
    ) {
      opt.trapTag = `防炮陷阱(${Math.round(opt.danger * 100)}%)`;
    } else if (
      opt.ukeire &&
      bestOpt.ukeire &&
      opt.ukeire.shanten <= bestOpt.ukeire.shanten &&
      opt.ukeire.totalCount > bestOpt.ukeire.totalCount &&
      (opt.qLoss ?? 0) >= 0.75
    ) {
      opt.trapTag = '牌效陷阱';
    } else if (
      opt.ukeire &&
      bestOpt.ukeire &&
      opt.ukeire.shanten > bestOpt.ukeire.shanten &&
      opt.rating === 'blunder'
    ) {
      opt.trapTag = `退${opt.ukeire.shanten - bestOpt.ukeire.shanten}向听`;
    }
  }

  // 生成教练总评（针对最容易误选的次选/陷阱选项做对照讲解）
  const foil =
    options.find((o) => o.trapTag) ??
    options.find((o) => o.rating === 'inaccuracy' || o.rating === 'blunder') ??
    options[1];
  let coachSummary = `AI 首选「${bestOpt.label}」`;
  if (foil) {
    const coach = buildDecisionCoach({
      view,
      pred,
      playerActionId: foil.id,
      playerActionLabel: foil.label,
      top1,
      rating: foil.rating === 'good' ? 'inaccuracy' : foil.rating,
      logitGap: Math.max(0.5, top1.logit - (pred.logits ? pred.logits[foil.id] : 0)),
      playerUkeire: foil.ukeire,
      top1Ukeire: bestOpt.ukeire,
    });
    coachSummary = coach.coachComment;
  }

  const phase =
    view.turnPhase === 'qishou' || view.turnPhase === 'react' || view.turnPhase === 'haidi'
      ? view.turnPhase
      : 'discard';

  return {
    id: meta.id,
    source: meta.source,
    category: meta.category,
    categoryLabel: HEQIE_CATEGORY_LABELS[meta.category],
    difficulty: meta.difficulty,
    title: meta.title,
    prompt: meta.prompt,
    turnPhase: phase,
    settings: {
      kamoMode,
      birdCount: view.settings.birdCount,
    },
    wallRemaining: view.wallRemaining,
    mySeat: view.seatIndex,
    dealerSeat: view.dealerSeat,
    hand: sortedHand,
    drawnTile: view.drawnTile,
    ...(offered !== undefined ? { offeredTile: offered } : {}),
    melds: myMelds,
    tableContext: buildTableContextSnapshot(view, pred),
    options,
    bestActionId: top1.id,
    expectedValue: Number(pred.value.toFixed(2)),
    coachSummary,
    ...(meta.sandboxSeed !== undefined ? { sandboxSeed: meta.sandboxSeed } : {}),
  };
}

/** 评估候选局面是否具有「高教学价值」（避免无脑切孤张或明显必胡局）。 */
function scoreCandidatePedagogy(
  view: PlayerView,
  pred: GameAIPrediction,
  topic: LiveHeqieTopic,
): number {
  if (view.legalActionIds.length < 2) return -1;
  if (view.legal_action_mask[ACTION_ID.hu] > 0.5) return -1; // 必胡题无悬念

  const { candidates } = extractTopCandidates(
    view,
    pred.logits,
    pred.id,
    4,
    1.6,
    pred.actionQ,
    pred.danger,
  );
  if (candidates.length < 2) return -1;
  const top1 = candidates[0];
  const top2 = candidates[1];

  let score = 0;
  // 偏好「有真实分歧，但 AI 首选态度明确」的局面
  const qGap = top2.qLoss ?? 0;
  if (qGap >= 0.35 && qGap <= 4.5) score += 2.2;
  if (top1.prob >= 0.35 && top1.prob <= 0.88) score += 1.5;

  // 检测是否包含「防炮」或「大胡路线」或「副露/开骰」精彩要素
  const hasDangerSplit =
    pred.danger &&
    top1.id < 54 &&
    candidates.slice(1).some((c) => c.id < 54 && pred.danger![c.id % 27] >= 0.16 && pred.danger![c.id % 27] - pred.danger![top1.id % 27] >= 0.08);
  if (hasDangerSplit) score += topic === 'defense' ? 6 : 2.5;

  if (view.turnPhase === 'react' || view.turnPhase === 'haidi') {
    score += topic === 'calls' ? 6 : 1.5;
  }
  const hasSpecial = view.legalActionIds.some(
    (id) => id >= ACTION_ID.an_gang && id < ACTION_ID.chi_low,
  );
  if (hasSpecial) score += topic === 'calls' ? 6 : 2;

  if (view.turnPhase === 'discard') {
    const known = collectKnownCounts(view.hand, view.drawnTile, view.players);
    const myMelds = view.players[view.seatIndex]?.melds ?? [];
    const uk = evaluateActionUkeire({
      hand: view.hand,
      drawnTile: view.drawnTile,
      melds: myMelds,
      knownCounts: known,
      kamoMode: view.settings.kamoMode,
      actionType: top1.actionType,
      tile: top1.tile,
    });
    if (uk) {
      if (uk.shanten <= 1) score += 2.0;
      const bigRoutes = describePromisingRoutes(uk.routes);
      if (bigRoutes.length > 0 && bigRoutes[0].shanten <= 1) {
        score += topic === 'dahu' ? 6 : 1.8;
      }
    }
  }

  return score;
}

/** 服务端用 RuleAdapter + 常驻神经网络实时流式抽一道有教学价值的实战何切题。 */
export async function generateLiveHeqieQuestion(
  policy: GameAIPolicy | null,
  options: {
    topic?: LiveHeqieTopic;
    difficulty?: HeqieDifficulty;
    kamoMode?: boolean;
    seed?: number;
    questionId?: string;
    source?: HeqieQuestionItem['source'];
    categoryOverride?: HeqieCategory;
  } = {},
): Promise<HeqieQuestionItem> {
  const topic: LiveHeqieTopic = options.topic ?? 'all';
  const table = policy?.table ?? loadOrBuildSuitTable();
  const baseSeed = (options.seed ?? ((Date.now() ^ crypto.randomBytes(4).readUInt32BE(0)) >>> 0)) || 1;
  const wantKamo = options.kamoMode ?? (topic === 'kamo' ? true : (baseSeed & 1) === 1);

  const candidates: { view: PlayerView; seed: number }[] = [];
  const maxGames = 10;

  for (let g = 0; g < maxGames && candidates.length < 10; g++) {
    const gameSeed = (baseSeed + g * 2654435761) >>> 0;
    const game = new RuleAdapter(
      gameSeed,
      {
        dealerSeat: g % 4,
        kamoMode: wantKamo,
        birdCount: 4,
      },
      table,
    );

    let step = 0;
    while (!game.isTerminal() && step++ < 220 && candidates.length < 10) {
      const seat = game.getDecisionSeat();
      if (seat < 0) break;
      const view = game.getPublicState(seat);
      if (view.legalActionIds.length === 0) break;

      const phaseOk =
        topic === 'discard'
          ? view.turnPhase === 'discard' && view.wallRemaining >= 16 && view.wallRemaining <= 46
          : topic === 'calls'
            ? view.turnPhase === 'react' ||
              view.turnPhase === 'haidi' ||
              view.legalActionIds.some((id) => id >= ACTION_ID.an_gang && id < ACTION_ID.chi_low)
            : topic === 'defense'
              ? view.turnPhase === 'discard' &&
                view.wallRemaining <= 26 &&
                view.players.some(
                  (p, idx) => idx !== seat && (p.melds.length >= 2 || p.isKaiShaiLocked),
                )
              : view.turnPhase === 'discard' || view.turnPhase === 'react' || view.turnPhase === 'haidi';

      if (
        phaseOk &&
        view.legalActionIds.length >= 2 &&
        view.legal_action_mask[ACTION_ID.hu] < 0.5 &&
        step >= 10 &&
        ((step + g * 7) % 3 === 0 || topic === 'calls' || topic === 'defense')
      ) {
        candidates.push({ view, seed: (gameSeed + step * 997) >>> 0 });
      }

      const chosen =
        view.legalActionIds.length === 1
          ? view.legalActionIds[0]
          : chooseGen0(view, table, (g + seat) % 5);
      game.stepById(chosen, seat);
    }
  }

  // 保底采样，确保永不失败
  if (candidates.length === 0) {
    const fallbackGame = new RuleAdapter(baseSeed, { kamoMode: wantKamo, birdCount: 4 }, table);
    while (!fallbackGame.isTerminal()) {
      const s = fallbackGame.getDecisionSeat();
      const v = fallbackGame.getPublicState(s);
      if (v.turnPhase === 'discard' && v.legalActionIds.length >= 2) {
        candidates.push({ view: v, seed: baseSeed });
        break;
      }
      fallbackGame.stepById(v.legalActionIds[0], s);
    }
  }

  const preds = policy
    ? await policy.predict(candidates.map((c) => c.view))
    : candidates.map((c) => buildRuleFallbackPrediction(c.view, table));

  let bestIdx = 0;
  let bestScore = -Infinity;
  for (let i = 0; i < candidates.length; i++) {
    const sc = scoreCandidatePedagogy(candidates[i].view, preds[i], topic);
    if (sc > bestScore) {
      bestScore = sc;
      bestIdx = i;
    }
  }

  const picked = candidates[bestIdx];
  const pickedPred = preds[bestIdx];
  const category: HeqieCategory =
    options.categoryOverride ??
    (topic === 'defense'
      ? 'defense'
      : topic === 'calls'
        ? 'calls'
        : topic === 'dahu'
          ? 'dahu'
          : topic === 'kamo'
            ? 'kamo_compare'
            : picked.view.turnPhase === 'react' || picked.view.turnPhase === 'haidi'
              ? 'calls'
              : 'efficiency');

  const difficulty: HeqieDifficulty =
    options.difficulty ??
    (picked.view.wallRemaining <= 20 || picked.view.turnPhase === 'react'
      ? '挑战'
      : picked.view.settings.kamoMode
        ? '进阶'
        : '入门');

  const phaseText =
    picked.view.turnPhase === 'react'
      ? '吃碰杠响应'
      : picked.view.turnPhase === 'haidi'
        ? '海底博弈'
        : '中盘切牌';

  return evaluateViewToHeqieQuestion(
    picked.view,
    policy,
    {
      id: options.questionId ?? `live_${baseSeed.toString(36)}_${Date.now().toString(36)}`,
      source: options.source ?? 'random',
      category,
      difficulty,
      title: `实战演练 · ${picked.view.settings.kamoMode ? '卡摸' : '常规'}${phaseText}`,
      prompt: `牌墙余 ${picked.view.wallRemaining} 张，${picked.view.settings.kamoMode ? '卡摸模式（平胡仅自摸，大胡可捉炮）' : '常规模式'}，综合牌效、大胡与三家河牌，这一手怎么选？`,
      sandboxSeed: picked.seed,
    },
    pickedPred,
  );
}

/** 获取当日全服同题 3 道「每日一题」并合并用户作答与全服选牌统计。 */
export async function getDailyHeqieBundle(
  policy: GameAIPolicy | null,
  store: Pick<
    typeof teahouseStore,
    'getHeqieDailyUserSubmissions' | 'getHeqieDailyCommunityStats'
  >,
  userId: string,
  dateKey = getTodayDateKey(),
): Promise<HeqieDailyBundle> {
  let baseQuestions = DAILY_CACHE.get(dateKey);
  if (!baseQuestions) {
    // 清理过旧日期缓存
    if (DAILY_CACHE.size > 5) {
      const oldest = DAILY_CACHE.keys().next().value;
      if (oldest) DAILY_CACHE.delete(oldest);
    }
    const specs: {
      suffix: string;
      topic: LiveHeqieTopic;
      difficulty: HeqieDifficulty;
      kamoMode: boolean;
      titlePrefix: string;
    }[] = [
      { suffix: 'q1', topic: 'discard', difficulty: '入门', kamoMode: false, titlePrefix: '每日第 1 题 · 牌效热身' },
      { suffix: 'q2', topic: 'calls', difficulty: '进阶', kamoMode: true, titlePrefix: '每日第 2 题 · 卡摸副露/攻守' },
      { suffix: 'q3', topic: 'defense', difficulty: '挑战', kamoMode: true, titlePrefix: '每日第 3 题 · 决胜高压局' },
    ];
    const built: HeqieQuestionItem[] = [];
    for (const sp of specs) {
      const seed = hashString32(`yuelu_daily_${dateKey}_${sp.suffix}`);
      const q = await generateLiveHeqieQuestion(policy, {
        topic: sp.topic,
        difficulty: sp.difficulty,
        kamoMode: sp.kamoMode,
        seed,
        questionId: `daily_${dateKey}_${sp.suffix}`,
        source: 'daily',
        categoryOverride: 'daily',
      });
      q.title = sp.titlePrefix;
      built.push(q);
    }
    baseQuestions = built;
    DAILY_CACHE.set(dateKey, baseQuestions);
  }

  const userSubs = store.getHeqieDailyUserSubmissions(dateKey, userId);
  const questions = baseQuestions.map((q) => {
    const prevAct = userSubs[q.id];
    const stats = store.getHeqieDailyCommunityStats(dateKey, q.id);
    return {
      ...q,
      ...(prevAct !== undefined ? { userPreviousActionId: prevAct, communityStats: stats } : {}),
    };
  });
  const completedCount = questions.filter((q) => q.userPreviousActionId !== undefined).length;
  return { dateKey, questions, completedCount };
}

/** 自由摆牌问 AI：严格校验牌数守恒后，调用 Gen 4.1 神经网与精确牌理给出全手切牌评分与教练解析。 */
export async function analyzeCustomHeqieHand(
  policy: GameAIPolicy | null,
  input: CustomHandAnalyzeInput,
): Promise<{ question: HeqieQuestionItem } | { error: string }> {
  const melds: Meld[] = (input.melds ?? []).slice(0, 4).map((m) => ({
    ...m,
    tiles: m.tiles.slice(),
  }));
  const expectedTotal = 14 - melds.length * 3;
  const rawHand = (input.hand ?? []).filter(
    (t) => Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES,
  );
  const drawnTile =
    input.drawnTile !== null &&
    input.drawnTile !== undefined &&
    Number.isInteger(input.drawnTile) &&
    input.drawnTile >= 0 &&
    input.drawnTile < TOTAL_TILE_TYPES
      ? input.drawnTile
      : null;

  const fullHand = drawnTile !== null ? [...rawHand, drawnTile] : [...rawHand];
  if (fullHand.length !== expectedTotal) {
    return {
      error: `当前有 ${melds.length} 组副露，暗手含摸牌需正好 ${expectedTotal} 张（目前 ${fullHand.length} 张）`,
    };
  }

  const visibleDiscards = (input.visibleDiscards ?? []).filter(
    (t) => Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES,
  );

  // 严格校验每种牌不超过 4 张
  const totalCounts = new Int8Array(TOTAL_TILE_TYPES);
  for (const t of fullHand) totalCounts[t]++;
  for (const m of melds) {
    for (const t of m.tiles) {
      if (t >= 0 && t < TOTAL_TILE_TYPES) totalCounts[t]++;
    }
  }
  for (const t of visibleDiscards) totalCounts[t]++;
  for (let t = 0; t < TOTAL_TILE_TYPES; t++) {
    if (totalCounts[t] > 4) {
      return { error: `「${tileLabel(t)}」总张数已达 ${totalCounts[t]} 张（超过 4 张上限），请检查摆牌` };
    }
  }

  const hand = drawnTile !== null ? sortTiles(rawHand) : sortTiles(fullHand.slice(0, fullHand.length - 1));
  const finalDrawn = drawnTile !== null ? drawnTile : fullHand[fullHand.length - 1];
  const oppMeldCounts = input.oppMeldCounts ?? [0, 0, 0];
  const oppLocked = input.oppLocked ?? [false, false, false];
  const wallRemaining = Math.max(4, Math.min(55, Math.round(input.wallRemaining ?? 32)));
  const birdCount: 0 | 2 | 4 | 6 =
    input.birdCount === 0 || input.birdCount === 2 || input.birdCount === 4 || input.birdCount === 6
      ? input.birdCount
      : 4;

  // 将可见牌河均匀分配到三家对手牌河用于特征编码
  const oppDiscards: [TileCode[], TileCode[], TileCode[]] = [[], [], []];
  for (let i = 0; i < visibleDiscards.length; i++) {
    oppDiscards[i % 3].push(visibleDiscards[i]);
  }

  const players: PlayerView['players'] = [0, 1, 2, 3].map((seatIdx) => {
    if (seatIdx === 0) {
      return {
        seatIndex: 0,
        score: 100,
        handCount: hand.length + 1,
        melds,
        discards: [],
        discardTedashi: [],
        isKaiShaiLocked: false,
        gangRevealTiles: [],
        qishouDeclared: [],
        revealedTiles: [],
      };
    }
    const rel = seatIdx - 1;
    const mCount = Math.max(0, Math.min(4, Math.round(oppMeldCounts[rel] ?? 0)));
    const placeholderMelds: Meld[] = [];
    for (let k = 0; k < mCount; k++) {
      placeholderMelds.push({ type: 'an_gang', tiles: [] });
    }
    return {
      seatIndex: seatIdx,
      score: 100,
      handCount: Math.max(1, 13 - mCount * 3),
      melds: placeholderMelds,
      discards: oppDiscards[rel],
      discardTedashi: oppDiscards[rel].map(() => true),
      isKaiShaiLocked: Boolean(oppLocked[rel]),
      gangRevealTiles: [],
      qishouDeclared: [],
      revealedTiles: [],
    };
  });

  const table = policy?.table ?? loadOrBuildSuitTable();
  const pseudoRoom = {
    settings: { kamoMode: Boolean(input.kamoMode), birdCount },
    dealerSeat: 0,
    wall: new Array(wallRemaining).fill(0),
    turnPhase: 'discard' as const,
    currentTurnSeat: 0,
    passedSelfHu: false,
    seaTile: undefined,
    lastDiscard: null,
    pendingBuGang: null,
    qishouQueue: [],
    pendingReactions: new Map(),
    submittedReactions: new Map(),
    seats: players.map((p) => ({
      seatIndex: p.seatIndex,
      hand: p.seatIndex === 0 ? hand : new Array(p.handCount).fill(0),
      drawnTile: p.seatIndex === 0 ? finalDrawn : null,
      melds: p.melds,
      discards: p.discards,
      isKaiShaiLocked: p.isKaiShaiLocked,
      gangRevealTiles: [],
      qishouDeclared: [],
      sixiDeclaredTiles: [],
    })),
  };

  const space = buildActionSpace(
    pseudoRoom as unknown as Parameters<typeof buildActionSpace>[0],
    0,
    table,
  );
  if (space.legalActionIds.length === 0) {
    return { error: '该手牌无合法出牌动作，请检查张数与副露' };
  }

  const view: PlayerView = {
    seatIndex: 0,
    settings: pseudoRoom.settings,
    dealerSeat: 0,
    dice: [1, 1],
    turnPhase: 'discard',
    currentTurnSeat: 0,
    wallRemaining,
    seaTile: undefined,
    lastDiscard: null,
    hand,
    drawnTile: finalDrawn,
    ...space,
    discardHistory: [],
    myReaction: null,
    myQishouTypes: [],
    players,
  };

  const question = await evaluateViewToHeqieQuestion(view, policy, {
    id: `custom_${Date.now().toString(36)}`,
    source: 'custom',
    category: 'custom',
    difficulty: '进阶',
    title: `自由摆牌诊断 · ${input.kamoMode ? '卡摸' : '常规'}模式`,
    prompt: `自定义手牌（余 ${wallRemaining} 张 · 扎 ${birdCount} 鸟），由神经网络结合精确牌理给出全手切牌评分。`,
    sandboxSeed: (Date.now() ^ 0x5f3759df) >>> 0,
  });

  return { question };
}

// ==================== 残局接管试打沙盘 ====================

function pruneExpiredSandboxes(): void {
  const now = Date.now();
  for (const [id, s] of SANDBOX_SESSIONS.entries()) {
    if (now - s.updatedAt > SANDBOX_TTL_MS) SANDBOX_SESSIONS.delete(id);
  }
  while (SANDBOX_SESSIONS.size > MAX_SANDBOX_SESSIONS) {
    const oldest = SANDBOX_SESSIONS.keys().next().value;
    if (!oldest) break;
    SANDBOX_SESSIONS.delete(oldest);
  }
}

function buildViewFromHeqieQuestion(
  q: HeqieQuestionItem,
  table: SuitTable,
): PlayerView | null {
  const seatIndex = q.mySeat ?? 0;
  const melds = (q.melds ?? []).map((m) => ({ ...m, tiles: [...m.tiles] }));
  let hand = sortTiles(q.hand);
  let drawnTile = q.drawnTile;
  if (q.turnPhase === 'discard' && drawnTile === null && hand.length % 3 === 2) {
    drawnTile = hand.pop()!;
  }
  const oppBySeat = new Map((q.tableContext?.opponents ?? []).map((o) => [o.seatIndex, o]));
  const players: PlayerView['players'] = [0, 1, 2, 3].map((s) => {
    if (s === seatIndex) {
      return {
        seatIndex: s,
        score: q.tableContext?.myScore ?? 100,
        handCount: hand.length + (drawnTile !== null ? 1 : 0),
        melds,
        discards: [],
        discardTedashi: [],
        isKaiShaiLocked: false,
        gangRevealTiles: [],
        qishouDeclared: [],
        revealedTiles: [],
      };
    }
    const opp = oppBySeat.get(s);
    const oppMelds = opp ? opp.melds.map((m) => ({ ...m, tiles: [...m.tiles] })) : [];
    return {
      seatIndex: s,
      score: opp?.score ?? 100,
      handCount: opp?.handCount ?? Math.max(1, 13 - oppMelds.length * 3),
      melds: oppMelds,
      discards: opp ? opp.discards.slice() : [],
      discardTedashi: opp ? opp.discards.map(() => true) : [],
      isKaiShaiLocked: Boolean(opp?.isKaiShaiLocked),
      gangRevealTiles: [],
      qishouDeclared: [],
      revealedTiles: [],
    };
  });

  // 校对未知牌总量与 wallRemaining，确保牌数守恒（108 张总牌）
  const known = collectKnownCounts(hand, drawnTile, players);
  let unseenTotal = 0;
  for (let t = 0; t < 27; t++) unseenTotal += Math.max(0, 4 - known[t]);
  let oppNeedSum = 0;
  for (const p of players) {
    if (p.seatIndex === seatIndex) continue;
    let anGangCount = 0;
    for (const m of p.melds) {
      if (m.type === 'an_gang' && m.tiles.length === 0) anGangCount++;
    }
    oppNeedSum += p.handCount + anGangCount * 4;
  }
  const adjustedWall = Math.max(0, unseenTotal - oppNeedSum);
  const fromSeat = (seatIndex + 3) % 4;
  const offered = q.offeredTile;

  const pseudoRoom = {
    settings: { ...q.settings },
    dealerSeat: q.dealerSeat ?? 0,
    wall: new Array(adjustedWall).fill(0),
    turnPhase: q.turnPhase,
    currentTurnSeat: q.turnPhase === 'react' ? fromSeat : seatIndex,
    passedSelfHu: false,
    seaTile: undefined,
    lastDiscard:
      q.turnPhase === 'react' && offered !== undefined
        ? { seat: fromSeat, tile: offered, tiles: [offered], dice: undefined }
        : null,
    pendingBuGang: null,
    qishouQueue: [],
    pendingReactions: new Map(),
    submittedReactions: new Map(),
    seats: players.map((p) => ({
      seatIndex: p.seatIndex,
      hand: p.seatIndex === seatIndex ? hand : new Array(p.handCount).fill(0),
      drawnTile: p.seatIndex === seatIndex ? drawnTile : null,
      melds: p.melds,
      discards: p.discards,
      isKaiShaiLocked: p.isKaiShaiLocked,
      gangRevealTiles: [],
      qishouDeclared: [],
      sixiDeclaredTiles: [],
    })),
  };

  if (q.turnPhase === 'react' && offered !== undefined) {
    const chiOptions: [TileCode, TileCode][] = [];
    for (const opt of q.options) {
      if (opt.actionType === 'chi' && opt.chiPair) chiOptions.push(opt.chiPair);
    }
    pseudoRoom.pendingReactions.set(seatIndex, {
      seatIndex,
      discardedTile: offered,
      fromSeat,
      canHu: q.options.some((o) => o.actionType === 'hu'),
      canPeng: q.options.some((o) => o.actionType === 'peng'),
      canGang: q.options.some((o) => o.actionType === 'gang'),
      canKaiShai: q.options.some((o) => o.actionType === 'kai_shai'),
      chiOptions,
    });
  }

  try {
    const space = buildActionSpace(
      pseudoRoom as unknown as Parameters<typeof buildActionSpace>[0],
      seatIndex,
      table,
    );
    return {
      seatIndex,
      settings: pseudoRoom.settings,
      dealerSeat: pseudoRoom.dealerSeat,
      dice: [1, 1],
      turnPhase: q.turnPhase,
      currentTurnSeat: pseudoRoom.currentTurnSeat,
      wallRemaining: adjustedWall,
      seaTile: undefined,
      lastDiscard: pseudoRoom.lastDiscard,
      hand,
      drawnTile,
      ...space,
      discardHistory: [],
      myReaction: pseudoRoom.pendingReactions.get(seatIndex) ?? null,
      myQishouTypes: [],
      players,
    };
  } catch {
    return null;
  }
}

function advanceSandboxUntilMyTurn(session: ActiveSandboxSession, table: SuitTable): void {
  const seatNames = ['东', '南', '西', '北'];
  let guard = 0;
  while (!session.game.isTerminal() && guard++ < 220) {
    const dSeat = session.game.getDecisionSeat();
    if (dSeat < 0) break;
    if (dSeat === session.mySeat) {
      const pub = session.game.getPublicState(dSeat);
      if (pub.legalActionIds.length === 1) {
        const onlyId = pub.legalActionIds[0];
        const act = decodeAction(pub, onlyId);
        session.recentEvents.push(`我（自动）：${formatActionLabel(onlyId, act, pub.myReaction?.discardedTile)}`);
        session.game.stepById(onlyId, dSeat);
        continue;
      }
      break;
    }
    const pub = session.game.getPublicState(dSeat);
    if (pub.legalActionIds.length === 0) break;
    const chosen =
      pub.legalActionIds.length === 1
        ? pub.legalActionIds[0]
        : chooseGen0(pub, table, (dSeat * 13 + guard) & 0xff);
    const act = decodeAction(pub, chosen);
    if (act.type !== 'pass') {
      const rel = (dSeat - session.mySeat + 4) % 4;
      const relTag = rel === 1 ? '下家' : rel === 2 ? '对家' : rel === 3 ? '上家' : seatNames[dSeat];
      session.recentEvents.push(`${relTag}：${formatActionLabel(chosen, act, pub.myReaction?.discardedTile)}`);
    }
    session.game.stepById(chosen, dSeat);
  }
  if (session.recentEvents.length > 14) {
    session.recentEvents = session.recentEvents.slice(-14);
  }
}

function serializeSandboxState(session: ActiveSandboxSession): HeqieSandboxState {
  const pub = session.game.getPublicState(session.mySeat);
  const offered = pub.myReaction?.discardedTile;
  const tableContext: ReviewTableContext = buildTableContextSnapshot(pub);
  const legalActions = session.game.isTerminal()
    ? []
    : pub.legalActionIds.map((id) => {
        const act: Action = decodeAction(pub, id);
        return {
          id,
          actionType: act.type,
          label: formatActionLabel(id, act, offered),
          tile: 'tile' in act ? act.tile : act.type === 'peng' || act.type === 'gang' ? offered : undefined,
          chiPair: act.type === 'chi' ? ([...act.chiPair] as [TileCode, TileCode]) : undefined,
          isTing: id >= ACTION_ID.ting && id < ACTION_ID.an_gang,
        };
      });

  const res = session.game.getResult();
  return {
    sessionId: session.id,
    mode: session.mode,
    initialActionLabel: session.initialActionLabel,
    stepsPlayed: session.stepsPlayed,
    isTerminal: session.game.isTerminal(),
    wallRemaining: pub.wallRemaining,
    mySeat: session.mySeat,
    dealerSeat: pub.dealerSeat,
    settings: { ...pub.settings },
    turnPhase: session.game.isTerminal()
      ? 'end'
      : (pub.turnPhase as HeqieSandboxState['turnPhase']),
    hand: sortTiles(pub.hand),
    drawnTile: pub.drawnTile,
    ...(offered !== undefined ? { offeredTile: offered } : {}),
    melds: (pub.players[session.mySeat]?.melds ?? []).map((m) => ({ ...m, tiles: [...m.tiles] })),
    tableContext,
    legalActions,
    recentEvents: session.recentEvents.slice(-10),
    ...(res
      ? {
          result: {
            myNet: res.scoreDeltas[session.mySeat] ?? 0,
            winSource: res.winSource,
            fanNames: res.wins.flatMap((w) => w.fanNames),
            winnerSeats: res.wins.map((w) => w.winnerSeat),
            loserSeat: res.loserSeat,
            scoreDeltas: [...res.scoreDeltas] as [number, number, number, number],
          },
        }
      : {}),
  };
}

/** 从任意何切题接管残局：按固定种子构造同一牌山，允许玩家对比“按自己打法 vs 按 AI 打法”的后续牌局演变。 */
export function startHeqieSandbox(params: {
  userId: string;
  question: HeqieQuestionItem;
  initialActionId: number;
  mode: 'player' | 'ai';
  table?: SuitTable;
}): { state: HeqieSandboxState } | { error: string } {
  pruneExpiredSandboxes();
  const table = params.table ?? loadOrBuildSuitTable();
  const view = buildViewFromHeqieQuestion(params.question, table);
  if (!view) return { error: '该题暂不支持残局接管（牌数或阶段无法映射为完整牌局）' };
  if (view.legal_action_mask[params.initialActionId] < 0.5) {
    return { error: '初始动作在当前沙盘中不合法' };
  }

  const baseSeed = (params.question.sandboxSeed ?? hashString32(params.question.id)) >>> 0;
  let sim: RuleAdapter | null = null;
  for (let attempt = 0; attempt < 24; attempt++) {
    const candidate = determinizeFromView(view, table, (baseSeed + attempt * 1000003) >>> 0);
    if (candidate && candidate.getLegalActionMask(view.seatIndex)[params.initialActionId] > 0.5) {
      sim = candidate;
      break;
    }
  }
  if (!sim) return { error: '残局牌山构建失败，请换一题再试' };

  const initAct = decodeAction(view, params.initialActionId);
  const initLabel = formatActionLabel(params.initialActionId, initAct, view.myReaction?.discardedTile);
  const session: ActiveSandboxSession = {
    id: `sb_${crypto.randomBytes(6).toString('hex')}`,
    userId: params.userId,
    game: sim,
    mySeat: view.seatIndex,
    mode: params.mode,
    initialActionLabel: initLabel,
    stepsPlayed: 1,
    recentEvents: [`开局接管（${params.mode === 'ai' ? 'AI 路线' : '你的路线'}）：${initLabel}`],
    updatedAt: Date.now(),
  };

  session.game.stepById(params.initialActionId, session.mySeat);
  advanceSandboxUntilMyTurn(session, table);
  SANDBOX_SESSIONS.set(session.id, session);
  return { state: serializeSandboxState(session) };
}

export function stepHeqieSandbox(params: {
  userId: string;
  sessionId: string;
  actionId: number;
  table?: SuitTable;
}): { state: HeqieSandboxState } | { error: string } {
  pruneExpiredSandboxes();
  const session = SANDBOX_SESSIONS.get(params.sessionId);
  if (!session || session.userId !== params.userId) {
    return { error: '残局沙盘已过期或不存在，请重新接管' };
  }
  if (session.game.isTerminal()) {
    return { state: serializeSandboxState(session) };
  }
  const table = params.table ?? loadOrBuildSuitTable();
  const pub = session.game.getPublicState(session.mySeat);
  if (pub.legal_action_mask[params.actionId] < 0.5) {
    return { error: '该操作当前不可执行' };
  }

  const act = decodeAction(pub, params.actionId);
  session.recentEvents.push(`我：${formatActionLabel(params.actionId, act, pub.myReaction?.discardedTile)}`);
  session.game.stepById(params.actionId, session.mySeat);
  session.stepsPlayed += 1;
  session.updatedAt = Date.now();
  advanceSandboxUntilMyTurn(session, table);

  if (session.game.isTerminal()) {
    SANDBOX_SESSIONS.delete(session.id);
  }
  return { state: serializeSandboxState(session) };
}
