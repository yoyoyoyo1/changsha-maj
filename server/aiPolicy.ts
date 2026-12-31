import { existsSync } from 'node:fs';
import {
  ACTION_COUNT,
  ACTION_ID,
  decodeAction,
  type Action,
} from '../src/mahjong-core/engine/RuleAdapter.ts';
import { buildActionSpace } from '../src/mahjong-core/engine/actionSpace.ts';
import type { PlayerView } from '../src/mahjong-core/features/encoder.ts';
import {
  decideWithDifficulty,
} from '../src/mahjong-core/ai/difficultyPolicy.ts';
import { chooseGen0 } from '../src/mahjong-core/ai/gen0.ts';
import { determinizeFromView } from '../src/mahjong-core/ai/monteCarlo.ts';
import {
  buildDecisionCoach,
  buildRoundCoachSummary,
} from '../src/mahjong-core/ai/reviewCoach.ts';
import {
  loadNodePolicy,
  loadOrBuildSuitTable,
  resolveModelFiles,
  type ExtendedModelInfo,
  type NodePolicyHandle,
} from '../src/mahjong-core/inference/nodePolicy.ts';
import type { SuitTable } from '../src/mahjong-core/lookup/suitTable.ts';
import {
  AI_PROFILE_CATALOG,
  DEFAULT_AI_DIFFICULTY,
  normalizeAIProfile,
} from '../src/shared/matchConfig.ts';
import { sortTiles, tileLabel } from '../src/shared/mahjongRules.ts';
import {
  buildHandDangerEntries,
  collectKnownCounts,
  evaluateActionUkeire,
  resolveDecisionHandContext,
} from '../src/shared/reviewHandAnalysis.ts';
import type {
  AIActionCandidate,
  AIAdviceResult,
  AIDecisionRating,
  AIDifficultyId,
  AIProfileId,
  AIProfileOption,
  DeepRolloutActionStat,
  DeepRolloutResult,
  Meld,
  OpponentRadarWait,
  PaipuAIDecisionReview,
  PaipuAIReview,
  PaipuRecord,
  ReviewActionEval,
  ReviewOpponentContext,
  ReviewOracleOpponentWait,
  ReviewTableContext,
  TileCode,
} from '../src/shared/types.ts';

export interface GameAIPrediction {
  id: number;
  action: Action;
  value: number;
  logits?: Float32Array;
  actionQ?: Float32Array;
  danger?: Float32Array;
  opponentDiscard?: Float32Array;
  meldPlan?: Float32Array;
  handEstimate?: Float32Array;
  waitEstimate?: Float32Array;
  oppTenpai?: Float32Array;
  oppThreat?: Float32Array;
}

export interface GameAIPolicy {
  readonly name: string;
  readonly modelPath?: string;
  readonly info?: ExtendedModelInfo;
  readonly table?: SuitTable;
  predict(views: PlayerView[]): Promise<GameAIPrediction[]>;
  release(): Promise<void>;
}

export interface GameAIStatus {
  mode: 'onnx' | 'rule';
  name: string;
  modelPath: string | null;
  epoch: number | null;
  sha256: string | null;
  predictions: number;
  fallbacks: number;
}

/** 单模型架构：优先加载实测 2 鸟最强的 Gen 4.1 (models/gen41)，缺省平滑回退 Gen 6 / Gen 4.2。 */
const DEFAULT_MODEL_CANDIDATES = ['models/gen41', 'models/gen6', 'models/gen42'] as const;
const ADVICE_TEMPERATURE = 1.6;

/** 模型权重与描述文件齐全时才允许选择。 */
function hasModelDirReady(dir: string): boolean {
  const { modelPath, infoPath } = resolveModelFiles(dir);
  return existsSync(modelPath) && existsSync(infoPath);
}

/** 扫描本地 Gen 4.2 单模型是否就绪，返回供前端选择的难度档位（默认雀豪）。 */
export function listAIProfileOptions(): AIProfileOption[] {
  const mode = (process.env.MAHJONG_AI_MODE ?? 'onnx').trim().toLowerCase();
  const neuralEnabled = mode !== 'rule' && mode !== 'off' && mode !== 'disabled';
  const explicit = (process.env.MAHJONG_AI_MODEL ?? '').trim();
  const modelReady =
    neuralEnabled &&
    (explicit
      ? hasModelDirReady(explicit)
      : DEFAULT_MODEL_CANDIDATES.some((dir) => hasModelDirReady(dir)));

  return AI_PROFILE_CATALOG.map((item) => ({
    ...item,
    available: modelReady,
    isDefault: modelReady && item.id === DEFAULT_AI_DIFFICULTY,
  }));
}

/** 单模型各档位共享同一份常驻 Gen 4.2 策略实例，避免重复加载权重。 */
export function policyMatchesProfile(policy: GameAIPolicy | null, _profile: AIProfileId): boolean {
  return Boolean(policy);
}

/** 按难度档位获取底层共享的 Gen 4.2 单模型策略实例。 */
export async function loadGamePolicyByProfile(_profile: AIProfileId): Promise<GameAIPolicy | null> {
  return loadDefaultGamePolicy();
}

/** 将 171 维动作空间中的任意合法动作转为简明中文标签。 */
export function formatActionLabel(id: number, action: Action, offeredTile?: TileCode): string {
  switch (action.type) {
    case 'discard': {
      const isTing = id >= ACTION_ID.ting && id < ACTION_ID.an_gang;
      return `打 ${tileLabel(action.tile)}${isTing ? '(听)' : ''}`;
    }
    case 'an_gang':
      return `暗杠 ${tileLabel(action.tile)}`;
    case 'bu_gang':
      return `加杠 ${tileLabel(action.tile)}`;
    case 'kai_shai':
      return `开骰 ${tileLabel(action.tile)}`;
    case 'midway_sixi':
      return `四喜 ${tileLabel(action.tile)}`;
    case 'chi': {
      const seq =
        offeredTile !== undefined
          ? sortTiles([action.chiPair[0], action.chiPair[1], offeredTile])
          : sortTiles([...action.chiPair]);
      return `吃 ${seq.map(tileLabel).join('')}`;
    }
    case 'peng':
      return offeredTile !== undefined ? `碰 ${tileLabel(offeredTile)}` : '碰';
    case 'gang':
      return offeredTile !== undefined ? `明杠 ${tileLabel(offeredTile)}` : '明杠';
    case 'hu':
      return '胡牌';
    case 'pass':
      return '过';
    case 'qishou_hu':
      return '起手胡';
    case 'haidi':
      return '摸海底';
  }
}

/** 从模型 logits[171] 经合法掩码 + 温度 Softmax 提取 Top-K 推荐动作及全量合法概率（附带动作 Q 值与点炮风险）。 */
export function extractTopCandidates(
  view: PlayerView,
  logits: Float32Array | undefined,
  fallbackId: number,
  topK = 3,
  temperature = ADVICE_TEMPERATURE,
  actionQ?: Float32Array,
  danger?: Float32Array,
): { candidates: AIActionCandidate[]; probs: Float32Array } {
  const probs = new Float32Array(ACTION_COUNT);
  const legalIds = view.legalActionIds;
  const offered = view.myReaction?.discardedTile;
  const hasQ = Boolean(actionQ && actionQ.length >= ACTION_COUNT);
  const hasDanger = Boolean(danger && danger.length >= 27);

  if (!logits || logits.length < ACTION_COUNT || legalIds.length === 0) {
    if (legalIds.length > 0 && view.legal_action_mask[fallbackId]) {
      probs[fallbackId] = 1;
      const act = decodeAction(view, fallbackId);
      const qv = hasQ && Number.isFinite(actionQ![fallbackId]) ? Number(actionQ![fallbackId].toFixed(2)) : undefined;
      const d = hasDanger && fallbackId < 54 ? Number(Math.max(0, Math.min(0.99, danger![fallbackId % 27])).toFixed(3)) : undefined;
      return {
        probs,
        candidates: [
          {
            id: fallbackId,
            actionType: act.type,
            label: formatActionLabel(fallbackId, act, offered),
            tile: 'tile' in act ? act.tile : offered,
            chiPair: act.type === 'chi' ? [...act.chiPair] : undefined,
            isTing: fallbackId >= ACTION_ID.ting && fallbackId < ACTION_ID.an_gang,
            prob: 1,
            logit: 0,
            ...(qv !== undefined ? { qValue: qv, qLoss: 0 } : {}),
            ...(d !== undefined ? { danger: d } : {}),
          },
        ],
      };
    }
    return { probs, candidates: [] };
  }

  const invT = 1 / Math.max(0.1, temperature);
  let maxScaled = -Infinity;
  for (const id of legalIds) {
    const v = logits[id] * invT;
    if (v > maxScaled) maxScaled = v;
  }
  let sumExp = 0;
  for (const id of legalIds) {
    const e = Math.exp(logits[id] * invT - maxScaled);
    probs[id] = e;
    sumExp += e;
  }
  if (sumExp > 0) {
    for (const id of legalIds) probs[id] /= sumExp;
  }

  const sorted = [...legalIds].sort((a, b) => logits[b] - logits[a] || a - b);
  const top1Id = sorted[0];
  const top1Q = hasQ && top1Id !== undefined && Number.isFinite(actionQ![top1Id]) ? actionQ![top1Id] : undefined;
  const candidates: AIActionCandidate[] = [];
  for (const id of sorted.slice(0, Math.max(1, topK))) {
    const act = decodeAction(view, id);
    const qv = hasQ && Number.isFinite(actionQ![id]) ? Number(actionQ![id].toFixed(2)) : undefined;
    const ql =
      qv !== undefined && top1Q !== undefined ? Number(Math.max(0, top1Q - actionQ![id]).toFixed(2)) : undefined;
    const d =
      hasDanger && id >= 0 && id < 54
        ? Number(Math.max(0, Math.min(0.99, danger![id % 27])).toFixed(3))
        : undefined;
    candidates.push({
      id,
      actionType: act.type,
      label: formatActionLabel(id, act, offered),
      tile: 'tile' in act ? act.tile : act.type === 'peng' || act.type === 'gang' ? offered : undefined,
      chiPair: act.type === 'chi' ? [...act.chiPair] : undefined,
      isTing: id >= ACTION_ID.ting && id < ACTION_ID.an_gang,
      prob: Number(probs[id].toFixed(4)),
      logit: Number(logits[id].toFixed(3)),
      ...(qv !== undefined ? { qValue: qv } : {}),
      ...(ql !== undefined ? { qLoss: ql } : {}),
      ...(d !== undefined ? { danger: d } : {}),
    });
  }
  return { candidates, probs };
}

/** 导出当前局面全部合法动作的 AI 偏好、动作 Q 差与放铳风险（供复盘手牌热力图与 What-If 探索）。 */
export function extractAllActionEvals(
  view: PlayerView,
  pred: GameAIPrediction,
  probs: Float32Array,
  top1Id: number,
): ReviewActionEval[] {
  const offered = view.myReaction?.discardedTile;
  const hasQ = Boolean(pred.actionQ && pred.actionQ.length >= ACTION_COUNT);
  const top1Q = hasQ && Number.isFinite(pred.actionQ![top1Id]) ? pred.actionQ![top1Id] : undefined;
  const hasDanger = Boolean(pred.danger && pred.danger.length >= 27);

  const sorted = [...view.legalActionIds].sort(
    (a, b) => (probs[b] ?? 0) - (probs[a] ?? 0) || a - b,
  );
  return sorted.map((id) => {
    const act = decodeAction(view, id);
    const qv = hasQ && Number.isFinite(pred.actionQ![id]) ? Number(pred.actionQ![id].toFixed(2)) : undefined;
    const ql =
      qv !== undefined && top1Q !== undefined
        ? Number(Math.max(0, top1Q - pred.actionQ![id]).toFixed(2))
        : undefined;
    const d =
      hasDanger && id >= 0 && id < 54
        ? Number(Math.max(0, Math.min(0.99, pred.danger![id % 27])).toFixed(3))
        : undefined;
    return {
      id,
      actionType: act.type,
      label: formatActionLabel(id, act, offered),
      tile: 'tile' in act ? act.tile : act.type === 'peng' || act.type === 'gang' ? offered : undefined,
      chiPair: act.type === 'chi' ? [...act.chiPair] : undefined,
      isTing: id >= ACTION_ID.ting && id < ACTION_ID.an_gang,
      prob: Number((probs[id] ?? 0).toFixed(4)),
      ...(qv !== undefined ? { qValue: qv } : {}),
      ...(ql !== undefined ? { qLoss: ql } : {}),
      ...(d !== undefined ? { danger: d } : {}),
    };
  });
}

const REL_LABELS: Record<1 | 2 | 3, '下家' | '对家' | '上家'> = {
  1: '下家',
  2: '对家',
  3: '上家',
};

/** 捕获决策瞬间的四家公开桌面状态与模型对手威胁雷达（严格零透视）。 */
export function buildTableContextSnapshot(
  view: PlayerView,
  pred?: GameAIPrediction,
): ReviewTableContext {
  const viewer = view.seatIndex;
  const me = view.players[viewer];
  const opponents: ReviewOpponentContext[] = ([1, 2, 3] as const).map((rel) => {
    const seatIndex = (viewer + rel) % 4;
    const opp = view.players[seatIndex];
    const tp = pred?.oppTenpai?.[rel - 1];
    const th = pred?.oppThreat?.[rel - 1] ?? 0;
    const tenpaiProb =
      tp !== undefined && Number.isFinite(tp)
        ? Number(Math.max(0, Math.min(1, opp?.isKaiShaiLocked ? Math.max(0.98, tp) : tp)).toFixed(3))
        : opp?.isKaiShaiLocked
          ? 0.98
          : undefined;

    const threatLevel: 'high' | 'medium' | 'low' =
      opp?.isKaiShaiLocked ||
      (opp?.melds.length ?? 0) >= 3 ||
      (tenpaiProb ?? 0) >= 0.5 ||
      th >= 0.42
        ? 'high'
        : (opp?.melds.length ?? 0) >= 2 || (tenpaiProb ?? 0) >= 0.22 || th >= 0.24
          ? 'medium'
          : 'low';

    let topWaits: OpponentRadarWait[] | undefined;
    if (pred?.waitEstimate && pred.waitEstimate.length >= 81) {
      const wOff = (rel - 1) * 27;
      const singleSuitMelds =
        (opp?.melds.length ?? 0) >= 2 &&
        new Set(opp!.melds.flatMap((m) => m.tiles).map((t) => Math.floor(t / 9))).size === 1;
      const rawWaits: OpponentRadarWait[] = [];
      for (let t = 0; t < 27; t++) {
        const pRaw = Math.max(0, Math.min(1, pred.waitEstimate[wOff + t]));
        // 还原训练期 pos_weight=8 的校准概率
        const pCal = pRaw / (pRaw + 8 * (1 - pRaw) + 1e-9);
        if (pCal >= 0.04) {
          rawWaits.push({
            tile: t,
            label: tileLabel(t),
            prob: Number(Math.min(0.99, pCal).toFixed(3)),
            isDaHu: th >= 0.42 || singleSuitMelds,
          });
        }
      }
      rawWaits.sort((a, b) => b.prob - a.prob || a.tile - b.tile);
      if (rawWaits.length > 0) topWaits = rawWaits.slice(0, 4);
    }

    return {
      seatIndex,
      relSeat: rel,
      relLabel: REL_LABELS[rel],
      score: opp?.score ?? 100,
      handCount: opp?.handCount ?? 13,
      discards: opp ? opp.discards.slice() : [],
      melds: opp
        ? opp.melds.map((m) => ({
            ...m,
            tiles: m.type === 'an_gang' ? [] : m.tiles.slice(),
          }))
        : [],
      isKaiShaiLocked: Boolean(opp?.isKaiShaiLocked),
      ...(tenpaiProb !== undefined ? { tenpaiProb } : {}),
      threatLevel,
      ...(topWaits ? { topWaits } : {}),
    };
  });

  return {
    myScore: me?.score ?? 100,
    isDealer: viewer === view.dealerSeat,
    dealerSeat: view.dealerSeat,
    opponents,
  };
}

/** 对当前玩家视角生成单步纯神经网「AI 一选 + Top-3 推荐 + 预期净分」（支持复用本回合缓存推理结果）。 */
export async function buildAIAdvice(
  policy: GameAIPolicy,
  view: PlayerView,
  turnId: number,
  existingPred?: GameAIPrediction,
): Promise<AIAdviceResult> {
  const pred = existingPred ?? (await policy.predict([view]))[0];
  const { candidates } = extractTopCandidates(
    view,
    pred.logits,
    pred.id,
    3,
    ADVICE_TEMPERATURE,
    pred.actionQ,
    pred.danger,
  );
  const dangerHandTiles =
    view.turnPhase === 'discard'
      ? buildHandDangerEntries(view.hand, view.drawnTile, pred.danger)
      : undefined;
  return {
    turnId,
    turnPhase: view.turnPhase as AIAdviceResult['turnPhase'],
    seatIndex: view.seatIndex,
    modelName: policy.name,
    expectedValue: Number(pred.value.toFixed(2)),
    candidates,
    ...(dangerHandTiles && dangerHandTiles.length > 0 ? { dangerHandTiles } : {}),
  };
}

/** 房间 AI 决策入口：统一按 5 档纯神经网裸网直出。 */
export async function predictWithThinking(
  policy: GameAIPolicy,
  view: PlayerView,
  existingPred?: GameAIPrediction,
  difficulty: AIProfileId = DEFAULT_AI_DIFFICULTY,
): Promise<GameAIPrediction> {
  const diffId: AIDifficultyId = normalizeAIProfile(difficulty);
  const res = await decideWithDifficulty(policy, view, diffId, {
    existingPred,
  });
  return {
    ...res.pred,
    id: res.id,
    value: res.value,
    action: res.action,
  };
}

export interface RecordedDecisionSample {
  view: PlayerView;
  playerActionId: number;
  /** 若对局中已对该回合做过同视角神经网络推理，局末复盘直接复用，省去重复前向计算。 */
  cachedPred?: GameAIPrediction;
  /** 事后复盘专用的三家真实听口快照（绝不输入神经网络，仅在复盘 UI 开启上帝视角时展示）。 */
  oracleOppWaits?: ReviewOracleOpponentWait[];
}

const REVIEW_INFER_BATCH_SIZE = 2;
const yieldEventLoop = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

/** 对整局真人玩家的全部关键决策做分片异步神经网络复盘检讨，优先复用局内缓存推理避免重复阻塞事件循环。 */
export async function analyzeRoundDecisions(
  policy: GameAIPolicy,
  samples: RecordedDecisionSample[],
): Promise<PaipuAIReview | null> {
  const freeSamples = samples.filter((s) => s.view.legalActions.length > 1);
  if (freeSamples.length === 0) return null;

  const preds: (GameAIPrediction | undefined)[] = freeSamples.map((s) => s.cachedPred);
  const missingIndices: number[] = [];
  for (let i = 0; i < freeSamples.length; i++) {
    if (!preds[i]) missingIndices.push(i);
  }
  if (missingIndices.length > 0) {
    await yieldEventLoop();
    for (let start = 0; start < missingIndices.length; start += REVIEW_INFER_BATCH_SIZE) {
      if (start > 0) await yieldEventLoop();
      const idxChunk = missingIndices.slice(start, start + REVIEW_INFER_BATCH_SIZE);
      const chunkPreds = await policy.predict(idxChunk.map((idx) => freeSamples[idx].view));
      for (let k = 0; k < idxChunk.length; k++) {
        preds[idxChunk[k]] = chunkPreds[k];
      }
    }
  }
  const decisions: PaipuAIDecisionReview[] = [];
  let top1Matches = 0;
  let top3Matches = 0;
  let blunderCount = 0;
  let inaccuracyCount = 0;
  let goodCount = 0;
  let prevValue: number | null = null;

  for (let i = 0; i < freeSamples.length; i++) {
    const { view, playerActionId, oracleOppWaits } = freeSamples[i];
    const pred = preds[i];
    if (!pred) continue;
    const { candidates, probs } = extractTopCandidates(
      view,
      pred.logits,
      pred.id,
      3,
      ADVICE_TEMPERATURE,
      pred.actionQ,
      pred.danger,
    );
    if (candidates.length === 0) continue;

    const top1 = candidates[0];
    const offered = view.myReaction?.discardedTile;
    const playerAction = decodeAction(view, playerActionId);
    const playerProb = Number(probs[playerActionId].toFixed(4));
    const playerLogit = pred.logits ? pred.logits[playerActionId] : top1.logit;
    const logitGap = Number(Math.max(0, top1.logit - playerLogit).toFixed(3));
    const expectedValue = Number(pred.value.toFixed(2));
    const valueDelta = prevValue === null ? 0 : Number((expectedValue - prevValue).toFixed(2));
    prevValue = expectedValue;

    const qArr = pred.actionQ && pred.actionQ.length >= ACTION_COUNT ? pred.actionQ : undefined;
    const rawQLoss = qArr ? qArr[top1.id] - qArr[playerActionId] : undefined;
    const qLossVal =
      rawQLoss !== undefined && Number.isFinite(rawQLoss) ? Math.max(0, rawQLoss) : undefined;

    let rating: AIDecisionRating;
    if (playerActionId === top1.id) {
      rating = 'match';
      top1Matches++;
      top3Matches++;
    } else {
      if (candidates.some((c) => c.id === playerActionId)) top3Matches++;
      if (qLossVal !== undefined) {
        if ((qLossVal >= 1.6 && logitGap >= 0.8) || (logitGap >= 3.2 && playerProb < 0.06 && qLossVal >= 0.35)) {
          rating = 'blunder';
          blunderCount++;
        } else if (
          qLossVal < 0.75 &&
          (playerProb >= 0.16 || logitGap <= 1.2 || (qLossVal <= 0.25 && (playerProb >= 0.08 || logitGap <= 2.4)))
        ) {
          rating = 'good';
          goodCount++;
        } else {
          rating = 'inaccuracy';
          inaccuracyCount++;
        }
      } else if (logitGap >= 3.2 && playerProb < 0.06) {
        rating = 'blunder';
        blunderCount++;
      } else if (playerProb >= 0.16 || logitGap <= 1.2) {
        rating = 'good';
        goodCount++;
      } else {
        rating = 'inaccuracy';
        inaccuracyCount++;
      }
    }

    const phase =
      view.turnPhase === 'qishou' || view.turnPhase === 'react' || view.turnPhase === 'haidi'
        ? view.turnPhase
        : 'discard';

    const playerActionLabel = formatActionLabel(playerActionId, playerAction, offered);
    const sortedHand = sortTiles(view.hand);
    const myMelds = (view.players[view.seatIndex]?.melds ?? []).map((m) => ({
      ...m,
      tiles: [...m.tiles],
    }));
    const knownCounts = collectKnownCounts(sortedHand, view.drawnTile, view.players);
    const kamoMode = Boolean(view.settings?.kamoMode);
    const playerUkeire = evaluateActionUkeire({
      hand: sortedHand,
      drawnTile: view.drawnTile,
      offeredTile: offered,
      melds: myMelds,
      knownCounts,
      kamoMode,
      actionType: playerAction.type,
      tile: 'tile' in playerAction ? playerAction.tile : offered,
      chiPair: playerAction.type === 'chi' ? playerAction.chiPair : undefined,
    });
    const top1Ukeire =
      playerActionId === top1.id
        ? playerUkeire
        : evaluateActionUkeire({
            hand: sortedHand,
            drawnTile: view.drawnTile,
            offeredTile: offered,
            melds: myMelds,
            knownCounts,
            kamoMode,
            actionType: top1.actionType,
            tile: top1.tile,
            chiPair: top1.chiPair,
          });

    const coach = buildDecisionCoach({
      view,
      pred,
      playerActionId,
      playerActionLabel,
      top1,
      rating,
      logitGap,
      playerUkeire,
      top1Ukeire,
    });

    const dangerTiles =
      phase === 'discard'
        ? buildHandDangerEntries(sortedHand, view.drawnTile, pred.danger)
        : [];
    const tableContext = buildTableContextSnapshot(view, pred);
    const allActions = extractAllActionEvals(view, pred, probs, top1.id);

    decisions.push({
      step: decisions.length + 1,
      turnPhase: phase,
      wallRemaining: view.wallRemaining,
      playerActionId,
      playerActionLabel,
      playerTile: 'tile' in playerAction ? playerAction.tile : offered,
      playerProb,
      top1,
      candidates,
      expectedValue,
      valueDelta,
      logitGap,
      rating,
      hand: sortedHand,
      drawnTile: view.drawnTile,
      ...(offered !== undefined ? { offeredTile: offered } : {}),
      ...(myMelds.length > 0 ? { melds: myMelds } : {}),
      tableContext,
      allActions,
      ...(oracleOppWaits && oracleOppWaits.length > 0 ? { oracleOppWaits } : {}),
      ...(playerUkeire ? { playerUkeire } : {}),
      ...(top1Ukeire ? { top1Ukeire } : {}),
      qLoss: coach.qLoss,
      playerDanger: coach.playerDanger,
      top1Danger: coach.top1Danger,
      ...(dangerTiles.length > 0 ? { dangerTiles } : {}),
      coachTags: coach.coachTags.length > 0 ? coach.coachTags : undefined,
      coachComment: coach.coachComment,
    });
  }

  if (decisions.length === 0) return null;
  const summary = buildRoundCoachSummary(decisions);
  return {
    modelName: policy.name,
    totalDecisions: decisions.length,
    top1Matches,
    top3Matches,
    agreementRate: Number((top1Matches / decisions.length).toFixed(4)),
    top3Rate: Number((top3Matches / decisions.length).toFixed(4)),
    blunderCount,
    inaccuracyCount,
    goodCount,
    totalQLoss: summary.totalQLoss,
    avgQLoss: summary.avgQLoss,
    grade: summary.grade,
    phaseStats: summary.phaseStats,
    coachSummary: summary.coachSummary,
    keyTurningStep: summary.keyTurningStep,
    decisions,
  };
}

/** 从已落盘的牌谱与单手复盘快照还原合法的 PlayerView（供模型重评与多世界深度推演复用）。 */
export function reconstructPlayerViewFromReview(
  record: PaipuRecord,
  decision: PaipuAIDecisionReview,
  table?: SuitTable,
): PlayerView | null {
  const ctx = resolveDecisionHandContext(record, decision);
  if (!ctx) return null;

  const seatIndex = record.mySeat;
  const dealerSeat = decision.tableContext?.dealerSeat ?? record.dealerSeat;
  const myMelds: Meld[] = ctx.melds.map((m) => ({ ...m, tiles: [...m.tiles] }));
  let hand = ctx.hand.slice();
  let drawnTile = ctx.drawnTile;
  if (decision.turnPhase === 'discard' && drawnTile === null && hand.length % 3 === 2) {
    drawnTile = hand.pop()!;
  }

  const oppBySeat = new Map<number, ReviewOpponentContext>();
  for (const opp of decision.tableContext?.opponents ?? []) {
    oppBySeat.set(opp.seatIndex, opp);
  }

  const players: PlayerView['players'] = [0, 1, 2, 3].map((s) => {
    if (s === seatIndex) {
      return {
        seatIndex: s,
        score: decision.tableContext?.myScore ?? 100,
        handCount: hand.length + (drawnTile !== null ? 1 : 0),
        melds: myMelds,
        discards: [],
        discardTedashi: [],
        isKaiShaiLocked: false,
        gangRevealTiles: [],
        qishouDeclared: [],
        revealedTiles: [],
      };
    }
    const opp = oppBySeat.get(s);
    const melds = opp ? opp.melds.map((m) => ({ ...m, tiles: [...m.tiles] })) : [];
    return {
      seatIndex: s,
      score: opp?.score ?? 100,
      handCount: opp?.handCount ?? Math.max(1, 13 - melds.length * 3),
      melds,
      discards: opp ? opp.discards.slice() : [],
      discardTedashi: opp ? opp.discards.map(() => true) : [],
      isKaiShaiLocked: Boolean(opp?.isKaiShaiLocked),
      gangRevealTiles: [],
      qishouDeclared: [],
      revealedTiles: [],
    };
  });

  // 构造最小兼容状态对象供 buildActionSpace 精确生成 171 维合法动作空间
  const offered = decision.offeredTile;
  const fromSeat = (seatIndex + 3) % 4;
  const pseudoRoom = {
    settings: {
      kamoMode: Boolean(record.settings.kamoMode),
      birdCount: record.settings.birdCount,
    },
    dealerSeat,
    wall: new Array(Math.max(0, decision.wallRemaining)).fill(0),
    turnPhase: decision.turnPhase,
    currentTurnSeat: decision.turnPhase === 'react' ? fromSeat : seatIndex,
    passedSelfHu: false,
    seaTile: decision.turnPhase === 'haidi' ? undefined : undefined,
    lastDiscard:
      decision.turnPhase === 'react' && offered !== undefined
        ? { seat: fromSeat, tile: offered, tiles: [offered], dice: undefined }
        : null,
    pendingBuGang: null,
    qishouQueue:
      decision.turnPhase === 'qishou' ? [{ seat: seatIndex, types: ['起手胡'], tiles: [] }] : [],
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

  if (decision.turnPhase === 'react' && offered !== undefined) {
    // 依据已存候选动作与手牌推导当时合法反应
    const allIds = new Set<number>([
      decision.playerActionId,
      decision.top1.id,
      ...decision.candidates.map((c) => c.id),
      ...(decision.allActions ?? []).map((a) => a.id),
    ]);
    const chiOptions: [TileCode, TileCode][] = [];
    const checkChi = (a: TileCode, b: TileCode) => {
      if (hand.includes(a) && hand.includes(b)) chiOptions.push([a, b]);
    };
    const suit = Math.floor(offered / 9);
    const rank = offered % 9;
    if (allIds.has(ACTION_ID.chi_low) && rank <= 6) checkChi(suit * 9 + rank + 1, suit * 9 + rank + 2);
    if (allIds.has(ACTION_ID.chi_middle) && rank >= 1 && rank <= 7) checkChi(suit * 9 + rank - 1, suit * 9 + rank + 1);
    if (allIds.has(ACTION_ID.chi_high) && rank >= 2) checkChi(suit * 9 + rank - 2, suit * 9 + rank - 1);
    const sameCnt = hand.filter((t) => t === offered).length;
    pseudoRoom.pendingReactions.set(seatIndex, {
      seatIndex,
      discardedTile: offered,
      fromSeat,
      canHu: allIds.has(ACTION_ID.hu),
      canPeng: sameCnt >= 2 && (allIds.has(ACTION_ID.peng) || true),
      canGang: sameCnt >= 3 && decision.wallRemaining > 0 && allIds.has(ACTION_ID.gang),
      canKaiShai: sameCnt >= 3 && decision.wallRemaining > 0 && allIds.has(ACTION_ID.kai_shai + offered),
      chiOptions,
    });
  }

  try {
    const space = buildActionSpace(
      pseudoRoom as unknown as Parameters<typeof buildActionSpace>[0],
      seatIndex,
      table,
    );
    if (!space.legal_action_mask[decision.playerActionId]) return null;
    const myReaction = pseudoRoom.pendingReactions.get(seatIndex) ?? null;
    return {
      seatIndex,
      settings: pseudoRoom.settings,
      dealerSeat,
      dice: record.dice ? [record.dice[0], record.dice[1]] : [1, 1],
      turnPhase: decision.turnPhase,
      currentTurnSeat: pseudoRoom.currentTurnSeat,
      wallRemaining: decision.wallRemaining,
      seaTile: undefined,
      lastDiscard: pseudoRoom.lastDiscard,
      hand,
      drawnTile,
      ...space,
      discardHistory: [],
      myReaction,
      myQishouTypes: decision.turnPhase === 'qishou' ? ['起手胡'] : [],
      players,
    };
  } catch {
    return null;
  }
}

/** 用当前最新模型重新分析一条已保存的牌谱（保留已有上帝视角快照与深度推演结果）。 */
export async function reanalyzePaipuRecord(
  policy: GameAIPolicy,
  record: PaipuRecord,
): Promise<PaipuAIReview | null> {
  const existing = record.aiReview?.decisions ?? [];
  if (existing.length === 0) return null;

  const samples: RecordedDecisionSample[] = [];
  const preservedRollouts = new Map<number, DeepRolloutResult>();
  for (const d of existing) {
    const view = reconstructPlayerViewFromReview(record, d, policy.table);
    if (!view) continue;
    samples.push({
      view,
      playerActionId: d.playerActionId,
      oracleOppWaits: d.oracleOppWaits,
    });
    if (d.deepRollout) preservedRollouts.set(samples.length, d.deepRollout);
  }
  if (samples.length === 0) return null;

  const next = await analyzeRoundDecisions(policy, samples);
  if (!next) return null;
  for (const d of next.decisions) {
    const r = preservedRollouts.get(d.step);
    if (r) d.deepRollout = r;
  }
  return next;
}

/**
 * 100% 公平无透视的「关键争议手多世界 CRN 深度推演」：
 * - 在完全相同的 W 组无透视采样世界里，分别执行候选动作并由 Gen0 专家推演至终局；
 * - 返回每个动作的模拟平均净分、和牌率、放铳率、大胡率。
 */
export function runDeepRolloutForDecision(
  view: PlayerView,
  tableArg?: SuitTable,
  candidateActionIds?: number[],
  worlds = 32,
  step = 1,
  seed?: number,
): DeepRolloutResult | null {
  const t0 = performance.now();
  const table = tableArg ?? loadOrBuildSuitTable();
  const targetWorlds = Math.max(8, Math.min(64, worlds));
  const actionIds = Array.from(
    new Set(
      (candidateActionIds && candidateActionIds.length > 0
        ? candidateActionIds
        : view.legalActionIds.slice(0, 4)
      ).filter((id) => id >= 0 && id < ACTION_COUNT && view.legal_action_mask[id] > 0.5),
    ),
  ).slice(0, 5);
  if (actionIds.length === 0) return null;

  const baseSeed =
    (seed ??
      ((view.wallRemaining * 2654435761) ^
        ((view.hand[0] ?? 5) * 2246822519) ^
        (step * 3266489917))) >>>
    0;

  // 先构建 W 组公共随机数（CRN）世界，确保不同候选动作在完全相同的暗手与牌山下公平竞争
  const baseWorlds: ReturnType<typeof determinizeFromView>[] = [];
  for (let attempt = 0; attempt < targetWorlds * 4 && baseWorlds.length < targetWorlds; attempt++) {
    const sim = determinizeFromView(view, table, (baseSeed + attempt * 1000003) >>> 0);
    if (sim && sim.getLegalActionMask(view.seatIndex)[actionIds[0]] > 0.5) {
      baseWorlds.push(sim);
    }
  }
  if (baseWorlds.length === 0) return null;

  const offered = view.myReaction?.discardedTile;
  const stats: DeepRolloutActionStat[] = [];
  const mySeat = view.seatIndex;

  for (const actionId of actionIds) {
    const act = decodeAction(view, actionId);
    let netSum = 0;
    let wins = 0;
    let dealIns = 0;
    let dahus = 0;
    let completed = 0;

    for (let wIdx = 0; wIdx < baseWorlds.length; wIdx++) {
      const sim = baseWorlds[wIdx]!.clone();
      try {
        if (sim.getLegalActionMask(mySeat)[actionId] < 0.5) continue;
        sim.stepById(actionId, mySeat);
        let guard = 0;
        while (!sim.isTerminal() && guard++ < 260) {
          const dSeat = sim.getDecisionSeat();
          if (dSeat < 0) break;
          const pub = sim.getPublicState(dSeat);
          if (pub.legalActionIds.length === 0) break;
          const chosen =
            pub.legalActionIds.length === 1
              ? pub.legalActionIds[0]
              : chooseGen0(pub, table, (baseSeed + wIdx * 131 + dSeat * 17) & 0xff);
          sim.stepById(chosen, dSeat);
        }
        const res = sim.getResult();
        if (!res) continue;
        completed++;
        netSum += res.scoreDeltas[mySeat] ?? 0;
        const myWin = res.wins.find((w) => w.winnerSeat === mySeat);
        if (myWin) {
          wins++;
          if (myWin.basePoints > 1) dahus++;
        } else if (res.loserSeat === mySeat) {
          dealIns++;
        }
      } catch {
        // 单个世界异常跳过
      }
    }

    if (completed > 0) {
      stats.push({
        actionId,
        label: formatActionLabel(actionId, act, offered),
        tile: 'tile' in act ? act.tile : act.type === 'peng' || act.type === 'gang' ? offered : undefined,
        worlds: completed,
        meanNet: Number((netSum / completed).toFixed(2)),
        winRate: Number((wins / completed).toFixed(3)),
        dealInRate: Number((dealIns / completed).toFixed(3)),
        dahuRate: Number((dahus / completed).toFixed(3)),
      });
    }
  }

  stats.sort((a, b) => b.meanNet - a.meanNet || b.winRate - a.winRate);
  if (stats.length === 0) return null;
  return {
    step,
    worlds: baseWorlds.length,
    elapsedMs: Math.max(1, Math.round(performance.now() - t0)),
    actions: stats,
  };
}

/** 将 Node ONNX 策略包装为服务端 RoomManager 可注入的策略接口（兼容 Gen 4.1 / Gen 4.2 / Gen 6 ExIt）。 */
export function wrapNodePolicy(handle: NodePolicyHandle, name?: string): GameAIPolicy {
  const inferredName =
    name ??
    (handle.info.featureVersion === 7
      ? 'v7-gen6-exit'
      : handle.info.featureVersion === 6
        ? 'v6-gen4.2-hakugin'
        : handle.info.arch === 'gen41'
          ? 'v4-gen4.1-ppo'
          : 'v4-gen4-ppo');

  return {
    name: inferredName,
    modelPath: handle.modelPath,
    info: handle.info,
    table: handle.table,
    async predict(views: PlayerView[]) {
      return handle.predict(views);
    },
    release: () => handle.release(),
  };
}

/** 优先加载环境变量指定的策略，未指定时按开房列表顺序加载可用权重。 */
export async function loadDefaultGamePolicy(): Promise<GameAIPolicy | null> {
  const mode = (process.env.MAHJONG_AI_MODE ?? 'onnx').trim().toLowerCase();
  if (mode === 'rule' || mode === 'off' || mode === 'disabled') {
    return null;
  }

  const explicit = (process.env.MAHJONG_AI_MODEL ?? '').trim();
  const candidates = explicit ? [explicit] : DEFAULT_MODEL_CANDIDATES;
  for (const target of candidates) {
    const { modelPath, infoPath } = resolveModelFiles(target);
    if (existsSync(modelPath) && existsSync(infoPath)) {
      const handle = await loadNodePolicy(target);
      return wrapNodePolicy(handle);
    }
  }
  return null;
}
