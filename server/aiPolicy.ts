import { existsSync } from 'node:fs';
import {
  ACTION_COUNT,
  ACTION_ID,
  decodeAction,
  type Action,
} from '../src/mahjong-core/engine/RuleAdapter.ts';
import type { PlayerView } from '../src/mahjong-core/features/encoder.ts';
import {
  decideWithDifficulty,
} from '../src/mahjong-core/ai/difficultyPolicy.ts';
import {
  buildDecisionCoach,
  buildRoundCoachSummary,
} from '../src/mahjong-core/ai/reviewCoach.ts';
import {
  loadNodePolicy,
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
} from '../src/shared/reviewHandAnalysis.ts';
import type {
  AIActionCandidate,
  AIAdviceResult,
  AIDecisionRating,
  AIDifficultyId,
  AIProfileId,
  AIProfileOption,
  PaipuAIDecisionReview,
  PaipuAIReview,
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

/** 从模型 logits[171] 经合法掩码 + 温度 Softmax 提取 Top-K 推荐动作及全量合法概率。 */
export function extractTopCandidates(
  view: PlayerView,
  logits: Float32Array | undefined,
  fallbackId: number,
  topK = 3,
  temperature = ADVICE_TEMPERATURE,
): { candidates: AIActionCandidate[]; probs: Float32Array } {
  const probs = new Float32Array(ACTION_COUNT);
  const legalIds = view.legalActionIds;
  const offered = view.myReaction?.discardedTile;

  if (!logits || logits.length < ACTION_COUNT || legalIds.length === 0) {
    if (legalIds.length > 0 && view.legal_action_mask[fallbackId]) {
      probs[fallbackId] = 1;
      const act = decodeAction(view, fallbackId);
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
  const candidates: AIActionCandidate[] = [];
  for (const id of sorted.slice(0, Math.max(1, topK))) {
    const act = decodeAction(view, id);
    candidates.push({
      id,
      actionType: act.type,
      label: formatActionLabel(id, act, offered),
      tile: 'tile' in act ? act.tile : act.type === 'peng' || act.type === 'gang' ? offered : undefined,
      chiPair: act.type === 'chi' ? [...act.chiPair] : undefined,
      isTing: id >= ACTION_ID.ting && id < ACTION_ID.an_gang,
      prob: Number(probs[id].toFixed(4)),
      logit: Number(logits[id].toFixed(3)),
    });
  }
  return { candidates, probs };
}

/** 对当前玩家视角生成单步纯神经网「AI 一选 + Top-3 推荐 + 预期净分」（支持复用本回合缓存推理结果）。 */
export async function buildAIAdvice(
  policy: GameAIPolicy,
  view: PlayerView,
  turnId: number,
  existingPred?: GameAIPrediction,
): Promise<AIAdviceResult> {
  const pred = existingPred ?? (await policy.predict([view]))[0];
  const { candidates } = extractTopCandidates(view, pred.logits, pred.id, 3);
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
    const { view, playerActionId } = freeSamples[i];
    const pred = preds[i];
    if (!pred) continue;
    const { candidates, probs } = extractTopCandidates(view, pred.logits, pred.id, 3);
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
    const coach = buildDecisionCoach({
      view,
      pred,
      playerActionId,
      playerActionLabel,
      top1,
      rating,
      logitGap,
    });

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

    const dangerTiles =
      phase === 'discard'
        ? buildHandDangerEntries(sortedHand, view.drawnTile, pred.danger)
        : [];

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
  const { coachSummary, keyTurningStep } = buildRoundCoachSummary(decisions);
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
    coachSummary,
    keyTurningStep,
    decisions,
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
