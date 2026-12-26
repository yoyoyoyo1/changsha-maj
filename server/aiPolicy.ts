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
  evaluateGen51SearchGate,
  runMonteCarloSearch,
} from '../src/mahjong-core/ai/monteCarlo.ts';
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
  worldWeights?: Float32Array;
  worldQ?: Float32Array;
  searchGain?: number;
  searchFlipProb?: number;
  thinkBudget?: number;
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

/** 单模型架构：优先加载 Gen 4.2 Hakugin 旗舰、Gen 5.1 元认知旗舰、Gen 5.0，未落盘时无缝回退 Gen 4.1 与 gen3.5。 */
const DEFAULT_MODEL_CANDIDATES = ['models/gen42', 'models/gen51', 'models/gen5', 'models/gen4', 'models/gen3.5'] as const;
/** 蒙特卡洛推演用的轻量级神经网对手（优先 Gen 5.1 蒸馏的 gen2.5，未落盘时无缝回退 gen2.4 / gen1.5 / gen1）。 */
const FAST_ROLLOUT_OPPONENT_CANDIDATES = ['models/gen2.5', 'models/gen2.4', 'models/gen1.5', 'models/gen1'] as const;
const ADVICE_TEMPERATURE = 1.6;

let fastOpponentPromise: Promise<GameAIPolicy | null> | null = null;
let fastOpponentPolicy: GameAIPolicy | null = null;

/** 懒加载并复用轻量级神经网对手（优先 models/gen2.5，回退 models/gen2.4）供在线 MC 推演，未就绪或显式关闭时回退 gen0。 */
export async function loadFastSearchOpponentPolicy(table?: SuitTable): Promise<GameAIPolicy | null> {
  const oppMode = (process.env.MAHJONG_MC_OPP_MODE ?? 'nn').trim().toLowerCase();
  if (oppMode === 'gen0' || oppMode === 'rule' || oppMode === 'off' || oppMode === 'disabled') {
    return null;
  }
  if (fastOpponentPolicy) return fastOpponentPolicy;
  if (!fastOpponentPromise) {
    fastOpponentPromise = (async () => {
      const explicit = (process.env.MAHJONG_MC_OPP_MODEL ?? '').trim();
      const candidates = explicit ? [explicit] : FAST_ROLLOUT_OPPONENT_CANDIDATES;
      for (const target of candidates) {
        if (!hasModelDirReady(target)) continue;
        try {
          const handle = await loadNodePolicy(target, { threads: 2, table });
          fastOpponentPolicy = wrapNodePolicy(handle);
          return fastOpponentPolicy;
        } catch (err) {
          console.warn(`[aiPolicy] 加载 MC 轻量神经推演对手失败 (${target})，将回退 gen0:`, err);
        }
      }
      return null;
    })();
  }
  return fastOpponentPromise;
}

/** 释放常驻的 MC 轻量神经网对手实例（供进程退出或单测清理调用）。 */
export async function releaseFastSearchOpponentPolicy(): Promise<void> {
  const active = fastOpponentPolicy;
  fastOpponentPolicy = null;
  fastOpponentPromise = null;
  if (active) {
    await active.release();
  }
}

/** 模型权重与描述文件齐全时才允许选择。 */
function hasModelDirReady(dir: string): boolean {
  const { modelPath, infoPath } = resolveModelFiles(dir);
  return existsSync(modelPath) && existsSync(infoPath);
}

/** 扫描本地 Gen 4.1 单模型是否就绪，返回供前端选择的 4 档难度（默认最高档为雀豪）。 */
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

/** 单模型 4 档共享同一份常驻 Gen 4.1 策略实例，避免重复加载权重。 */
export function policyMatchesProfile(policy: GameAIPolicy | null, _profile: AIProfileId): boolean {
  return Boolean(policy);
}

/** 按难度档位获取底层共享的 Gen 4.1 单模型策略实例。 */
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

/** 仅在开启深度思考时引入 4.1 收益候选。保留策略前二，并允许高收益打张或副露路线竞争第三位。 */
export function searchCandidates(view: PlayerView, pred: GameAIPrediction) {
  const guided = !!pred.actionQ && !view.legal_action_mask[ACTION_ID.hu] &&
    (view.turnPhase === 'discard' || view.turnPhase === 'react');
  const { candidates } = extractTopCandidates(view, pred.logits, pred.id, guided ? ACTION_COUNT : 3);
  if (!guided || candidates.length < 2) return candidates;
  const q = pred.actionQ!;
  const top = candidates.slice(0, 3);
  const routes = candidates.filter(c => c.id < 54 || (c.id >= 162 && c.id <= 165) || c.id === ACTION_ID.pass);
  if (!routes.some(c => c.id === top[0].id)) return top;
  const best = routes.reduce((a, b) => q[b.id] > q[a.id] ? b : a);
  if (top.length === 3 && q[best.id] > q[top[0].id] + 0.5 && !top.includes(best)) top[2] = best;
  return top.map(c => ({
    ...c, actionQ: q[c.id], danger: c.id < 54 ? pred.danger?.[c.id % 27] : undefined,
  }));
}

/** 对当前玩家视角生成单步「AI 一选 + Top-3 推荐 + 预期净分」，支持可选蒙特卡洛深度推演。 */
export async function buildAIAdvice(
  policy: GameAIPolicy,
  view: PlayerView,
  turnId: number,
  options: { deep?: boolean } = {},
): Promise<AIAdviceResult> {
  const [pred] = await policy.predict([view]);
  // 线上默认纯裸网直出，仅当显式设置 MAHJONG_ENABLE_MC=1 时允许开启深度 MC 推演
  const allowDeepMC = options.deep === true && process.env.MAHJONG_ENABLE_MC === '1';
  const candidates = allowDeepMC ? searchCandidates(view, pred) :
    extractTopCandidates(view, pred.logits, pred.id, 3).candidates;
  if (!allowDeepMC || candidates.length < 2) {
    return {
      turnId,
      turnPhase: view.turnPhase as AIAdviceResult['turnPhase'],
      seatIndex: view.seatIndex,
      modelName: policy.name,
      mode: 'fast',
      expectedValue: Number(pred.value.toFixed(2)),
      candidates,
    };
  }

  const table = policy.table ?? loadOrBuildSuitTable();
  const opponentPolicy = await loadFastSearchOpponentPolicy(table);
  const metaGate = evaluateGen51SearchGate(view, candidates, {
    searchGain: pred.searchGain,
    searchFlipProb: pred.searchFlipProb,
    thinkBudget: pred.thinkBudget,
    hasNeuralOpponent: Boolean(opponentPolicy),
  });
  const worlds = Math.max(16, metaGate?.worlds ?? 16);
  const maxBudgetMs = Math.max(opponentPolicy ? 1100 : 500, metaGate?.budgetMs ?? 0);
  const mc = await runMonteCarloSearch(policy, view, table, candidates, pred.value, {
    worlds,
    topK: 3,
    multiCircle: true,
    maxSteps: 16,
    maxBudgetMs,
    opponentPolicy: opponentPolicy ?? undefined,
    danger: pred.danger,
    handEstimate: pred.handEstimate,
    waitEstimate: pred.waitEstimate,
    actionQ: pred.actionQ,
    oppTenpai: pred.oppTenpai,
    oppThreat: pred.oppThreat,
    worldWeights: pred.worldWeights,
    worldQ: pred.worldQ,
    includeRadar: true,
  });
  if (!mc.used) {
    return {
      turnId,
      turnPhase: view.turnPhase as AIAdviceResult['turnPhase'],
      seatIndex: view.seatIndex,
      modelName: policy.name,
      mode: 'fast',
      simulations: 0,
      searchMs: mc.searchMs,
      expectedValue: Number(pred.value.toFixed(2)),
      candidates,
    };
  }

  const scored = candidates
    .map((c) => {
      const st = mc.stats.get(c.id);
      return {
        cand: {
          ...c,
          mcValue: st?.mcValue,
          mcDealInRate: st?.mcDealInRate,
          mcWinRate: st?.mcWinRate,
        },
        score: st ? st.combinedScore : c.logit,
      };
    })
    .sort((a, b) => b.score - a.score || a.cand.id - b.cand.id);

  const invT = 1 / ADVICE_TEMPERATURE;
  let maxScore = -Infinity;
  for (const item of scored) {
    if (item.score * invT > maxScore) maxScore = item.score * invT;
  }
  let sumExp = 0;
  const exps = scored.map((item) => {
    const e = Math.exp(item.score * invT - maxScore);
    sumExp += e;
    return e;
  });
  const reranked: AIActionCandidate[] = scored.map((item, idx) => ({
    ...item.cand,
    prob: sumExp > 0 ? Number((exps[idx] / sumExp).toFixed(4)) : item.cand.prob,
  }));

  return {
    turnId,
    turnPhase: view.turnPhase as AIAdviceResult['turnPhase'],
    seatIndex: view.seatIndex,
    modelName: policy.name,
    mode: 'mc',
    simulations: mc.simulations,
    searchMs: mc.searchMs,
    expectedValue: mc.expectedValue,
    candidates: reranked,
    radar: mc.radar ? { ...mc.radar, turnId, modelName: policy.name } : undefined,
  };
}

/** 房间 AI 决策入口：统一按 5 档纯神经网裸网直出（默认全局关闭在线 MC 搜索）。 */
export async function predictWithThinking(
  policy: GameAIPolicy,
  view: PlayerView,
  thinkingMode: boolean | 'auto' = false,
  existingPred?: GameAIPrediction,
  difficulty: AIProfileId = DEFAULT_AI_DIFFICULTY,
): Promise<GameAIPrediction> {
  const diffId: AIDifficultyId = normalizeAIProfile(difficulty);
  const table = policy.table ?? loadOrBuildSuitTable();
  const enableMC: boolean | 'auto' = process.env.MAHJONG_ENABLE_MC === '1' ? thinkingMode : false;
  const res = await decideWithDifficulty(policy, view, diffId, {
    enableMC,
    opponentPolicy: enableMC ? () => loadFastSearchOpponentPolicy(table) : undefined,
    existingPred,
    table,
    includeRadar: false,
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
}

/** 对整局真人玩家的全部关键决策做单次批量神经网络复盘检讨，统计一致率、恶手/疑问手及期望分曲线。 */
export async function analyzeRoundDecisions(
  policy: GameAIPolicy,
  samples: RecordedDecisionSample[],
): Promise<PaipuAIReview | null> {
  const freeSamples = samples.filter((s) => s.view.legalActions.length > 1);
  if (freeSamples.length === 0) return null;

  const preds = await policy.predict(freeSamples.map((s) => s.view));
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

    let rating: AIDecisionRating;
    if (playerActionId === top1.id) {
      rating = 'match';
      top1Matches++;
      top3Matches++;
    } else {
      if (candidates.some((c) => c.id === playerActionId)) top3Matches++;
      if (logitGap >= 3.2 && playerProb < 0.06) {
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
      qLoss: coach.qLoss,
      playerDanger: coach.playerDanger,
      top1Danger: coach.top1Danger,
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

/** 将 Node ONNX 策略包装为服务端 RoomManager 可注入的策略接口。 */
export function wrapNodePolicy(handle: NodePolicyHandle, name?: string): GameAIPolicy {
  const lower = handle.modelPath.toLowerCase();
  const isV6 = handle.info.featureVersion === 6;
  const isV5 = handle.info.featureVersion === 5;
  const isV4 = handle.info.featureVersion === 4;
  const isV3 = handle.info.featureVersion === 3;
  const isV2 = handle.info.featureVersion === 2;

  // 指定模型优先按架构/目录命名，支持 Gen 4.2 Hakugin、Gen 5.1 元认知、Gen 5.0 旗舰、Gen 4.1 与历史版本。
  let inferredName =
    name ??
    (handle.info.arch === 'gen42'
      ? 'v6-gen4.2-hakugin'
      : handle.info.arch === 'gen51'
        ? 'v5-gen5.1-metacog'
        : handle.info.arch === 'gen5'
          ? 'v5-gen5.0-flagship'
          : handle.info.arch === 'gen41'
            ? 'v4-gen4.1-ppo'
            : undefined);
  if (inferredName == null) {
    if (handle.info.arch === 'gen42' || lower.includes('gen42') || isV6) inferredName = 'v6-gen4.2-hakugin';
    else if (handle.info.arch === 'gen51' || lower.includes('gen51')) inferredName = 'v5-gen5.1-metacog';
    else if (handle.info.arch === 'gen5' || isV5) inferredName = 'v5-gen5.0-flagship';
    else if (handle.info.arch === 'gen41') inferredName = 'v4-gen4.1-ppo';
    else if (lower.includes('gen5')) inferredName = 'v5-gen5.0-flagship';
    else if (lower.includes('gen4')) inferredName = isV4 ? 'v4-gen4-ppo' : 'v3-gen4-ppo';
    else if (lower.includes('gen3.5')) inferredName = 'v3-gen3.5-ppo';
    else if (lower.includes('gen2.5')) inferredName = 'v4-gen2.5-distill';
    else if (lower.includes('gen2.4')) inferredName = 'v4-gen2.4-distill';
    else if (lower.includes('gen1.5')) inferredName = 'v4-gen1.5-distill';
    else if (lower.includes('gen3.4') || lower.includes('gen3.8')) inferredName = 'v3-gen3.4-ppo';
    else if (lower.includes('v2-gen3')) inferredName = 'v2-gen3-ppo';
    else if (isV4) inferredName = 'v4-ppo-onnx';
    else if (isV3) inferredName = 'v3-ppo-onnx';
    else if (isV2) inferredName = lower.includes('ppo') ? 'v2-ppo-onnx' : 'v2-sl-onnx';
    else inferredName = lower.includes('ppo') ? 'ppo-onnx' : 'gen1-onnx';
  }

  return {
    name: inferredName,
    modelPath: handle.modelPath,
    info: handle.info,
    table: handle.table,
    async predict(views: PlayerView[]) {
      const results = await handle.predict(views);
      return results;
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
      const handle = await loadNodePolicy(target, { threads: 2 });
      return wrapNodePolicy(handle);
    }
  }
  return null;
}
