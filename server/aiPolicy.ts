import { existsSync } from 'node:fs';
import {
  ACTION_COUNT,
  ACTION_ID,
  decodeAction,
  type Action,
} from '../src/mahjong-core/engine/RuleAdapter.ts';
import type { PlayerView } from '../src/mahjong-core/features/encoder.ts';
import {
  runMonteCarloSearch,
  shouldTriggerMonteCarlo,
} from '../src/mahjong-core/ai/monteCarlo.ts';
import {
  loadNodePolicy,
  loadOrBuildSuitTable,
  resolveModelFiles,
  type ExtendedModelInfo,
  type NodePolicyHandle,
} from '../src/mahjong-core/inference/nodePolicy.ts';
import type { SuitTable } from '../src/mahjong-core/lookup/suitTable.ts';
import { AI_PROFILE_CATALOG } from '../src/shared/matchConfig.ts';
import { sortTiles, tileLabel } from '../src/shared/mahjongRules.ts';
import type {
  AIActionCandidate,
  AIAdviceResult,
  AIDecisionRating,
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

/** 各可选 AI 类别对应的模型目录映射。 */
const PROFILE_MODEL_DIRS: Record<Exclude<AIProfileId, 'auto'>, string> = {
  gen4: 'models/gen4',
  'gen3.5': 'models/gen3.5',
  'gen2.4': 'models/gen2.4',
  'gen1.5': 'models/gen1.5',
};

/** 根据开房列表的顺序查找默认模型，保证自动选择和大厅推荐一致。 */
const DEFAULT_MODEL_CANDIDATES = AI_PROFILE_CATALOG.flatMap(({ id }) =>
  id === 'auto' ? [] : [PROFILE_MODEL_DIRS[id]],
);
const ADVICE_TEMPERATURE = 1.6;

/** 模型权重与描述文件齐全时才允许选择。 */
function hasModelDirReady(dir: string): boolean {
  const { modelPath, infoPath } = resolveModelFiles(dir);
  return existsSync(modelPath) && existsSync(infoPath);
}

/** 扫描本地可用模型权重，返回供前端开房选择的 AI 类别清单及推荐默认档位。 */
export function listAIProfileOptions(): AIProfileOption[] {
  const mode = (process.env.MAHJONG_AI_MODE ?? 'onnx').trim().toLowerCase();
  const neuralEnabled = mode !== 'rule' && mode !== 'off' && mode !== 'disabled';
  let defaultAssigned = false;

  return AI_PROFILE_CATALOG.map((item) => {
    const available =
      neuralEnabled && hasModelDirReady(PROFILE_MODEL_DIRS[item.id as Exclude<AIProfileId, 'auto'>]);
    const isDefault = available && !defaultAssigned;
    if (isDefault) defaultAssigned = true;
    return {
      ...item,
      available,
      isDefault,
    };
  });
}

/** 判断已加载的策略是否对应指定 AI 类别（避免重复加载同一份 ONNX 权重）。 */
export function policyMatchesProfile(policy: GameAIPolicy | null, profile: AIProfileId): boolean {
  if (!policy) return false;
  if (profile === 'auto') return true;
  const lowerPath = (policy.modelPath ?? '').replace(/\\/g, '/').toLowerCase();
  const lowerName = policy.name.toLowerCase();
  return lowerPath.includes(`/${profile}/`) || lowerName.includes(profile);
}

/** 按房间指定的 AI 类别按需加载对应 ONNX 策略；缺失文件时返回 null。 */
export async function loadGamePolicyByProfile(profile: AIProfileId): Promise<GameAIPolicy | null> {
  if (profile === 'auto') return loadDefaultGamePolicy();
  const dir = PROFILE_MODEL_DIRS[profile];
  if (!dir || !hasModelDirReady(dir)) return null;
  const handle = await loadNodePolicy(dir, { threads: 2 });
  return wrapNodePolicy(handle);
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
  const candidates = options.deep ? searchCandidates(view, pred) :
    extractTopCandidates(view, pred.logits, pred.id, 3).candidates;
  if (!options.deep || candidates.length < 2) {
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
  const mc = await runMonteCarloSearch(policy, view, table, candidates, pred.value, {
    worlds: 8,
    topK: 3,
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

/** 房间 AI 决策入口：关闭思考模式或普通清晰巡目直接秒出，仅在关键分歧局面自动触发蒙特卡洛推演。 */
export async function predictWithThinking(
  policy: GameAIPolicy,
  view: PlayerView,
  thinkingMode: boolean,
  existingPred?: GameAIPrediction,
): Promise<GameAIPrediction> {
  const pred = existingPred ?? (await policy.predict([view]))[0];
  if (!thinkingMode || !pred.logits) return pred;
  const candidates = searchCandidates(view, pred);
  if (!shouldTriggerMonteCarlo(view, candidates)) return pred;
  const table = policy.table ?? loadOrBuildSuitTable();
  const mc = await runMonteCarloSearch(policy, view, table, candidates, pred.value, {
    worlds: 6,
    topK: 3,
  });
  if (!mc.used || !view.legal_action_mask[mc.bestId]) return pred;
  return {
    ...pred,
    id: mc.bestId,
    value: mc.expectedValue,
    action: decodeAction(view, mc.bestId),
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

    decisions.push({
      step: decisions.length + 1,
      turnPhase: phase,
      wallRemaining: view.wallRemaining,
      playerActionId,
      playerActionLabel: formatActionLabel(playerActionId, playerAction, offered),
      playerTile: 'tile' in playerAction ? playerAction.tile : offered,
      playerProb,
      top1,
      candidates,
      expectedValue,
      valueDelta,
      logitGap,
      rating,
    });
  }

  if (decisions.length === 0) return null;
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
    decisions,
  };
}

/** 将 Node ONNX 策略包装为服务端 RoomManager 可注入的策略接口。 */
export function wrapNodePolicy(handle: NodePolicyHandle, name?: string): GameAIPolicy {
  const lower = handle.modelPath.toLowerCase();
  const isV4 = handle.info.featureVersion === 4;
  const isV3 = handle.info.featureVersion === 3;
  const isV2 = handle.info.featureVersion === 2;

  // 指定模型优先按目录命名，手动加载的旧版 gen3.8 路径也使用新的实战名称。
  let inferredName = name ?? (handle.info.arch === 'gen41' ? 'v4-gen4.1-ppo' : undefined);
  if (inferredName == null) {
    if (handle.info.arch === 'gen41') inferredName = 'v4-gen4.1-ppo';
    else if (lower.includes('gen4')) inferredName = isV4 ? 'v4-gen4-ppo' : 'v3-gen4-ppo';
    else if (lower.includes('gen3.5')) inferredName = 'v3-gen3.5-ppo';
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
