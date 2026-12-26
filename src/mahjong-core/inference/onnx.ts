import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, decodeAction, type Action } from '../engine/RuleAdapter.ts';
import {
  CHANNELS, CHANNELS_V2, CHANNELS_V3, CHANNELS_V4, CHANNELS_V5, CHANNELS_V6,
  FEATURE_VERSION, FEATURE_VERSION_V2, FEATURE_VERSION_V3, FEATURE_VERSION_V4, FEATURE_VERSION_V5, FEATURE_VERSION_V6,
  SEQ_DIM_V5, SEQ_LEN_V5,
  encodeBatch, type PlayerView,
} from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

type Tensor = { data: unknown; dims: readonly number[] };
type Session<T> = { run(feeds: Record<string, T>): Promise<Record<string, Tensor>>; release(): Promise<void> };
export type Runtime<T extends Tensor> = {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => T;
  InferenceSession: { create(bytes: Uint8Array): Promise<Session<T>> };
};
export interface ModelInfo {
  arch?: string;
  sha256: string;
  featureVersion: number;
  actionVersion: number;
  actionIds: Record<string, number>;
  channels: number;
  tiles: number;
  actionCount: number;
  embeddingSize: number;
  smoke: boolean;
  outputs?: string[];
}

export interface PolicyPrediction {
  id: number;
  action: Action;
  value: number;
  embedding: Float32Array;
  logits: Float32Array;
  /** Gen 4.1 171 维动作期望收益估值（真实分数尺度）。 */
  actionQ?: Float32Array;
  /** Gen 4.1 27 种牌打出后放铳概率（0~1）。 */
  danger?: Float32Array;
  /** Gen 4.1 三家对手下一步出牌分布（3×27=81）。 */
  opponentDiscard?: Float32Array;
  /** Gen 4.1 副露计划分布（4×27=108）。 */
  meldPlan?: Float32Array;
  /** Gen 4.1 三家对手暗手张数/持有概率估计（3×27=81，按相对座位 1/2/3 排列）。 */
  handEstimate?: Float32Array;
  /** Gen 4.1 / 5.0 三家对手听口概率估计（3×27=81，按相对座位 1/2/3 排列）。 */
  waitEstimate?: Float32Array;
  /** Gen 5.0 三家对手是否听牌概率（3，按相对座位 1/2/3 排列）。 */
  oppTenpai?: Float32Array;
  /** Gen 5.0 三家对手听牌最大番数威胁估计（3，归一化 /12）。 */
  oppThreat?: Float32Array;
  /** Gen 5.0 K=4 语义原型隐世界权重（顺风无听 / 单家听牌 / 大胡警戒 / CVaR 下尾）。 */
  worldWeights?: Float32Array;
  /** Gen 5.0 / 5.1 K=4 语义原型隐世界动作估值（4×171=684）。 */
  worldQ?: Float32Array;
  /** Gen 5.1 元认知预测：此刻开在线搜索相对直觉的期望净分增益（可正可负，单位：分）。 */
  searchGain?: number;
  /** Gen 5.1 元认知预测：开在线搜索后改变首选动作的概率（0~1）。 */
  searchFlipProb?: number;
  /** Gen 5.1 元认知预测：推荐动态思考/搜索预算比例（0~1，映射世界数与猫猫长考节奏）。 */
  thinkBudget?: number;
}

/** 拒绝截断张量、错误批次和非有限预测，防止异常值被解释为有效决策。 */
function checked(tensor: Tensor | undefined, batch: number, width: number): Float32Array {
  if (!tensor || tensor.dims.length !== 2 || tensor.dims[0] !== batch || tensor.dims[1] !== width ||
      !(tensor.data instanceof Float32Array) || tensor.data.length !== batch * width ||
      !tensor.data.every(Number.isFinite)) throw new Error('模型输出维度或数值异常');
  return tensor.data;
}

/** 对 Gen 4.1 辅助输出做存在即强校验，旧版 3 输出模型自动返回 null。 */
function checkedOptional(tensor: Tensor | undefined, batch: number, width: number): Float32Array | null {
  if (!tensor) return null;
  return checked(tensor, batch, width);
}

/** 由宿主注入 ONNX Runtime，先校验文件摘要及接口版本（兼容 V1~V4 及 Gen 4.1 九输出）。冒烟权重不允许加载到对局。 */
export async function loadPolicy<T extends Tensor>(
  runtime: Runtime<T>, bytes: Uint8Array, info: ModelInfo, table: SuitTable,
) {
  const validFeature =
    (info.featureVersion === FEATURE_VERSION && info.channels === CHANNELS) ||
    (info.featureVersion === FEATURE_VERSION_V2 && info.channels === CHANNELS_V2) ||
    (info.featureVersion === FEATURE_VERSION_V3 && info.channels === CHANNELS_V3) ||
    (info.featureVersion === FEATURE_VERSION_V4 && info.channels === CHANNELS_V4) ||
    (info.featureVersion === FEATURE_VERSION_V5 && info.channels === CHANNELS_V5) ||
    (info.featureVersion === FEATURE_VERSION_V6 && info.channels === CHANNELS_V6);
  if (info.smoke !== false || !validFeature || info.actionVersion !== ACTION_SPACE_VERSION ||
      info.tiles !== 27 || info.actionCount !== ACTION_COUNT || info.embeddingSize !== 128 ||
      Object.entries(ACTION_ID).some(([name, id]) => info.actionIds?.[name] !== id)) {
    throw new Error('模型版本或动作协议不兼容');
  }
  const featureVersion = info.featureVersion;
  const channels = info.channels;
  const data = Uint8Array.from(bytes);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  const hex = Array.from(hash, b => b.toString(16).padStart(2, '0')).join('');
  if (hex !== info.sha256) throw new Error('模型摘要不一致');
  const session = await runtime.InferenceSession.create(data);

  return {
    /** 输入一次可包括多桌玩家。输出仅作建议，提交时由 RuleAdapter 再按当前座位校验。 */
    async predict(views: PlayerView[]): Promise<PolicyPrediction[]> {
      const { features, legal_action_mask, events, batch } = encodeBatch(views, table, featureVersion);
      const feeds: Record<string, T> = {
        features: new runtime.Tensor('float32', features, [batch, channels, 27]),
        legal_action_mask: new runtime.Tensor('float32', legal_action_mask, [batch, ACTION_COUNT]),
      };
      if (featureVersion === FEATURE_VERSION_V5 && events) {
        feeds.events = new runtime.Tensor('float32', events, [batch, SEQ_LEN_V5, SEQ_DIM_V5]);
      }
      const outputs = await session.run(feeds);
      const logits = checked(outputs.logits, batch, ACTION_COUNT);
      const values = checked(outputs.value, batch, 1);
      const vectors = checked(outputs.embedding, batch, 128);
      // Gen 4.1 / Gen 4.2 / Gen 5.0 / Gen 5.1 要求完整辅助头；旧版模型按存在即强校验。
      const isGen42 = info.arch === 'gen42';
      const isGen51 = info.arch === 'gen51';
      const isGen5 = info.arch === 'gen5' || isGen51;
      const checkAux = (info.arch === 'gen41' || isGen42 || isGen5) ? checked : checkedOptional;
      const checkTenpai = (isGen42 || isGen5) ? checked : checkedOptional;
      const checkWorlds = isGen5 ? checked : checkedOptional;
      const checkGen51 = isGen51 ? checked : checkedOptional;
      const actionQ = checkAux(outputs.action_q, batch, ACTION_COUNT);
      const danger = checkAux(outputs.danger, batch, 27);
      const opponentDiscard = checkAux(outputs.opponent_discard, batch, 81);
      const meldPlan = checkAux(outputs.meld_plan, batch, 108);
      const handEstimate = checkAux(outputs.hand_estimate, batch, 81);
      const waitEstimate = checkAux(outputs.wait_estimate, batch, 81);
      const oppTenpai = checkTenpai(outputs.opp_tenpai, batch, 3);
      const oppThreat = checkTenpai(outputs.opp_threat, batch, 3);
      const worldWeights = checkWorlds(outputs.world_weights, batch, 4);
      const worldQ = checkWorlds(outputs.world_q, batch, 684);
      const searchGain = checkGen51(outputs.search_gain, batch, 1);
      const searchFlipProb = checkGen51(outputs.search_flip_prob, batch, 1);
      const thinkBudget = checkGen51(outputs.think_budget, batch, 1);

      const results: PolicyPrediction[] = [];
      for (let i = 0; i < batch; i++) {
        const view = views[i];
        const offset = i * ACTION_COUNT;
        let id = -1;
        // 独立使用规则掩码再过滤一次，分数相同按较小编号选择。
        for (let j = 0; j < ACTION_COUNT; j++) {
          if (legal_action_mask[offset + j] && view.legal_action_mask[j] &&
              (id < 0 || logits[offset + j] > logits[offset + id])) id = j;
        }
        const entry: PolicyPrediction = {
          id,
          action: decodeAction(view, id),
          value: values[i],
          embedding: vectors.slice(i * 128, (i + 1) * 128),
          logits: logits.slice(offset, offset + ACTION_COUNT),
        };
        if (actionQ) entry.actionQ = actionQ.slice(offset, offset + ACTION_COUNT);
        if (danger) entry.danger = danger.slice(i * 27, (i + 1) * 27);
        if (opponentDiscard) entry.opponentDiscard = opponentDiscard.slice(i * 81, (i + 1) * 81);
        if (meldPlan) entry.meldPlan = meldPlan.slice(i * 108, (i + 1) * 108);
        if (handEstimate) entry.handEstimate = handEstimate.slice(i * 81, (i + 1) * 81);
        if (waitEstimate) entry.waitEstimate = waitEstimate.slice(i * 81, (i + 1) * 81);
        if (oppTenpai) entry.oppTenpai = oppTenpai.slice(i * 3, (i + 1) * 3);
        if (oppThreat) entry.oppThreat = oppThreat.slice(i * 3, (i + 1) * 3);
        if (worldWeights) entry.worldWeights = worldWeights.slice(i * 4, (i + 1) * 4);
        if (worldQ) entry.worldQ = worldQ.slice(i * 684, (i + 1) * 684);
        if (searchGain) entry.searchGain = searchGain[i];
        if (searchFlipProb) entry.searchFlipProb = searchFlipProb[i];
        if (thinkBudget) entry.thinkBudget = thinkBudget[i];
        results.push(entry);
      }
      return results;
    },

    /** 对局服务切换模型或退出时释放运行时资源。 */
    async release() {
      await session.release();
    },
  };
}
