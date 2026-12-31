import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, decodeAction, type Action } from '../engine/RuleAdapter.ts';
import {
  CHANNELS_V4,
  CHANNELS_V6,
  CHANNELS_V7,
  FEATURE_VERSION_V4,
  FEATURE_VERSION_V6,
  FEATURE_VERSION_V7,
  encodeBatch, type PlayerView,
} from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { is258 } from '../../shared/mahjongRules.ts';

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
  /** Gen 4.2 171 维动作期望收益估值（真实分数尺度）。 */
  actionQ?: Float32Array;
  /** Gen 4.2 27 种牌打出后放铳概率（0~1）。 */
  danger?: Float32Array;
  /** Gen 4.2 三家对手下一步出牌分布（3×27=81）。 */
  opponentDiscard?: Float32Array;
  /** Gen 4.2 副露计划分布（4×27=108）。 */
  meldPlan?: Float32Array;
  /** Gen 4.2 三家对手暗手持有概率估计（3×27=81，按相对座位 1/2/3 排列）。 */
  handEstimate?: Float32Array;
  /** Gen 4.2 三家对手听口概率估计（3×27=81，按相对座位 1/2/3 排列）。 */
  waitEstimate?: Float32Array;
  /** Gen 4.2 三家对手是否听牌概率（3，按相对座位 1/2/3 排列）。 */
  oppTenpai?: Float32Array;
  /** Gen 4.2 三家对手听牌最大番数威胁估计（3，归一化 /12）。 */
  oppThreat?: Float32Array;
}

/** 拒绝截断张量、错误批次和非有限预测，防止异常值被解释为有效决策。 */
function checked(tensor: Tensor | undefined, batch: number, width: number): Float32Array {
  if (!tensor || tensor.dims.length !== 2 || tensor.dims[0] !== batch || tensor.dims[1] !== width ||
      !(tensor.data instanceof Float32Array) || tensor.data.length !== batch * width ||
      !tensor.data.every(Number.isFinite)) throw new Error('模型输出维度或数值异常');
  return tensor.data;
}

/**
 * 为 V4 9 输出模型（Gen 4.1，无独立 opp_tenpai / opp_threat 头）从其原生的 wait_estimate / hand_estimate
 * 与公开副露/锁听状态推导校准后的三家听牌概率与大胡威胁度，实现完整 11 输出复盘与战术兼容。
 */
function deriveV4OppTenpaiAndThreat(
  views: PlayerView[],
  waitEstimate: Float32Array,
  handEstimate: Float32Array,
): { oppTenpai: Float32Array; oppThreat: Float32Array } {
  const batch = views.length;
  const oppTenpai = new Float32Array(batch * 3);
  const oppThreat = new Float32Array(batch * 3);

  for (let i = 0; i < batch; i++) {
    const view = views[i];
    for (let rel = 0; rel < 3; rel++) {
      const opp = view.players[(view.seatIndex + rel + 1) % 4];
      const wOff = i * 81 + rel * 27;
      const hOff = i * 81 + rel * 27;

      // 撤销训练期 pos_weight=8 偏置后做 27 牌 noisy-OR 聚合得到三家听牌概率
      let missProd = 1.0;
      for (let t = 0; t < 27; t++) {
        const p = Math.max(0, Math.min(1, waitEstimate[wOff + t]));
        const pCal = p / (p + 8 * (1 - p) + 1e-9);
        missProd *= 1 - pCal;
      }
      let tp = 1 - missProd;
      if (opp?.isKaiShaiLocked) tp = Math.max(tp, 0.98);
      else if (opp && opp.melds.length >= 4) tp = Math.max(tp, 0.85);
      tp = Math.max(0, Math.min(1, tp));
      oppTenpai[i * 3 + rel] = tp;

      // 结合明副露结构 + handEstimate 暗手花色/258 集中度推导大胡威胁 (0~1, 对应番型倍数 / 12)
      let dahuSignal = 0;
      if (opp) {
        if (opp.melds.length >= 3) dahuSignal = Math.max(dahuSignal, 0.85);
        const pub = opp.melds.filter((m) => m.type !== 'an_gang').flatMap((m) => m.tiles);
        if (pub.length >= 3) {
          const suits = new Set(pub.map((t) => Math.floor(t / 9)));
          if (suits.size === 1) dahuSignal = Math.max(dahuSignal, 0.85);
          if (pub.every(is258)) dahuSignal = Math.max(dahuSignal, 0.85);
        }
        if (opp.melds.length >= 2 && opp.melds.every((m) => m.type !== 'chi')) {
          dahuSignal = Math.max(dahuSignal, 0.7);
        }
        // handEstimate 暗手单花色集中度（门清清一色迹象）
        const suitMass = [0, 0, 0];
        let totalMass = 0;
        for (let t = 0; t < 27; t++) {
          const m = Math.max(0, handEstimate[hOff + t]);
          suitMass[Math.floor(t / 9)] += m;
          totalMass += m;
        }
        if (totalMass > 0.5 && Math.max(...suitMass) / totalMass >= 0.72) {
          dahuSignal = Math.max(dahuSignal, 0.75);
        }
      }
      const multScale = dahuSignal > 0 ? dahuSignal : opp?.isKaiShaiLocked ? 0.65 : 0.22;
      oppThreat[i * 3 + rel] = Math.max(0, Math.min(1, tp * multScale));
    }
  }
  return { oppTenpai, oppThreat };
}

/** 由宿主注入 ONNX Runtime，校验 Gen 4.1 (V4/108ch)、Gen 4.2 (V6/164ch) 或 Gen 6 ExIt (V7/176ch) 协议。 */
export async function loadPolicy<T extends Tensor>(
  runtime: Runtime<T>, bytes: Uint8Array, info: ModelInfo, table: SuitTable,
) {
  const validFeature =
    (info.featureVersion === FEATURE_VERSION_V4 && info.channels === CHANNELS_V4) ||
    (info.featureVersion === FEATURE_VERSION_V6 && info.channels === CHANNELS_V6) ||
    (info.featureVersion === FEATURE_VERSION_V7 && info.channels === CHANNELS_V7);
  if (info.smoke !== false || !validFeature || info.actionVersion !== ACTION_SPACE_VERSION ||
      info.tiles !== 27 || info.actionCount !== ACTION_COUNT || info.embeddingSize !== 128 ||
      Object.entries(ACTION_ID).some(([name, id]) => info.actionIds?.[name] !== id)) {
    throw new Error('模型版本或动作协议不兼容');
  }
  const featureVersion = info.featureVersion;
  const channels = info.channels;
  const data: Uint8Array<ArrayBuffer> =
    bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? (bytes as Uint8Array<ArrayBuffer>)
      : Uint8Array.from(bytes);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  const hex = Array.from(hash, b => b.toString(16).padStart(2, '0')).join('');
  if (hex !== info.sha256) throw new Error('模型摘要不一致');
  const session = await runtime.InferenceSession.create(data);

  return {
    /** 输入一次可包括多桌玩家。输出仅作建议，提交时由 RuleAdapter 再按当前座位校验。 */
    async predict(views: PlayerView[]): Promise<PolicyPrediction[]> {
      const { features, legal_action_mask, batch } = encodeBatch(views, table, featureVersion);
      const feeds: Record<string, T> = {
        features: new runtime.Tensor('float32', features, [batch, channels, 27]),
        legal_action_mask: new runtime.Tensor('float32', legal_action_mask, [batch, ACTION_COUNT]),
      };
      const outputs = await session.run(feeds);
      const logits = checked(outputs.logits, batch, ACTION_COUNT);
      const values = checked(outputs.value, batch, 1);
      const vectors = checked(outputs.embedding, batch, 128);
      const actionQ = checked(outputs.action_q, batch, ACTION_COUNT);
      const danger = checked(outputs.danger, batch, 27);
      const opponentDiscard = checked(outputs.opponent_discard, batch, 81);
      const meldPlan = checked(outputs.meld_plan, batch, 108);
      const handEstimate = checked(outputs.hand_estimate, batch, 81);
      const waitEstimate = checked(outputs.wait_estimate, batch, 81);
      let oppTenpai: Float32Array;
      let oppThreat: Float32Array;
      if (outputs.opp_tenpai && outputs.opp_threat) {
        oppTenpai = checked(outputs.opp_tenpai, batch, 3);
        oppThreat = checked(outputs.opp_threat, batch, 3);
      } else {
        const derived = deriveV4OppTenpaiAndThreat(views, waitEstimate, handEstimate);
        oppTenpai = derived.oppTenpai;
        oppThreat = derived.oppThreat;
      }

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
        results.push({
          id,
          action: decodeAction(view, id),
          value: values[i],
          embedding: batch === 1 ? vectors : vectors.slice(i * 128, (i + 1) * 128),
          logits: batch === 1 ? logits : logits.slice(offset, offset + ACTION_COUNT),
          actionQ: batch === 1 ? actionQ : actionQ.slice(offset, offset + ACTION_COUNT),
          danger: batch === 1 ? danger : danger.slice(i * 27, (i + 1) * 27),
          opponentDiscard: batch === 1 ? opponentDiscard : opponentDiscard.slice(i * 81, (i + 1) * 81),
          meldPlan: batch === 1 ? meldPlan : meldPlan.slice(i * 108, (i + 1) * 108),
          handEstimate: batch === 1 ? handEstimate : handEstimate.slice(i * 81, (i + 1) * 81),
          waitEstimate: batch === 1 ? waitEstimate : waitEstimate.slice(i * 81, (i + 1) * 81),
          oppTenpai: batch === 1 ? oppTenpai : oppTenpai.slice(i * 3, (i + 1) * 3),
          oppThreat: batch === 1 ? oppThreat : oppThreat.slice(i * 3, (i + 1) * 3),
        });
      }
      return results;
    },

    /** 对局服务切换模型或退出时释放运行时资源。 */
    async release() {
      await session.release();
    },
  };
}
