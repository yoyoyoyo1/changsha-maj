import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, decodeAction } from '../engine/RuleAdapter.ts';
import {
  CHANNELS, CHANNELS_V2, CHANNELS_V3, CHANNELS_V4,
  FEATURE_VERSION, FEATURE_VERSION_V2, FEATURE_VERSION_V3, FEATURE_VERSION_V4,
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
  sha256: string;
  featureVersion: number;
  actionVersion: number;
  actionIds: Record<string, number>;
  channels: number;
  tiles: number;
  actionCount: number;
  embeddingSize: number;
  smoke: boolean;
}

/** 拒绝截断张量、错误批次和非有限预测，防止异常值被解释为有效决策。 */
function checked(tensor: Tensor, batch: number, width: number) {
  if (!tensor || tensor.dims.length !== 2 || tensor.dims[0] !== batch || tensor.dims[1] !== width ||
      !(tensor.data instanceof Float32Array) || tensor.data.length !== batch * width ||
      !tensor.data.every(Number.isFinite)) throw new Error('模型输出维度或数值异常');
  return tensor.data;
}

/** 由宿主注入 ONNX Runtime，先校验文件摘要及接口版本（兼容 V1 64ch 与 V2 80ch）。冒烟权重不允许加载到对局。 */
export async function loadPolicy<T extends Tensor>(
  runtime: Runtime<T>, bytes: Uint8Array, info: ModelInfo, table: SuitTable,
) {
  const validFeature =
    (info.featureVersion === FEATURE_VERSION && info.channels === CHANNELS) ||
    (info.featureVersion === FEATURE_VERSION_V2 && info.channels === CHANNELS_V2) ||
    (info.featureVersion === FEATURE_VERSION_V3 && info.channels === CHANNELS_V3) ||
    (info.featureVersion === FEATURE_VERSION_V4 && info.channels === CHANNELS_V4);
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
    async predict(views: PlayerView[]) {
      const { features, legal_action_mask, batch } = encodeBatch(views, table, featureVersion);
      const outputs = await session.run({
        features: new runtime.Tensor('float32', features, [batch, channels, 27]),
        legal_action_mask: new runtime.Tensor('float32', legal_action_mask, [batch, ACTION_COUNT]),
      });
      const logits = checked(outputs.logits, batch, ACTION_COUNT);
      const values = checked(outputs.value, batch, 1);
      const vectors = checked(outputs.embedding, batch, 128);
      const results = [];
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
          id, action: decodeAction(view, id), value: values[i],
          embedding: vectors.slice(i * 128, (i + 1) * 128),
          logits: logits.slice(offset, offset + ACTION_COUNT),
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
