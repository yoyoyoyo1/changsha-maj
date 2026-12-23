import { existsSync } from 'node:fs';
import type { Action } from '../src/mahjong-core/engine/RuleAdapter.ts';
import type { PlayerView } from '../src/mahjong-core/features/encoder.ts';
import {
  loadNodePolicy,
  resolveModelFiles,
  type ExtendedModelInfo,
  type NodePolicyHandle,
} from '../src/mahjong-core/inference/nodePolicy.ts';
import type { SuitTable } from '../src/mahjong-core/lookup/suitTable.ts';

export interface GameAIPrediction {
  id: number;
  action: Action;
  value: number;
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

const DEFAULT_MODEL_DIR = 'models/gen1';

/** 将 Node ONNX 策略包装为服务端 RoomManager 可注入的策略接口。 */
export function wrapNodePolicy(handle: NodePolicyHandle, name?: string): GameAIPolicy {
  const inferredName =
    name ?? (handle.modelPath.toLowerCase().includes('ppo') ? 'ppo-onnx' : 'gen1-onnx');
  return {
    name: inferredName,
    modelPath: handle.modelPath,
    info: handle.info,
    table: handle.table,
    async predict(views: PlayerView[]) {
      const results = await handle.predict(views);
      return results.map((r) => ({ id: r.id, action: r.action, value: r.value }));
    },
    release: () => handle.release(),
  };
}

/** 按环境变量与本地权重文件自动加载默认 ONNX AI；显式设为 rule 或无权重时返回 null 回退规则 AI。 */
export async function loadDefaultGamePolicy(): Promise<GameAIPolicy | null> {
  const mode = (process.env.MAHJONG_AI_MODE ?? 'onnx').trim().toLowerCase();
  if (mode === 'rule' || mode === 'off' || mode === 'disabled') {
    return null;
  }

  const target = (process.env.MAHJONG_AI_MODEL ?? DEFAULT_MODEL_DIR).trim() || DEFAULT_MODEL_DIR;
  const { modelPath, infoPath } = resolveModelFiles(target);
  if (!existsSync(modelPath) || !existsSync(infoPath)) {
    return null;
  }

  const handle = await loadNodePolicy(target, { threads: 2 });
  return wrapNodePolicy(handle);
}
