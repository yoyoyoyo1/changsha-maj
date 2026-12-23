import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import type { PlayerView } from '../features/encoder.ts';
import { buildSuitTable, SuitTable, TABLE_BYTES } from '../lookup/suitTable.ts';
import { loadPolicy, type ModelInfo, type Runtime } from './onnx.ts';

export type LoadedPolicy = Awaited<ReturnType<typeof loadPolicy>>;

export interface ExtendedModelInfo extends ModelInfo {
  manifestSHA256?: string;
  teacher?: string;
  epoch?: number;
  valid?: Record<string, unknown>;
}

export interface NodePolicyHandle {
  modelPath: string;
  infoPath: string;
  info: ExtendedModelInfo;
  table: SuitTable;
  policy: LoadedPolicy;
  predict: LoadedPolicy['predict'];
  release: LoadedPolicy['release'];
}

const DEFAULT_TABLE_PATH = 'build/nanikiru/tables/suit-v1.bin';

/** 优先从本地二进制缓存加载单色查表，不存在或长度不符时自动内存重建。 */
export function loadOrBuildSuitTable(tablePath = DEFAULT_TABLE_PATH): SuitTable {
  const full = resolve(tablePath);
  if (existsSync(full) && statSync(full).size === TABLE_BYTES) {
    const buf = new SharedArrayBuffer(TABLE_BYTES);
    new Uint8Array(buf).set(readFileSync(full));
    return new SuitTable(buf);
  }
  return buildSuitTable();
}

/** 解析模型目录或 .onnx 路径，定位权重文件及同目录 model.json。 */
export function resolveModelFiles(modelDirOrPath: string): { modelPath: string; infoPath: string } {
  const target = resolve(modelDirOrPath);
  if (target.endsWith('.onnx')) {
    return { modelPath: target, infoPath: join(dirname(target), 'model.json') };
  }
  const candidates = ['Model_PPO.onnx', 'Model_Weak.onnx'];
  for (const name of candidates) {
    const file = join(target, name);
    if (existsSync(file)) {
      return { modelPath: file, infoPath: join(target, 'model.json') };
    }
  }
  return { modelPath: join(target, 'Model_Weak.onnx'), infoPath: join(target, 'model.json') };
}

/** 在 Node 宿主中加载已校验的 ONNX 策略模型（基于 onnxruntime-node CPU）。 */
export async function loadNodePolicy(
  modelDirOrPath: string,
  options: { table?: SuitTable; tablePath?: string; threads?: number } = {},
): Promise<NodePolicyHandle> {
  const { modelPath, infoPath } = resolveModelFiles(modelDirOrPath);
  if (!existsSync(modelPath)) throw new Error(`找不到 ONNX 模型文件: ${modelPath}`);
  if (!existsSync(infoPath)) throw new Error(`找不到模型描述文件: ${infoPath}`);

  const bytes = new Uint8Array(readFileSync(modelPath));
  const info = JSON.parse(readFileSync(infoPath, 'utf8')) as ExtendedModelInfo;
  const table = options.table ?? loadOrBuildSuitTable(options.tablePath);

  const ort = await import('onnxruntime-node');
  type OrtTensor = InstanceType<typeof ort.Tensor>;
  const sessionOptions = options.threads
    ? { intraOpNumThreads: options.threads, interOpNumThreads: 1 }
    : undefined;

  const runtime: Runtime<OrtTensor> = {
    Tensor: ort.Tensor as unknown as Runtime<OrtTensor>['Tensor'],
    InferenceSession: {
      async create(data: Uint8Array) {
        const session = await ort.InferenceSession.create(data, sessionOptions);
        return {
          async run(feeds: Record<string, OrtTensor>) {
            return (await session.run(feeds)) as unknown as Record<string, { data: unknown; dims: readonly number[] }>;
          },
          async release() {
            await session.release();
          },
        };
      },
    },
  };

  const policy = await loadPolicy(runtime, bytes, info, table);
  return {
    modelPath,
    infoPath,
    info,
    table,
    policy,
    predict: (views: PlayerView[]) => policy.predict(views),
    release: () => policy.release(),
  };
}
