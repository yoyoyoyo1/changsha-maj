import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import type { PlayerView } from '../features/encoder.ts';
import { buildSuitTable, SuitTable, TABLE_BYTES } from '../lookup/suitTable.ts';
import { loadPolicy, type ModelInfo } from './onnx.ts';
import { createPureOnnxRuntime } from './pureOnnx.ts';

export type LoadedPolicy = Awaited<ReturnType<typeof loadPolicy>>;

export interface ExtendedModelInfo extends ModelInfo {
  manifestSHA256?: string;
  arch?: string;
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

/** 解析模型目录或 .onnx 路径，定位权重文件（支持 .part1 分片）及同目录 model.json。 */
export function resolveModelFiles(modelDirOrPath: string): { modelPath: string; infoPath: string } {
  const target = resolve(modelDirOrPath);
  if (target.endsWith('.onnx') || /\.onnx\.part1$/.test(target)) {
    return { modelPath: target, infoPath: join(dirname(target), 'model.json') };
  }
  const candidates = ['Model_PPO.onnx', 'Model_V2_SL.onnx', 'Model_Weak.onnx'];
  for (const name of candidates) {
    const file = join(target, name);
    if (existsSync(file)) {
      return { modelPath: file, infoPath: join(target, 'model.json') };
    }
    const part1 = join(target, `${name}.part1`);
    if (existsSync(part1)) {
      return { modelPath: part1, infoPath: join(target, 'model.json') };
    }
  }
  return { modelPath: join(target, 'Model_Weak.onnx'), infoPath: join(target, 'model.json') };
}

/** 读取单文件或按 `.part1`, `.part2` ... 顺序拼接分片 ONNX 权重。 */
function readModelBytes(modelPath: string): Uint8Array {
  if (!modelPath.endsWith('.part1')) {
    return new Uint8Array(readFileSync(modelPath));
  }
  const prefix = modelPath.slice(0, -'part1'.length);
  const chunks: Buffer[] = [];
  for (let i = 1; ; i++) {
    const partPath = `${prefix}part${i}`;
    if (!existsSync(partPath)) break;
    chunks.push(readFileSync(partPath));
  }
  return new Uint8Array(Buffer.concat(chunks));
}

/** 在 Node 宿主中加载已校验的 ONNX 策略模型（基于内置零依赖纯 TS CPU 推理引擎）。 */
export async function loadNodePolicy(
  modelDirOrPath: string,
  options: { table?: SuitTable; tablePath?: string; threads?: number } = {},
): Promise<NodePolicyHandle> {
  const { modelPath, infoPath } = resolveModelFiles(modelDirOrPath);
  if (!existsSync(modelPath)) throw new Error(`找不到 ONNX 模型文件: ${modelPath}`);
  if (!existsSync(infoPath)) throw new Error(`找不到模型描述文件: ${infoPath}`);

  const bytes = readModelBytes(modelPath);
  const info = JSON.parse(readFileSync(infoPath, 'utf8')) as ExtendedModelInfo;
  const table = options.table ?? loadOrBuildSuitTable(options.tablePath);

  const runtime = createPureOnnxRuntime();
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
