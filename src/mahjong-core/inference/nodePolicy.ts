import { existsSync, readFileSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import type { PlayerView } from '../features/encoder.ts';
import { buildSuitTable, SuitTable, TABLE_BYTES } from '../lookup/suitTable.ts';
import { loadPolicy, type ModelInfo, type Runtime } from './onnx.ts';
import { createPureOnnxRuntime, PureOnnxTensor } from './pureOnnx.ts';

export type LoadedPolicy = Awaited<ReturnType<typeof loadPolicy>>;

export interface ExtendedModelInfo extends ModelInfo {
  manifestSHA256?: string;
  arch?: string;
  teacher?: string;
  epoch?: number;
  iter?: number;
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
const cachedSuitTables = new Map<string, SuitTable>();
const pendingSuitTables = new Map<string, Promise<SuitTable>>();

/** 优先从本地二进制缓存加载单色查表（按路径全局单例缓存，杜绝每次读牌雷达重复分配 88MB / 阻塞 1.6s）。 */
export function loadOrBuildSuitTable(tablePath = DEFAULT_TABLE_PATH): SuitTable {
  const full = resolve(tablePath);
  const existing = cachedSuitTables.get(full);
  if (existing) return existing;
  let table: SuitTable;
  if (existsSync(full) && statSync(full).size === TABLE_BYTES) {
    const buf = new SharedArrayBuffer(TABLE_BYTES);
    new Uint8Array(buf).set(readFileSync(full));
    table = new SuitTable(buf);
  } else {
    table = buildSuitTable();
  }
  cachedSuitTables.set(full, table);
  return table;
}

/** 异步在 worker_threads 中构建或加载 88MB 单色查表并零拷贝共享给主线程，彻底消除 2s+ 主线程事件循环冻结。 */
export async function loadOrBuildSuitTableAsync(
  tablePath = DEFAULT_TABLE_PATH,
  useWorker = true,
): Promise<SuitTable> {
  const full = resolve(tablePath);
  const existing = cachedSuitTables.get(full);
  if (existing) return existing;

  if (!useWorker) {
    return loadOrBuildSuitTable(tablePath);
  }

  let inflight = pendingSuitTables.get(full);
  if (!inflight) {
    inflight = new Promise<SuitTable>((resolveTable, rejectTable) => {
      let settled = false;
      const w = new Worker(new URL('./policyWorker.ts', import.meta.url));
      const finish = (err: Error | null, table?: SuitTable) => {
        if (settled) return;
        settled = true;
        void w.terminate().catch(() => {});
        if (err) rejectTable(err);
        else resolveTable(table!);
      };
      w.on('message', (msg: { type: string; buffer?: SharedArrayBuffer; message?: string }) => {
        if (msg.type === 'suitTableResult' && msg.buffer instanceof SharedArrayBuffer) {
          const table = new SuitTable(msg.buffer);
          cachedSuitTables.set(full, table);
          finish(null, table);
        } else if (msg.type === 'err') {
          finish(new Error(msg.message || 'SuitTable Worker 构建失败'));
        }
      });
      w.on('error', (err) => finish(err instanceof Error ? err : new Error(String(err))));
      w.on('exit', (code) => {
        if (!settled) finish(new Error(`SuitTable Worker 提前退出 (code=${code})`));
      });
      w.postMessage({ type: 'loadSuitTable', id: 1, tablePath: full });
    })
      .catch((err) => {
        console.warn('[nodePolicy] SuitTable Worker 构建失败，回退主线程构建:', err instanceof Error ? err.message : err);
        return loadOrBuildSuitTable(tablePath);
      })
      .finally(() => {
        pendingSuitTables.delete(full);
      });
    pendingSuitTables.set(full, inflight);
  }
  return inflight;
}

/** 解析模型目录或 .onnx 路径，定位 Gen 4.2 权重文件（支持 .part1 分片）及同目录 model.json。 */
export function resolveModelFiles(modelDirOrPath: string): { modelPath: string; infoPath: string } {
  const target = resolve(modelDirOrPath);
  if (target.endsWith('.onnx') || /\.onnx\.part1$/.test(target)) {
    return { modelPath: target, infoPath: join(dirname(target), 'model.json') };
  }
  const single = join(target, 'Model_PPO.onnx');
  if (existsSync(single)) {
    return { modelPath: single, infoPath: join(target, 'model.json') };
  }
  return { modelPath: join(target, 'Model_PPO.onnx.part1'), infoPath: join(target, 'model.json') };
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

/** 异步读取单文件或分片 ONNX 权重，避免启动预热阻塞主线程事件循环。 */
async function readModelBytesAsync(modelPath: string): Promise<Uint8Array> {
  if (!modelPath.endsWith('.part1')) {
    const buf = await readFile(modelPath);
    return new Uint8Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  }
  const prefix = modelPath.slice(0, -'part1'.length);
  const partPaths: string[] = [];
  for (let i = 1; ; i++) {
    const partPath = `${prefix}part${i}`;
    if (!existsSync(partPath)) break;
    partPaths.push(partPath);
  }
  const chunks = await Promise.all(partPaths.map((p) => readFile(p)));
  const totalLen = chunks.reduce((sum, c) => sum + c.byteLength, 0);
  const out = new Uint8Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

/**
 * 将纯 TS/Wasm ONNX 推理卸载到独立 worker_threads，确保 AI 思考（20~70ms）完全不阻塞主线程 WS/HTTP 事件循环。
 * 空闲时自动 unref 防止挂住脚本/测试进程，请求期间自动 ref；运行期若 Worker 异常退出可按需拉起或降级主线程。
 */
export function createWorkerPureOnnxRuntime(reloadBytes?: () => Uint8Array): Runtime<PureOnnxTensor> {
  return {
    Tensor: PureOnnxTensor,
    InferenceSession: {
      async create(bytes: Uint8Array) {
        let released = false;
        let fallbackSession: Awaited<ReturnType<ReturnType<typeof createPureOnnxRuntime>['InferenceSession']['create']>> | null = null;
        let respawnPromise: Promise<void> | null = null;

        let worker: Worker | null = null;
        let nextId = 1;
        let workerAlive = false;
        const pending = new Map<number, { resolve: (val: unknown) => void; reject: (err: Error) => void }>();

        const settleAll = (err: Error) => {
          for (const entry of pending.values()) entry.reject(err);
          pending.clear();
        };

        const sendToWorker = <T>(
          w: Worker,
          payload: Record<string, unknown>,
          transferList?: readonly ArrayBuffer[],
        ): Promise<T> => {
          const id = nextId++;
          w.ref();
          return new Promise<T>((resolve, reject) => {
            pending.set(id, { resolve: resolve as (val: unknown) => void, reject });
            try {
              if (transferList && transferList.length > 0) {
                w.postMessage({ ...payload, id }, transferList);
              } else {
                w.postMessage({ ...payload, id });
              }
            } catch (err) {
              pending.delete(id);
              if (pending.size === 0 && workerAlive) w.unref();
              reject(err instanceof Error ? err : new Error(String(err)));
            }
          });
        };

        const spawnWorker = async (modelBytes: Uint8Array): Promise<void> => {
          const w = new Worker(new URL('./policyWorker.ts', import.meta.url));
          worker = w;
          workerAlive = true;

          w.on('message', (msg: { type: string; id: number; outputs?: Array<{ name: string; data: Float32Array; dims: number[] }>; message?: string }) => {
            const entry = pending.get(msg.id);
            if (!entry) return;
            pending.delete(msg.id);
            if (pending.size === 0 && workerAlive && worker === w) w.unref();
            if (msg.type === 'err') {
              entry.reject(new Error(msg.message || 'ONNX Worker 推理异常'));
            } else if (msg.type === 'runResult') {
              const out: Record<string, PureOnnxTensor> = {};
              for (const o of msg.outputs ?? []) {
                out[o.name] = new PureOnnxTensor('float32', o.data, o.dims);
              }
              entry.resolve(out);
            } else {
              entry.resolve(undefined);
            }
          });
          w.on('error', (err) => {
            if (worker !== w) return;
            workerAlive = false;
            settleAll(err instanceof Error ? err : new Error(String(err)));
          });
          w.on('exit', (code) => {
            if (worker !== w) return;
            workerAlive = false;
            worker = null;
            if (pending.size > 0) settleAll(new Error(`ONNX Worker 提前退出 (code=${code})`));
          });

          try {
            const canTransfer =
              modelBytes.buffer instanceof ArrayBuffer &&
              modelBytes.byteOffset === 0 &&
              modelBytes.byteLength === modelBytes.buffer.byteLength;
            await sendToWorker<void>(
              w,
              { type: 'init', bytes: modelBytes },
              canTransfer ? [modelBytes.buffer] : undefined,
            );
          } catch (err) {
            workerAlive = false;
            if (worker === w) worker = null;
            await w.terminate().catch(() => {});
            throw err;
          }
        };

        const ensureReady = async (): Promise<void> => {
          if (released) throw new Error('ONNX Worker 已释放');
          if (fallbackSession || (worker && workerAlive)) return;
          if (!reloadBytes) throw new Error('ONNX Worker 已异常退出');
          if (!respawnPromise) {
            respawnPromise = (async () => {
              const freshBytes = reloadBytes();
              try {
                await spawnWorker(freshBytes);
              } catch (err) {
                console.warn('[nodePolicy] ONNX Worker 重建失败，降级进程内纯 TS 推理:', err instanceof Error ? err.message : err);
                fallbackSession = await createPureOnnxRuntime().InferenceSession.create(freshBytes);
              }
            })().finally(() => {
              respawnPromise = null;
            });
          }
          await respawnPromise;
        };

        await spawnWorker(bytes);

        return {
          async run(feeds: Record<string, PureOnnxTensor>) {
            await ensureReady();
            if (fallbackSession) return fallbackSession.run(feeds);
            const activeWorker = worker;
            if (!activeWorker || !workerAlive) throw new Error('ONNX Worker 不可用');
            const feedList = Object.entries(feeds).map(([name, t]) => ({
              name,
              data: t.data,
              dims: t.dims,
            }));
            return sendToWorker<Record<string, PureOnnxTensor>>(activeWorker, { type: 'run', feeds: feedList });
          },
          async release() {
            if (released) return;
            released = true;
            if (fallbackSession) {
              await fallbackSession.release();
              fallbackSession = null;
            }
            const activeWorker = worker;
            if (activeWorker) {
              if (workerAlive) {
                try {
                  await sendToWorker<void>(activeWorker, { type: 'release' });
                } catch {
                  // ignore release errors if worker already shutting down
                }
              }
              workerAlive = false;
              worker = null;
              await activeWorker.terminate().catch(() => {});
            }
          },
        };
      },
    },
  };
}

/** 在 Node 宿主中加载已校验的 ONNX 策略模型（默认通过 worker_threads 异步推理，异常时自动回退主线程纯 TS 引擎）。 */
export async function loadNodePolicy(
  modelDirOrPath: string,
  options: { table?: SuitTable; tablePath?: string; worker?: boolean } = {},
): Promise<NodePolicyHandle> {
  const { modelPath, infoPath } = resolveModelFiles(modelDirOrPath);
  if (!existsSync(modelPath)) throw new Error(`找不到 ONNX 模型文件: ${modelPath}`);
  if (!existsSync(infoPath)) throw new Error(`找不到模型描述文件: ${infoPath}`);

  const useWorker = options.worker ?? process.env.PURE_ONNX_IN_PROCESS !== '1';
  const [bytes, infoRaw, table] = await Promise.all([
    readModelBytesAsync(modelPath),
    readFile(infoPath, 'utf8'),
    options.table ? Promise.resolve(options.table) : loadOrBuildSuitTableAsync(options.tablePath, useWorker),
  ]);
  const info = JSON.parse(infoRaw) as ExtendedModelInfo;
  let policy: LoadedPolicy;
  if (useWorker) {
    try {
      policy = await loadPolicy(
        createWorkerPureOnnxRuntime(() => readModelBytes(modelPath)),
        bytes,
        info,
        table,
      );
    } catch (err) {
      console.warn('[nodePolicy] worker_threads 初始化失败，自动回退进程内纯 TS 推理:', err instanceof Error ? err.message : err);
      const fallbackBytes = bytes.byteLength > 0 ? bytes : readModelBytes(modelPath);
      policy = await loadPolicy(createPureOnnxRuntime(), fallbackBytes, info, table);
    }
  } else {
    policy = await loadPolicy(createPureOnnxRuntime(), bytes, info, table);
  }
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
