import { existsSync, mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join } from 'node:path';
import { isMainThread, Worker, workerData } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';
import { simulate } from './simulate.ts';
import { total, batch, directory } from './replay.ts';

const limit = Number(process.env.PAIPU_WORKERS ?? 8);
if (!Number.isSafeInteger(limit) || limit < 1) throw new Error('PAIPU_WORKERS 须为正整数');
const workers = Math.min(limit, Math.max(1, availableParallelism() - 2), Math.ceil(total / batch));

/** 每个工作线程只处理自己的分片，全部生成和压缩成功后再原子改名。 */
function runPart(worker: number) {
  for (let start = 1 + worker * batch; start <= total; start += workers * batch) {
    const file = join(directory, String(start).padStart(7, '0') + '.jsonl.gz');
    if (existsSync(file)) continue;

    const lines: string[] = [];
    const end = Math.min(total, start + batch - 1);
    for (let id = start; id <= end; id++) lines.push(JSON.stringify(simulate(id)));
    const data = gzipSync(lines.join('\n') + '\n', { level: 3 });
    writeFileSync(file + '.partial', data);
    renameSync(file + '.partial', file);
    console.log('已保存', start, '至', end, data.length, '字节');
  }
}

if (isMainThread) {
  mkdirSync(directory, { recursive: true });
  console.log('启动', workers, '个线程，共', Math.ceil(total / batch), '批');
  for (let worker = 0; worker < workers; worker++) {
    new Worker(new URL(import.meta.url), { workerData: worker });
  }
} else {
  runPart(workerData);
}
