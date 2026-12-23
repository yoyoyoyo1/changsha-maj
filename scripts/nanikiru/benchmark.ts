import { availableParallelism, cpus } from 'node:os';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { strict as assert } from 'node:assert';
import { ACTION_COUNT, ACTION_SPACE_VERSION, decodeAction, RuleAdapter } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState } from '../../src/mahjong-core/engine/state.ts';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import { buildSuitTable, SuitTable, TABLE_BYTES, verifySuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';
import { installSuitCosts } from '../../src/shared/handDistance.ts';

const root = 'build/nanikiru/benchmark';
const chunkSize = 500;
const firstSeed = 20261223;
const version = 'm13-gen0-v1';

interface Options {
  games: number;
  workers: number;
  firstSeed: number;
  chunkSize: number;
  version: string;
  actionSpace: number;
}

interface Job {
  buffer: SharedArrayBuffer;
  options: Options;
  worker: number;
  next: number;
}

/** 只保留定长动作分布与结算统计，局面和牌墙在单局结束后复用或释放。 */
function emptyStats() {
  return {
    games: 0, steps: 0, forced: 0, kamo: 0, wins: 0, multiWins: 0, maxSteps: 0, checksum: 0,
    outcomes: {} as Record<string, number>, actions: Array<number>(ACTION_COUNT).fill(0),
  };
}
type Stats = ReturnType<typeof emptyStats>;

/** 每个线程独占一条等间隔的种子分片序列，分片内部逐局重新初始化。 */
function runWorker(job: Job) {
  const { options, worker, buffer } = job;
  const table = new SuitTable(buffer);
  installSuitCosts(table.costs);
  const game = new RuleAdapter(0, {}, table);
  const stride = options.workers * chunkSize;
  for (let offset = job.next; offset < options.games; offset += stride) {
    const stats = emptyStats();
    for (let i = offset; i < Math.min(offset + chunkSize, options.games); i++) {
      const seed = options.firstSeed + i;
      const kamoMode = i % 8 < 4;
      game.reset(seed, { dealerSeat: i % 4, kamoMode, birdCount: 4 });
      let steps = 0, trace = seed;
      while (!game.isTerminal()) {
        if (++steps > 256) throw new Error('决策数越界，种子 ' + seed);
        const seat = game.getDecisionSeat();
        const view = game.getPublicState(seat);
        const id = chooseGen0(view, table, (seed + seat) % 5);
        // 从公开视角生成策略编号，再由内核按当前座位重新验证动作。
        game.step(decodeAction(view, id));
        stats.actions[id]++;
        if (view.legalActions.length === 1) stats.forced++;
        trace = Math.imul(trace ^ (seat * ACTION_COUNT + id), 16777619) >>> 0;
      }
      const final = game.getOracleState();
      auditState(final);
      const result = final.result!;
      if (result.scoreDeltas.reduce((sum, n) => sum + n, 0) !== 0) throw new Error('分数异常，种子 ' + seed);
      for (const delta of result.scoreDeltas) trace = Math.imul(trace ^ delta, 16777619) >>> 0;
      stats.checksum = (stats.checksum + trace) >>> 0;
      stats.games++;
      stats.steps += steps;
      stats.maxSteps = Math.max(stats.maxSteps, steps);
      stats.kamo += Number(kamoMode);
      stats.wins += result.wins.length;
      stats.multiWins += Number(result.wins.length > 1);
      stats.outcomes[result.winSource] = (stats.outcomes[result.winSource] ?? 0) + 1;
    }
    parentPort!.postMessage({ worker, offset, stats });
  }
}

/** 所有计数均可交换合并，任务调度顺序不参与随机数或决策。 */
function merge(to: Stats, part: Stats) {
  for (const key of ['games', 'steps', 'forced', 'kamo', 'wins', 'multiWins'] as const) to[key] += part[key];
  to.maxSteps = Math.max(to.maxSteps, part.maxSteps);
  to.checksum = (to.checksum + part.checksum) >>> 0;
  for (const [key, n] of Object.entries(part.outcomes)) to.outcomes[key] = (to.outcomes[key] ?? 0) + n;
  for (let i = 0; i < ACTION_COUNT; i++) to.actions[i] += part.actions[i];
}

/** 单文件原子替换。中断后每条线程序列从上次提交的分片末尾恢复。 */
function writeReport(file: string, value: unknown) {
  writeFileSync(file + '.tmp', JSON.stringify(value, null, 2) + '\n');
  renameSync(file + '.tmp', file);
}

/** 计时包括工作线程启动、公开观测、Gen 0 决策、规则推进和逐局校验，不含一次性建表。 */
async function benchmark(games: number, workers: number, buffer: SharedArrayBuffer, resume: boolean) {
  const options: Options = { games, workers, firstSeed, chunkSize, version, actionSpace: ACTION_SPACE_VERSION };
  const file = root + '/' + version + '-' + games + '-' + workers + 't.json';
  let next = Array.from({ length: workers }, (_, i) => i * chunkSize);
  let stats = emptyStats();
  let pastSeconds = 0, pastCpu = 0, previousPeak = 0;
  if (resume && existsSync(file)) {
    const previous = JSON.parse(readFileSync(file, 'utf8'));
    assert.deepEqual(previous.options, options);
    next = previous.next;
    stats = previous.stats;
    pastSeconds = previous.seconds;
    pastCpu = previous.cpuSeconds;
    previousPeak = previous.peakRssMiB;
    if (previous.complete) return previous;
  }

  const started = performance.now();
  const initial = process.cpuUsage();
  const cores = availableParallelism();
  const machine = cpus()[0].model;
  const tasks: Promise<void>[] = [];
  let checkpoint = stats.games;

  /** 记录本次与已完成分片的累计墙钟和进程 CPU 时间，停机时间不计入。 */
  function save(complete: boolean) {
    const seconds = pastSeconds + (performance.now() - started) / 1000;
    const cpu = process.cpuUsage(initial);
    const cpuSeconds = pastCpu + (cpu.user + cpu.system) / 1e6;
    const report = {
      complete, options, machine, cores, node: process.version, next, stats, seconds, cpuSeconds,
      stepsPerSecond: stats.steps / seconds, gamesPerSecond: stats.games / seconds,
      averageSteps: stats.steps / stats.games, cpuPercent: 100 * cpuSeconds / seconds / cores,
      peakRssMiB: Math.max(previousPeak, process.resourceUsage().maxRSS / 1024),
    };
    writeReport(file, report);
    console.log(workers + ' 线程', stats.games + '/' + games, report.stepsPerSecond.toFixed(0) + ' steps/s',
      report.gamesPerSecond.toFixed(0) + ' 局/秒', seconds.toFixed(2) + ' 秒');
    return report;
  }

  for (let worker = 0; worker < workers; worker++) {
    const job: Job = { worker, options, buffer, next: next[worker] };
    const thread = new Worker(new URL(import.meta.url), { workerData: job });
    tasks.push(new Promise<void>((resolve, reject) => {
      thread.on('message', ({ offset, stats: part }: { offset: number; stats: Stats }) => {
        assert.equal(offset, next[worker]);
        assert.equal(part.games, Math.min(chunkSize, games - offset));
        next[worker] += chunkSize * workers;
        merge(stats, part);
        if (stats.games - checkpoint >= 10000 && stats.games < games) {
          save(false);
          checkpoint = stats.games;
        }
      });
      thread.on('error', reject);
      thread.on('exit', code => code === 0 ? resolve() : reject(new Error('工作线程退出码 ' + code)));
    }));
  }
  await Promise.all(tasks);
  assert.equal(stats.games, games);
  assert.equal(stats.actions.reduce((sum, n) => sum + n, 0), stats.steps);
  assert.equal(Object.values(stats.outcomes).reduce((sum, n) => sum + n, 0), games);
  return save(true);
}

/** 解析运行规模和并发配置，四档对照必须得到完全相同的动作及结算统计。 */
async function main() {
  const args = process.argv.slice(2);
  const games = Number(args.find(a => a.startsWith('--games='))?.slice(8) ?? 1000000);
  const parallel = args.find(a => a.startsWith('--workers='))?.slice(10) ?? '8';
  const levels = parallel.split(',').map(Number);
  if (!Number.isSafeInteger(games) || games < 1 || games + firstSeed > 2 ** 32 ||
      levels.some(n => !Number.isInteger(n) || n < 1 || n > availableParallelism())) throw new Error('局数或线程数超出范围');
  mkdirSync(root, { recursive: true });
  const path = 'build/nanikiru/tables/suit-v1.bin';
  let buffer: SharedArrayBuffer;
  if (existsSync(path)) {
    const bytes = readFileSync(path);
    assert.equal(bytes.length, TABLE_BYTES);
    buffer = new SharedArrayBuffer(TABLE_BYTES);
    new Uint8Array(buffer).set(bytes);
  } else {
    buffer = buildSuitTable().costs.buffer as SharedArrayBuffer;
  }
  verifySuitTable(new SuitTable(buffer));

  let expected: Stats | undefined;
  for (const workers of levels) {
    const result = await benchmark(games, workers, buffer, args.includes('--resume'));
    if (expected) assert.deepEqual(result.stats, expected, '并发规模改变了模拟结果');
    expected = result.stats;
  }
}

if (isMainThread) await main();
else runWorker(workerData);
