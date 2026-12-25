import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join } from 'node:path';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';
import { strict as assert } from 'node:assert';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState } from '../../src/mahjong-core/engine/state.ts';
import {
  CHANNELS, CHANNELS_V2, CHANNELS_V3, CHANNELS_V4, CHANNELS_V5,
  FEATURE_VERSION, FEATURE_VERSION_V2, FEATURE_VERSION_V3, FEATURE_VERSION_V4, FEATURE_VERSION_V5,
  ORACLE_BYTES, ORACLE_BYTES_V4,
  PUBLIC_BYTES, PUBLIC_BYTES_V2, PUBLIC_BYTES_V3, PUBLIC_BYTES_V4, PUBLIC_BYTES_V5, PHASES,
  packOracleRow, packPublic, packPublicV2, packPublicV3, packPublicV4, packPublicV5,
  unpackPublic, unpackPublicV2, unpackPublicV3, unpackPublicV4, unpackPublicV5,
} from '../../src/mahjong-core/features/encoder.ts';
import { buildSuitTable, SuitTable, TABLE_BYTES, verifySuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';

const shardGames = 1250;

interface Shard {
  split: 'train' | 'valid';
  seed: number;
  games: number;
  offset: number;
}

interface Job {
  directory: string;
  oracle: boolean;
  resume: boolean;
  featureVersion: 1 | 2 | 3 | 4 | 5;
  birdCounts: (0 | 2 | 4 | 6)[];
  teacher: string;
  shards: Shard[];
  buffer: SharedArrayBuffer;
}

/** 临时文件成功写完才更新正式文件。 */
function save(file: string, data: Buffer | string) {
  writeFileSync(file + '.tmp', data);
  renameSync(file + '.tmp', file);
}

/** 记录传输校验值，Colab 在第一次解压前复核。 */
function digest(bytes: Buffer) {
  return createHash('sha256').update(bytes).digest('hex');
}

/** 只缓存当前分片，按玩家行动前的视角编码，结算后统一回填本人净收益。 */
function exportShard(job: Job, part: Shard, table: SuitTable) {
  const rowBytes =
    job.featureVersion === 5 ? PUBLIC_BYTES_V5 :
    job.featureVersion === 4 ? PUBLIC_BYTES_V4 :
    job.featureVersion === 3 ? PUBLIC_BYTES_V3 :
    job.featureVersion === 2 ? PUBLIC_BYTES_V2 : PUBLIC_BYTES;
  const oracleBytes = job.featureVersion >= 4 ? ORACLE_BYTES_V4 : ORACLE_BYTES;
  const name = part.split + '-' + part.seed;
  const meta = join(job.directory, 'progress', name + '.json');
  if (job.resume && existsSync(meta)) {
    const previous = JSON.parse(readFileSync(meta, 'utf8'));
    const files = job.oracle ? [previous.actor, previous.oracle] : [previous.actor];
    if (previous.version === job.featureVersion && previous.teacher === job.teacher &&
        previous.part.games === part.games && previous.part.offset === part.offset &&
        files.every(item => item && existsSync(join(job.directory, item.file)) &&
          digest(readFileSync(join(job.directory, item.file))) === item.sha256)) return;
  }
  const game = new RuleAdapter(0, {}, table);
  const records: Buffer[] = [], hidden: Buffer[] = [];
  const rows = Buffer.alloc(rowBytes * 256);
  const secret = Buffer.alloc(oracleBytes * 256);
  const actions = Array<number>(ACTION_COUNT).fill(0);
  let samples = 0, forced = 0;
  for (let i = 0; i < part.games; i++) {
    const seed = part.seed + i;
    const index = part.offset + i;
    const birds = job.birdCounts[index % job.birdCounts.length];
    game.reset(seed, { dealerSeat: index % 4, kamoMode: index % 8 < 4, birdCount: birds });
    let step = 0;
    while (!game.isTerminal()) {
      if (step >= 256) throw new Error('决策步数异常 ' + seed);
      const seat = game.getDecisionSeat();
      const view = game.getPublicState(seat);
      const style = (seed + seat) % 5;
      const id = chooseGen0(view, table, style);
      const row = rows.subarray(step * rowBytes, (step + 1) * rowBytes);
      if (job.featureVersion === 5) packPublicV5(view, table, row);
      else if (job.featureVersion === 4) packPublicV4(view, table, row);
      else if (job.featureVersion === 3) packPublicV3(view, table, row);
      else if (job.featureVersion === 2) packPublicV2(view, table, row);
      else packPublic(view, table, row);
      row.writeUInt32LE(seed, 0);
      row[4] = step;
      row[5] = seat;
      row[6] = id;
      row[7] = style;
      if (job.oracle) {
        const other = secret.subarray(step * oracleBytes, (step + 1) * oracleBytes);
        row.copy(other, 0, 0, 6);
        packOracleRow(game.peekOracleState(), seat, other, table, job.featureVersion >= 4);
      }
      game.step(decodeAction(view, id));
      actions[id]++;
      if (view.legalActions.length === 1) forced++;
      step++;
    }

    const end = game.getOracleState();
    auditState(end);
    for (let j = 0; j < step; j++) {
      const pos = j * rowBytes;
      rows.writeInt32LE(end.result!.scoreDeltas[rows[pos+5]], pos+8);
    }
    records.push(Buffer.from(rows.subarray(0, step * rowBytes)));
    if (job.oracle) hidden.push(Buffer.from(secret.subarray(0, step * oracleBytes)));
    samples += step;
  }

  const actor = writeShard(job.directory, 'actor/' + name + '.bin.gz', records);
  const oracle = job.oracle ? writeShard(job.directory, 'oracle/' + name + '.bin.gz', hidden) : undefined;
  // 用每片首行校准跨语言特征，防止公开特征与训练解码器发生偏移。
  const firstRow = records[0].subarray(0, rowBytes);
  const check =
    job.featureVersion === 5 ? unpackPublicV5(firstRow) :
    job.featureVersion === 4 ? unpackPublicV4(firstRow) :
    job.featureVersion === 3 ? unpackPublicV3(firstRow) :
    job.featureVersion === 2 ? unpackPublicV2(firstRow) : unpackPublic(firstRow);
  const parity = { x: Array.from(check.features), mask: Array.from(check.legal_action_mask) };
  save(meta, JSON.stringify({ part, teacher: job.teacher, version: job.featureVersion, samples, forced, actions, actor, oracle, parity }));
  console.log(name, part.games, '局', samples, '条');
}

/** 将一个分片写成单独的 gzip 数据流，训练时可独立读取。 */
function writeShard(directory: string, file: string, rows: Buffer[]) {
  const data = gzipSync(Buffer.concat(rows), { level: 3 });
  save(join(directory, file), data);
  return { file, bytes: data.length, sha256: digest(data) };
}

/** 按整局划分训练与验证，分片和线程数量均不改变种子对应的策略和牌桌。 */
async function main() {
  const flags = process.argv.slice(2);
  const games = Number(flags.find(v => v.startsWith('--games='))?.slice(8) ?? 100000);
  const first = Number(flags.find(v => v.startsWith('--seed='))?.slice(7) ?? 20261223);
  const workers = Number(flags.find(v => v.startsWith('--workers='))?.slice(10) ?? Math.min(4, availableParallelism()));
  assert.ok(Number.isInteger(first) && first >= 0 && Number.isInteger(games) && games >= 2 && first + games <= 2**32);
  assert.ok(Number.isInteger(workers) && workers >= 1 && workers <= availableParallelism());
  const oracle = !flags.includes('--no-oracle');
  const featureVersion: 1 | 2 | 3 | 4 | 5 =
    flags.includes('--v5') || flags.includes('--feature-version=5') ? 5 :
    flags.includes('--v4') || flags.includes('--feature-version=4') ? 4 :
    flags.includes('--v3') || flags.includes('--feature-version=3') ? 3 :
    flags.includes('--v2') || flags.includes('--feature-version=2') ? 2 : 1;
  const birdsArg = flags.find(v => v.startsWith('--birds='))?.slice(8);
  const birdCounts: (0 | 2 | 4 | 6)[] = birdsArg
    ? birdsArg.split(',').map(s => Number(s.trim()) as 0 | 2 | 4 | 6)
    : featureVersion >= 2 ? [0, 2, 4, 6] : [4];
  assert.ok(birdCounts.length > 0 && birdCounts.every(b => b === 0 || b === 2 || b === 4 || b === 6), '--birds 只支持 0,2,4,6');
  const teacher = featureVersion === 5 ? 'm13-gen0-v5' : featureVersion === 4 ? 'm13-gen0-v4' : featureVersion === 3 ? 'm13-gen0-v3' : 'm13-gen0-v1';
  const tag = featureVersion === 5 ? 'v5-' : featureVersion === 4 ? 'v4-' : featureVersion === 3 ? 'v3-' : featureVersion === 2 ? 'v2-' : '';
  const directory = 'build/nanikiru/m15-' + tag + games + '-' + first + (oracle ? '' : '-public');
  for (const folder of ['actor', 'progress', ...(oracle ? ['oracle'] : [])]) mkdirSync(join(directory, folder), { recursive: true });
  const trainGames = games - Math.max(1, Math.floor(games / 20));
  const parts: Shard[] = [];
  for (let offset = 0; offset < games;) {
    const train = offset < trainGames;
    const size = Math.min(shardGames, (train ? trainGames : games) - offset);
    parts.push({ split: train ? 'train' : 'valid', seed: first + offset, offset, games: size });
    offset += size;
  }

  const path = 'build/nanikiru/tables/suit-v1.bin';
  const buffer = existsSync(path) ? new SharedArrayBuffer(TABLE_BYTES) : buildSuitTable().costs.buffer as SharedArrayBuffer;
  if (existsSync(path)) new Uint8Array(buffer).set(readFileSync(path));
  verifySuitTable(new SuitTable(buffer));
  const tasks: Promise<void>[] = [];
  for (let i = 0; i < Math.min(workers, parts.length); i++) {
    const job: Job = { directory, oracle, resume: flags.includes('--resume'), featureVersion, birdCounts, teacher, buffer, shards: parts.filter((_, j) => j % workers === i) };
    const worker = new Worker(new URL(import.meta.url), { workerData: job });
    tasks.push(new Promise<void>((resolve, reject) => {
      worker.on('error', reject);
      worker.on('exit', code => code === 0 ? resolve() : reject(new Error('导出线程异常 ' + code)));
    }));
  }
  await Promise.all(tasks);

  const stats = { train: 0, valid: 0, forced: 0, actions: Array<number>(ACTION_COUNT).fill(0) };
  const actor = [], secret = [];
  for (const part of parts) {
    const meta = JSON.parse(readFileSync(join(directory, 'progress', part.split + '-' + part.seed + '.json'), 'utf8'));
    assert.deepEqual(meta.part, part);
    stats[part.split] += meta.samples;
    stats.forced += meta.forced;
    meta.actions.forEach((n: number, id: number) => { stats.actions[id] += n; });
    const info = { ...part, samples: meta.samples };
    actor.push({ ...info, ...meta.actor, parity: meta.parity });
    if (oracle) secret.push({ ...info, ...meta.oracle });
  }
  const common = {
    teacher, first, games, trainGames,
    featureVersion:
      featureVersion === 5 ? FEATURE_VERSION_V5 :
      featureVersion === 4 ? FEATURE_VERSION_V4 :
      featureVersion === 3 ? FEATURE_VERSION_V3 :
      featureVersion === 2 ? FEATURE_VERSION_V2 : FEATURE_VERSION,
    actionVersion: ACTION_SPACE_VERSION,
  };
  const manifest = {
    ...common,
    channels:
      featureVersion === 5 ? CHANNELS_V5 :
      featureVersion === 4 ? CHANNELS_V4 :
      featureVersion === 3 ? CHANNELS_V3 :
      featureVersion === 2 ? CHANNELS_V2 : CHANNELS,
    tiles: 27, actionCount: ACTION_COUNT, actionIds: ACTION_ID, phases: PHASES,
    rowBytes:
      featureVersion === 5 ? PUBLIC_BYTES_V5 :
      featureVersion === 4 ? PUBLIC_BYTES_V4 :
      featureVersion === 3 ? PUBLIC_BYTES_V3 :
      featureVersion === 2 ? PUBLIC_BYTES_V2 : PUBLIC_BYTES,
    stats, shards: actor,
  };
  const oracleRowBytes = featureVersion >= 4 ? ORACLE_BYTES_V4 : ORACLE_BYTES;
  save(join(directory, 'manifest.json'), JSON.stringify(manifest) + '\n');
  if (oracle) {
    save(
      join(directory, 'oracle.json'),
      JSON.stringify({ ...common, rowBytes: oracleRowBytes, oracleChannels: featureVersion >= 4 ? 19 : 16, shards: secret }) + '\n',
    );
  }
  console.log(directory, '训练', stats.train, '验证', stats.valid, '动作覆盖', stats.actions.filter(Boolean).length);
}

if (isMainThread) await main();
else {
  const job: Job = workerData;
  const table = new SuitTable(job.buffer);
  for (const shard of job.shards) exportShard(job, shard, table);
}
