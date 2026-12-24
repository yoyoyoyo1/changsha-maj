/** 三模型同桌轮换赛。运行时隔离在 build 目录，比赛沿用线上特征、掩码和无头规则。 */
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync, renameSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState } from '../../src/mahjong-core/engine/state.ts';
import { loadOrBuildSuitTable, resolveModelFiles } from '../../src/mahjong-core/inference/nodePolicy.ts';
import { loadPolicy } from '../../src/mahjong-core/inference/onnx.ts';

const models = [
  ['Gen2', 'build/nanikiru/arena-gen2-5c1daea/models/v2-gen2'],
  ['Gen3', 'build/nanikiru/models/v2-gen3'],
  ['Gen3.5', 'models/gen3.5'],
];
const first = 884500000;
const games = 50000;
const perBatch = 6;
const total = Math.ceil(games / (12 * perBatch));
const folder = 'build/nanikiru/trio-' + games + '-' + first;
const script = fileURLToPath(import.meta.url);
const runtime = createRequire(import.meta.url)(resolve('build/nanikiru/arena-runtime/node_modules/onnxruntime-node'));

/** 固定 CPU 单线程 FP32，多进程同时推进各自负责的牌局。 */
async function createSession(bytes) {
  return runtime.InferenceSession.create(bytes, {
    intraOpNumThreads: 1, interOpNumThreads: 1, executionMode: 'sequential',
    graphOptimizationLevel: 'all', executionProviders: ['cpu'],
  });
}

/** 每副牌三组四座轮换，三种相对座次交替，最后不足十二局时仍保留完整四座。 */
function makeTables(batch, table) {
  const tables = [];
  for (let d = batch * perBatch; d < (batch + 1) * perBatch; d++) {
    for (let extra = 0; extra < 3; extra++) {
      if (d * 12 + extra * 4 >= games) break;
      const a = extra, b = (a + 1) % 3, c = (a + 2) % 3;
      const layout = [[a, a, b, c], [a, a, c, b], [a, b, a, c]][d % 3];
      const seed = first + d;
      for (let turn = 0; turn < 4; turn++) {
        const roles = layout.slice(turn).concat(layout.slice(0, turn));
        const options = { dealerSeat: d % 4, kamoMode: d % 8 < 4, birdCount: 4 };
        const game = new RuleAdapter(seed, options, table);
        tables.push({ game, seed, roles, extra, turn, steps: 0 });
      }
    }
  }
  return tables;
}

/** 只使用玩家公开观测推理。同一模型在完全相同观测上的贪心动作可复用，不跨批留存。 */
async function playBatch(batch, table, policies) {
  const tables = makeTables(batch, table);
  const cache = models.map(() => new Map());
  let evaluated = 0, forced = 0, reused = 0;
  while (tables.some(slot => !slot.game.isTerminal())) {
    const queue = models.map(() => new Map());
    for (const slot of tables) {
      const game = slot.game;
      while (!game.isTerminal()) {
        assert.ok(++slot.steps <= 256);
        const seat = game.getDecisionSeat();
        const view = game.getPublicState(seat);
        const model = slot.roles[seat];
        if (view.legalActions.length === 1) {
          forced++;
          game.step(view.legalActions[0]);
          continue;
        }
        const key = JSON.stringify(view);
        const cached = cache[model].get(key);
        if (cached !== undefined) {
          reused++;
          game.step(decodeAction(view, cached));
          continue;
        }
        const pending = queue[model].get(key);
        if (pending) {
          reused++;
          pending.games.push(game);
        } else queue[model].set(key, { view, games: [game] });
        break;
      }
    }

    for (let i = 0; i < policies.length; i++) {
      if (!queue[i].size) continue;
      const inputs = Array.from(queue[i].values(), entry => entry.view);
      const outputs = await policies[i].predict(inputs);
      assert.equal(outputs.length, inputs.length);
      evaluated += outputs.length;
      let offset = 0;
      for (const [key, pending] of queue[i]) {
        const { id, action } = outputs[offset++];
        cache[i].set(key, id);
        for (const game of pending.games) game.step(action);
      }
    }
  }

  // 局末才读取完整状态审计，只保留座次和结算统计。
  const rows = [];
  for (const { game, seed, roles, extra, turn, steps } of tables) {
    const end = game.getOracleState();
    auditState(end);
    const { scoreDeltas, loserSeat, wins, winSource } = end.result;
    assert.equal(scoreDeltas.reduce((sum, x) => sum + x, 0), 0);
    rows.push({ seed, extra, turn, roles, steps, scores: scoreDeltas, loserSeat, winSource,
      winners: wins.map(w => w.winnerSeat),
      big: wins.filter(w => w.fanNames.some(f => f !== '平胡')).map(w => w.winnerSeat) });
  }
  assert.equal(evaluated + forced + reused, rows.reduce((n, row) => n + row.steps, 0));
  return { batch, evaluated, forced, reused, rows };
}

/** 按输出摘要和代码版本绑定断点，续跑时拒绝混用不同权重和规则。 */
function getConfig() {
  const paths = [script, 'src/mahjong-core/engine/RuleAdapter.ts', 'src/mahjong-core/engine/roundRules.ts',
    'src/mahjong-core/engine/state.ts', 'src/mahjong-core/engine/actionSpace.ts', 'src/mahjong-core/ai/gen0.ts',
    'src/mahjong-core/features/encoder.ts', 'src/mahjong-core/inference/onnx.ts', 'src/shared/mahjongAI.ts',
    'src/shared/mahjongRules.ts', 'src/mahjong-core/lookup/fastHand.ts', 'src/shared/wall.ts'];
  const hash = createHash('sha256');
  for (const path of paths) hash.update(readFileSync(path));
  const weights = models.map(([name, dir]) => {
    const { modelPath, infoPath } = resolveModelFiles(dir);
    const { epoch, sha256, featureVersion, channels } = JSON.parse(readFileSync(infoPath, 'utf8'));
    assert.equal(createHash('sha256').update(readFileSync(modelPath)).digest('hex'), sha256);
    return { name, dir, epoch, sha256, featureVersion, channels };
  });
  return { first, games, perBatch, total, weights, code: hash.digest('hex'), runtime: runtime.env.versions.node };
}

/** 每个子进程持有三份模型和本地查表，按批次原子保存核验后的局末数据。 */
async function worker(index, workers) {
  const table = loadOrBuildSuitTable();
  const policies = [];
  for (const [, dir] of models) {
    const { modelPath, infoPath } = resolveModelFiles(dir);
    policies.push(await loadPolicy({ Tensor: runtime.Tensor, InferenceSession: { create: createSession } },
      readFileSync(modelPath), JSON.parse(readFileSync(infoPath, 'utf8')), table));
  }
  for (let i = index; i < total; i += workers) {
    const file = folder + '/batches/' + i + '.json';
    if (existsSync(file)) {
      const done = JSON.parse(readFileSync(file, 'utf8'));
      assert.equal(done.batch, i);
      assert.equal(done.rows.length, Math.min(12 * perBatch, games - i * 12 * perBatch));
      process.send({ games: done.rows.length, restored: true });
      continue;
    }
    const result = await playBatch(i, table, policies);
    writeFileSync(file + '.tmp', JSON.stringify(result));
    renameSync(file + '.tmp', file);
    process.send({ games: result.rows.length, restored: false });
  }
  for (const policy of policies) await policy.release();
}

/** 调度本地轮换赛，同时输出可供中途查看的进度与吞吐。 */
async function main() {
  const workers = Number(process.argv[2] ?? 8);
  assert.ok(Number.isInteger(workers) && workers >= 1 && workers <= 16);
  mkdirSync(folder + '/batches', { recursive: true });
  const config = getConfig();
  const meta = folder + '/config.json';
  if (existsSync(meta)) assert.deepEqual(JSON.parse(readFileSync(meta, 'utf8')), config);
  else writeFileSync(meta, JSON.stringify(config, null, 2));
  const start = Date.now();
  const jobs = [];
  let played = 0, restored = 0, logged = 0;
  for (let i = 0; i < workers; i++) {
    const child = fork(script, ['worker', String(i), String(workers)], { windowsHide: true });
    child.on('message', msg => {
      if (msg.restored) restored += msg.games;
      else played += msg.games;
      const seconds = (Date.now() - start) / 1000;
      if (seconds - logged > 15 || logged === 0 || played + restored === games) {
        console.log('完成', played + restored, '局，当前进程耗时', Math.round(seconds), '秒，平均', (played / seconds).toFixed(2), '局/秒');
        logged = seconds;
      }
    });
    jobs.push(new Promise((accept, reject) => {
      child.on('exit', code => code === 0 ? accept() : reject(new Error('子进程异常 ' + i + ' ' + code)));
      child.on('error', reject);
    }));
  }
  await Promise.all(jobs);
  assert.equal(played + restored, games);
}

if (process.argv[2] === 'worker') await worker(Number(process.argv[3]), Number(process.argv[4]));
else await main();
