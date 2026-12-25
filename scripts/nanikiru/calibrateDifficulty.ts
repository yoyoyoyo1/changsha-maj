/**
 * Gen 4.1 单模型 4 档难度自动化梯度标定与双向镜像评测脚本（固定种子、四座轮换、2 鸟规则）。
 *
 * 用法：
 *   npx --yes tsx scripts/nanikiru/calibrateDifficulty.ts
 *   npx --yes tsx scripts/nanikiru/calibrateDifficulty.ts --seeds=128 --mc-seeds=16 --workers=4
 */
import { fork } from 'node:child_process';
import { availableParallelism } from 'node:os';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import {
  createSeededRng,
  decideWithDifficulty,
  selectActionByDifficultySync,
} from '../../src/mahjong-core/ai/difficultyPolicy.ts';
import { ACTION_ID, RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState } from '../../src/mahjong-core/engine/state.ts';
import type { PlayerView } from '../../src/mahjong-core/features/encoder.ts';
import { loadNodePolicy, loadOrBuildSuitTable, type NodePolicyHandle } from '../../src/mahjong-core/inference/nodePolicy.ts';
import type { SuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';
import { AI_DIFFICULTY_CONFIGS, AI_DIFFICULTY_ORDER } from '../../src/shared/difficultyConfig.ts';
import type { AIDifficultyId } from '../../src/shared/types.ts';

type AgentKind = AIDifficultyId | 'gen0';

interface EvalStats {
  seatRounds: number;
  net: number;
  wins: number;
  dealIns: number;
  meldRounds: number;
  decisions: number;
  decisionMs: number;
  mcTriggers: number;
  missedHuCount: number;
  maxQDropObserved: number;
  overGapCount: number;
  dealNets: Record<number, { sum: number; count: number }>;
}

interface SeriesJob {
  label: string;
  target: AgentKind;
  opponent: AgentKind;
  mode: '1v3' | '3v1';
  startDeal: number;
  endDeal: number;
  firstSeed: number;
  batchSize: number;
  kamoMode: 'mix' | 'true' | 'false';
}

interface WorkerPayload {
  jobs: SeriesJob[];
}

interface WorkerResult {
  results: Record<string, EvalStats>;
}

function createEmptyStats(): EvalStats {
  return {
    seatRounds: 0,
    net: 0,
    wins: 0,
    dealIns: 0,
    meldRounds: 0,
    decisions: 0,
    decisionMs: 0,
    mcTriggers: 0,
    missedHuCount: 0,
    maxQDropObserved: 0,
    overGapCount: 0,
    dealNets: {},
  };
}

function mergeStats(dst: EvalStats, src: EvalStats): void {
  dst.seatRounds += src.seatRounds;
  dst.net += src.net;
  dst.wins += src.wins;
  dst.dealIns += src.dealIns;
  dst.meldRounds += src.meldRounds;
  dst.decisions += src.decisions;
  dst.decisionMs += src.decisionMs;
  dst.mcTriggers += src.mcTriggers;
  dst.missedHuCount += src.missedHuCount;
  dst.maxQDropObserved = Math.max(dst.maxQDropObserved, src.maxQDropObserved);
  dst.overGapCount += src.overGapCount;
  for (const [dealKey, val] of Object.entries(src.dealNets)) {
    const k = Number(dealKey);
    const cur = dst.dealNets[k] ?? { sum: 0, count: 0 };
    cur.sum += val.sum;
    cur.count += val.count;
    dst.dealNets[k] = cur;
  }
}

function summarize(st: EvalStats) {
  const meanNet = st.seatRounds > 0 ? st.net / st.seatRounds : 0;
  const dealMeans: number[] = [];
  for (const d of Object.values(st.dealNets)) {
    if (d.count > 0) dealMeans.push(d.sum / d.count);
  }
  let sq = 0;
  for (const m of dealMeans) sq += (m - meanNet) ** 2;
  const se = dealMeans.length > 1 ? Math.sqrt(sq / (dealMeans.length * (dealMeans.length - 1))) : 0;
  return {
    seatRounds: st.seatRounds,
    meanNet,
    ci95: 1.96 * se,
    winRate: st.seatRounds > 0 ? st.wins / st.seatRounds : 0,
    dealInRate: st.seatRounds > 0 ? st.dealIns / st.seatRounds : 0,
    meldRate: st.seatRounds > 0 ? st.meldRounds / st.seatRounds : 0,
    avgDecisionMs: st.decisions > 0 ? st.decisionMs / st.decisions : 0,
    mcRate: st.decisions > 0 ? st.mcTriggers / st.decisions : 0,
    missedHuCount: st.missedHuCount,
    maxQDropObserved: st.maxQDropObserved,
    overGapCount: st.overGapCount,
  };
}

/** 固定种子、四座轮换、2 鸟规则的单个分片执行器（复用单份 Gen 4.1 权重并按批推理）。 */
async function runJobChunk(
  handle: NodePolicyHandle,
  table: SuitTable,
  job: SeriesJob,
): Promise<EvalStats> {
  const stats = createEmptyStats();
  const seatLayouts: [AgentKind, AgentKind, AgentKind, AgentKind][] =
    job.mode === '1v3'
      ? [
          [job.target, job.opponent, job.opponent, job.opponent],
          [job.opponent, job.target, job.opponent, job.opponent],
          [job.opponent, job.opponent, job.target, job.opponent],
          [job.opponent, job.opponent, job.opponent, job.target],
        ]
      : [
          [job.opponent, job.target, job.target, job.target],
          [job.target, job.opponent, job.target, job.target],
          [job.target, job.target, job.opponent, job.target],
          [job.target, job.target, job.target, job.opponent],
        ];

  interface ActiveSlot {
    game: RuleAdapter;
    dealIdx: number;
    seed: number;
    layout: [AgentKind, AgentKind, AgentKind, AgentKind];
    rngs: [() => number, () => number, () => number, () => number];
    steps: number;
  }

  const queue: Array<{ dealIdx: number; seed: number; layoutIdx: number }> = [];
  for (let d = job.startDeal; d < job.endDeal; d++) {
    for (let li = 0; li < 4; li++) {
      queue.push({ dealIdx: d, seed: job.firstSeed + d, layoutIdx: li });
    }
  }

  const active: ActiveSlot[] = [];
  let cursor = 0;
  const refill = () => {
    while (active.length < job.batchSize && cursor < queue.length) {
      const q = queue[cursor++];
      const kamo =
        job.kamoMode === 'true' ? true : job.kamoMode === 'false' ? false : q.dealIdx % 8 < 4;
      const game = new RuleAdapter(
        q.seed,
        { dealerSeat: q.dealIdx % 4, kamoMode: kamo, birdCount: 2 },
        table,
      );
      const base = ((q.seed * 2654435761) ^ (q.layoutIdx * 374761393)) >>> 0;
      active.push({
        game,
        dealIdx: q.dealIdx,
        seed: q.seed,
        layout: seatLayouts[q.layoutIdx],
        rngs: [
          createSeededRng((base + 11) >>> 0),
          createSeededRng((base + 23) >>> 0),
          createSeededRng((base + 37) >>> 0),
          createSeededRng((base + 53) >>> 0),
        ],
        steps: 0,
      });
    }
  };

  refill();

  while (active.length > 0) {
    const batchViews: PlayerView[] = [];
    const batchMeta: Array<{ slot: ActiveSlot; seat: number; kind: AIDifficultyId }> = [];

    for (let i = active.length - 1; i >= 0; i--) {
      const slot = active[i];
      while (!slot.game.isTerminal()) {
        const seat = slot.game.getDecisionSeat();
        const kind = slot.layout[seat];
        const view = slot.game.getPublicState(seat);

        // 单合法动作直接推进，节省无意义的神经网络前向开销
        if (view.legalActionIds.length === 1) {
          slot.game.step(view.legalActions[0]);
          slot.steps++;
          continue;
        }
        // 可胡必胡硬规则快通
        if (kind !== 'gen0' && view.legal_action_mask[ACTION_ID.hu] > 0.5) {
          slot.game.step(decodeAction(view, ACTION_ID.hu));
          slot.steps++;
          if (kind === job.target) {
            stats.decisions++;
          }
          continue;
        }
        if (kind === 'gen0') {
          const t0 = performance.now();
          const id = chooseGen0(view, table, (slot.seed + seat) % 5);
          const dt = performance.now() - t0;
          if (kind === job.target) {
            stats.decisions++;
            stats.decisionMs += dt;
          }
          slot.game.step(decodeAction(view, id));
          slot.steps++;
          continue;
        }

        batchViews.push(view);
        batchMeta.push({ slot, seat, kind });
        break;
      }

      if (slot.game.isTerminal()) {
        const end = slot.game.getOracleState();
        auditState(end);
        const res = end.result!;
        for (let s = 0; s < 4; s++) {
          if (slot.layout[s] !== job.target) continue;
          const delta = res.scoreDeltas[s];
          stats.seatRounds++;
          stats.net += delta;
          if (end.seats[s].melds.length > 0) stats.meldRounds++;
          const cur = stats.dealNets[slot.dealIdx] ?? { sum: 0, count: 0 };
          cur.sum += delta;
          cur.count += 1;
          stats.dealNets[slot.dealIdx] = cur;
        }
        for (const w of res.wins) {
          if (slot.layout[w.winnerSeat] === job.target) stats.wins++;
        }
        if (res.loserSeat !== null && slot.layout[res.loserSeat] === job.target) {
          stats.dealIns++;
        }
        active.splice(i, 1);
      }
    }

    if (batchViews.length > 0) {
      const tBatch = performance.now();
      const preds = await handle.predict(batchViews);
      const perViewMs = (performance.now() - tBatch) / batchViews.length;

      for (let k = 0; k < preds.length; k++) {
        const meta = batchMeta[k];
        const view = batchViews[k];
        const pred = preds[k];
        const spec = AI_DIFFICULTY_CONFIGS[meta.kind];

        let chosenId: number;
        let extraMs = 0;
        let usedMC = false;

        if (spec.enableMC) {
          const tDec = performance.now();
          const res = await decideWithDifficulty(handle, view, spec, {
            existingPred: pred,
            enableMC: true,
            table,
            includeRadar: false,
            seed: ((meta.slot.seed * 73856093) ^ (meta.slot.steps * 19349663) ^ meta.seat) >>> 0,
          });
          extraMs = performance.now() - tDec;
          chosenId = res.id;
          usedMC = res.usedMC;
        } else {
          const tDec = performance.now();
          chosenId = selectActionByDifficultySync(view, pred, spec, meta.slot.rngs[meta.seat]);
          extraMs = performance.now() - tDec;
        }

        if (meta.kind === job.target) {
          stats.decisions++;
          stats.decisionMs += perViewMs + extraMs;
          if (usedMC) stats.mcTriggers++;
          if (view.legal_action_mask[ACTION_ID.hu] > 0.5 && chosenId !== ACTION_ID.hu) {
            stats.missedHuCount++;
          }
          if (pred.actionQ && spec.qGap > 0) {
            let maxQ = -Infinity;
            for (const id of view.legalActionIds) {
              if (pred.actionQ[id] > maxQ) maxQ = pred.actionQ[id];
            }
            const drop = maxQ - pred.actionQ[chosenId];
            if (drop > stats.maxQDropObserved) stats.maxQDropObserved = drop;
            if (drop > spec.qGap + 1e-4) stats.overGapCount++;
          }
        }

        meta.slot.game.step(decodeAction(view, chosenId));
        meta.slot.steps++;
      }
    }

    refill();
  }

  return stats;
}

async function runWorker() {
  const payload = JSON.parse(process.env.CALIB_WORKER_PAYLOAD || '{}') as WorkerPayload;
  const table = loadOrBuildSuitTable();
  const handle = await loadNodePolicy('models/gen4', { table });
  const results: Record<string, EvalStats> = {};

  try {
    for (const job of payload.jobs) {
      const st = await runJobChunk(handle, table, job);
      if (!results[job.label]) {
        results[job.label] = st;
      } else {
        mergeStats(results[job.label], st);
      }
    }
  } finally {
    await handle.release();
  }

  if (process.send) {
    process.send({ results } satisfies WorkerResult);
  }
}

async function runMaster() {
  const args = process.argv.slice(2);
  const readNum = (flag: string, def: number) => {
    const hit = args.find((a) => a.startsWith(`${flag}=`));
    return hit ? Number(hit.slice(flag.length + 1)) : def;
  };
  const readStr = (flag: string, def: string) => {
    const hit = args.find((a) => a.startsWith(`${flag}=`));
    return hit ? hit.slice(flag.length + 1) : def;
  };

  const bareSeeds = readNum('--seeds', 128);
  const firstSeed = readNum('--seed', 884600000);
  const batchSize = readNum('--batch', 16);
  const kamoMode = readStr('--kamo', 'true') as 'mix' | 'true' | 'false';
  const requestedWorkers = readNum('--workers', Math.max(1, Math.min(8, availableParallelism())));
  const tierFilter = readStr('--tiers', 'chuxin,queshi,quejie,quehao')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean) as AIDifficultyId[];
  const oppFilter = readStr('--opponents', 'quehao,gen0')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean) as AgentKind[];

  console.log(
    `[Calibrate] Gen 4.1 四档纯网难度双向镜像评测 | 2鸟规则 | kamo=${kamoMode} | 种子=${bareSeeds}(${bareSeeds * 4}局/方向) | workers=${requestedWorkers}`,
  );
  for (const id of AI_DIFFICULTY_ORDER) {
    const c = AI_DIFFICULTY_CONFIGS[id];
    console.log(
      `  - ${c.label}(${c.id}): qGap=${c.qGap.toFixed(2)}, temp=${c.temp.toFixed(2)}, callBias=${c.callBias.toFixed(2)}, defBias=${c.defBias.toFixed(2)}`,
    );
  }

  const allJobs: SeriesJob[] = [];
  const seriesOrder: Array<{ key: string; target: AIDifficultyId; opponent: AgentKind; seeds: number }> = [];

  for (const opponent of oppFilter) {
    for (const target of tierFilter) {
      if (target === opponent) continue;
      const seeds = bareSeeds;
      const key = `${target}_vs_${opponent}`;
      seriesOrder.push({ key, target, opponent, seeds });

      // 双向镜像（1v3 与 3v1 各占一半种子或全部种子均跑四座轮换；每种子 4 局）
      const half = Math.max(1, Math.floor(seeds / 2));
      const modes: Array<{ mode: '1v3' | '3v1'; start: number; end: number }> = [
        { mode: '1v3', start: 0, end: half },
        { mode: '3v1', start: half, end: seeds },
      ];

      for (const seg of modes) {
        const chunkLen = Math.max(1, Math.ceil((seg.end - seg.start) / requestedWorkers));
        for (let s = seg.start; s < seg.end; s += chunkLen) {
          allJobs.push({
            label: key,
            target,
            opponent,
            mode: seg.mode,
            startDeal: s,
            endDeal: Math.min(seg.end, s + chunkLen),
            firstSeed,
            batchSize,
            kamoMode,
          });
        }
      }
    }
  }

  const t0 = performance.now();
  const buckets: SeriesJob[][] = Array.from({ length: requestedWorkers }, () => []);
  allJobs.forEach((job, idx) => buckets[idx % requestedWorkers].push(job));

  const merged: Record<string, EvalStats> = {};
  const scriptPath = fileURLToPath(import.meta.url);

  if (requestedWorkers <= 1) {
    const table = loadOrBuildSuitTable();
    const handle = await loadNodePolicy('models/gen4', { table });
    try {
      for (const job of allJobs) {
        const st = await runJobChunk(handle, table, job);
        if (!merged[job.label]) merged[job.label] = st;
        else mergeStats(merged[job.label], st);
      }
    } finally {
      await handle.release();
    }
  } else {
    const activeBuckets = buckets.filter((b) => b.length > 0);
    await Promise.all(
      activeBuckets.map(
        (jobs) =>
          new Promise<void>((resolvePromise, rejectPromise) => {
            const child = fork(scriptPath, ['--worker'], {
              env: {
                ...process.env,
                CALIB_WORKER_PAYLOAD: JSON.stringify({ jobs } satisfies WorkerPayload),
              },
              execArgv: process.execArgv,
            });
            child.on('message', (msg: WorkerResult) => {
              for (const [k, st] of Object.entries(msg.results)) {
                if (!merged[k]) merged[k] = st;
                else mergeStats(merged[k], st);
              }
            });
            child.on('error', rejectPromise);
            child.on('exit', (code) => {
              if (code === 0) resolvePromise();
              else rejectPromise(new Error(`Worker exited with code ${code}`));
            });
          }),
      ),
    );
  }

  const totalSec = ((performance.now() - t0) / 1000).toFixed(1);
  console.log(`\n评测完成（总耗时 ${totalSec}s）\n`);

  for (const opponent of oppFilter) {
    const oppTitle = opponent === 'quehao' ? '雀豪（Gen 4.1 裸网基准）' : 'Gen 0 规则 AI';
    console.log(`### 对阵基准：${oppTitle}`);
    console.log(
      '| 难度档位 | 席位局数 | meanNet | ci95 | winRate | dealInRate | meldRate | avgDecisionMs | MC触发率 | 漏胡 | 最大Q差 |',
    );
    console.log('| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const target of tierFilter) {
      if (target === opponent) {
        console.log(
          `| ${AI_DIFFICULTY_CONFIGS[target].label} (${target}) | 基准 | +0.000 | ±0.000 | - | - | - | - | 0.0% | 0 | 0.00 |`,
        );
        continue;
      }
      const key = `${target}_vs_${opponent}`;
      const st = merged[key];
      if (!st) continue;
      const s = summarize(st);
      const sign = s.meanNet >= 0 ? '+' : '';
      console.log(
        `| ${AI_DIFFICULTY_CONFIGS[target].label} (${target}) | ${s.seatRounds} | ${sign}${s.meanNet.toFixed(3)} | ±${s.ci95.toFixed(3)} | ${(s.winRate * 100).toFixed(1)}% | ${(s.dealInRate * 100).toFixed(1)}% | ${(s.meldRate * 100).toFixed(1)}% | ${s.avgDecisionMs.toFixed(1)}ms | ${(s.mcRate * 100).toFixed(1)}% | ${s.missedHuCount} | ${s.maxQDropObserved.toFixed(2)} |`,
      );
    }
    console.log('');
  }
}

if (process.argv.includes('--worker')) {
  void runWorker();
} else {
  void runMaster();
}
