import { strict as assert } from 'node:assert';
import { performance } from 'node:perf_hooks';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import { RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState } from '../../src/mahjong-core/engine/state.ts';
import type { PlayerView } from '../../src/mahjong-core/features/encoder.ts';
import { loadNodePolicy, loadOrBuildSuitTable, type NodePolicyHandle } from '../../src/mahjong-core/inference/nodePolicy.ts';
import type { SuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';

interface Participant {
  name: string;
  handle: NodePolicyHandle | null; // null = Gen 0 规则基准
}

interface SeatStat {
  net: number;
  wins: number;
  dahu: number;
  dealIns: number;
  seatRounds: number;
}

interface MatchConfig {
  label: string;
  seatAssignments: [number, number, number, number][]; // 每种座次轮换映射 -> participant index
}

/** 批量驱动任意 4 席组合的独立种子轮换赛，兼容 V1/V2 ONNX 与 Gen 0 同台竞技。 */
async function runSeries(
  participants: Participant[],
  table: SuitTable,
  cfg: MatchConfig,
  deals: number,
  firstSeed: number,
  birdCounts: (0 | 2 | 4 | 6)[],
  batchSize: number,
) {
  const stats = participants.map<SeatStat>(() => ({ net: 0, wins: 0, dahu: 0, dealIns: 0, seatRounds: 0 }));
  const dealNets = participants.map(() => new Float64Array(deals));
  const dealCounts = participants.map(() => new Int32Array(deals));

  const jobs: Array<{ seed: number; dealIdx: number; assign: [number, number, number, number] }> = [];
  for (let d = 0; d < deals; d++) {
    for (const assign of cfg.seatAssignments) {
      jobs.push({ seed: firstSeed + d, dealIdx: d, assign });
    }
  }

  let next = 0;
  const active: Array<{ game: RuleAdapter; seed: number; dealIdx: number; assign: [number, number, number, number] }> = [];
  const refill = () => {
    while (active.length < batchSize && next < jobs.length) {
      const job = jobs[next++];
      const game = new RuleAdapter(
        job.seed,
        {
          dealerSeat: job.dealIdx % 4,
          kamoMode: job.dealIdx % 8 < 4,
          birdCount: birdCounts[job.dealIdx % birdCounts.length],
        },
        table,
      );
      active.push({ game, ...job });
    }
  };

  refill();
  while (active.length > 0) {
    const byModel = new Map<number, { views: PlayerView[]; slots: typeof active }>();

    for (let i = active.length - 1; i >= 0; i--) {
      const slot = active[i];
      while (!slot.game.isTerminal()) {
        const seat = slot.game.getDecisionSeat();
        const pIdx = slot.assign[seat];
        const part = participants[pIdx];
        const view = slot.game.getPublicState(seat);
        if (!part.handle) {
          const id = chooseGen0(view, table, (slot.seed + seat) % 5);
          slot.game.step(decodeAction(view, id));
          continue;
        }
        let bucket = byModel.get(pIdx);
        if (!bucket) {
          bucket = { views: [], slots: [] };
          byModel.set(pIdx, bucket);
        }
        bucket.views.push(view);
        bucket.slots.push(slot);
        break;
      }

      if (slot.game.isTerminal()) {
        const end = slot.game.getOracleState();
        auditState(end);
        const res = end.result!;
        for (let s = 0; s < 4; s++) {
          const pIdx = slot.assign[s];
          const delta = res.scoreDeltas[s];
          stats[pIdx].net += delta;
          stats[pIdx].seatRounds++;
          dealNets[pIdx][slot.dealIdx] += delta;
          dealCounts[pIdx][slot.dealIdx]++;
        }
        for (const w of res.wins) {
          const pIdx = slot.assign[w.winnerSeat];
          stats[pIdx].wins++;
          if (w.fanNames.some((f) => f !== '平胡')) stats[pIdx].dahu++;
        }
        if (res.loserSeat !== null) {
          stats[slot.assign[res.loserSeat]].dealIns++;
        }
        active.splice(i, 1);
      }
    }

    for (const [pIdx, bucket] of byModel.entries()) {
      const preds = await participants[pIdx].handle!.predict(bucket.views);
      for (let k = 0; k < preds.length; k++) {
        bucket.slots[k].game.step(preds[k].action);
      }
    }
    refill();
  }

  return stats.map((st, idx) => {
    const mean = st.seatRounds > 0 ? st.net / st.seatRounds : 0;
    let sq = 0;
    let validDeals = 0;
    for (let d = 0; d < deals; d++) {
      if (dealCounts[idx][d] > 0) {
        const dm = dealNets[idx][d] / dealCounts[idx][d];
        sq += (dm - mean) ** 2;
        validDeals++;
      }
    }
    const se = validDeals > 1 ? Math.sqrt(sq / (validDeals * (validDeals - 1))) : 0;
    return {
      name: participants[idx].name,
      seatRounds: st.seatRounds,
      meanNet: mean,
      ci95: 1.96 * se,
      winRate: st.seatRounds > 0 ? st.wins / st.seatRounds : 0,
      dahuRate: st.seatRounds > 0 ? st.dahu / st.seatRounds : 0,
      dealInRate: st.seatRounds > 0 ? st.dealIns / st.seatRounds : 0,
    };
  });
}

async function main() {
  const flags = process.argv.slice(2);
  const modelsArg = flags.find((f) => f.startsWith('--models='))?.slice(9) ?? 'gen0,gen1:models/gen1';
  const deals = Number(flags.find((f) => f.startsWith('--deals='))?.slice(8) ?? 48);
  const firstSeed = Number(flags.find((f) => f.startsWith('--seed='))?.slice(7) ?? 60261223);
  const batchSize = Number(flags.find((f) => f.startsWith('--batch='))?.slice(8) ?? 24);
  const birdsArg = flags.find((f) => f.startsWith('--birds='))?.slice(8) ?? '4';
  const birdCounts = birdsArg.split(',').map((s) => Number(s.trim())) as (0 | 2 | 4 | 6)[];
  assert.ok(birdCounts.every((b) => b === 0 || b === 2 || b === 4 || b === 6), '--birds 只支持 0,2,4,6');

  const table = loadOrBuildSuitTable();
  const participants: Participant[] = [];
  for (const spec of modelsArg.split(',').map((s) => s.trim()).filter(Boolean)) {
    if (spec === 'gen0') {
      participants.push({ name: 'Gen0', handle: null });
    } else {
      const idx = spec.indexOf(':');
      const name = idx > 0 ? spec.slice(0, idx) : spec;
      const path = idx > 0 ? spec.slice(idx + 1) : spec;
      const handle = await loadNodePolicy(path, { table });
      participants.push({ name: `${name}(v${handle.info.featureVersion})`, handle });
    }
  }
  assert.ok(participants.length >= 2, '至少提供 2 个参战模型');

  const t0 = performance.now();
  console.log(`\n=== 长沙麻将多模型循环赛 (${participants.map((p) => p.name).join(' vs ')}, ${deals} 副牌/组, 鸟=${birdCounts.join('/')}) ===`);

  const n = participants.length;
  const mirrorSum = new Float64Array(n);
  const mirrorPairs = new Int32Array(n);

  // 1. 两两双向 1v3 / 3v1 镜像对抗（消除提款机效应的最硬指标）
  console.log('\n[1] 双向 1v3 / 3v1 镜像对抗（无弱手干扰）:');
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const assign1v3: [number, number, number, number][] = [
        [i, j, j, j], [j, i, j, j], [j, j, i, j], [j, j, j, i],
      ];
      const assign3v1: [number, number, number, number][] = [
        [j, i, i, i], [i, j, i, i], [i, i, j, i], [i, i, i, j],
      ];
      const r1 = await runSeries(participants, table, { label: '1v3', seatAssignments: assign1v3 }, deals, firstSeed + (i * 10 + j) * 10000, birdCounts, batchSize);
      const r2 = await runSeries(participants, table, { label: '3v1', seatAssignments: assign3v1 }, deals, firstSeed + (i * 10 + j) * 10000 + 5000, birdCounts, batchSize);
      const mirrorNet = 0.5 * (r1[i].meanNet + r2[i].meanNet);
      mirrorSum[i] += mirrorNet;
      mirrorSum[j] -= mirrorNet;
      mirrorPairs[i]++;
      mirrorPairs[j]++;
      console.log(
        `  ${participants[i].name} vs ${participants[j].name}: ` +
        `1v3=${r1[i].meanNet >= 0 ? '+' : ''}${r1[i].meanNet.toFixed(3)}±${r1[i].ci95.toFixed(3)}, ` +
        `3v1=${r2[i].meanNet >= 0 ? '+' : ''}${r2[i].meanNet.toFixed(3)}±${r2[i].ci95.toFixed(3)}, ` +
        `双向镜像=${mirrorNet >= 0 ? '+' : ''}${mirrorNet.toFixed(3)}/局`,
      );
    }
  }

  // 2. 两两 2v2 对家对抗
  console.log('\n[2] 两两 2v2 对家组队对抗:');
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const assign2v2: [number, number, number, number][] = [
        [i, j, i, j], [j, i, j, i],
      ];
      const r = await runSeries(participants, table, { label: '2v2', seatAssignments: assign2v2 }, deals, firstSeed + 500000 + (i * 10 + j) * 10000, birdCounts, batchSize);
      console.log(
        `  ${participants[i].name} vs ${participants[j].name}: ` +
        `${r[i].meanNet >= 0 ? '+' : ''}${r[i].meanNet.toFixed(3)}±${r[i].ci95.toFixed(3)}/局 ` +
        `(胡 ${(100 * r[i].winRate).toFixed(1)}% 大胡 ${(100 * r[i].dahuRate).toFixed(1)}% 放铳 ${(100 * r[i].dealInRate).toFixed(1)}%)`,
      );
    }
  }

  // 3. 四家混坐桌（>=4 模型时取前 4 名四座轮换）
  if (n >= 4) {
    console.log('\n[3] 四家混坐桌（1+1+1+1 四座轮换）:');
    const assign4: [number, number, number, number][] = [
      [0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2],
    ];
    const r4 = await runSeries(participants, table, { label: '4way', seatAssignments: assign4 }, deals, firstSeed + 900000, birdCounts, batchSize);
    for (let i = 0; i < 4; i++) {
      console.log(
        `  ${r4[i].name}: ${r4[i].meanNet >= 0 ? '+' : ''}${r4[i].meanNet.toFixed(3)}±${r4[i].ci95.toFixed(3)}/局 ` +
        `(胡 ${(100 * r4[i].winRate).toFixed(1)}% 大胡 ${(100 * r4[i].dahuRate).toFixed(1)}% 放铳 ${(100 * r4[i].dealInRate).toFixed(1)}%)`,
      );
    }
  }

  console.log('\n[综合双向镜像均分排名]');
  const ranked = participants
    .map((p, i) => ({ name: p.name, score: mirrorSum[i] / Math.max(1, mirrorPairs[i]) }))
    .sort((a, b) => b.score - a.score);
  ranked.forEach((r, idx) => console.log(`  #${idx + 1} ${r.name}: ${r.score >= 0 ? '+' : ''}${r.score.toFixed(3)}/局`));
  console.log(`总耗时: ${((performance.now() - t0) / 1000).toFixed(2)}s`);

  for (const p of participants) {
    if (p.handle) await p.handle.release();
  }
}

await main();
