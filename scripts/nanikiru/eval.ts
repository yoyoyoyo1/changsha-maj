import { strict as assert } from 'node:assert';
import { performance } from 'node:perf_hooks';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import { RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState } from '../../src/mahjong-core/engine/state.ts';
import type { PlayerView } from '../../src/mahjong-core/features/encoder.ts';
import { loadNodePolicy } from '../../src/mahjong-core/inference/nodePolicy.ts';

interface MatchSlot {
  game: RuleAdapter;
  seed: number;
  dealIndex: number;
  modelSeat: number;
}

/** 独立种子四座轮换评估：同一手牌让模型分别坐 0/1/2/3 号位对抗三家 Gen 0，消除起手牌运方差。 */
async function main() {
  const flags = process.argv.slice(2);
  const modelArg = flags.find((f) => f.startsWith('--model='))?.slice(8) ?? 'models/gen1';
  const deals = Number(flags.find((f) => f.startsWith('--deals='))?.slice(8) ?? 100);
  const firstSeed = Number(flags.find((f) => f.startsWith('--seed='))?.slice(7) ?? 30261223);
  const batchSize = Number(flags.find((f) => f.startsWith('--batch='))?.slice(8) ?? 16);
  const birdRaw = Number(flags.find((f) => f.startsWith('--birds='))?.slice(8) ?? 4);
  assert.ok(birdRaw === 0 || birdRaw === 2 || birdRaw === 4 || birdRaw === 6, '--birds 必须为 0/2/4/6');
  const birdCount: 0 | 2 | 4 | 6 = birdRaw;
  assert.ok(Number.isInteger(deals) && deals >= 1, '--deals 必须为正整数');
  assert.ok(Number.isInteger(batchSize) && batchSize >= 1, '--batch 必须为正整数');

  const t0 = performance.now();
  const handle = await loadNodePolicy(modelArg);
  const loadMs = performance.now() - t0;
  console.log(
    `[Eval] 已加载模型 ${handle.modelPath} (epoch=${handle.info.epoch ?? '?'}, sha256=${handle.info.sha256.slice(0, 12)}, 加载耗时 ${loadMs.toFixed(0)}ms)`,
  );

  const totalRounds = deals * 4;
  const dealNetScores = new Float64Array(deals);
  let onnxDecisions = 0;
  let onnxBatches = 0;
  let onnxInferMs = 0;
  let illegalCount = 0;
  let modelWins = 0;
  let modelDaHu = 0;
  let modelDealIns = 0;
  let gen0Wins = 0;
  let gen0DealIns = 0;
  let draws = 0;
  let modelTotalNet = 0;

  const jobs: Array<{ seed: number; dealIndex: number; modelSeat: number }> = [];
  for (let d = 0; d < deals; d++) {
    const seed = firstSeed + d;
    for (let seat = 0; seat < 4; seat++) {
      jobs.push({ seed, dealIndex: d, modelSeat: seat });
    }
  }

  let nextJob = 0;
  const active: MatchSlot[] = [];
  const spawnNext = () => {
    while (active.length < batchSize && nextJob < jobs.length) {
      const job = jobs[nextJob++];
      const game = new RuleAdapter(
        job.seed,
        { dealerSeat: job.dealIndex % 4, kamoMode: job.dealIndex % 8 < 4, birdCount },
        handle.table,
      );
      active.push({ game, ...job });
    }
  };

  const evalStart = performance.now();
  spawnNext();

  while (active.length > 0) {
    const pendingViews: PlayerView[] = [];
    const pendingSlots: MatchSlot[] = [];

    // 先推进所有 Gen 0 座位直到每个活跃牌局都轮到模型决策或终局
    for (let i = active.length - 1; i >= 0; i--) {
      const slot = active[i];
      while (!slot.game.isTerminal()) {
        const seat = slot.game.getDecisionSeat();
        const view = slot.game.getPublicState(seat);
        if (seat === slot.modelSeat) {
          pendingViews.push(view);
          pendingSlots.push(slot);
          break;
        }
        const style = (slot.seed + seat) % 5;
        const id = chooseGen0(view, handle.table, style);
        slot.game.step(decodeAction(view, id));
      }

      if (slot.game.isTerminal()) {
        const end = slot.game.getOracleState();
        auditState(end);
        const res = end.result!;
        const delta = res.scoreDeltas[slot.modelSeat];
        modelTotalNet += delta;
        dealNetScores[slot.dealIndex] += delta / 4;
        if (res.wins.length === 0) {
          draws++;
        } else {
          for (const w of res.wins) {
            if (w.winnerSeat === slot.modelSeat) {
              modelWins++;
              if (w.fanNames.some((f) => f !== '平胡')) modelDaHu++;
            } else {
              gen0Wins++;
            }
          }
          if (res.loserSeat !== null) {
            if (res.loserSeat === slot.modelSeat) modelDealIns++;
            else gen0DealIns++;
          }
        }
        active.splice(i, 1);
      }
    }

    if (pendingViews.length > 0) {
      const tInf = performance.now();
      const preds = await handle.predict(pendingViews);
      onnxInferMs += performance.now() - tInf;
      onnxDecisions += pendingViews.length;
      onnxBatches++;

      for (let i = 0; i < pendingViews.length; i++) {
        const slot = pendingSlots[i];
        const view = pendingViews[i];
        const pred = preds[i];
        if (!view.legal_action_mask[pred.id]) {
          illegalCount++;
          throw new Error(`非法动作: seed=${slot.seed} seat=${slot.modelSeat} id=${pred.id}`);
        }
        slot.game.step(pred.action);
      }
    }

    spawnNext();
  }

  const totalSec = (performance.now() - evalStart) / 1000;
  const meanNet = modelTotalNet / totalRounds;
  let sqDiff = 0;
  for (let d = 0; d < deals; d++) {
    const diff = dealNetScores[d] - meanNet;
    sqDiff += diff * diff;
  }
  const se = deals > 1 ? Math.sqrt(sqDiff / (deals * (deals - 1))) : 0;
  const ci95 = 1.96 * se;

  console.log('\n=== Gen 1 ONNX vs Gen 0 独立种子轮换对战结果 ===');
  console.log(`种子范围: ${firstSeed}..${firstSeed + deals - 1} (${deals} 副牌 × 4 座轮换 = ${totalRounds} 局, 抓${birdCount}鸟)`);
  console.log(`非法动作数: ${illegalCount}`);
  console.log(`模型平均净分/局: ${meanNet >= 0 ? '+' : ''}${meanNet.toFixed(3)} ± ${ci95.toFixed(3)} (95% CI)`);
  console.log(
    `胡牌率: 模型 ${(100 * modelWins / totalRounds).toFixed(2)}% (大胡 ${(100 * modelDaHu / totalRounds).toFixed(2)}%)` +
    ` vs Gen 0 场均 ${(100 * gen0Wins / (totalRounds * 3)).toFixed(2)}%`,
  );
  console.log(
    `放铳率: 模型 ${(100 * modelDealIns / totalRounds).toFixed(2)}%` +
    ` vs Gen 0 场均 ${(100 * gen0DealIns / (totalRounds * 3)).toFixed(2)}% | 荒庄 ${(100 * draws / totalRounds).toFixed(2)}%`,
  );
  console.log(
    `推理统计: ${onnxDecisions.toLocaleString()} 次决策 / ${onnxBatches.toLocaleString()} 批, ` +
    `ONNX 净耗时 ${(onnxInferMs / 1000).toFixed(2)}s (${(onnxDecisions / (onnxInferMs / 1000)).toFixed(0)} dec/s, ${(onnxInferMs / Math.max(1, onnxDecisions)).toFixed(2)} ms/dec), ` +
    `总耗时 ${totalSec.toFixed(2)}s`,
  );

  await handle.release();
}

await main();
