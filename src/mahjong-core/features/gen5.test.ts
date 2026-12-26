import { strict as assert } from 'node:assert';
import test from 'node:test';
import { labelGen5, LABEL5_WIDTH } from '../ai/gen5Labels.ts';
import { RuleAdapter, ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION } from '../engine/RuleAdapter.ts';
import {
  CHANNELS_V4,
  CHANNELS_V5,
  FEATURE_VERSION_V5,
  PUBLIC_BYTES_V4,
  PUBLIC_BYTES_V5,
  SEQ_DIM_V5,
  SEQ_LEN_V5,
  encodeBatch,
  encodeEventSequenceV5,
  packPublicV4,
  packPublicV5,
  unpackPublicV4,
  unpackPublicV5,
} from './encoder.ts';
import { loadPolicy, type ModelInfo } from '../inference/onnx.ts';
import { loadNodePolicy, loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import { buildWasmSimdKernelBytes, getWasmSimdKernel } from '../inference/wasmSimdKernel.ts';
import { evaluateGen51SearchGate } from '../ai/monteCarlo.ts';
import { decideWithDifficulty } from '../ai/difficultyPolicy.ts';
import { computeDenoisedScoreDeltas, expectedBirdMultiplier } from '../../../scripts/nanikiru/ppoBridge.ts';

const table = loadOrBuildSuitTable();

test('Wasm SIMD128 二进制内核通过 WebAssembly.validate 且 sgemmNN/sgemmNT 数值精确对齐', () => {
  const bytes = buildWasmSimdKernelBytes(32);
  assert.equal(WebAssembly.validate(bytes), true, '生成的 .wasm 二进制模块必须合法');
  const kernel = getWasmSimdKernel();
  assert.ok(kernel, 'Node 24 环境应成功编译 Wasm SIMD128 内核');

  const cases = [
    { M: 17, N: 31, K: 29 },
    { M: 27, N: 320, K: 136 },
    { M: 9, N: 64, K: 96 },
  ];
  for (const { M, N, K } of cases) {
    const A = new Float32Array(M * K);
    const B_nn = new Float32Array(K * N);
    const B_nt = new Float32Array(N * K);
    for (let i = 0; i < A.length; i++) A[i] = Math.sin(i * 0.37) * 0.5;
    for (let i = 0; i < B_nn.length; i++) B_nn[i] = Math.cos(i * 0.29) * 0.5;
    for (let n = 0; n < N; n++) {
      for (let k = 0; k < K; k++) B_nt[n * K + k] = B_nn[k * N + n];
    }

    const ref = new Float32Array(M * N);
    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        let s = 0;
        for (let k = 0; k < K; k++) s += A[m * K + k] * B_nn[k * N + n];
        ref[m * N + n] = s;
      }
    }

    const outNN = new Float32Array(M * N);
    const outNT = new Float32Array(M * N);
    kernel.sgemmNN(M, N, K, A, 0, B_nn, 0, outNN, 0);
    kernel.sgemmNT(M, N, K, A, 0, B_nt, 0, outNT, 0);

    let errNN = 0;
    let errNT = 0;
    for (let i = 0; i < ref.length; i++) {
      errNN = Math.max(errNN, Math.abs(outNN[i] - ref[i]));
      errNT = Math.max(errNT, Math.abs(outNT[i] - ref[i]));
    }
    assert.ok(errNN < 1e-4, `sgemmNN 误差过大 (${M}x${N}x${K}): ${errNN}`);
    assert.ok(errNT < 1e-4, `sgemmNT 误差过大 (${M}x${N}x${K}): ${errNT}`);
  }
});

test('V5 136 通道前缀与 V4 逐位一致，抓鸟余牌密度归一化正确，32 步事件序列无 NaN', () => {
  const game = new RuleAdapter(20260501, { birdCount: 2, kamoMode: false }, table);
  const rowV4 = new Uint8Array(PUBLIC_BYTES_V4);
  const rowV5 = new Uint8Array(PUBLIC_BYTES_V5);
  const seq = new Float32Array(SEQ_LEN_V5 * SEQ_DIM_V5);

  let checkedSteps = 0;
  while (!game.isTerminal() && checkedSteps < 40) {
    const seat = game.getDecisionSeat();
    const view = game.getPublicState(seat);
    packPublicV4(view, table, rowV4);
    packPublicV5(view, table, rowV5);
    const u4 = unpackPublicV4(rowV4);
    const u5 = unpackPublicV5(rowV5);
    assert.equal(u5.features.length, CHANNELS_V5 * 27);

    // 前 108 通道与 V4 严格逐位一致（允许旧 V4/4.1 对手零拷贝切片）
    for (let i = 0; i < CHANNELS_V4 * 27; i++) {
      assert.equal(u5.features[i], u4.features[i], `V5 与 V4 通道 ${Math.floor(i / 27)} 不一致`);
    }
    // 抓鸟余牌密度 ch 116..119 之和应约为 1.0
    const birdSum =
      u5.features[116 * 27] +
      u5.features[117 * 27] +
      u5.features[118 * 27] +
      u5.features[119 * 27];
    assert.ok(Math.abs(birdSum - 1.0) < 0.03, `抓鸟余牌密度之和异常: ${birdSum}`);

    encodeEventSequenceV5(view, seq, 0);
    assert.ok(seq.every(Number.isFinite));
    game.step(view.legalActions[0]);
    checkedSteps++;
  }
  assert.ok(checkedSteps >= 20);
});

test('Gen 5.0 精确放铳反事实标签 (dealin_target) 与实际点炮终局去噪分完全一致（含起手胡基准）', () => {
  const row = new Float32Array(LABEL5_WIDTH);
  let verifiedDealin = 0;

  for (let seed = 700001; seed < 700060 && verifiedDealin < 10; seed++) {
    const game = new RuleAdapter(seed, { birdCount: 2, kamoMode: false }, table);
    while (!game.isTerminal()) {
      const seat = game.getDecisionSeat();
      const view = game.getPublicState(seat);
      labelGen5(row, game, view, table, expectedBirdMultiplier, -1);

      if (view.turnPhase === 'discard') {
        for (const act of view.legalActions) {
          if (act.type !== 'discard') continue;
          const t = act.tile;
          if (row[1 + t] > 0.5) {
            // 克隆引擎真的打出该炮牌，让所有能胡的对手全部选择胡牌，核对精确去噪分
            const sim = game.clone();
            sim.step(act);
            while (!sim.isTerminal() && sim.getPublicState(sim.getDecisionSeat()).turnPhase === 'react') {
              const rs = sim.getDecisionSeat();
              const rv = sim.getPublicState(rs);
              const huAct = rv.legalActions.find((a) => a.type === 'hu');
              sim.step(huAct ?? rv.legalActions.find((a) => a.type === 'pass')!);
            }
            assert.equal(sim.isTerminal(), true, '点炮后全部胡牌应立刻终局');
            const actualDenoised = computeDenoisedScoreDeltas(sim.peekOracleState())[seat];
            const predicted = row[28 + t];
            assert.ok(
              Math.abs(actualDenoised - predicted) < 1e-4,
              `精确放铳去噪分偏移: seed=${seed} actual=${actualDenoised} predicted=${predicted} pastQishou=${row[59]}`,
            );
            verifiedDealin++;
            break;
          }
        }
      }
      game.step(view.legalActions[0]);
    }
  }
  assert.ok(verifiedDealin >= 5, `未能采到足够点炮样本: ${verifiedDealin}`);
});

test('onnx.ts 支持 Gen 5.0 (featureVersion=5, channels=136) 事件序列输入与 13 项输出校验', async () => {
  const game = new RuleAdapter(20260509, { birdCount: 2, kamoMode: false }, table);
  const view = game.getPublicState(game.getDecisionSeat());
  const bytes = new Uint8Array([1, 2, 3, 4]);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const sha256 = Array.from(hash, (b) => b.toString(16).padStart(2, '0')).join('');

  let sawEventsDims: number[] | null = null;
  const fakeRuntime = {
    Tensor: class {
      type: 'float32';
      data: Float32Array;
      dims: number[];
      constructor(type: 'float32', data: Float32Array, dims: number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
    },
    InferenceSession: {
      async create() {
        return {
          async run(feeds: Record<string, { data: Float32Array; dims: number[] }>) {
            sawEventsDims = feeds.events?.dims ?? null;
            const b = feeds.features.dims[0];
            const mk = (w: number, fill = 0) => ({ data: new Float32Array(b * w).fill(fill), dims: [b, w] });
            const logits = new Float32Array(b * ACTION_COUNT).fill(-1e9);
            const firstLegal = view.legalActionIds[0];
            logits[firstLegal] = 2.0;
            return {
              logits: { data: logits, dims: [b, ACTION_COUNT] },
              value: mk(1, 0.5),
              embedding: mk(128, 0.1),
              action_q: mk(ACTION_COUNT, 0.2),
              danger: mk(27, 0.05),
              opponent_discard: mk(81, 1 / 27),
              meld_plan: mk(108, 1 / 27),
              hand_estimate: mk(81, 0.1),
              wait_estimate: mk(81, 0.02),
              opp_tenpai: mk(3, 0.2),
              opp_threat: mk(3, 0.3),
              world_weights: mk(4, 0.25),
              world_q: mk(684, 0.1),
            };
          },
          async release() {},
        };
      },
    },
  };

  const info: ModelInfo = {
    arch: 'gen5',
    sha256,
    featureVersion: FEATURE_VERSION_V5,
    actionVersion: ACTION_SPACE_VERSION,
    actionIds: { ...ACTION_ID },
    channels: CHANNELS_V5,
    tiles: 27,
    actionCount: ACTION_COUNT,
    embeddingSize: 128,
    smoke: false,
  };
  const policy = await loadPolicy(fakeRuntime, bytes, info, table);
  const [pred] = await policy.predict([view]);
  assert.deepEqual(sawEventsDims, [1, SEQ_LEN_V5, SEQ_DIM_V5]);
  assert.equal(pred.id, view.legalActionIds[0]);
  assert.equal(pred.oppTenpai?.length, 3);
  assert.equal(pred.oppThreat?.length, 3);
  assert.equal(pred.worldWeights?.length, 4);
  assert.equal(pred.worldQ?.length, 684);
  const batchCheck = encodeBatch([view], table, FEATURE_VERSION_V5);
  assert.equal(batchCheck.events?.length, SEQ_LEN_V5 * SEQ_DIM_V5);
  await policy.release();
});

test('Wasm SIMD128 实跑现网 Gen 4.2 Hakugin FP16 ONNX 推理通过且输出合法有限', async () => {
  const handle = await loadNodePolicy('models/gen42', { table });
  const game = new RuleAdapter(20260512, { birdCount: 2, kamoMode: false }, table);
  // 推进 8 步到中盘
  for (let i = 0; i < 8 && !game.isTerminal(); i++) {
    const v = game.getPublicState(game.getDecisionSeat());
    game.step(v.legalActions[0]);
  }
  const view = game.getPublicState(game.getDecisionSeat());
  // 预热 1 次 + 测 5 次平均耗时
  const [warm] = await handle.predict([view]);
  assert.equal(view.legal_action_mask[warm.id], 1);
  assert.ok(Number.isFinite(warm.value));
  const t0 = performance.now();
  for (let i = 0; i < 5; i++) {
    const [p] = await handle.predict([view]);
    assert.equal(p.id, warm.id);
  }
  const avgMs = (performance.now() - t0) / 5;
  assert.ok(avgMs < 500, `Wasm SIMD128 推理耗时异常: ${avgMs.toFixed(1)}ms`);
  await handle.release();
});

test('Gen 5.1 十六头 ONNX 加载与元认知自适应搜索门控（开/关/动态世界数）校验通过', async () => {
  const game = new RuleAdapter(20260521, { birdCount: 2, kamoMode: false }, table);
  // 推进到普通自由出牌阶段
  while (!game.isTerminal()) {
    const v = game.getPublicState(game.getDecisionSeat());
    if (v.turnPhase === 'discard' && v.legalActions.length >= 3 && !v.legal_action_mask[ACTION_ID.hu]) break;
    game.step(v.legalActions[0]);
  }
  const view = game.getPublicState(game.getDecisionSeat());
  const cands = view.legalActionIds.slice(0, 3).map((id, i) => ({
    id,
    prob: i === 0 ? 0.55 : 0.22,
    logit: i === 0 ? 1.2 : 0.3,
  }));

  // 无 searchGain 字段（旧模型）返回 null 回退启发式
  assert.equal(evaluateGen51SearchGate(view, cands, {}), null);

  // 搜索收益为负或极低 -> 果断关闭搜索
  assert.deepEqual(
    evaluateGen51SearchGate(view, cands, { searchGain: -0.25, searchFlipProb: 0.4, thinkBudget: 0.9 }),
    { trigger: false, worlds: 0, budgetMs: 0 },
  );
  // 改选概率极低 -> 无需浪费算力
  assert.deepEqual(
    evaluateGen51SearchGate(view, cands, { searchGain: 0.4, searchFlipProb: 0.05, thinkBudget: 0.8 }),
    { trigger: false, worlds: 0, budgetMs: 0 },
  );
  // 明显正收益 -> 按 thinkBudget 动态分配 16 / 20 / 24 信念世界，并区分有无神经对手的时间预算
  assert.deepEqual(
    evaluateGen51SearchGate(view, cands, { searchGain: 0.15, searchFlipProb: 0.3, thinkBudget: 0.25 }),
    { trigger: true, worlds: 16, budgetMs: 420 },
  );
  assert.deepEqual(
    evaluateGen51SearchGate(view, cands, { searchGain: 0.45, searchFlipProb: 0.5, thinkBudget: 0.55 }),
    { trigger: true, worlds: 20, budgetMs: 560 },
  );
  assert.deepEqual(
    evaluateGen51SearchGate(view, cands, { searchGain: 1.2, searchFlipProb: 0.75, thinkBudget: 0.88 }),
    { trigger: true, worlds: 24, budgetMs: 720 },
  );
  assert.deepEqual(
    evaluateGen51SearchGate(view, cands, {
      searchGain: 1.2,
      searchFlipProb: 0.75,
      thinkBudget: 0.88,
      hasNeuralOpponent: true,
    }),
    { trigger: true, worlds: 24, budgetMs: 1800 },
  );

  // 端到端校验 onnx.ts (arch='gen51') 16 输出与 decideWithDifficulty 自动关搜索
  const bytes = new Uint8Array([5, 1, 5, 1]);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const sha256 = Array.from(hash, (b) => b.toString(16).padStart(2, '0')).join('');
  const fakeRuntime = {
    Tensor: class {
      type: 'float32';
      data: Float32Array;
      dims: number[];
      constructor(type: 'float32', data: Float32Array, dims: number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
    },
    InferenceSession: {
      async create() {
        return {
          async run(feeds: Record<string, { data: Float32Array; dims: number[] }>) {
            const b = feeds.features.dims[0];
            const mk = (w: number, fill = 0) => ({ data: new Float32Array(b * w).fill(fill), dims: [b, w] });
            const logits = new Float32Array(b * ACTION_COUNT).fill(-1e9);
            for (const id of view.legalActionIds) logits[id] = 0.2;
            logits[view.legalActionIds[0]] = 0.5;
            return {
              logits: { data: logits, dims: [b, ACTION_COUNT] },
              value: mk(1, 0.3),
              embedding: mk(128, 0.1),
              action_q: mk(ACTION_COUNT, 0.1),
              danger: mk(27, 0.2),
              opponent_discard: mk(81, 1 / 27),
              meld_plan: mk(108, 1 / 27),
              hand_estimate: mk(81, 0.1),
              wait_estimate: mk(81, 0.02),
              opp_tenpai: mk(3, 0.2),
              opp_threat: mk(3, 0.2),
              world_weights: mk(4, 0.25),
              world_q: mk(684, 0.1),
              search_gain: mk(1, -0.15),       // 元认知预测“开搜索反而亏分”
              search_flip_prob: mk(1, 0.4),
              think_budget: mk(1, 0.0),
            };
          },
          async release() {},
        };
      },
    },
  };
  const policy = await loadPolicy(
    fakeRuntime,
    bytes,
    {
      arch: 'gen51',
      sha256,
      featureVersion: FEATURE_VERSION_V5,
      actionVersion: ACTION_SPACE_VERSION,
      actionIds: { ...ACTION_ID },
      channels: CHANNELS_V5,
      tiles: 27,
      actionCount: ACTION_COUNT,
      embeddingSize: 128,
      smoke: false,
    },
    table,
  );
  const [pred] = await policy.predict([view]);
  assert.ok(Math.abs((pred.searchGain ?? 0) - (-0.15)) < 1e-6);
  assert.ok(Math.abs((pred.searchFlipProb ?? 0) - 0.4) < 1e-6);
  assert.equal(pred.thinkBudget, 0);

  // 即使 enableMC=true 且 danger=0.2、logits 很接近，Gen 5.1 预测 searchGain=-0.15 也应自动关闭搜索！
  const res = await decideWithDifficulty({ ...policy, table }, view, 'quehao', { enableMC: true, table });
  assert.equal(res.usedMC, false, 'searchGain < 0 时 Gen 5.1 应自动关闭在线搜索');
  await policy.release();

  // 验证 Gen 5.1 自主开启蒙特卡洛（无需外部传 enableMC=true）：满血档 quehao 自主触发 20 世界，低档位与显式 false 保持关闭
  let autoMetaGain = 0.55;
  let autoMetaFlip = 0.65;
  let autoMetaBudget = 0.55;
  let lazyOppLoaded = 0;
  const autoPolicy = {
    table,
    async predict(views: typeof view[]) {
      return views.map((v) => {
        const logits = new Float32Array(ACTION_COUNT).fill(-1e9);
        const actionQ = new Float32Array(ACTION_COUNT).fill(0);
        for (const id of v.legalActionIds) logits[id] = 0.2;
        if (v.legalActionIds.length > 0) logits[v.legalActionIds[0]] = 0.5;
        return {
          id: v.legalActionIds[0] ?? 0,
          action: v.legalActions[0] ?? { seat: v.seatIndex, type: 'pass' as const },
          value: 0.2,
          logits,
          actionQ,
          danger: new Float32Array(27).fill(0.05),
          handEstimate: new Float32Array(81).fill(0.07),
          waitEstimate: new Float32Array(81).fill(0.02),
          oppTenpai: new Float32Array(3).fill(0.2),
          oppThreat: new Float32Array(3).fill(0.2),
          worldWeights: new Float32Array([0.4, 0.3, 0.15, 0.15]),
          worldQ: new Float32Array(4 * ACTION_COUNT).fill(0.1),
          searchGain: autoMetaGain,
          searchFlipProb: autoMetaFlip,
          thinkBudget: autoMetaBudget,
        };
      });
    },
  };
  const mockOppPolicy = {
    async predict(views: typeof view[]) {
      return views.map((v) => ({ id: v.legalActionIds[0] ?? 0, value: 0 }));
    },
  };
  const lazyOpp = async () => {
    lazyOppLoaded++;
    return mockOppPolicy;
  };

  // 1) 未传 enableMC（默认 auto）：quehao 自主开启 20 世界 MC 并按需加载神经对手
  const autoRes = await decideWithDifficulty(autoPolicy, view, 'quehao', {
    table,
    seed: 5151,
    opponentPolicy: lazyOpp,
  });
  assert.equal(autoRes.usedMC, true, 'Gen 5.1 在 quehao 满血档应自主开启蒙特卡洛');
  assert.ok((autoRes.mcResult?.simulations ?? 0) >= 40, 'thinkBudget=0.55 应展开 20 个信念世界');
  assert.equal(lazyOppLoaded, 1);

  // 2) 低中档位（queshi / quejie）即使使用 Gen 5.1 也不触发 MC，保持难度分层与极速
  const midRes = await decideWithDifficulty(autoPolicy, view, 'quejie', {
    table,
    seed: 5151,
    opponentPolicy: lazyOpp,
  });
  assert.equal(midRes.usedMC, false, '非满血档位不应自主开启 MC');
  assert.equal(lazyOppLoaded, 1, '未触发 MC 时不得调用对手懒加载器');

  // 3) 显式 enableMC=false 仍可硬关闭搜索（便于纯直觉评测）
  const offRes = await decideWithDifficulty(autoPolicy, view, 'quehao', {
    enableMC: false,
    table,
    seed: 5151,
    opponentPolicy: lazyOpp,
  });
  assert.equal(offRes.usedMC, false, '显式 enableMC=false 必须关闭 MC');
  assert.equal(lazyOppLoaded, 1);

  // 4) 当 Gen 5.1 判断 searchGain 偏低时，auto 模式下自主关搜索且不加载对手
  autoMetaGain = 0.01;
  autoMetaFlip = 0.05;
  autoMetaBudget = 0.0;
  const skipRes = await decideWithDifficulty(autoPolicy, view, 'quehao', {
    enableMC: 'auto',
    table,
    seed: 5151,
    opponentPolicy: lazyOpp,
  });
  assert.equal(skipRes.usedMC, false, 'searchGain<=0.06 时 Gen 5.1 应自主跳过搜索');
  assert.equal(lazyOppLoaded, 1);
});
