import assert from 'node:assert/strict';
import test from 'node:test';
import { ACTION_COUNT, ACTION_ID, RuleAdapter } from '../engine/RuleAdapter.ts';
import { auditState } from '../engine/state.ts';
import { loadNodePolicy, loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import { chooseGen0 } from './gen0.ts';
import {
  buildTileReadingRadar,
  determinizeFromView,
  runMonteCarloSearch,
  shouldTriggerGen50MonteCarlo,
  shouldTriggerMonteCarlo,
  type SearchPolicyLike,
} from './monteCarlo.ts';

test('determinizeFromView 仅用公开视角生成守恒世界，交换对手真实暗牌结果不变且尊重亮牌与暗杠', () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  // 种子 387 起手有大四喜，申报亮牌并推进几步
  engine.step({ seat: 0, type: 'qishou_hu' });
  for (let i = 0; i < 8 && !engine.isTerminal(); i++) {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, (387 + s) % 5), s);
  }
  const seat = engine.getDecisionSeat();
  const view1 = engine.getPublicState(seat);

  // 偷换对手真实暗牌与牌墙，验证公开视角及采样器完全不依赖暗手真相（零透视）
  const swapped = engine.getOracleState();
  const oppSeat = (seat + 1) % 4;
  const swapIdx = swapped.wall.findIndex((t) => t !== swapped.seats[oppSeat].hand[0]);
  if (swapIdx >= 0) {
    [swapped.seats[oppSeat].hand[0], swapped.wall[swapIdx]] = [
      swapped.wall[swapIdx],
      swapped.seats[oppSeat].hand[0],
    ];
  }
  const view2 = new RuleAdapter(swapped, {}, table).getPublicState(seat);

  const det1 = determinizeFromView(view1, table, 42);
  const det2 = determinizeFromView(view2, table, 42);
  assert.ok(det1 && det2, '应成功构建合规采样沙盘');
  const st1 = det1.getOracleState();
  const st2 = det2.getOracleState();
  auditState(st1);
  assert.deepEqual(st1, st2, '交换对手真实暗手后同种子采样结果必须逐字节一致');
  assert.deepEqual(st1.seats[seat].hand, view1.hand);
  assert.equal(st1.seats[seat].drawnTile, view1.drawnTile);
  assert.equal(st1.wall.length, view1.wallRemaining);

  // 验证暗杠对手在公开视图 tiles=[] 时也能正确采样出 4 张暗杠牌并通过守恒审计
  const agEngine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  agEngine.step({ seat: 0, type: 'pass' });
  agEngine.step({ seat: 0, type: 'an_gang', tile: 21 });
  // 推进到 1 号位决策，此时 1 号位看不到 0 号位的暗杠牌码
  for (let i = 0; i < 6 && !agEngine.isTerminal(); i++) {
    const s = agEngine.getDecisionSeat();
    if (s === 1) break;
    const v = agEngine.getPublicState(s);
    agEngine.stepById(chooseGen0(v, table, 0), s);
  }
  if (!agEngine.isTerminal() && agEngine.getDecisionSeat() === 1) {
    const viewOpp = agEngine.getPublicState(1);
    assert.equal(viewOpp.players[0].melds[0].tiles.length, 0);
    const detOpp = determinizeFromView(viewOpp, table, 99);
    assert.ok(detOpp, '含他家隐藏暗杠的局面应能合法采样');
    const stOpp = detOpp.getOracleState();
    auditState(stOpp);
    assert.equal(stOpp.seats[0].melds[0].tiles.length, 4);
  }
});

test('runMonteCarloSearch 可批量评估 Top-3 候选、识别高净分动作并控制耗时', async () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(20261225, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  while (!engine.isTerminal() && engine.getPublicState(engine.getDecisionSeat()).turnPhase !== 'discard') {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, 0), s);
  }
  const seat = engine.getDecisionSeat();
  const view = engine.getPublicState(seat);
  const discardIds = view.legalActionIds.filter((id) => id < ACTION_ID.an_gang);
  assert.ok(discardIds.length >= 3, '出牌阶段应至少有 3 个候选打张');

  const cands = [
    { id: discardIds[0], prob: 0.48, logit: 1.0 },
    { id: discardIds[1], prob: 0.44, logit: 0.9 },
    { id: discardIds[2], prob: 0.08, logit: -0.5 },
  ];
  assert.equal(shouldTriggerMonteCarlo(view, cands), true, 'Top-1 概率 < 72% 应触发蒙特卡洛思考');
  assert.equal(
    shouldTriggerMonteCarlo(view, [
      { id: discardIds[0], prob: 0.91, logit: 4.0 },
      { id: discardIds[1], prob: 0.09, logit: 1.0 },
    ]),
    false,
    'Top-1 把握 > 72% 的常规弃牌不应触发长考',
  );

  // 构造模拟策略：给打掉第 2 个候选后的局面赋予显著更高的期望价值 (+6 分)，检验 MC 能否正确重排翻盘
  const targetDiscardedTile = discardIds[1] % 27;
  let batchCalls = 0;
  const mockPolicy: SearchPolicyLike = {
    async predict(views) {
      batchCalls++;
      return views.map((v) => {
        const lastMine = v.players[v.seatIndex].discards[v.players[v.seatIndex].discards.length - 1];
        return {
          id: v.legalActionIds[0] ?? 0,
          value: lastMine === targetDiscardedTile ? 6.0 : -1.0,
        };
      });
    },
  };

  const res = await runMonteCarloSearch(mockPolicy, view, table, cands, 0, {
    worlds: 6,
    topK: 3,
    seed: 777,
  });
  assert.equal(res.used, true);
  assert.equal(res.simulations, 18);
  assert.ok(batchCalls <= 1, `所有非终局叶子应打包在至多 1 次批量推理中（实际 ${batchCalls} 次）`);
  assert.equal(res.bestId, discardIds[1], 'MC 发现候选 #2 明显高出 +7 分时应将其重排为一选');
  const s1 = res.stats.get(discardIds[1])!;
  assert.ok(s1.mcValue > res.stats.get(discardIds[0])!.mcValue);
  assert.ok(Number.isFinite(s1.mcDealInRate) && Number.isFinite(s1.mcWinRate));
  assert.ok(res.radar && res.radar.opponents.length === 3, 'MC 思考应顺带输出三家读牌雷达');

  // 同一批世界、相同的强偏好，只有带 4.1 收益头的推理可以突破旧的分数上限。
  const sharp = [
    { ...cands[0], logit: 10, prob: 1 },
    { ...cands[1], logit: -2, prob: 0 },
  ];
  const guided = [{ ...sharp[0], actionQ: -1 }, { ...sharp[1], actionQ: 2 }];
  const options = { worlds: 6, seed: 777 };
  assert.equal(shouldTriggerMonteCarlo(view, sharp), false);
  assert.equal(shouldTriggerMonteCarlo(view, guided), true);
  assert.equal((await runMonteCarloSearch(mockPolicy, view, table, sharp, 0, options)).bestId, discardIds[0]);
  assert.equal((await runMonteCarloSearch(mockPolicy, view, table, guided, 0, options)).bestId, discardIds[1]);
  const tiePolicy = {
    /** 收益头单独看好次选时，推演持平应保留首选。 */
    async predict(batch: typeof view[]) {
      return batch.map(v => ({ id: v.legalActionIds[0], value: 0 }));
    },
  };
  assert.equal((await runMonteCarloSearch(tiePolicy, view, table, guided, 0, options)).bestId, discardIds[0]);
});

test('buildTileReadingRadar 零透视且能正常汇总三家风格与手牌危险度', () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  engine.step({ seat: 0, type: 'pass' });
  for (let i = 0; i < 10 && !engine.isTerminal(); i++) {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, 0), s);
  }
  const seat = engine.getDecisionSeat();
  const view1 = engine.getPublicState(seat);

  const swapped = engine.getOracleState();
  const oppSeat = (seat + 1) % 4;
  const swapIdx = swapped.wall.findIndex((t) => t !== swapped.seats[oppSeat].hand[0]);
  if (swapIdx >= 0) {
    [swapped.seats[oppSeat].hand[0], swapped.wall[swapIdx]] = [
      swapped.wall[swapIdx],
      swapped.seats[oppSeat].hand[0],
    ];
  }
  const view2 = new RuleAdapter(swapped, {}, table).getPublicState(seat);

  const r1 = buildTileReadingRadar(view1, table, { worlds: 12, seed: 2026, turnId: 9 });
  const r2 = buildTileReadingRadar(view2, table, { worlds: 12, seed: 2026, turnId: 9 });
  assert.ok(r1 && r2);
  assert.deepEqual(
    { opponents: r1.opponents, dangerHandTiles: r1.dangerHandTiles, worlds: r1.worlds },
    { opponents: r2.opponents, dangerHandTiles: r2.dangerHandTiles, worlds: r2.worlds },
    '交换对手真实暗手后读牌雷达输出必须完全一致（零透视）',
  );
  assert.equal(r1.opponents.length, 3);
  assert.deepEqual(
    r1.opponents.map((o) => o.relLabel),
    ['下家', '对家', '上家'],
  );
});

test('MC 三项升级：波次批量神经对手推演 + worldQ CVaR 尾风险规避 + Gen 5.0 收紧触发器 + gen2.4 实跑', async () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(20261229, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  while (!engine.isTerminal() && engine.getPublicState(engine.getDecisionSeat()).turnPhase !== 'discard') {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, 0), s);
  }
  const seat = engine.getDecisionSeat();
  const view = engine.getPublicState(seat);
  const discardIds = view.legalActionIds.filter((id) => id < ACTION_ID.an_gang);
  assert.ok(discardIds.length >= 3);

  // 1) Gen 5.0 收紧触发器：常规笃定手跳过，真正 50/50 或 actionQ 胶着或高危分歧才触发
  const lowDanger = new Float32Array(27).fill(0.02);
  const highDanger = new Float32Array(27).fill(0.02);
  highDanger[view.hand[0]] = 0.22;
  const qClear = new Float32Array(ACTION_COUNT).fill(-1);
  qClear[discardIds[0]] = 1.5;
  qClear[discardIds[1]] = 0.2;
  const qTight = new Float32Array(ACTION_COUNT).fill(-1);
  qTight[discardIds[0]] = 1.0;
  qTight[discardIds[1]] = 0.78;

  assert.equal(
    shouldTriggerGen50MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.78, logit: 2.2 },
        { id: discardIds[1], prob: 0.22, logit: 0.9 },
      ],
      lowDanger,
      qClear,
    ),
    false,
    'Gen 5.0 概率 78% 且 Q 差 1.3 分的清晰局应跳过搜索',
  );
  assert.equal(
    shouldTriggerGen50MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.49, logit: 1.1 },
        { id: discardIds[1], prob: 0.45, logit: 1.0 },
      ],
      lowDanger,
      qClear,
    ),
    true,
    'Gen 5.0 首选概率 < 55% 应触发搜索',
  );
  assert.equal(
    shouldTriggerGen50MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.74, logit: 2.0 },
        { id: discardIds[1], prob: 0.26, logit: 1.0 },
      ],
      lowDanger,
      qTight,
    ),
    true,
    'Gen 5.0 actionQ 前二差距 < 0.40 应触发搜索',
  );
  assert.equal(
    shouldTriggerGen50MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.92, logit: 4.0 },
        { id: discardIds[1], prob: 0.08, logit: 1.5 },
      ],
      highDanger,
      qClear,
    ),
    false,
    '高危局面下 Gen 5.0 已有 >85% 把握且 Q 优势明显时不应多此一举',
  );
  assert.equal(
    shouldTriggerGen50MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.72, logit: 2.0 },
        { id: discardIds[1], prob: 0.28, logit: 1.0 },
      ],
      highDanger,
      qClear,
    ),
    true,
    '高危且概率 < 85% 的攻防分歧局应触发搜索',
  );

  // 2) worldQ CVaR 桶 3 尾风险规避 + 波次批量神经对手推演
  const cands = [
    { id: discardIds[0], prob: 0.52, logit: 1.1, actionQ: 0.5 },
    { id: discardIds[1], prob: 0.48, logit: 1.0, actionQ: 0.5 },
  ];
  const tieLeafPolicy: SearchPolicyLike = {
    async predict(views) {
      return views.map((v) => ({ id: v.legalActionIds[0] ?? 0, value: 0.5 }));
    },
  };
  let oppBatchCalls = 0;
  let oppTotalViews = 0;
  const mockOpp: SearchPolicyLike = {
    async predict(views) {
      oppBatchCalls++;
      oppTotalViews += views.length;
      return views.map((v) => ({ id: chooseGen0(v, table, 0), value: 0 }));
    },
  };
  const worldQ = new Float32Array(4 * ACTION_COUNT).fill(0);
  // 候选 0 在最惨 20% CVaR 世界会大亏 -6 分，候选 1 稳健为 0 分
  worldQ[3 * ACTION_COUNT + discardIds[0]] = -6.0;
  worldQ[3 * ACTION_COUNT + discardIds[1]] = 0.0;
  const worldWeights = new Float32Array([0.35, 0.25, 0.2, 0.2]);

  const resCvar = await runMonteCarloSearch(tieLeafPolicy, view, table, cands, 0.5, {
    worlds: 16,
    topK: 2,
    selectionMode: 'expected_value',
    priorWeight: 4.5,
    opponentPolicy: mockOpp,
    handEstimate: new Float32Array(81).fill(0.08),
    waitEstimate: new Float32Array(81).fill(0.02),
    oppTenpai: new Float32Array([0.4, 0.2, 0.1]),
    oppThreat: new Float32Array([0.5, 0.2, 0.1]),
    worldWeights,
    worldQ,
    includeRadar: false,
    seed: 202612,
  });
  assert.equal(resCvar.used, true);
  assert.equal(resCvar.simulations, 32);
  assert.ok(oppBatchCalls >= 1 && oppBatchCalls <= 4, `神经对手推演应按波次批量调用 (实际 ${oppBatchCalls} 次)`);
  assert.ok(oppTotalViews >= 16, `应批量覆盖 16 个暗牌世界的对手动作 (实际 ${oppTotalViews} 步)`);
  assert.equal(resCvar.bestId, discardIds[1], '均值持平时 CVaR 桶 3 尾风险更低的候选 1 应胜出');

  // 3) multiCircle=true 真多圈推演（推满 16 步约 4 圈不早停、不重复计数，对齐离线 Gen 5.1 标定）
  let mcMultiWaves = 0;
  let mcMultiSelfCalls = 0;
  let maxLeafDiscards = 0;
  const initMyDiscards = view.players[seat].discards.length;
  const multiLeafPolicy: SearchPolicyLike = {
    async predict(views) {
      for (const v of views) {
        maxLeafDiscards = Math.max(maxLeafDiscards, v.players[seat].discards.length);
      }
      return views.map((v) => ({ id: v.legalActionIds[0] ?? 0, value: 0.5 }));
    },
  };
  const multiOpp: SearchPolicyLike = {
    async predict(views) {
      mcMultiWaves++;
      for (const v of views) {
        if (v.seatIndex === seat) mcMultiSelfCalls++;
      }
      return views.map((v) => ({ id: chooseGen0(v, table, 0), value: 0 }));
    },
  };
  const resMulti = await runMonteCarloSearch(multiLeafPolicy, view, table, cands, 0.5, {
    worlds: 8,
    topK: 2,
    selectionMode: 'combined',
    multiCircle: true,
    maxSteps: 16,
    opponentPolicy: multiOpp,
    includeRadar: false,
    seed: 202614,
  });
  assert.equal(resMulti.used, true);
  assert.equal(resMulti.simulations, 16);
  assert.ok(mcMultiWaves >= 8, `multiCircle=true 应跨多圈推演至少 8 波 (实际 ${mcMultiWaves})`);
  assert.ok(mcMultiSelfCalls >= 8, `multiCircle=true 中间回到本座应继续续打而非 1 圈早停 (实际本座续打 ${mcMultiSelfCalls} 步)`);
  assert.ok(
    maxLeafDiscards >= initMyDiscards + 3,
    `multiCircle=true 叶子应推进多巡出牌 (初始 ${initMyDiscards} -> 叶子最大 ${maxLeafDiscards})`,
  );
  for (const cand of cands) {
    const st = resMulti.stats.get(cand.id)!;
    assert.equal(st.samples, 8, `multiCircle=true 每个候选样本数必须严格等于世界数 8，禁止重复计数 (实际 ${st.samples})`);
  }

  // 4) 真实加载 models/gen2.4 端到端实跑 16 信念世界多圈推演
  const gen24 = await loadNodePolicy('models/gen2.4', { table });
  try {
    const resRealOpp = await runMonteCarloSearch(tieLeafPolicy, view, table, cands, 0.5, {
      worlds: 16,
      topK: 2,
      selectionMode: 'combined',
      multiCircle: true,
      maxSteps: 16,
      priorWeight: 4.5,
      maxBudgetMs: 1800,
      opponentPolicy: gen24,
      handEstimate: new Float32Array(81).fill(0.08),
      worldWeights,
      worldQ,
      includeRadar: false,
      seed: 202613,
    });
    assert.equal(resRealOpp.used, true, '挂载真实 models/gen2.4 对手应顺利完成 16 世界多圈推演');
    assert.equal(resRealOpp.simulations, 32);
  } finally {
    await gen24.release();
  }
});
