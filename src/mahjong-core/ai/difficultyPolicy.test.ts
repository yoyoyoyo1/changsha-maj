import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AI_DIFFICULTY_CONFIGS,
  AI_DIFFICULTY_ORDER,
  DEFAULT_AI_DIFFICULTY,
  normalizeAIDifficulty,
} from '../../shared/difficultyConfig.ts';
import {
  ACTION_COUNT,
  ACTION_ID,
  ACTION_SPACE_VERSION,
  RuleAdapter,
  decodeAction,
} from '../engine/RuleAdapter.ts';
import type { PlayerView } from '../features/encoder.ts';
import { loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import { chooseGen0 } from './gen0.ts';
import {
  createSeededRng,
  decideWithDifficulty,
  selectActionByDifficultySync,
  selectGen41MCCandidates,
  type DifficultyPolicyLike,
  type DifficultyPredictionInput,
} from './difficultyPolicy.ts';
import {
  runMonteCarloSearch,
  shouldTriggerGen41MonteCarlo,
} from './monteCarlo.ts';

function makeMockView(
  legalIds: number[],
  overrides: Partial<PlayerView> = {},
): PlayerView {
  const mask = new Uint8Array(ACTION_COUNT);
  for (const id of legalIds) mask[id] = 1;
  return {
    seatIndex: 0,
    dealerSeat: 0,
    dice: [3, 4],
    wallRemaining: 30,
    seaTile: null,
    turnPhase: 'discard',
    currentTurnSeat: 0,
    settings: { birdCount: 2, kamoMode: true },
    hand: [0, 1, 2, 10, 11, 12, 18, 19, 20, 4, 4, 7, 8],
    drawnTile: 25,
    players: [0, 1, 2, 3].map((s) => ({
      seatIndex: s,
      score: 100,
      handCount: s === 0 ? 13 : 13,
      melds: [],
      discards: [],
      discardTedashi: [],
      qishouDeclared: [],
      isKaiShaiLocked: false,
      gangRevealTiles: [],
      revealedTiles: [],
    })),
    lastDiscard: null,
    discardHistory: [],
    myReaction: null,
    myQishouTypes: [],
    action_space_version: ACTION_SPACE_VERSION,
    legalActionIds: legalIds,
    legalActions: legalIds.map((id) => {
      if (id === ACTION_ID.hu) return { seat: 0, type: 'hu' as const };
      if (id === ACTION_ID.pass) return { seat: 0, type: 'pass' as const };
      if (id === ACTION_ID.peng) return { seat: 0, type: 'peng' as const };
      if (id === ACTION_ID.chi_low) return { seat: 0, type: 'chi' as const, chiPair: [1, 2] as [number, number] };
      return { seat: 0, type: 'discard' as const, tile: id % 27 };
    }),
    legal_action_mask: mask,
    ...overrides,
  };
}

function makePred(
  logitsMap: Record<number, number>,
  qMap?: Record<number, number>,
  dangerMap?: Record<number, number>,
): DifficultyPredictionInput {
  const logits = new Float32Array(ACTION_COUNT).fill(-1e9);
  let bestId = 0;
  let bestL = -Infinity;
  for (const [k, v] of Object.entries(logitsMap)) {
    const id = Number(k);
    logits[id] = v;
    if (v > bestL) {
      bestL = v;
      bestId = id;
    }
  }
  let actionQ: Float32Array | undefined;
  if (qMap) {
    actionQ = new Float32Array(ACTION_COUNT).fill(-10);
    for (const [k, v] of Object.entries(qMap)) actionQ[Number(k)] = v;
  }
  let danger: Float32Array | undefined;
  if (dangerMap) {
    danger = new Float32Array(27);
    for (const [k, v] of Object.entries(dangerMap)) danger[Number(k)] = v;
  }
  return {
    id: bestId,
    action: { seat: 0, type: 'discard', tile: bestId % 27 },
    value: 0,
    logits,
    actionQ,
    danger,
  };
}

test('硬规则兜底：全档位绝不漏胡（167必胡）且单合法动作直接返回', () => {
  // 即使胡牌 logit 刻意低于过牌、且处于高温度雀士档，依然必须强制返回 167
  const huView = makeMockView([ACTION_ID.hu, ACTION_ID.pass], { turnPhase: 'react' });
  const huPred = makePred(
    { [ACTION_ID.hu]: -5.0, [ACTION_ID.pass]: 10.0 },
    { [ACTION_ID.hu]: 2.0, [ACTION_ID.pass]: 3.0 },
  );

  for (const diff of AI_DIFFICULTY_ORDER) {
    const rng = createSeededRng(1001);
    for (let i = 0; i < 20; i++) {
      assert.equal(
        selectActionByDifficultySync(huView, huPred, diff, rng),
        ACTION_ID.hu,
        `${diff} 档在可胡局面必须强制返回 167`,
      );
    }
  }

  // 单合法动作直出
  const singleView = makeMockView([12]);
  const singlePred = makePred({ 12: -2.0 });
  for (const diff of AI_DIFFICULTY_ORDER) {
    assert.equal(selectActionByDifficultySync(singleView, singlePred, diff), 12);
  }
});

test('雀士/雀杰 action_q 容错带宽过滤绝不选中超带宽蠢招，且可复现 RNG 稳定一致', () => {
  // 动作 4 为最优 (Q=2.0)，动作 7 落在雀士 qGap=1.80 内 (Q=0.5)，动作 25 为拆成型顺子的蠢招 (Q=-3.0)
  const view = makeMockView([4, 7, 25]);
  const pred = makePred(
    { 4: 2.0, 7: 1.5, 25: 1.2 },
    { 4: 2.0, 7: 0.5, 25: -3.0 },
    { 4: 0.02, 7: 0.03, 25: 0.02 },
  );

  const rngA = createSeededRng(424242);
  const rngB = createSeededRng(424242);
  const picksA: number[] = [];
  const picksB: number[] = [];

  for (let i = 0; i < 120; i++) {
    const a = selectActionByDifficultySync(view, pred, 'queshi', rngA);
    const b = selectActionByDifficultySync(view, pred, 'queshi', rngB);
    assert.notEqual(a, 25, '超出 qGap 带宽的低 Q 动作绝不可被采样');
    picksA.push(a);
    picksB.push(b);
  }
  assert.deepEqual(picksA, picksB, '相同种子 RNG 必须输出逐次一致的采样序列');
  assert.ok(picksA.includes(4) && picksA.includes(7), '带宽内合理候选应均被温度采样覆盖');

  // 雀豪必须确定性返回 argmax(logits) = 4
  for (let i = 0; i < 20; i++) {
    assert.equal(selectActionByDifficultySync(view, pred, 'quehao'), 4);
  }
});

test('callBias 提升低档吃碰倾向，负 defBias 提升低档冲高危生张概率', () => {
  // 吃碰测试：过与碰分差不大时，雀士 (callBias=+0.65) 的碰牌率显著高于雀豪 (确定性过)
  const reactView = makeMockView([ACTION_ID.peng, ACTION_ID.pass], { turnPhase: 'react' });
  const reactPred = makePred(
    { [ACTION_ID.peng]: 0.9, [ACTION_ID.pass]: 1.1 },
    { [ACTION_ID.peng]: 0.4, [ACTION_ID.pass]: 0.6 },
  );
  assert.equal(selectActionByDifficultySync(reactView, reactPred, 'quehao'), ACTION_ID.pass);

  const rngCall = createSeededRng(777);
  let pengCount = 0;
  for (let i = 0; i < 400; i++) {
    if (selectActionByDifficultySync(reactView, reactPred, 'queshi', rngCall) === ACTION_ID.peng) {
      pengCount++;
    }
  }
  assert.ok(pengCount > 210, `雀士在 callBias=+0.65 下碰牌率应高于 52%，实际 ${pengCount}/400`);

  // 防守偏置测试：牌 7 为高危生张 (danger=0.60)，牌 4 为安张 (danger=0.01)，三档均满足 qGap 带宽，验证 初心 > 雀士 > 雀杰 梯度
  const defView = makeMockView([4, 7]);
  const defPred = makePred(
    { 4: 1.5, 7: 0.9 },
    { 4: 0.8, 7: 0.1 },
    { 4: 0.01, 7: 0.6 },
  );
  const rngChu = createSeededRng(888);
  const rngShi = createSeededRng(888);
  const rngJie = createSeededRng(888);
  let chuRisky = 0;
  let shiRisky = 0;
  let jieRisky = 0;
  for (let i = 0; i < 600; i++) {
    if (selectActionByDifficultySync(defView, defPred, 'chuxin', rngChu) === 7) chuRisky++;
    if (selectActionByDifficultySync(defView, defPred, 'queshi', rngShi) === 7) shiRisky++;
    if (selectActionByDifficultySync(defView, defPred, 'quejie', rngJie) === 7) jieRisky++;
  }
  assert.ok(
    chuRisky > shiRisky && shiRisky > jieRisky,
    `冲高危生张比例应满足 初心(${chuRisky}) > 雀士(${shiRisky}) > 雀杰(${jieRisky})`,
  );
});

test('雀圣 MC 智能触发器、按跨世界均值择优与超时优雅回退', async () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(20261228, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  while (!engine.isTerminal() && engine.getPublicState(engine.getDecisionSeat()).turnPhase !== 'discard') {
    const s = engine.getDecisionSeat();
    const v = engine.getPublicState(s);
    engine.stepById(chooseGen0(v, table, 0), s);
  }
  const seat = engine.getDecisionSeat();
  const view = engine.getPublicState(seat);
  const discardIds = view.legalActionIds.filter((id) => id < ACTION_ID.an_gang);
  assert.ok(discardIds.length >= 3);

  const lowDanger = new Float32Array(27).fill(0.02);
  const highDanger = new Float32Array(27).fill(0.02);
  highDanger[view.hand[0]] = 0.25;

  // 1) 明显必打（prob > 0.95 且手牌最高 danger < 0.12 且非吃碰）跳过搜索
  assert.equal(
    shouldTriggerGen41MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.97, logit: 5.0 },
        { id: discardIds[1], prob: 0.03, logit: 1.5 },
      ],
      lowDanger,
    ),
    false,
  );
  // 2) 高危防守（手牌存在 danger >= 0.12）即便首选概率 > 0.95 也强制触发防守搜索
  assert.equal(
    shouldTriggerGen41MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.96, logit: 5.0 },
        { id: discardIds[1], prob: 0.04, logit: 1.8 },
      ],
      highDanger,
    ),
    true,
  );
  // 3) 策略分歧（prob < 0.88）触发搜索
  assert.equal(
    shouldTriggerGen41MonteCarlo(
      view,
      [
        { id: discardIds[0], prob: 0.72, logit: 2.0 },
        { id: discardIds[1], prob: 0.28, logit: 1.1 },
      ],
      lowDanger,
    ),
    true,
  );

  // 4) 严格先对多暗牌世界期望收益求加权平均，再选平均收益最高动作
  const betterTile = discardIds[1] % 27;
  const logits = new Float32Array(ACTION_COUNT).fill(-1e9);
  const actionQ = new Float32Array(ACTION_COUNT).fill(-2);
  logits[discardIds[0]] = 2.0;
  logits[discardIds[1]] = 1.6;
  logits[discardIds[2]] = 1.0;
  actionQ[discardIds[0]] = 0.0;
  actionQ[discardIds[1]] = 0.2;
  actionQ[discardIds[2]] = -0.3;

  const handEstimate = new Float32Array(81).fill(0.07);
  const waitEstimate = new Float32Array(81).fill(0.01);

  const mockPolicy: DifficultyPolicyLike = {
    table,
    async predict(views) {
      return views.map((v) => {
        const lastMine = v.players[v.seatIndex].discards[v.players[v.seatIndex].discards.length - 1];
        const val = lastMine === betterTile ? 5.5 : -1.5;
        return {
          id: discardIds[0],
          action: decodeAction(v, v.legalActionIds[0] ?? 0),
          value: val,
          logits,
          actionQ,
          danger: highDanger,
          handEstimate,
          waitEstimate,
        };
      });
    },
  };

  const pred0 = (await mockPolicy.predict([view]))[0];
  const mcCands = selectGen41MCCandidates(view, pred0, 4);
  assert.ok(mcCands.length >= 2 && mcCands.length <= 4);

  const mc = await runMonteCarloSearch(mockPolicy, view, table, mcCands, pred0.value, {
    worlds: 8,
    topK: 3,
    selectionMode: 'expected_value',
    priorWeight: 2,
    defBias: 0.25,
    danger: highDanger,
    handEstimate,
    waitEstimate,
    actionQ,
    includeRadar: false,
    seed: 2026,
  });
  assert.equal(mc.used, true);
  assert.equal(mc.bestId, discardIds[1], '跨世界平均期望收益更高的候选应被选为最优解');

  // 5) 五档统一纯神经网极速决策：默认档位为雀豪（quehao）且不触发 MC，新增骚比版（saobi），旧编号 quesheng/auto 自动映射为 quehao
  assert.deepEqual(AI_DIFFICULTY_ORDER, ['chuxin', 'queshi', 'quejie', 'quehao', 'saobi']);
  for (const id of AI_DIFFICULTY_ORDER) {
    assert.equal(AI_DIFFICULTY_CONFIGS[id].enableMC, false);
  }
  const decision = await decideWithDifficulty(mockPolicy, view, DEFAULT_AI_DIFFICULTY, {
    seed: 2026,
    table,
  });
  assert.equal(decision.usedMC, false);
  assert.equal(decision.id, discardIds[0]);
  assert.equal(normalizeAIDifficulty('auto'), 'quehao');
  assert.equal(normalizeAIDifficulty('quesheng'), 'quehao');
  assert.equal(normalizeAIDifficulty('saobi'), 'saobi');
});

test('骚比版（saobi）：红线内留绝张、扣下家生张、过水憋大胡，且超 qGap 红线绝不犯蠢', () => {
  // 1) 留绝张测试：牌 8（九万）场上已见 3 张、手里 1 张为绝张；牌 25 为普通孤张，两者 actionQ 仅差 0.10（在 0.35 红线内）
  const baseView = makeMockView([8, 25], {
    hand: [0, 1, 2, 10, 11, 12, 18, 19, 20, 4, 4, 7, 8],
    drawnTile: 25,
    players: [0, 1, 2, 3].map((s) => ({
      seatIndex: s,
      score: 100,
      handCount: 13,
      melds: [],
      discards: s === 1 ? [8, 8] : s === 2 ? [8] : [],
      discardTedashi: [],
      qishouDeclared: [],
      isKaiShaiLocked: false,
      gangRevealTiles: [],
      revealedTiles: [],
    })),
  });
  const tiedPred = makePred(
    { 8: 1.5, 25: 1.45 },
    { 8: 1.0, 25: 0.9 },
    { 8: 0.01, 25: 0.01 },
  );
  // 雀豪直接按 logit 打掉 8；骚比版应明显倾向留住绝张 8、改打 25
  assert.equal(selectActionByDifficultySync(baseView, tiedPred, 'quehao'), 8);
  const rngDead = createSeededRng(202601);
  let keptDead = 0;
  for (let i = 0; i < 300; i++) {
    if (selectActionByDifficultySync(baseView, tiedPred, 'saobi', rngDead) === 25) keptDead++;
  }
  assert.ok(keptDead > 210, `骚比版在 Q 持平时应大概率留住绝张 8（实际保留 ${keptDead}/300）`);

  // 2) 只骚不傻：若改打 25 会硬亏 1.2 分（远超 qGap=0.35 红线），骚比版必须 100% 果断打掉 8
  const costlyPred = makePred(
    { 8: 1.5, 25: 1.45 },
    { 8: 1.0, 25: -0.2 },
    { 8: 0.01, 25: 0.01 },
  );
  const rngSafe = createSeededRng(202602);
  for (let i = 0; i < 50; i++) {
    assert.equal(selectActionByDifficultySync(baseView, costlyPred, 'saobi', rngSafe), 8);
  }

  // 3) 扣下家同花色生张：下家有筒子副露（18,19,20），手里 22 为筒子生张（外见 0）、4 为万子熟张（外见 2）
  const blockView = makeMockView([4, 22], {
    hand: [0, 1, 2, 4, 10, 11, 12, 18, 19, 20, 7, 7, 22],
    drawnTile: null,
    players: [0, 1, 2, 3].map((s) => ({
      seatIndex: s,
      score: 100,
      handCount: s === 1 ? 10 : 13,
      melds: s === 1 ? [{ type: 'chi' as const, tiles: [18, 19, 20] }] : [],
      discards: s === 2 ? [4, 4] : [],
      discardTedashi: [],
      qishouDeclared: [],
      isKaiShaiLocked: false,
      gangRevealTiles: [],
      revealedTiles: [],
    })),
  });
  const blockPred = makePred(
    { 22: 1.25, 4: 1.2 },
    { 22: 0.5, 4: 0.45 },
    { 22: 0.08, 4: 0.02 },
  );
  const rngBlock = createSeededRng(202603);
  let blockedLive = 0;
  for (let i = 0; i < 300; i++) {
    if (selectActionByDifficultySync(blockView, blockPred, 'saobi', rngBlock) === 4) blockedLive++;
  }
  assert.ok(blockedLive > 210, `骚比版应扣住下家副露同花色生张 22、改切熟张 4（实际 ${blockedLive}/300）`);

  // 4) 过水憋大胡：手里清一色万子胚子（>=9张万），碰与过 Q 几乎持平时，骚比版显著倾向过水
  const passView = makeMockView([ACTION_ID.peng, ACTION_ID.pass], {
    turnPhase: 'react',
    hand: [0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 12, 13, 14],
    drawnTile: null,
  });
  const passPred = makePred(
    { [ACTION_ID.peng]: 1.1, [ACTION_ID.pass]: 1.0 },
    { [ACTION_ID.peng]: 0.8, [ACTION_ID.pass]: 0.7 },
  );
  const rngPass = createSeededRng(202604);
  let passCount = 0;
  for (let i = 0; i < 300; i++) {
    if (selectActionByDifficultySync(passView, passPred, 'saobi', rngPass) === ACTION_ID.pass) passCount++;
  }
  assert.ok(passCount > 210, `骚比版在清一色胚子且分差极小时应优先过水憋大胡（实际 ${passCount}/300）`);
});
