import { strict as assert } from 'node:assert';
import test from 'node:test';
import { ACTION_COUNT, ACTION_ID, RuleAdapter } from '../mahjong-core/engine/RuleAdapter.ts';
import { loadOrBuildSuitTable } from '../mahjong-core/inference/nodePolicy.ts';
import { buildDecisionCoach, buildRoundCoachSummary } from '../mahjong-core/ai/reviewCoach.ts';
import {
  aggregateReviewProfile,
  buildPaipuListSummary,
  collectKnownCounts,
  computeHandUkeire,
  evaluateActionUkeire,
} from '../shared/reviewHandAnalysis.ts';
import type { PaipuRecord, ReviewUkeireSummary } from '../shared/types.ts';
import { getCuratedHeqieById, getCuratedHeqieQuestions } from './curatedBank.ts';
import {
  buildHeqieFromPaipuDecision,
  buildMistakeKey,
  extractMistakeQuestionsFromPaipu,
} from './mistakeExtractor.ts';
import {
  analyzeCustomHeqieHand,
  generateLiveHeqieQuestion,
  getDailyHeqieBundle,
  startHeqieSandbox,
  stepHeqieSandbox,
} from '../../server/heqieService.ts';
import { runDeepRolloutForDecision } from '../../server/aiPolicy.ts';

const table = loadOrBuildSuitTable();

test('精选专题题库严格满足牌数守恒、张数合法与答案一致性', () => {
  const questions = getCuratedHeqieQuestions();
  assert.ok(questions.length >= 14, `应至少包含 14 道精选专题题，实际 ${questions.length}`);

  for (const q of questions) {
    const counts = new Array<number>(27).fill(0);
    const fullConcealed = q.drawnTile !== null ? [...q.hand, q.drawnTile] : [...q.hand];
    const expectedLen = (q.turnPhase === 'discard' ? 14 : 13) - q.melds.length * 3;
    assert.equal(
      fullConcealed.length,
      expectedLen,
      `${q.id} 手牌长度应为 ${expectedLen}，实际 ${fullConcealed.length}`,
    );

    for (const t of fullConcealed) {
      assert.ok(t >= 0 && t < 27, `${q.id} 存在非法牌码 ${t}`);
      counts[t]++;
    }
    for (const m of q.melds) {
      for (const t of m.tiles) counts[t]++;
    }
    for (const opp of q.tableContext?.opponents ?? []) {
      for (const t of opp.discards) counts[t]++;
      for (const m of opp.melds) {
        for (const t of m.tiles) counts[t]++;
      }
    }
    for (let t = 0; t < 27; t++) {
      assert.ok(counts[t] <= 4, `${q.id} 牌码 ${t} 总出现 ${counts[t]} 次（超过 4 张）`);
    }

    const best = q.options.find((o) => o.id === q.bestActionId);
    assert.ok(best, `${q.id} 缺少 bestActionId 对应选项`);
    assert.equal(best.rating, 'match', `${q.id} 最佳选项 rating 应为 match`);
    assert.equal(best.qLoss ?? 0, 0, `${q.id} 最佳选项 qLoss 应为 0`);
  }

  // 卡摸对照双问：完全同一手牌，规则相反，最佳切牌也反转
  const kamoA = getCuratedHeqieById('cur_kamo_a')!;
  const kamoB = getCuratedHeqieById('cur_kamo_b')!;
  assert.deepEqual(kamoA.hand, kamoB.hand);
  assert.equal(kamoA.drawnTile, kamoB.drawnTile);
  assert.equal(kamoA.settings.kamoMode, false);
  assert.equal(kamoB.settings.kamoMode, true);
  assert.notEqual(kamoA.bestActionId, kamoB.bestActionId);

  // 牌河绝张题：打二条 0 张活听，打六条 6 张活听
  const riverQ = getCuratedHeqieById('cur_eff_03')!;
  const cut2Tiao = riverQ.options.find((o) => o.tile === 10);
  const cut6Tiao = riverQ.options.find((o) => o.tile === 14);
  assert.equal(cut2Tiao?.ukeire?.totalCount, 0);
  assert.equal(cut6Tiao?.ukeire?.totalCount, 6);

  // 34556筒假听陷阱：切五筒无法平胡作将，不是 0 向听
  const jiangTrap = getCuratedHeqieById('cur_258_02')!;
  const cut5Tong = jiangTrap.options.find((o) => o.tile === 22);
  const cut6Tong = jiangTrap.options.find((o) => o.tile === 23);
  assert.ok((cut5Tong?.ukeire?.shanten ?? 0) >= 1);
  assert.equal(cut6Tong?.ukeire?.shanten, 0);
});

test('进张分析支持五路线大胡向听、1向听好形率与杠/开骰动作，并支持跨局技术画像聚合', () => {
  // 1向听双两面 vs 坎张，好形率应显著高于 0.8
  const hand1 = [0, 1, 2, 4, 4, 10, 11, 18, 19, 20, 21, 22, 14];
  const known1 = collectKnownCounts(hand1, null, []);
  const uk1 = computeHandUkeire(hand1, [], known1, false);
  assert.ok(uk1);
  assert.equal(uk1.shanten, 1);
  assert.ok(uk1.routes && uk1.routes.normal === 1);
  assert.ok((uk1.goodShapeRate ?? 0) >= 0.9, `双两面1向听好形率应接近100%，实际 ${uk1.goodShapeRate}`);

  // 暗杠与开骰进张评估
  const gangHand = [0, 0, 0, 4, 4, 15, 16, 17, 18, 19, 20, 21, 22];
  const knownG = collectKnownCounts(gangHand, 0, []);
  const ksUk = evaluateActionUkeire({
    hand: gangHand,
    drawnTile: 0,
    melds: [],
    knownCounts: knownG,
    kamoMode: true,
    actionType: 'kai_shai',
    tile: 0,
  });
  assert.ok(ksUk);
  assert.equal(ksUk.shanten, 0);
  assert.equal(ksUk.totalCount, 7); // 123筒已占1张三筒 -> 三筒剩3 + 六筒剩4 = 7张

  // 跨局技术画像聚合
  const mockRec = {
    id: 'r1',
    userId: 'u1',
    playedAt: '2026-12-31T10:00:00.000Z',
    roomCode: '1001',
    isSinglePlayer: true,
    roundNumber: 1,
    totalRounds: 4,
    mySeat: 0,
    dealerSeat: 0,
    settings: { birdCount: 4, kamoMode: true },
    winSource: 'self',
    winnerSeats: [0],
    loserSeat: null,
    fanNames: ['平胡'],
    myScoreDelta: 6,
    myFinalScore: 106,
    myOutcome: 'win',
    scoreDeltas: [6, -2, -2, -2],
    openingHands: [[], [], [], []],
    playerSnapshots: [],
    birds: [],
    qishouRecords: [],
    actions: [],
    aiReview: {
      modelName: 'v4-gen4.1-ppo',
      totalDecisions: 2,
      top1Matches: 1,
      top3Matches: 2,
      agreementRate: 0.5,
      top3Rate: 1,
      blunderCount: 1,
      inaccuracyCount: 0,
      goodCount: 0,
      decisions: [
        {
          step: 1,
          turnPhase: 'discard',
          wallRemaining: 40,
          playerActionId: 0,
          playerActionLabel: '打 一万',
          playerTile: 0,
          playerProb: 0.85,
          top1: { id: 0, actionType: 'discard', label: '打 一万', tile: 0, prob: 0.85, logit: 2.5 },
          candidates: [{ id: 0, actionType: 'discard', label: '打 一万', tile: 0, prob: 0.85, logit: 2.5 }],
          expectedValue: 1.2,
          valueDelta: 0,
          logitGap: 0,
          rating: 'match',
          qLoss: 0,
        },
        {
          step: 5,
          turnPhase: 'react',
          wallRemaining: 24,
          playerActionId: ACTION_ID.peng,
          playerActionLabel: '碰 五筒',
          playerTile: 22,
          playerProb: 0.04,
          top1: { id: ACTION_ID.pass, actionType: 'pass', label: '过', prob: 0.88, logit: 3.1 },
          candidates: [
            { id: ACTION_ID.pass, actionType: 'pass', label: '过', prob: 0.88, logit: 3.1 },
            { id: ACTION_ID.peng, actionType: 'peng', label: '碰 五筒', tile: 22, prob: 0.04, logit: 0.1 },
          ],
          expectedValue: -1.5,
          valueDelta: -2.7,
          logitGap: 3.0,
          rating: 'blunder',
          hand: [0, 1, 2, 4, 4, 10, 11, 14, 15, 16, 22, 22, 26],
          drawnTile: null,
          offeredTile: 22,
          qLoss: 2.4,
          coachTags: ['吃碰后患'],
          coachComment: '强行碰牌后患大。',
        },
      ],
    },
  } as unknown as PaipuRecord;

  const summary = buildPaipuListSummary(mockRec);
  assert.ok(summary.aiReviewSummary);
  assert.equal(summary.aiReviewSummary.totalQLoss, 2.4);
  const profile = aggregateReviewProfile([summary]);
  assert.ok(profile);
  assert.equal(profile.reviewedRounds, 1);
  assert.equal(profile.topWeaknesses[0]?.tag, '吃碰后患');
  assert.equal(profile.topWeaknesses[0]?.totalQLoss, 2.4);

  // 错题本自动抽取与已掌握过滤
  const mistakes = extractMistakeQuestionsFromPaipu([mockRec]);
  assert.equal(mistakes.length, 1);
  assert.equal(mistakes[0].bestActionId, ACTION_ID.pass);
  const mKey = buildMistakeKey('r1', 5);
  assert.equal(extractMistakeQuestionsFromPaipu([mockRec], new Set([mKey]), false).length, 0);
  assert.ok(buildHeqieFromPaipuDecision(mockRec, mockRec.aiReview!.decisions[1]));
});

test('复盘教练修复 Gen 4.1 关键胜负手触发并覆盖开骰/海底/好形/大胡路线点评', () => {
  const game = new RuleAdapter(20260777, { birdCount: 4, kamoMode: true }, table);
  let view = game.getPublicState(game.getDecisionSeat());
  while (!game.isTerminal() && (view.turnPhase !== 'discard' || view.legalActionIds.length < 2)) {
    game.step(view.legalActions[0]);
    view = game.getPublicState(game.getDecisionSeat());
  }
  const [a0, a1] = view.legalActionIds;

  // 1) 无 searchGain 时，凭 Gen 4.1 原生 actionQ 跨度 >= 1.45 即可触发「关键胜负手」
  const actionQ = new Float32Array(ACTION_COUNT);
  actionQ[a0] = 2.0;
  actionQ[a1] = -0.5;
  const splitRes = buildDecisionCoach({
    view,
    pred: { value: 1.0, actionQ },
    playerActionId: a1,
    playerActionLabel: '打 一万',
    top1: { id: a0, actionType: 'discard', label: '打 九筒', prob: 0.8, logit: 2.5 },
    rating: 'blunder',
    logitGap: 2.8,
  });
  assert.ok(splitRes.coachTags.includes('关键胜负手'));

  // 2) 开骰过激与错失海底专项标签
  const ksBad = buildDecisionCoach({
    view,
    pred: { value: 0.3 },
    playerActionId: ACTION_ID.kai_shai + 0,
    playerActionLabel: '开骰 一万',
    top1: { id: a0, actionType: 'discard', label: '打 九筒', prob: 0.8, logit: 2.4 },
    rating: 'inaccuracy',
    logitGap: 2.1,
  });
  assert.ok(ksBad.coachTags.includes('开骰过激'));

  const haidiView = structuredClone(view);
  haidiView.turnPhase = 'haidi';
  const haidiMiss = buildDecisionCoach({
    view: haidiView,
    pred: { value: 0.8 },
    playerActionId: ACTION_ID.pass,
    playerActionLabel: '过',
    top1: { id: ACTION_ID.haidi, actionType: 'haidi', label: '摸海底', prob: 0.78, logit: 2.2 },
    rating: 'inaccuracy',
    logitGap: 2.0,
  });
  assert.ok(haidiMiss.coachTags.includes('错失海底'));

  // 3) 1向听好形率差异触发「好形取舍」
  const ukLow: ReviewUkeireSummary = { shanten: 1, types: 4, totalCount: 14, tiles: [], goodShapeRate: 0.3 };
  const ukHigh: ReviewUkeireSummary = { shanten: 1, types: 4, totalCount: 14, tiles: [], goodShapeRate: 0.88 };
  const shapeRes = buildDecisionCoach({
    view,
    pred: { value: 0.5 },
    playerActionId: a1,
    playerActionLabel: '打 一万',
    top1: { id: a0, actionType: 'discard', label: '打 九筒', prob: 0.72, logit: 2.0 },
    rating: 'inaccuracy',
    logitGap: 1.9,
    playerUkeire: ukLow,
    top1Ukeire: ukHigh,
  });
  assert.ok(shapeRes.coachTags.includes('好形取舍'));

  // 4) 整局总结产出综合评级与分阶段统计
  const summary = buildRoundCoachSummary([]);
  assert.equal(summary.grade, 'S');
});

test('服务端何切抽题、每日一题、自由摆牌、CRN 深度推演与残局接管沙盘端到端跑通', async () => {
  // 1) 无尽实时抽题（规则兜底模式）
  const liveQ = await generateLiveHeqieQuestion(null, { topic: 'discard', seed: 123456 });
  assert.ok(liveQ.options.length >= 2);
  assert.ok(liveQ.tableContext && liveQ.tableContext.opponents.length === 3);

  // 2) 每日一题确定性 3 题
  const mockStore = {
    getHeqieDailyUserSubmissions: () => ({}),
    getHeqieDailyCommunityStats: () => ({ totalSubmissions: 0, byActionId: {} }),
  };
  const bundle = await getDailyHeqieBundle(null, mockStore, 'u_test', '2026-12-31');
  assert.equal(bundle.questions.length, 3);
  assert.equal(bundle.dateKey, '2026-12-31');

  // 3) 自由摆牌：拒绝超 4 张，接受合法 14 张
  const badCustom = await analyzeCustomHeqieHand(null, {
    hand: [0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
    drawnTile: 9,
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 30,
  });
  assert.ok('error' in badCustom);

  const okCustom = await analyzeCustomHeqieHand(null, {
    hand: [0, 1, 2, 4, 4, 10, 11, 14, 16, 18, 19, 20, 21],
    drawnTile: 22,
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 30,
  });
  assert.ok('question' in okCustom);
  assert.ok(okCustom.question.options.length >= 5);

  // 4) 多世界 CRN 深度推演
  const game = new RuleAdapter(20260999, { birdCount: 4, kamoMode: false }, table);
  let dView = game.getPublicState(game.getDecisionSeat());
  while (!game.isTerminal() && (dView.turnPhase !== 'discard' || dView.legalActionIds.length < 3)) {
    game.step(dView.legalActions[0]);
    dView = game.getPublicState(game.getDecisionSeat());
  }
  const rollout = runDeepRolloutForDecision(dView, table, dView.legalActionIds.slice(0, 3), 12, 1, 42);
  assert.ok(rollout);
  assert.equal(rollout.worlds, 12);
  assert.equal(rollout.actions.length, 3);
  assert.ok(Number.isFinite(rollout.actions[0].meanNet));

  // 5) 残局接管沙盘：同牌山启动与步进
  const curated = getCuratedHeqieById('cur_eff_01')!;
  const sb = startHeqieSandbox({
    userId: 'u_sb',
    question: curated,
    initialActionId: curated.bestActionId,
    mode: 'ai',
    table,
  });
  assert.ok('state' in sb, `沙盘启动失败: ${'error' in sb ? sb.error : ''}`);
  if ('state' in sb && !sb.state.isTerminal && sb.state.legalActions.length > 0) {
    const stepped = stepHeqieSandbox({
      userId: 'u_sb',
      sessionId: sb.state.sessionId,
      actionId: sb.state.legalActions[0].id,
      table,
    });
    assert.ok('state' in stepped);
    assert.equal(stepped.state.stepsPlayed, 2);
  }
});
