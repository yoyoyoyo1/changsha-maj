import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildHandDangerEntries,
  collectKnownCounts,
  computeHandUkeire,
  evaluateActionUkeire,
  resolveDecisionDangerEntries,
  resolveDecisionHandContext,
} from './reviewHandAnalysis.ts';
import type { PaipuAIDecisionReview, PaipuRecord } from './types.ts';

// 牌码速查：0-8 一万~九万；9-17 一条~九条；18-26 一筒~九筒

test('听牌局面精确计算听口与剩余张数（扣减场上已见牌）', () => {
  // 123万 + 456万 + 22条(258将) + 789条 + 45筒 -> 听 3筒(20)、6筒(23)
  const hand = [0, 1, 2, 3, 4, 5, 10, 10, 15, 16, 17, 21, 22];
  const known = collectKnownCounts(hand, null, [
    { discards: [20, 20, 23], melds: [] }, // 场上已见 2 张三筒、1 张六筒
  ]);
  const res = computeHandUkeire(hand, [], known, false);
  assert.ok(res);
  assert.equal(res.shanten, 0);
  assert.equal(res.types, 2);
  assert.equal(res.totalCount, 5); // 3筒剩2张 + 6筒剩3张
  assert.deepEqual(
    res.tiles.map((t) => ({ tile: t.tile, remaining: t.remaining })),
    [
      { tile: 20, remaining: 2 },
      { tile: 23, remaining: 3 },
    ],
  );
});

test('出牌对比可清晰区分「进张更宽」与「倒退向听」', () => {
  // 123万 + 456万 + 22条(将) + 789条 + 45筒 + 9筒(多余孤张)
  // 打 9筒(26) -> 听牌（听3筒/6筒，共8张）
  // 打 4筒(21) -> 1向听
  const hand = [0, 1, 2, 3, 4, 5, 10, 10, 15, 16, 17, 21, 22];
  const drawnTile = 26;
  const known = collectKnownCounts(hand, drawnTile, []);

  const good = evaluateActionUkeire({
    hand,
    drawnTile,
    melds: [],
    knownCounts: known,
    kamoMode: false,
    actionType: 'discard',
    tile: 26,
  });
  const bad = evaluateActionUkeire({
    hand,
    drawnTile,
    melds: [],
    knownCounts: known,
    kamoMode: false,
    actionType: 'discard',
    tile: 21,
  });

  assert.ok(good && bad);
  assert.equal(good.shanten, 0);
  assert.equal(good.totalCount, 8);
  assert.equal(bad.shanten, 1);
  assert.ok(bad.totalCount > 0);
});

test('响应阶段吃牌模拟最优下一打并给出吃后进张与副露切张', () => {
  // 123万 + 22条(将) + 789条 + 45筒 + 78筒 + 1条(孤张)，上家打出 3筒(20) 可吃 45筒 -> 切 1条(9) 直接听 6筒/9筒
  const hand = [0, 1, 2, 9, 10, 10, 15, 16, 17, 21, 22, 24, 25];
  const offeredTile = 20;
  const known = collectKnownCounts(hand, null, [{ discards: [offeredTile], melds: [] }]);

  const chiUkeire = evaluateActionUkeire({
    hand,
    drawnTile: null,
    offeredTile,
    melds: [],
    knownCounts: known,
    kamoMode: false,
    actionType: 'chi',
    chiPair: [21, 22],
  });
  const passUkeire = evaluateActionUkeire({
    hand,
    drawnTile: null,
    offeredTile,
    melds: [],
    knownCounts: known,
    kamoMode: false,
    actionType: 'pass',
  });

  assert.ok(chiUkeire && passUkeire);
  assert.equal(chiUkeire.shanten, 0);
  assert.equal(chiUkeire.followupDiscard, 9);
  assert.deepEqual(
    chiUkeire.tiles.map((t) => t.tile),
    [23, 26],
  );
  assert.equal(passUkeire.shanten, 1);
});

test('旧牌谱无 hand 字段时可精确还原庄家首巡手牌并现算进张', () => {
  const opening = [0, 1, 2, 3, 4, 5, 10, 10, 15, 16, 17, 21, 22, 26];
  const decision: PaipuAIDecisionReview = {
    step: 1,
    turnPhase: 'discard',
    wallRemaining: 55,
    playerActionId: 21,
    playerActionLabel: '打 四筒',
    playerTile: 21,
    playerProb: 0.04,
    top1: {
      id: 26 + 27,
      actionType: 'discard',
      label: '打 九筒(听)',
      tile: 26,
      isTing: true,
      prob: 0.88,
      logit: 4.2,
    },
    candidates: [],
    expectedValue: 2.1,
    valueDelta: 0,
    logitGap: 3.5,
    rating: 'blunder',
  };

  const legacyRecord = {
    id: 'p_legacy',
    userId: 'u1',
    playedAt: '2026-12-28T00:00:00.000Z',
    roomCode: '1234',
    isSinglePlayer: true,
    roundNumber: 1,
    totalRounds: 4,
    mySeat: 0,
    dealerSeat: 0,
    settings: { birdCount: 2, kamoMode: false },
    winSource: 'draw',
    winnerSeats: [],
    loserSeat: null,
    fanNames: [],
    myScoreDelta: 0,
    myFinalScore: 100,
    myOutcome: 'draw',
    scoreDeltas: [0, 0, 0, 0],
    openingHands: [opening, [], [], []],
    playerSnapshots: [],
    birds: [],
    qishouRecords: [],
    actions: [],
    aiReview: {
      modelName: 'test',
      totalDecisions: 1,
      top1Matches: 0,
      top3Matches: 0,
      agreementRate: 0,
      top3Rate: 0,
      blunderCount: 1,
      inaccuracyCount: 0,
      goodCount: 0,
      decisions: [decision],
    },
  } as unknown as PaipuRecord;

  const ctx = resolveDecisionHandContext(legacyRecord, decision);
  assert.ok(ctx);
  assert.equal(ctx.isReconstructed, true);
  assert.equal(ctx.hand.length, 14);
  assert.equal(ctx.top1Ukeire?.shanten, 0);
  assert.equal(ctx.top1Ukeire?.totalCount, 8);
  assert.equal(ctx.playerUkeire?.shanten, 1);
});

test('buildHandDangerEntries 对手牌与摸牌去重、按阈值分级并按点炮风险降序排列', () => {
  const nnDanger = new Float32Array(27);
  nnDanger[3] = 0.24; // 四万 -> danger
  nnDanger[12] = 0.11; // 四条 -> warn
  nnDanger[20] = 0.04; // 三筒 -> safe (filtered out)
  nnDanger[26] = 0.18; // 九筒 (drawnTile) -> danger

  const entries = buildHandDangerEntries([3, 3, 12, 20], 26, nnDanger);
  assert.deepEqual(
    entries.map((e) => ({ tile: e.tile, level: e.level, risk: e.risk })),
    [
      { tile: 3, level: 'danger', risk: 0.24 },
      { tile: 26, level: 'danger', risk: 0.18 },
      { tile: 12, level: 'warn', risk: 0.11 },
    ],
  );
});

test('resolveDecisionDangerEntries 优先使用 dangerTiles，旧牌谱自动回退 playerDanger/top1Danger', () => {
  const baseDecision: PaipuAIDecisionReview = {
    step: 4,
    turnPhase: 'discard',
    wallRemaining: 28,
    playerActionId: 3,
    playerActionLabel: '打 四万',
    playerTile: 3,
    playerProb: 0.12,
    top1: {
      id: 26,
      actionType: 'discard',
      label: '打 九筒',
      tile: 26,
      isTing: false,
      prob: 0.72,
      logit: 2.8,
    },
    candidates: [],
    expectedValue: -0.4,
    valueDelta: -0.8,
    logitGap: 1.9,
    rating: 'inaccuracy',
    playerDanger: 0.22,
    top1Danger: 0.09,
  };

  // 无 dangerTiles 时由 playerDanger/top1Danger 补全
  const fallback = resolveDecisionDangerEntries(baseDecision);
  assert.deepEqual(
    fallback.map((e) => ({ tile: e.tile, level: e.level })),
    [
      { tile: 3, level: 'danger' },
      { tile: 26, level: 'warn' },
    ],
  );

  // 非出牌阶段不输出危险张
  assert.deepEqual(
    resolveDecisionDangerEntries({ ...baseDecision, turnPhase: 'react' }),
    [],
  );
});
