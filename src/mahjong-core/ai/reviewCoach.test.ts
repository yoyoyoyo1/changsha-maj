import { strict as assert } from 'node:assert';
import test from 'node:test';
import { ACTION_COUNT, ACTION_ID, RuleAdapter } from '../engine/RuleAdapter.ts';
import { loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import {
  buildDecisionCoach,
  buildRoundCoachSummary,
  type ReviewCoachPrediction,
} from './reviewCoach.ts';
import type { AIActionCandidate, PaipuAIDecisionReview } from '../../shared/types.ts';

const table = loadOrBuildSuitTable();

function sampleDiscardView() {
  const game = new RuleAdapter(20260601, { birdCount: 2, kamoMode: false }, table);
  while (!game.isTerminal()) {
    const seat = game.getDecisionSeat();
    const view = game.getPublicState(seat);
    if (view.turnPhase === 'discard' && view.legalActionIds.length >= 2) {
      return view;
    }
    game.step(view.legalActions[0]);
  }
  throw new Error('未找到出牌局面');
}

test('防炮提醒：玩家打高危牌而 AI 选安全牌时，准确报出对手威胁与点炮风险', () => {
  const view = sampleDiscardView();
  const [safeId, riskyId] = view.legalActionIds;
  const danger = new Float32Array(27);
  danger[riskyId % 27] = 0.34;
  danger[safeId % 27] = 0.04;
  const actionQ = new Float32Array(ACTION_COUNT);
  actionQ[safeId] = 1.2;
  actionQ[riskyId] = -1.6;
  const oppTenpai = new Float32Array([0.82, 0.1, 0.05]);
  const oppThreat = new Float32Array([0.65, 0.1, 0.05]);

  const pred: ReviewCoachPrediction = {
    value: 1.0,
    actionQ,
    danger,
    oppTenpai,
    oppThreat,
    searchGain: 0.35,
  };
  const top1: AIActionCandidate = {
    id: safeId,
    actionType: 'discard',
    label: '打 1万',
    prob: 0.85,
    logit: 3.0,
  };
  const res = buildDecisionCoach({
    view,
    pred,
    playerActionId: riskyId,
    playerActionLabel: '打 5万',
    top1,
    rating: 'blunder',
    logitGap: 4.1,
  });

  assert.ok(res.coachTags.includes('防炮提醒'));
  assert.ok(res.coachTags.includes('关键胜负手'));
  assert.equal(res.qLoss, 2.8);
  assert.match(res.coachComment, /下家有大胡听牌威胁/);
  assert.match(res.coachComment, /34%/);
  assert.match(res.coachComment, /2\.8 分/);
});

test('2-ply 吃碰后患：玩家强行碰牌导致下一步必打高危牌时，准确给出下一张炮牌预警', () => {
  const view = sampleDiscardView();
  const danger = new Float32Array(27);
  danger[5] = 0.28; // 6万高危
  const meldPlan = new Float32Array(108);
  const pengSlot = ACTION_ID.peng - ACTION_ID.chi_low;
  meldPlan[pengSlot * 27 + 5] = 0.72;
  const actionQ = new Float32Array(ACTION_COUNT);
  actionQ[ACTION_ID.pass] = 0.6;
  actionQ[ACTION_ID.peng] = -0.9;

  const res = buildDecisionCoach({
    view,
    pred: { value: 0.5, actionQ, danger, meldPlan },
    playerActionId: ACTION_ID.peng,
    playerActionLabel: '碰 5筒',
    top1: { id: ACTION_ID.pass, actionType: 'pass', label: '过', prob: 0.78, logit: 2.1 },
    rating: 'inaccuracy',
    logitGap: 2.3,
  });

  assert.ok(res.coachTags.includes('吃碰后患'));
  assert.match(res.coachComment, /六万/);
  assert.match(res.coachComment, /28%/);
});

test('精准防守与整局教练总评：正确识别最大转折手与聚焦建议', () => {
  const view = sampleDiscardView();
  const [safeId, riskyId] = view.legalActionIds;
  const danger = new Float32Array(27);
  danger[safeId % 27] = 0.03;
  danger[riskyId % 27] = 0.31;

  const praise = buildDecisionCoach({
    view,
    pred: { value: 0.2, danger, oppTenpai: new Float32Array([0.1, 0.76, 0.1]) },
    playerActionId: safeId,
    playerActionLabel: '打 9条',
    top1: { id: safeId, actionType: 'discard', label: '打 9条', prob: 0.82, logit: 2.8 },
    rating: 'match',
    logitGap: 0,
  });
  assert.ok(praise.coachTags.includes('精准防守'));
  assert.match(praise.coachComment, /对家/);

  const decisions: PaipuAIDecisionReview[] = [
    {
      step: 1,
      turnPhase: 'discard',
      wallRemaining: 50,
      playerActionId: safeId,
      playerActionLabel: '打 9条',
      playerProb: 0.82,
      top1: { id: safeId, actionType: 'discard', label: '打 9条', prob: 0.82, logit: 2.8 },
      candidates: [],
      expectedValue: 0.2,
      valueDelta: 0,
      logitGap: 0,
      rating: 'match',
      qLoss: 0,
      coachTags: praise.coachTags,
      coachComment: praise.coachComment,
    },
    {
      step: 7,
      turnPhase: 'discard',
      wallRemaining: 28,
      playerActionId: riskyId,
      playerActionLabel: '打 5万',
      playerProb: 0.03,
      top1: { id: safeId, actionType: 'discard', label: '打 1万', prob: 0.85, logit: 3.1 },
      candidates: [],
      expectedValue: -1.8,
      valueDelta: -2.0,
      logitGap: 3.8,
      rating: 'blunder',
      qLoss: 2.4,
      coachTags: ['防炮提醒'],
      coachComment: '点炮风险偏高。',
    },
  ];
  const summary = buildRoundCoachSummary(decisions);
  assert.equal(summary.keyTurningStep, 7);
  assert.match(summary.coachSummary, /第 7 手/);
  assert.match(summary.coachSummary, /2\.4 分/);
  assert.match(summary.coachSummary, /防炮|点炮/);
});

test('长沙特色复盘：已有3组副露错过吃碰报「全求人机会」，拆掉唯一258将对报「保258将」，卡摸防炮补大胡提示', () => {
  const baseView = sampleDiscardView();
  const seat = baseView.seatIndex;

  // 1) 已有 3 组副露 + react 阶段错过吃碰 -> 全求人机会
  const qqrView = structuredClone(baseView);
  qqrView.turnPhase = 'react';
  qqrView.players[seat].melds = [
    { type: 'peng', tiles: [0, 0, 0] },
    { type: 'chi', tiles: [10, 11, 12] },
    { type: 'peng', tiles: [20, 20, 20] },
  ];
  const missQqr = buildDecisionCoach({
    view: qqrView,
    pred: { value: 0.8 },
    playerActionId: ACTION_ID.pass,
    playerActionLabel: '过',
    top1: { id: ACTION_ID.peng, actionType: 'peng', label: '碰 6条', prob: 0.82, logit: 2.6 },
    rating: 'inaccuracy',
    logitGap: 2.5,
  });
  assert.ok(missQqr.coachTags.includes('全求人机会'));
  assert.match(missQqr.coachComment, /全求人/);

  const hitQqr = buildDecisionCoach({
    view: qqrView,
    pred: { value: 1.5 },
    playerActionId: ACTION_ID.peng,
    playerActionLabel: '碰 6条',
    top1: { id: ACTION_ID.peng, actionType: 'peng', label: '碰 6条', prob: 0.88, logit: 3.1 },
    rating: 'match',
    logitGap: 0,
  });
  assert.ok(hitQqr.coachTags.includes('全求人成型'));

  // 2) 拆掉手里唯一的 2/5/8 将对 (5万 = tile 4)，而 AI 推荐切孤张 1筒 (tile 9)
  const jiangView = structuredClone(baseView);
  jiangView.turnPhase = 'discard';
  jiangView.settings.kamoMode = true;
  jiangView.players[seat].melds = [];
  jiangView.hand = [0, 1, 2, 4, 4, 9, 11, 12, 13, 18, 19, 20, 24];
  jiangView.drawnTile = 25;
  const break258 = buildDecisionCoach({
    view: jiangView,
    pred: { value: 0.4 },
    playerActionId: 4, // 打 5万（拆唯一258将对）
    playerActionLabel: '打 五万',
    top1: { id: 9, actionType: 'discard', label: '打 一筒', prob: 0.75, logit: 2.2 },
    rating: 'inaccuracy',
    logitGap: 2.1,
  });
  assert.ok(break258.coachTags.includes('保258将'));
  assert.match(break258.coachComment, /2\/5\/8/);

  // 3) 卡摸局防炮补充大胡高失分提示
  const danger = new Float32Array(27);
  danger[9] = 0.02;
  danger[24] = 0.28;
  const kamoWarn = buildDecisionCoach({
    view: jiangView,
    pred: { value: -0.5, danger },
    playerActionId: 24,
    playerActionLabel: '打 七条',
    top1: { id: 9, actionType: 'discard', label: '打 一筒', prob: 0.85, logit: 3.1 },
    rating: 'blunder',
    logitGap: 3.5,
  });
  assert.ok(kamoWarn.coachTags.includes('防炮提醒'));
  assert.match(kamoWarn.coachComment, /卡摸局点炮必是大胡/);
});
