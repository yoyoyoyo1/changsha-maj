import test from 'node:test';
import assert from 'node:assert/strict';
import { ACTION_COUNT, ACTION_ID } from '../mahjong-core/engine/actionSpace.ts';
import { computeFear, computeHesitation, computeMood, type EmotionView } from './catEmotion.ts';

function view(legal: number[], patch: Partial<EmotionView> = {}): EmotionView {
  const mask = new Uint8Array(ACTION_COUNT);
  for (const id of legal) mask[id] = 1;
  return { seatIndex: 0, currentTurnSeat: 0, turnPhase: 'discard', hand: [1, 2, 3], drawnTile: null, legal_action_mask: mask, ...patch };
}

function dangerOf(map: Record<number, number>): Float32Array {
  const d = new Float32Array(27);
  for (const [k, v] of Object.entries(map)) d[Number(k)] = v;
  return d;
}

test('恐惧值：放炮概率 3% / 12% / 25% 约对应 10 / 40 / 83，30% 以上封顶', () => {
  for (const [p, expect] of [[0.03, 10], [0.12, 40], [0.25, 83], [0.5, 100]] as const) {
    const pred = { id: 1, value: 0, danger: dangerOf({ 1: p, 2: p, 3: p }) };
    assert.equal(computeFear(view([1, 2, 3]), pred), expect);
  }
});

test('恐惧值：出牌阶段 0.7 看要打的牌、0.3 看手里最危险的；轮不到自己只看最危险的', () => {
  const pred = { id: 1, value: 0, danger: dangerOf({ 1: 0.03, 3: 0.3 }) };
  // 0.7*0.03 + 0.3*0.3 = 0.111 → 37
  assert.equal(computeFear(view([1, 2, 3]), pred), 37);
  assert.equal(computeFear(view([], { turnPhase: 'react', currentTurnSeat: 2 }), pred), 100);
  // 摸进来的牌也算手里的
  assert.equal(computeFear(view([], { currentTurnSeat: 1, hand: [1], drawnTile: 3 }), pred), 100);
  // 没有 danger 输出时为 0
  assert.equal(computeFear(view([1]), { id: 1, value: 0 }), 0);
});

test('犹豫值：前两名收益差 0 / 0.2 / 0.6 / 1.5 对应 100 / 72 / 37 / 8', () => {
  for (const [gap, expect] of [[0, 100], [0.2, 72], [0.6, 37], [1.5, 8]] as const) {
    const q = new Float32Array(ACTION_COUNT).fill(-9);
    q[1] = 1;
    q[2] = 1 - gap;
    q[5] = 50; // 不合法的动作不参与比较
    assert.equal(computeHesitation(view([1, 2, 3]), { id: 1, value: 0, actionQ: q }), expect);
  }
});

test('犹豫值：只有一个合法动作或能胡时为 0；没有 action_q 时用 logits 兜底', () => {
  const q = new Float32Array(ACTION_COUNT);
  assert.equal(computeHesitation(view([1]), { id: 1, value: 0, actionQ: q }), 0);
  assert.equal(computeHesitation(view([1, 2, ACTION_ID.hu]), { id: 1, value: 0, actionQ: q }), 0);
  const logits = new Float32Array(ACTION_COUNT);
  logits[1] = Math.log(3); // p = 0.75 / 0.25 → 1 - 0.5 = 50
  assert.equal(computeHesitation(view([1, 2]), { id: 1, value: 0, logits }), 50);
});

test('心情值：raw 0 / +2.5 / -2.5 对应 50 / 88 / 12，摸到好牌往上走', () => {
  assert.equal(computeMood(0, 0), 50);
  assert.equal(computeMood(2.5 / 0.6, 0), 88);
  assert.equal(computeMood(-2.5 / 0.6, 0), 12);
  assert.ok(computeMood(0.5, 1) > computeMood(0.5, 0));
  assert.ok(computeMood(0.5, -1) < computeMood(0.5, 0));
});
