import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { chooseGen0 } from '../ai/gen0.ts';
import { ACTION_COUNT, ACTION_ID, RuleAdapter, decodeAction } from '../engine/RuleAdapter.ts';
import { buildSuitTable } from '../lookup/suitTable.ts';
import { loadPolicy } from '../inference/onnx.ts';
import {
  CHANNELS_V2, FEATURE_VERSION_V2, PUBLIC_BYTES, PUBLIC_BYTES_V2, PHASES,
  encodeBatch, packPublic, packPublicV2, unpackPublic, unpackPublicV2,
} from './encoder.ts';

const table = buildSuitTable();

test('四个阶段逐步核验张量、相对座位、出牌选项和掩码，不使用标签与结算', () => {
  const game = new RuleAdapter(0, {}, table);
  const phases = new Set();
  const row = new Uint8Array(PUBLIC_BYTES);
  for (let seed = 0; seed < 80; seed++) {
    game.reset(seed, { dealerSeat: seed % 4, kamoMode: seed % 8 < 4 });
    while (!game.isTerminal()) {
      const seat = game.getDecisionSeat();
      const view = game.getPublicState(seat);
      phases.add(view.turnPhase);
      packPublic(view, table, row);
      const sample = unpackPublic(row);
      row.fill(255, 0, 12);
      assert.deepEqual(unpackPublic(row), sample);
      const { features: x, legal_action_mask: mask } = sample;
      assert.equal(x.length, 64 * 27);
      assert.ok(x.every(Number.isFinite));
      assert.deepEqual(mask, Float32Array.from(view.legal_action_mask));
      assert.equal(x[(36 + PHASES.indexOf(view.turnPhase)) * 27], 1);
      assert.equal(x[43 * 27], Math.fround(((view.dealerSeat - seat + 4) % 4) / 3));
      assert.equal(x[45 * 27], Math.fround(view.players[seat].handCount / 14));
      for (let t = 0; t < 27; t++) {
        assert.equal(x[35 * 27 + t], Number(view.legalActions.some(o => o.type === 'discard' && o.tile === t)));
      }
      game.step(decodeAction(view, chooseGen0(view, table, (seat + seed) % 5)));
    }
  }
  assert.deepEqual(phases, new Set(PHASES));
  assert.throws(() => encodeBatch([game.getPublicState(0)], table), /无决策/);
  assert.throws(() => encodeBatch([], table), /空批次/);
});

test('交换对手手牌和牌山且改变后续随机流，当前玩家的输入完全不变', () => {
  const game = new RuleAdapter(387, {}, table);
  const seat = game.getDecisionSeat();
  const state = game.getOracleState();
  const hand = state.seats[(seat + 1) % 4].hand;
  const tile = state.wall.findIndex(t => t !== hand[0]);
  [hand[0], state.wall[tile]] = [state.wall[tile], hand[0]];
  state.rng++;
  const changed = new RuleAdapter(state, {}, table);
  assert.deepEqual(encodeBatch([game.getPublicState(seat)], table),
    encodeBatch([changed.getPublicState(seat)], table));
});

class MockTensor {
  data: Float32Array;
  dims: number[];

  /** 仅模拟 ONNX 张量的公开结构，核对运行时传入的数据类型。 */
  constructor(type: 'float32', data: Float32Array, dims: number[]) {
    assert.equal(type, 'float32');
    this.data = data;
    this.dims = dims;
  }
}

test('批量推理按规则屏蔽最高非法项，拒绝错版、错文件、冒烟权重和异常输出', async () => {
  const game = new RuleAdapter(387, {}, table);
  const first = game.getPublicState(0);
  game.step({ seat: 0, type: 'pass' });
  const second = game.getPublicState(0);
  const bytes = new Uint8Array([2, 0, 2, 6]);
  const info = {
    sha256: createHash('sha256').update(bytes).digest('hex'), featureVersion: 1, actionVersion: 1,
    actionIds: ACTION_ID, channels: 64, tiles: 27, actionCount: ACTION_COUNT, embeddingSize: 128, smoke: false,
  };
  let broken = false, closed = false;
  const runtime = {
    Tensor: MockTensor,
    InferenceSession: {
      /** 返回故意偏好非法动作的模拟会话。 */
      async create(data: Uint8Array) {
        assert.deepEqual(data, bytes);
        return {
          /** 首行起手胡，次行暗杠，两行都禁止海底。 */
          async run(feeds: Record<string, MockTensor>) {
            assert.deepEqual(feeds.features.dims, [2, 64, 27]);
            assert.deepEqual(feeds.legal_action_mask.dims, [2, 171]);
            const logits = new Float32Array(342);
            logits[170] = logits[341] = 1000;
            logits[ACTION_ID.qishou_hu] = 5;
            logits[171 + ACTION_ID.an_gang + 21] = 9;
            return {
              logits: { data: logits, dims: [2, 171] },
              value: { data: new Float32Array([3, broken ? NaN : -5]), dims: [2, 1] },
              embedding: { data: new Float32Array(256), dims: [2, 128] },
            };
          },
          /** 记录资源释放结果。 */
          async release() { closed = true; },
        };
      },
    },
  };
  await assert.rejects(loadPolicy(runtime, bytes, { ...info, featureVersion: 2 }, table), /不兼容/);
  await assert.rejects(loadPolicy(runtime, bytes, { ...info, smoke: true }, table), /不兼容/);
  await assert.rejects(loadPolicy(runtime, bytes, { ...info, sha256: '' }, table), /摘要/);
  const policy = await loadPolicy(runtime, bytes, info, table);
  const result = await policy.predict([first, second]);
  assert.equal(result[0].action.type, 'qishou_hu');
  assert.deepEqual(result[1].action, { seat: 0, type: 'an_gang', tile: 21 });
  assert.equal(result[1].value, -5);
  assert.equal(result[0].embedding.length, 128);
  broken = true;
  await assert.rejects(policy.predict([first, second]), /异常/);
  await policy.release();
  assert.ok(closed);
});

test('V2 80 通道编码（摸切/手切、大胡先验、现物安全）与 V2 ONNX 加载校验通过', async () => {
  const game = new RuleAdapter(387, {}, table);
  const rowV2 = new Uint8Array(PUBLIC_BYTES_V2);
  let sawTedashi = false;
  let sawTsumogiri = false;
  for (let steps = 0; steps < 60 && !game.isTerminal(); steps++) {
    const seat = game.getDecisionSeat();
    const view = game.getPublicState(seat);
    packPublicV2(view, table, rowV2);
    const v2 = unpackPublicV2(rowV2);
    assert.equal(v2.features.length, CHANNELS_V2 * 27);
    assert.ok(v2.features.every(Number.isFinite));
    // 前 64 通道与 V1 完全一致
    const v1 = unpackPublic(rowV2.subarray(0, PUBLIC_BYTES));
    assert.deepEqual(v2.features.subarray(0, 64 * 27), v1.features);
    for (const p of view.players) {
      assert.equal(p.discards.length, p.discardTedashi.length);
      if (p.discardTedashi.includes(true)) sawTedashi = true;
      if (p.discardTedashi.includes(false)) sawTsumogiri = true;
    }
    game.step(decodeAction(view, chooseGen0(view, table, seat)));
  }
  assert.ok(sawTedashi || sawTsumogiri, '应记录摸切/手切标记');

  // 核验 loadPolicy 支持 V2 (featureVersion=2, channels=80)
  const fresh = new RuleAdapter(387, {}, table);
  const view0 = fresh.getPublicState(fresh.getDecisionSeat());
  const bytes = new Uint8Array([2, 0, 2, 7]);
  const infoV2 = {
    sha256: createHash('sha256').update(bytes).digest('hex'),
    featureVersion: FEATURE_VERSION_V2, actionVersion: 1, actionIds: ACTION_ID,
    channels: CHANNELS_V2, tiles: 27, actionCount: ACTION_COUNT, embeddingSize: 128, smoke: false,
  };
  const runtime = {
    Tensor: MockTensor,
    InferenceSession: {
      async create() {
        return {
          async run(feeds: Record<string, MockTensor>) {
            assert.deepEqual(feeds.features.dims, [1, CHANNELS_V2, 27]);
            assert.deepEqual(feeds.legal_action_mask.dims, [1, ACTION_COUNT]);
            return {
              logits: { data: new Float32Array(ACTION_COUNT), dims: [1, ACTION_COUNT] },
              value: { data: new Float32Array([1.5]), dims: [1, 1] },
              embedding: { data: new Float32Array(128), dims: [1, 128] },
            };
          },
          async release() {},
        };
      },
    },
  };
  const policyV2 = await loadPolicy(runtime, bytes, infoV2, table);
  const [pred] = await policyV2.predict([view0]);
  assert.ok(view0.legal_action_mask[pred.id] === 1);
  await policyV2.release();
});
