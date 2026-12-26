import assert from 'node:assert/strict';
import test from 'node:test';
import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, RuleAdapter } from '../engine/RuleAdapter.ts';
import { loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import { loadPolicy } from '../inference/onnx.ts';
import {
  CHANNELS_V4,
  CHANNELS_V5,
  CHANNELS_V6,
  FEATURE_VERSION_V4,
  FEATURE_VERSION_V5,
  FEATURE_VERSION_V6,
  PUBLIC_BYTES_V6,
  encodeBatch,
  packPublicV6,
  unpackPublicV6,
} from './encoder.ts';

const table = loadOrBuildSuitTable();

test('V6 (Gen 4.2) 164 通道前缀与 V5/V4 逐位一致，牌河最近 6 巡与手切/摸切空间平面无 NaN 且不含事件流', () => {
  const game = new RuleAdapter(20260420, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  // 推进 30 步以积累多巡牌河与手切/摸切历史
  for (let i = 0; i < 30 && !game.isTerminal(); i++) {
    const seat = game.getDecisionSeat();
    const v = game.getPublicState(seat);
    game.step(v.legalActions[0]);
  }
  const seat = game.getDecisionSeat();
  const view = game.getPublicState(seat);

  const b4 = encodeBatch([view], table, FEATURE_VERSION_V4);
  const b5 = encodeBatch([view], table, FEATURE_VERSION_V5);
  const b6 = encodeBatch([view], table, FEATURE_VERSION_V6);

  assert.equal(b6.channels, CHANNELS_V6);
  assert.equal(b6.features.length, CHANNELS_V6 * 27);
  assert.equal(b6.events, undefined, 'V6 纯空间平面不应生成 32 步事件张量');
  assert.deepEqual(b6.features.subarray(0, CHANNELS_V4 * 27), b4.features);
  assert.deepEqual(b6.features.subarray(0, CHANNELS_V5 * 27), b5.features);
  assert.deepEqual(b6.legal_action_mask, b5.legal_action_mask);
  assert.ok(b6.features.every(Number.isFinite));

  // 验证 pack/unpack 字节宽与对手最近一巡精确槽位命中 ch 136..153
  const row = new Uint8Array(PUBLIC_BYTES_V6);
  packPublicV6(view, table, row);
  const unpacked = unpackPublicV6(row);
  assert.deepEqual(unpacked.features, b6.features);

  for (let rel = 1; rel <= 3; rel++) {
    const opp = view.players[(seat + rel) % 4];
    if (opp.discards.length > 0) {
      const latestTile = opp.discards[opp.discards.length - 1];
      const slot0Ch = CHANNELS_V5 + (rel - 1) * 6;
      assert.equal(b6.features[slot0Ch * 27 + latestTile], 1, `对手 rel=${rel} 最近舍牌应命中 slot0`);
      const tedCh = CHANNELS_V5 + 18 + (rel - 1);
      const tsuCh = CHANNELS_V5 + 21 + (rel - 1);
      const isTed = (opp.discardTedashi?.[opp.discards.length - 1]) !== false;
      assert.equal(b6.features[(isTed ? tedCh : tsuCh) * 27 + latestTile], 1, '最近舍牌应命中手切/摸切衰减图 1.0');
    }
  }
  // 全局最近一手舍牌应命中 ch 163 = 1.0
  if (view.discardHistory.length > 0) {
    const lastGlobal = view.discardHistory[view.discardHistory.length - 1].tile;
    assert.equal(b6.features[163 * 27 + lastGlobal], 1);
  }
});

test('onnx.ts 支持 Gen 4.2 (arch=gen42, featureVersion=6, 164ch) 零事件两输入 + 十一项公开输出强校验', async () => {
  const game = new RuleAdapter(20260421, { dealerSeat: 1, kamoMode: false, birdCount: 2 }, table);
  const view = game.getPublicState(game.getDecisionSeat());
  const bytes = new Uint8Array([4, 2, 4, 2]);
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const sha256 = Array.from(hash, (b) => b.toString(16).padStart(2, '0')).join('');

  let seenFeedKeys: string[] = [];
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
            seenFeedKeys = Object.keys(feeds).sort();
            const b = feeds.features.dims[0];
            assert.deepEqual(feeds.features.dims, [b, CHANNELS_V6, 27]);
            const mk = (w: number, fill = 0) => ({ data: new Float32Array(b * w).fill(fill), dims: [b, w] });
            const logits = new Float32Array(b * ACTION_COUNT).fill(-1e9);
            for (const id of view.legalActionIds) logits[id] = 0.1;
            logits[view.legalActionIds[0]] = 1.2;
            return {
              logits: { data: logits, dims: [b, ACTION_COUNT] },
              value: mk(1, 0.45),
              embedding: mk(128, 0.2),
              action_q: mk(ACTION_COUNT, 0.3),
              danger: mk(27, 0.05),
              opponent_discard: mk(81, 1 / 27),
              meld_plan: mk(108, 1 / 27),
              hand_estimate: mk(81, 0.1),
              wait_estimate: mk(81, 0.02),
              opp_tenpai: mk(3, 0.15),
              opp_threat: mk(3, 0.25),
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
      arch: 'gen42',
      sha256,
      featureVersion: FEATURE_VERSION_V6,
      actionVersion: ACTION_SPACE_VERSION,
      actionIds: { ...ACTION_ID },
      channels: CHANNELS_V6,
      tiles: 27,
      actionCount: ACTION_COUNT,
      embeddingSize: 128,
      smoke: false,
    },
    table,
  );
  const [pred] = await policy.predict([view]);
  assert.deepEqual(seenFeedKeys, ['features', 'legal_action_mask'], 'Gen 4.2 线上推理严禁传入 events 张量');
  assert.equal(pred.id, view.legalActionIds[0]);
  assert.ok(Math.abs(pred.value - 0.45) < 1e-6);
  assert.equal(pred.actionQ?.length, ACTION_COUNT);
  assert.equal(pred.danger?.length, 27);
  assert.equal(pred.oppTenpai?.length, 3);
  assert.equal(pred.oppThreat?.length, 3);
  assert.equal(pred.worldWeights, undefined);
  assert.equal(pred.searchGain, undefined);
  await policy.release();
});
