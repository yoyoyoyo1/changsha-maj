import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import test from 'node:test';
import { LABEL6_WIDTH, computeMathCandidates, labelGen6 } from '../ai/gen6Labels.ts';
import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, RuleAdapter } from '../engine/RuleAdapter.ts';
import { expectedBirdMultiplier, type OracleState } from '../engine/state.ts';
import { loadOrBuildSuitTable } from '../inference/nodePolicy.ts';
import { loadPolicy } from '../inference/onnx.ts';
import {
  CHANNELS_V6,
  CHANNELS_V7,
  FEATURE_VERSION_V6,
  FEATURE_VERSION_V7,
  PUBLIC_BYTES_V7,
  encodeBatch,
  packPublicV7,
  unpackPublicV7,
} from './encoder.ts';

const table = loadOrBuildSuitTable();

function permTile(t: number, perm: readonly [number, number, number]): number {
  return perm[Math.floor(t / 9)] * 9 + (t % 9);
}

function permuteOracleState(src: OracleState, perm: readonly [number, number, number]): OracleState {
  const st = structuredClone(src);
  st.wall = st.wall.map((t) => permTile(t, perm));
  if (st.seaTile !== undefined) st.seaTile = permTile(st.seaTile, perm);
  if (st.lastDiscard) {
    st.lastDiscard.tile = permTile(st.lastDiscard.tile, perm);
    st.lastDiscard.tiles = st.lastDiscard.tiles.map((t) => permTile(t, perm));
  }
  if (st.pendingBuGang) st.pendingBuGang.tile = permTile(st.pendingBuGang.tile, perm);
  st.discardHistory = st.discardHistory.map((e) => ({ ...e, tile: permTile(e.tile, perm) }));
  st.qishouRecords = st.qishouRecords.map((r) => ({ ...r, tiles: r.tiles.map((t) => permTile(t, perm)) }));
  for (const s of st.seats) {
    s.hand = s.hand.map((t) => permTile(t, perm)).sort((a, b) => a - b);
    if (s.drawnTile !== null) s.drawnTile = permTile(s.drawnTile, perm);
    s.discards = s.discards.map((t) => permTile(t, perm));
    s.gangRevealTiles = s.gangRevealTiles.map((t) => permTile(t, perm));
    s.sixiDeclaredTiles = s.sixiDeclaredTiles.map((t) => permTile(t, perm));
    s.melds = s.melds.map((m) => ({
      ...m,
      tiles: m.tiles.map((t) => permTile(t, perm)).sort((a, b) => a - b),
      ...(m.calledTile !== undefined ? { calledTile: permTile(m.calledTile, perm) } : {}),
    }));
  }
  const nextPending = new Map();
  for (const [seat, r] of st.pendingReactions.entries()) {
    nextPending.set(seat, {
      ...r,
      discardedTile: permTile(r.discardedTile, perm),
      chiOptions: r.chiOptions.map((pair) => pair.map((t) => permTile(t, perm)).sort((a, b) => a - b) as [number, number]),
      ...(r.revealedTiles ? { revealedTiles: r.revealedTiles.map((t) => permTile(t, perm)) } : {}),
    });
  }
  st.pendingReactions = nextPending;
  return st;
}

test('V7 (Gen 6 ExIt) 176 通道前缀与 V6 逐位一致，react 路线掩码和为 1 且严格满足 6× 花色置换等变', () => {
  let sawReact = false;
  let sawDiscard = false;
  const perms: ReadonlyArray<readonly [number, number, number]> = [
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ];

  for (let seed = 20260601; seed < 20260615 && (!sawReact || !sawDiscard); seed++) {
    const game = new RuleAdapter(seed, { dealerSeat: seed % 4, kamoMode: seed % 2 === 0, birdCount: 2 }, table);
    for (let step = 0; step < 50 && !game.isTerminal(); step++) {
      const seat = game.getDecisionSeat();
      const view = game.getPublicState(seat);
      const b6 = encodeBatch([view], table, FEATURE_VERSION_V6);
      const b7 = encodeBatch([view], table, FEATURE_VERSION_V7);

      assert.equal(b7.channels, CHANNELS_V7);
      assert.equal(b7.features.length, CHANNELS_V7 * 27);
      assert.deepEqual(b7.features.subarray(0, CHANNELS_V6 * 27), b6.features);
      assert.ok(b7.features.every(Number.isFinite));

      const row = new Uint8Array(PUBLIC_BYTES_V7);
      packPublicV7(view, table, row);
      assert.deepEqual(unpackPublicV7(row).features, b7.features);

      if (view.turnPhase === 'react' && view.myReaction && !sawReact) {
        const hasCall = view.legalActions.some((a) => a.type === 'chi' || a.type === 'peng' || a.type === 'gang');
        if (hasCall) {
          sawReact = true;
          // 检查 ch 168..171 路线掩码和为 1.0
          let anyMaskOne = false;
          for (let r = 0; r < 4; r++) {
            let sum = 0;
            for (let t = 0; t < 27; t++) sum += b7.features[(168 + r) * 27 + t];
            assert.ok(sum === 0 || Math.abs(sum - 1) < 1e-5, `react route ${r} mask sum=${sum}`);
            if (Math.abs(sum - 1) < 1e-5) anyMaskOne = true;
          }
          assert.ok(anyMaskOne, '有吃碰杠的 react 阶段至少有一条路线掩码和为 1');

          // 严格 6× 花色等变检查（排除 V1 ch 9..11 绝对花色 one-hot）
          const baseOracle = game.getOracleState();
          for (const p of perms) {
            const gPerm = new RuleAdapter(permuteOracleState(baseOracle, p), {}, table);
            const vPerm = gPerm.getPublicState(seat);
            const b7p = encodeBatch([vPerm], table, FEATURE_VERSION_V7);
            for (let c = 164; c < CHANNELS_V7; c++) {
              for (let t = 0; t < 27; t++) {
                const pt = permTile(t, p);
                const diff = Math.abs(b7.features[c * 27 + t] - b7p.features[c * 27 + pt]);
                assert.ok(diff < 1e-6, `react ch=${c} t=${t} perm=${p} diff=${diff}`);
              }
            }
          }
        }
      }

      if (view.turnPhase === 'discard' && step >= 12 && !sawDiscard) {
        sawDiscard = true;
        const baseOracle = game.getOracleState();
        for (const p of perms) {
          const gPerm = new RuleAdapter(permuteOracleState(baseOracle, p), {}, table);
          const vPerm = gPerm.getPublicState(seat);
          const b7p = encodeBatch([vPerm], table, FEATURE_VERSION_V7);
          for (let c = 164; c < CHANNELS_V7; c++) {
            for (let t = 0; t < 27; t++) {
              const pt = permTile(t, p);
              const diff = Math.abs(b7.features[c * 27 + t] - b7p.features[c * 27 + pt]);
              assert.ok(diff < 1e-6, `discard ch=${c} t=${t} perm=${p} diff=${diff}`);
            }
          }
        }
        const cands = computeMathCandidates(view, table);
        assert.ok(cands[0] >= 0 && view.legal_action_mask[cands[0]] === 1, 'math cand[0] 必须是合法动作');
        const lbl = new Float32Array(LABEL6_WIDTH);
        labelGen6(lbl, game, view, table, expectedBirdMultiplier, 0, true);
        assert.equal(lbl[58], 0);
        assert.equal(lbl[60], cands[0]);
      }

      game.step(view.legalActions[0]);
    }
  }
  assert.ok(sawReact && sawDiscard, '测试用例应覆盖 react 和 discard 阶段');
});

test('onnx.ts 同时兼容 Gen 6 ExIt (featureVersion=7, 176ch) 与 Gen 4.2 (V6, 164ch)', async () => {
  const game = new RuleAdapter(20260699, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  const view = game.getPublicState(game.getDecisionSeat());
  const bytes = new Uint8Array([6, 0, 7, 6]);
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
            assert.deepEqual(feeds.features.dims, [b, CHANNELS_V7, 27]);
            const mk = (w: number, fill = 0) => ({ data: new Float32Array(b * w).fill(fill), dims: [b, w] });
            const logits = new Float32Array(b * ACTION_COUNT).fill(-1e9);
            for (const id of view.legalActionIds) logits[id] = 0.2;
            logits[view.legalActionIds[0]] = 2.0;
            return {
              logits: { data: logits, dims: [b, ACTION_COUNT] },
              value: mk(1, 0.8),
              embedding: mk(128, 0.1),
              action_q: mk(ACTION_COUNT, 0.5),
              danger: mk(27, 0.04),
              opponent_discard: mk(81, 1 / 27),
              meld_plan: mk(108, 1 / 27),
              hand_estimate: mk(81, 0.1),
              wait_estimate: mk(81, 0.02),
              opp_tenpai: mk(3, 0.1),
              opp_threat: mk(3, 0.2),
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
      arch: 'gen6',
      sha256,
      featureVersion: FEATURE_VERSION_V7,
      actionVersion: ACTION_SPACE_VERSION,
      actionIds: { ...ACTION_ID },
      channels: CHANNELS_V7,
      tiles: 27,
      actionCount: ACTION_COUNT,
      embeddingSize: 128,
      smoke: false,
    },
    table,
  );
  const [pred] = await policy.predict([view]);
  assert.equal(pred.id, view.legalActionIds[0]);
  assert.ok(Math.abs(pred.value - 0.8) < 1e-6);
  await policy.release();
});

test('exitBridge.ts 端到端 IPC 实跑：V7 176ch 对局快照 + CRN 同随机数多分支推演（含牌数守恒审计）', async () => {
  const proc = spawn(process.execPath, ['scripts/nanikiru/exitBridge.ts'], {
    cwd: process.cwd(),
    env: { ...process.env, MAJ_GEN6_LABELS: '1', EXIT_AUDIT: '1' },
    stdio: ['pipe', 'pipe', 'pipe'],
  });

  let stderr = '';
  proc.stderr.on('data', (chunk) => {
    stderr += chunk.toString('utf8');
  });

  let buf: Buffer = Buffer.alloc(0);
  const waiters: Array<(frame: Buffer) => void> = [];
  let procErr: Error | null = null;
  proc.once('error', (err) => {
    procErr = err;
  });
  proc.stdout.on('data', (chunk: Buffer) => {
    buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
    while (buf.length >= 4) {
      const len = buf.readUInt32LE(0);
      if (buf.length < 4 + len) break;
      const frame = buf.subarray(4, 4 + len);
      buf = buf.subarray(4 + len);
      waiters.shift()?.(frame);
    }
  });

  const sendRecv = (op: number, body: Buffer): Promise<Buffer> => {
    if (procErr) return Promise.reject(procErr);
    const hdr = Buffer.allocUnsafe(5);
    hdr.writeUInt32LE(1 + body.length, 0);
    hdr[4] = op;
    return new Promise((resolve) => {
      waiters.push(resolve);
      proc.stdin.write(hdr);
      if (body.length) proc.stdin.write(body);
    });
  };

  try {
    // 1) OP_RESET (8 桌, V7 176ch, 2 鸟, 保存快照)
    let frame = await sendRecv(
      1,
      Buffer.from(
        JSON.stringify({
          numEnvs: 8,
          seed: 20261230,
          featureVersion: 7,
          birdCounts: [2],
          autoReset: false,
          saveSnapshots: true,
          maxSnapshots: 64,
        }),
      ),
    );

    const savedSnaps: Array<{ snapId: number; actions: number[] }> = [];
    for (let iter = 0; iter < 80; iter++) {
      const M = frame.readUInt32LE(0);
      const F = frame.readUInt32LE(4);
      const ch = frame.readUInt32LE(12);
      assert.equal(ch, CHANNELS_V7);
      if (M === 0) break;

      let off = 16 + F * 64 + M * 16 + M * ch * 27 * 4;
      const masks = new Float32Array(frame.buffer, frame.byteOffset + off, M * ACTION_COUNT);
      off += M * ACTION_COUNT * 4 + M * 19 * 27 * 4;
      const labels = new Float32Array(frame.buffer, frame.byteOffset + off, M * LABEL6_WIDTH);

      const acts = new Int32Array(M);
      for (let i = 0; i < M; i++) {
        const legal: number[] = [];
        for (let a = 0; a < ACTION_COUNT; a++) {
          if (masks[i * ACTION_COUNT + a] > 0.5) legal.push(a);
        }
        assert.ok(legal.length > 0);
        acts[i] = legal.includes(ACTION_ID.hu) ? ACTION_ID.hu : legal[0];
        const snapId = Math.round(labels[i * LABEL6_WIDTH + 58]);
        if (snapId >= 0 && savedSnaps.length < 4 && legal.length >= 2) {
          savedSnaps.push({ snapId, actions: legal.slice(0, Math.min(3, legal.length)) });
        }
      }
      frame = await sendRecv(2, Buffer.from(acts.buffer, acts.byteOffset, acts.byteLength));
    }

    assert.ok(savedSnaps.length >= 2, `应至少采集到 2 个快照，实际=${savedSnaps.length}`);

    // 2) OP_CRN_START: 对每个快照跑 2 个共享牌墙洗牌的 CRN 分支
    const jobs = savedSnaps.map((s, idx) => ({
      snapId: s.snapId,
      actions: s.actions,
      wallShuffles: 2,
      seed: 99000 + idx,
      maxSteps: 16,
      rolloutMode: 'self',
    }));
    const expectedBranches = jobs.reduce((acc, j) => acc + j.actions.length * j.wallShuffles, 0);
    let crn = await sendRecv(4, Buffer.from(JSON.stringify({ featureVersion: 7, jobs })));
    let leavesDone = 0;
    const seenIdx = new Set<number>();

    for (let guard = 0; guard < 120; guard++) {
      const M = crn.readUInt32LE(0);
      const L = crn.readUInt32LE(4);
      const C = crn.readUInt32LE(8);
      const ch = crn.readUInt32LE(12);
      assert.equal(ch, CHANNELS_V7);

      const masksOff = 16 + M * 12 + M * ch * 27 * 4;
      const masks = new Float32Array(crn.buffer, crn.byteOffset + masksOff, M * ACTION_COUNT);
      const leafMetaOff = masksOff + M * ACTION_COUNT * 4;
      for (let l = 0; l < L; l++) {
        const bIdx = crn.readInt32LE(leafMetaOff + l * 16);
        const doneType = crn.readInt32LE(leafMetaOff + l * 16 + 4);
        assert.ok(doneType === 1 || doneType === 2);
        seenIdx.add(bIdx);
        leavesDone++;
      }
      assert.ok(C <= L);
      if (M === 0) break;

      const acts = new Int32Array(M);
      for (let i = 0; i < M; i++) {
        let pick = -1;
        for (let a = 0; a < ACTION_COUNT; a++) {
          if (masks[i * ACTION_COUNT + a] > 0.5) {
            pick = a;
            break;
          }
        }
        assert.ok(pick >= 0);
        acts[i] = pick;
      }
      crn = await sendRecv(5, Buffer.from(acts.buffer, acts.byteOffset, acts.byteLength));
    }

    assert.equal(leavesDone, expectedBranches, `CRN 所有分支应全部完成: ${leavesDone}/${expectedBranches}`);
    assert.equal(seenIdx.size, expectedBranches);
    assert.equal(stderr, '', `exitBridge 不应有 stderr 报错: ${stderr}`);
  } finally {
    const bye = Buffer.allocUnsafe(5);
    bye.writeUInt32LE(1, 0);
    bye[4] = 3;
    proc.stdin.write(bye);
    proc.stdin.end();
    await new Promise((r) => proc.once('close', r));
  }
});
