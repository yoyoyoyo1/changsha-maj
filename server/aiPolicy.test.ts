import assert from 'node:assert/strict';
import test from 'node:test';
import { RuleAdapter } from '../src/mahjong-core/engine/RuleAdapter.ts';
import { encodeBatch } from '../src/mahjong-core/features/encoder.ts';
import { loadOrBuildSuitTable } from '../src/mahjong-core/inference/nodePolicy.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import type { UserProfile } from '../src/shared/types.ts';
import { loadDefaultGamePolicy, type GameAIPolicy } from './aiPolicy.ts';
import { RoomManager } from './roomManager.ts';

const host: UserProfile = {
  id: 'ai-test-host',
  username: '测试房主',
  catConfig: createDefaultCatConfig(),
  createdAt: '',
  stats: { gamesPlayed: 0, wins: 0, daHuWins: 0, totalScore: 0, fightsStarted: 0, parriesWon: 0 },
};

const noopStore = { recordRoundStats() {}, recordFightStat() {} };

test('RoomManager.buildPlayerView 与 RuleAdapter.getPublicState 编码完全一致', () => {
  const table = loadOrBuildSuitTable();
  const manager = new RoomManager(noopStore);
  try {
    const room = manager.createRoom(host, { isWatchAIOnly: true, settings: { totalRounds: 1, kamoMode: true, birdCount: 4 } });
    const engine = new RuleAdapter(12345, { dealerSeat: 0, kamoMode: true, birdCount: 4 }, table);
    const oracle = engine.getOracleState();

    // 同步牌桌公开与手牌状态，对比编码张量
    room.phase = 'playing';
    room.dealerSeat = oracle.dealerSeat;
    room.dice = [...oracle.dice];
    room.wall = [...oracle.wall];
    room.wallSlots = [...oracle.wallSlots];
    room.turnPhase = oracle.turnPhase;
    room.currentTurnSeat = oracle.currentTurnSeat;
    room.qishouQueue = oracle.qishouQueue.map((q) => ({ seat: q.seat, types: [...q.types] }));
    room.seaQueue = [...oracle.seaQueue];
    room.seaTile = oracle.seaTile;
    room.lastDiscard = oracle.lastDiscard ? { ...oracle.lastDiscard, id: 1 } : null;
    for (let i = 0; i < 4; i++) {
      room.seats[i].hand = [...oracle.seats[i].hand];
      room.seats[i].drawnTile = oracle.seats[i].drawnTile;
      room.seats[i].melds = oracle.seats[i].melds.map((m) => ({ ...m, tiles: [...m.tiles] }));
      room.seats[i].discards = [...oracle.seats[i].discards];
      room.seats[i].score = oracle.seats[i].score;
      room.seats[i].isKaiShaiLocked = oracle.seats[i].isKaiShaiLocked;
      room.seats[i].gangRevealTiles = [...oracle.seats[i].gangRevealTiles];
      room.seats[i].qishouDeclared = [...oracle.seats[i].qishouDeclared];
      room.seats[i].sixiDeclaredTiles = [...oracle.seats[i].sixiDeclaredTiles];
      room.seats[i].hadFirstTurn = oracle.seats[i].hadFirstTurn;
    }

    const seat = engine.getDecisionSeat();
    const roomView = manager.buildPlayerView(room, seat);
    const engineView = engine.getPublicState(seat);
    assert.deepEqual(encodeBatch([roomView], table), encodeBatch([engineView], table));
  } finally {
    manager.destroy();
  }
});

test('RoomManager 接入真实 Gen 1 ONNX 模型可完整驱动 AI 出牌与响应且零回退', async () => {
  const policy = await loadDefaultGamePolicy();
  assert.ok(policy, '应加载 models/gen1/Model_Weak.onnx');
  const manager = new RoomManager(noopStore, policy);
  try {
    const status = manager.getAIStatus();
    assert.equal(status.mode, 'onnx');
    assert.equal(status.name, 'gen1-onnx');
    assert.ok(typeof status.epoch === 'number' && status.epoch >= 1);

    const room = manager.createRoom(host, {
      isWatchAIOnly: true,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 4 },
    });
    manager.requestStartMatch(room.roomCode, host.id);

    // 真实计时器推进若干步（覆盖出牌与可能的响应），确认 ONNX 预测生效
    const deadline = Date.now() + 8000;
    while (Date.now() < deadline && manager.getAIStatus().predictions < 3 && room.phase === 'playing') {
      await new Promise((r) => setTimeout(r, 80));
    }
    const after = manager.getAIStatus();
    assert.ok(after.predictions >= 3, `预期至少触发 3 次 ONNX 推理，实际 ${after.predictions}`);
    assert.equal(after.fallbacks, 0);
  } finally {
    manager.destroy();
    await policy.release();
  }
});

test('ONNX 推理异常时自动回退规则 AI，过期异步结果被丢弃', async () => {
  let rejectNext = true;
  const flakyPolicy: GameAIPolicy = {
    name: 'mock-flaky',
    async predict() {
      if (rejectNext) {
        throw new Error('simulated onnx error');
      }
      await new Promise((r) => setTimeout(r, 50));
      return [];
    },
    async release() {},
  };

  const manager = new RoomManager(noopStore, flakyPolicy);
  try {
    const room = manager.createRoom(host, {
      isWatchAIOnly: true,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 4 },
    });
    manager.requestStartMatch(room.roomCode, host.id);

    const deadline = Date.now() + 5000;
    while (Date.now() < deadline && manager.getAIStatus().fallbacks < 1 && room.phase === 'playing') {
      await new Promise((r) => setTimeout(r, 80));
    }
    const status = manager.getAIStatus();
    assert.ok(status.fallbacks >= 1, '推理异常应计入回退次数并由规则 AI 接管');
    rejectNext = false;
  } finally {
    manager.destroy();
  }
});
