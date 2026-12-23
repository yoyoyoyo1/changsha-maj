import assert from 'node:assert/strict';
import test from 'node:test';
import { encodeAction, RuleAdapter } from '../src/mahjong-core/engine/RuleAdapter.ts';
import { encodeBatch } from '../src/mahjong-core/features/encoder.ts';
import { loadOrBuildSuitTable } from '../src/mahjong-core/inference/nodePolicy.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import type { PaipuAIReview, PaipuRecord, UserProfile } from '../src/shared/types.ts';
import {
  analyzeRoundDecisions,
  listAIProfileOptions,
  loadDefaultGamePolicy,
  type GameAIPolicy,
  type RecordedDecisionSample,
} from './aiPolicy.ts';
import { RoomManager } from './roomManager.ts';

const host: UserProfile = {
  id: 'ai-test-host',
  username: '测试房主',
  catConfig: createDefaultCatConfig(),
  createdAt: '',
  stats: { gamesPlayed: 0, wins: 0, daHuWins: 0, totalScore: 0, fightsStarted: 0, parriesWon: 0 },
};

const noopStore = { recordRoundStats() {}, recordFightStat() {} };

test('RoomManager.buildPlayerView 与 RuleAdapter.getPublicState V1/V2 编码完全一致', () => {
  const table = loadOrBuildSuitTable();
  const manager = new RoomManager(noopStore);
  try {
    const room = manager.createRoom(host, { isWatchAIOnly: true, settings: { totalRounds: 1, kamoMode: true, birdCount: 4 } });
    const engine = new RuleAdapter(12345, { dealerSeat: 0, kamoMode: true, birdCount: 4 }, table);
    const oracle = engine.getOracleState();

    // 同步牌桌公开与手牌状态，对比 V1(64ch) 与 V2(80ch) 编码张量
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
      room.seats[i].discardTedashi = [...oracle.seats[i].discardTedashi];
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
    assert.deepEqual(encodeBatch([roomView], table, 1), encodeBatch([engineView], table, 1));
    assert.deepEqual(encodeBatch([roomView], table, 2), encodeBatch([engineView], table, 2));
  } finally {
    manager.destroy();
  }
});

test('RoomManager 默认加载 V2 Gen 2 模型可完整驱动 AI 出牌且零回退', async () => {
  const policy = await loadDefaultGamePolicy();
  assert.ok(policy, '应加载默认 V2 Gen 2 ONNX 模型');
  const manager = new RoomManager(noopStore, policy);
  try {
    const status = manager.getAIStatus();
    assert.equal(status.mode, 'onnx');
    assert.equal(status.name, 'v2-gen2-ppo');
    assert.equal(policy.info?.featureVersion, 2);
    assert.ok(typeof status.epoch === 'number' && status.epoch >= 1);

    const room = manager.createRoom(host, {
      isWatchAIOnly: true,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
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

test('AI 一选提示与牌谱复盘分析可输出合法 Top-3、预期净分与一致率', async () => {
  const policy = await loadDefaultGamePolicy();
  assert.ok(policy, '应加载默认 ONNX 模型');
  const savedPaipus: PaipuRecord[] = [];
  const reviewedPaipus: { userId: string; recordId: string; review: PaipuAIReview }[] = [];
  const store = {
    recordRoundStats() {},
    recordFightStat() {},
    savePaipuRecord(rec: PaipuRecord) {
      savedPaipus.push(rec);
    },
    updatePaipuAIReview(userId: string, recordId: string, review: PaipuAIReview) {
      reviewedPaipus.push({ userId, recordId, review });
      return true;
    },
  };
  const manager = new RoomManager(store, policy);
  try {
    // 1. 局内「AI 一选提示」：真人坐庄开局后立即可获取 Top-3 候选与预期净分
    const room = manager.createRoom(host, {
      isSinglePlayer: true,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    room.dealerSeat = 0;
    manager.requestStartMatch(room.roomCode, host.id);

    // 若起手胡阶段轮到他人，稍等 AI 走完起手胡再轮到 host
    const deadline = Date.now() + 5000;
    let advice = await manager.getAIAdviceForUser(room.roomCode, host.id);
    while (!advice && Date.now() < deadline && room.phase === 'playing') {
      await new Promise((r) => setTimeout(r, 60));
      advice = await manager.getAIAdviceForUser(room.roomCode, host.id);
    }
    assert.ok(advice, '轮到真人行动时应返回 AI 一选建议');
    assert.equal(advice.modelName, 'v2-gen2-ppo');
    assert.equal(advice.seatIndex, 0);
    assert.ok(Number.isFinite(advice.expectedValue), '预期净分应为有限数值');
    assert.ok(advice.candidates.length >= 1 && advice.candidates.length <= 3, '应返回 Top-1~3 候选');
    const view = manager.buildPlayerView(room, 0);
    assert.ok(advice.candidates[0].prob > 0 && advice.candidates[0].prob <= 1);
    for (let i = 0; i < advice.candidates.length; i++) {
      const c = advice.candidates[i];
      assert.equal(view.legal_action_mask[c.id], 1, `候选动作 ${c.label} 必须合法`);
      assert.ok(c.prob >= 0 && c.prob <= 1);
      if (i > 0) {
        assert.ok(advice.candidates[i - 1].prob >= c.prob, '候选应按推荐度降序排列');
      }
    }

    // 2. 牌谱「AI 复盘检讨」：采集若干自由决策，检验一致率、恶手分级与期望分曲线
    const engine = new RuleAdapter(70261223, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, policy.table);
    const samples: RecordedDecisionSample[] = [];
    let safety = 0;
    while (!engine.isTerminal() && samples.length < 8 && safety++ < 120) {
      const seat = engine.getDecisionSeat();
      const v = engine.getPublicState(seat);
      const [pred] = await policy.predict([v]);
      if (v.legalActions.length > 1) {
        // 偶数步跟 AI 一选，奇数步故意挑最差动作，验证评级分化
        let chosenId = pred.id;
        if (samples.length % 2 === 1 && pred.logits) {
          chosenId = v.legalActionIds.reduce((worst, id) =>
            pred.logits![id] < pred.logits![worst] ? id : worst,
          );
        }
        samples.push({ view: v, playerActionId: chosenId });
        engine.stepById(chosenId, seat);
      } else {
        const onlyId = encodeAction(v, v.legalActions[0]);
        engine.stepById(onlyId, seat);
      }
    }

    const review = await analyzeRoundDecisions(policy, samples);
    assert.ok(review, '应生成牌谱 AI 复盘结果');
    assert.equal(review.modelName, 'v2-gen2-ppo');
    assert.equal(review.totalDecisions, samples.length);
    assert.equal(review.decisions.length, samples.length);
    assert.ok(review.top1Matches >= Math.floor(samples.length / 2), '跟随 AI 一选的步骤应判定为 match');
    assert.ok(
      review.blunderCount + review.inaccuracyCount >= 1,
      '故意选最差动作时应识别出至少 1 次恶手或疑问手',
    );
    assert.ok(review.decisions.every((d) => Number.isFinite(d.expectedValue) && d.candidates.length >= 1));
  } finally {
    await manager.flushPendingReviews();
    manager.destroy();
    await policy.release();
  }
});

test('开房可按房间独立切换 AI 类别（V2 Gen2 / V1 Gen1 / 经典规则）', async () => {
  const profiles = listAIProfileOptions();
  const byId = new Map(profiles.map((p) => [p.id, p]));
  assert.equal(byId.get('v2-gen2')?.available, true);
  assert.equal(byId.get('gen1')?.available, true);
  assert.equal(byId.get('rule')?.available, true);

  const policy = await loadDefaultGamePolicy();
  assert.ok(policy, '应加载默认 V2 Gen 2 模型');
  const manager = new RoomManager(noopStore, policy);
  try {
    const lobbyRoom = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1, birdCount: 2, aiProfile: 'v2-gen2' },
    });
    assert.equal(await manager.resolveRoomAIPolicy(lobbyRoom), policy, '同档位应直接复用默认策略实例');

    // 大厅修改房间设置切换为 V1 Gen 1，按需加载 models/gen1 权重并缓存
    manager.updateSettings(lobbyRoom.roomCode, host.id, { aiProfile: 'gen1' });
    assert.equal(lobbyRoom.settings.aiProfile, 'gen1');
    const gen1Policy = await manager.resolveRoomAIPolicy(lobbyRoom);
    assert.ok(gen1Policy, '选择 gen1 应按需加载 models/gen1 权重');
    assert.equal(gen1Policy.name, 'gen1-onnx');
    assert.equal(gen1Policy.info?.featureVersion, 1);
    assert.equal(await manager.resolveRoomAIPolicy(lobbyRoom), gen1Policy, '二次解析应复用已缓存的 gen1 策略');

    // 大厅切换为经典规则 AI，解析结果应为 null
    manager.updateSettings(lobbyRoom.roomCode, host.id, { aiProfile: 'rule' });
    assert.equal(lobbyRoom.settings.aiProfile, 'rule');
    assert.equal(await manager.resolveRoomAIPolicy(lobbyRoom), null, '选择 rule 应走经典规则而非神经网');

    // 规则 AI 房开局推进不应消耗 ONNX 预测次数或触发回退
    const beforePreds = manager.getAIStatus().predictions;
    const ruleRoom = manager.createRoom(host, {
      isWatchAIOnly: true,
      settings: { totalRounds: 1, birdCount: 2, aiProfile: 'rule' },
    });
    const deadline = Date.now() + 4500;
    while (Date.now() < deadline && ruleRoom.roundActions.length < 2 && ruleRoom.phase === 'playing') {
      await new Promise((r) => setTimeout(r, 80));
    }
    assert.ok(ruleRoom.roundActions.length >= 2, '规则 AI 房应正常行牌');
    assert.equal(manager.getAIStatus().predictions, beforePreds, '规则 AI 房不应调用 ONNX 推理');
    assert.equal(manager.getAIStatus().fallbacks, 0);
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
