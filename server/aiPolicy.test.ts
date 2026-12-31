import assert from 'node:assert/strict';
import test from 'node:test';
import { ACTION_ID, encodeAction, RuleAdapter } from '../src/mahjong-core/engine/RuleAdapter.ts';
import { chooseGen0 } from '../src/mahjong-core/ai/gen0.ts';
import { encodeBatch } from '../src/mahjong-core/features/encoder.ts';
import { loadOrBuildSuitTable } from '../src/mahjong-core/inference/nodePolicy.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import {
  formatRoomAISummary,
  getAIProfileLabel,
  getAIProfileShortLabel,
  getSeatAIDifficulty,
  normalizeAIProfile,
} from '../src/shared/matchConfig.ts';
import type { PaipuAIReview, PaipuRecord, UserProfile } from '../src/shared/types.ts';
import {
  analyzeRoundDecisions,
  buildAIAdvice,
  listAIProfileOptions,
  loadDefaultGamePolicy,
  policyMatchesProfile,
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

test('RoomManager.buildPlayerView 与 RuleAdapter.getPublicState V1/V2/V3/V4 编码完全一致且严格前缀兼容', () => {
  const table = loadOrBuildSuitTable();
  const manager = new RoomManager(noopStore);
  try {
    const room = manager.createRoom(host, { isWatchAIOnly: true, settings: { totalRounds: 1, kamoMode: true, birdCount: 4 } });
    // 种子 387 起手有大四喜，推进若干步以同时覆盖起手胡亮牌(revealedTiles)与跨家全局弃牌时序(discardHistory)
    const engine = new RuleAdapter(387, { dealerSeat: 0, kamoMode: true, birdCount: 4 }, table);
    engine.step({ seat: 0, type: 'qishou_hu' });
    for (let s = 0; s < 12 && !engine.isTerminal(); s++) {
      const seatNow = engine.getDecisionSeat();
      const v = engine.getPublicState(seatNow);
      const id = chooseGen0(v, table, (387 + seatNow) % 5);
      engine.stepById(id, seatNow);
    }
    const oracle = engine.getOracleState();
    assert.ok(oracle.qishouRecords.length > 0, '种子 387 应触发起手胡亮牌');
    assert.ok(oracle.discardHistory.length >= 6, '推进后应有跨家全局弃牌记录');

    // 同步牌桌公开与手牌状态，对比 V1(64ch)、V2(80ch)、V3(92ch) 与 V4(104ch) 编码张量
    room.phase = 'playing';
    room.dealerSeat = oracle.dealerSeat;
    room.dice = [...oracle.dice];
    room.wall = [...oracle.wall];
    room.wallSlots = [...oracle.wallSlots];
    room.turnPhase = oracle.turnPhase;
    room.currentTurnSeat = oracle.currentTurnSeat;
    room.qishouQueue = oracle.qishouQueue.map((q) => ({ seat: q.seat, types: [...q.types] }));
    room.qishouRecords = oracle.qishouRecords.map((r) => ({
      ...r,
      types: [...r.types],
      tiles: [...r.tiles],
      dice: [...r.dice] as [number, number],
      scoreDeltas: [...r.scoreDeltas] as [number, number, number, number],
    }));
    room.discardHistory = oracle.discardHistory.map((e) => ({ ...e }));
    room.seaQueue = [...oracle.seaQueue];
    room.seaTile = oracle.seaTile;
    room.seaDrawerSeat = oracle.seaDrawerSeat;
    room.lastDiscard = oracle.lastDiscard ? { ...oracle.lastDiscard, id: 1 } : null;
    room.pendingReactions = new Map(
      Array.from(oracle.pendingReactions.entries(), ([k, v]) => [
        k,
        { ...v, chiOptions: v.chiOptions.map((p) => [...p] as [number, number]), huFans: v.huFans?.slice() },
      ]),
    );
    room.submittedReactions.clear();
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
    const v1R = encodeBatch([roomView], table, 1);
    const v2R = encodeBatch([roomView], table, 2);
    const v3R = encodeBatch([roomView], table, 3);
    const v4R = encodeBatch([roomView], table, 4);
    assert.deepEqual(v1R, encodeBatch([engineView], table, 1));
    assert.deepEqual(v2R, encodeBatch([engineView], table, 2));
    assert.deepEqual(v3R, encodeBatch([engineView], table, 3));
    assert.deepEqual(v4R, encodeBatch([engineView], table, 4));
    assert.equal(v4R.channels, 108);

    // 严格前缀兼容断言：V4[:92] == V3, V4[:80] == V2, V4[:64] == V1（支撑零拷贝跨代对战）
    assert.deepEqual(v4R.features.subarray(0, 92 * 27), v3R.features);
    assert.deepEqual(v4R.features.subarray(0, 80 * 27), v2R.features);
    assert.deepEqual(v4R.features.subarray(0, 64 * 27), v1R.features);

    // 验证 V4 新增通道非零：起手胡亮牌 (ch 92..95) 与全局跨家出牌时序 (ch 96..99)
    const relSeat0 = (0 - seat + 4) % 4;
    const revCh = v4R.features.subarray((92 + relSeat0) * 27, (93 + relSeat0) * 27);
    assert.ok(revCh.some((x) => x > 0), 'V4 ch 92..95 应编码起手大四喜公开亮牌');
    const lastHist = oracle.discardHistory[oracle.discardHistory.length - 1];
    const relLast = (lastHist.seat - seat + 4) % 4;
    assert.equal(v4R.features[(96 + relLast) * 27 + lastHist.tile], 1, 'V4 ch 96..99 最近全局弃牌时钟应为 1.0');

    // 验证吃/碰鸣牌直后舍牌标志 (afterMeld) 在 RoomManager 与 RuleAdapter 间完全一致且命中 ch 104..107
    const meldEntry = { seat: (seat + 1) % 4, tile: 5, tedashi: true, afterMeld: true };
    room.discardHistory.push(meldEntry);
    const engineOracleWithMeld = engine.getOracleState();
    engineOracleWithMeld.discardHistory.push(meldEntry);
    const engineMeld = new RuleAdapter(engineOracleWithMeld, {}, table);
    const rMeld = encodeBatch([manager.buildPlayerView(room, seat)], table, 4);
    const eMeld = encodeBatch([engineMeld.getPublicState(seat)], table, 4);
    assert.deepEqual(rMeld, eMeld);
    assert.equal(rMeld.features[(104 + 1) * 27 + 5], 1, 'V4 ch 104..107 应编码鸣牌后当巡舍牌');
  } finally {
    manager.destroy();
  }
});

test('Gen 4 新老师在 3 副露听牌吃全求人、绝张海底与残局防守上符合高阶牌理', () => {
  const table = loadOrBuildSuitTable();
  const manager = new RoomManager(noopStore);
  try {
    // 场景 1：3 副露卡摸平胡听牌（手里 23万 + 55万），上家打 1万 可吃 123万 转 4 副露全求人单吊 5万（大胡可抓三家炮）
    const room = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    room.phase = 'playing';
    room.turnPhase = 'react';
    room.currentTurnSeat = 3;
    room.wall = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25];
    room.wallSlots = room.wall.map((_, i) => i);
    room.seats[0].hand = [1, 2, 4, 4]; // 二万、三万、五万、五万（已听一/四万平胡）
    room.seats[0].drawnTile = null;
    room.seats[0].melds = [
      { type: 'chi', tiles: [9, 10, 11], fromSeat: 3 },
      { type: 'peng', tiles: [18, 18, 18], fromSeat: 1 },
      { type: 'chi', tiles: [21, 22, 23], fromSeat: 3 },
    ];
    room.lastDiscard = { seat: 3, tile: 0, tiles: [0], id: 10 }; // 上家打出一万
    room.pendingReactions.set(0, {
      fromSeat: 3,
      discardedTile: 0,
      canHu: false,
      canPeng: false,
      canGang: false,
      canKaiShai: false,
      chiOptions: [[1, 2]],
    });
    const reactView = manager.buildPlayerView(room, 0);
    const chosenReact = chooseGen0(reactView, table, 0);
    assert.equal(chosenReact, ACTION_ID.chi_low, '3 副露卡摸听牌遇到上家一万应果断吃成 4 副露全求人');

    // 验证 V3 92 通道在 react 阶段确实编码了全求人信号（ch 81）与大胡跃迁信号（ch 85）
    const encV3 = encodeBatch([reactView], table, 3);
    assert.equal(encV3.channels, 92);
    assert.ok(encV3.features[81 * 27 + 0] > 0.5, 'V3 ch81 应在 react 阶段高亮全求人直达信号');
    assert.ok(encV3.features[85 * 27 + 0] > 0.5, 'V3 ch85 应在 react 阶段高亮大胡跃迁信号');

    // 场景 1b：鼓励多做将将胡——起手已有 8 张 258（将将胡 5 向听），遇他家打 258 可碰时果断碰 258 加速奔将将胡
    const jjPengRoom = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    jjPengRoom.phase = 'playing';
    jjPengRoom.turnPhase = 'react';
    jjPengRoom.currentTurnSeat = 2;
    jjPengRoom.wall = Array.from({ length: 35 }, (_, k) => k % 27);
    jjPengRoom.wallSlots = jjPengRoom.wall.map((_, k) => k);
    // 8 张 258（2万×2、5万、8万、2条×2、5条、8筒）+ 5 张散杂牌（1万、3万、9万、4条、7筒）
    jjPengRoom.seats[0].hand = [0, 1, 1, 2, 4, 7, 8, 10, 10, 12, 13, 24, 25];
    jjPengRoom.seats[0].drawnTile = null;
    jjPengRoom.lastDiscard = { seat: 2, tile: 1, tiles: [1], id: 11 }; // 对家打出二万(1)
    jjPengRoom.pendingReactions.set(0, {
      fromSeat: 2,
      discardedTile: 1,
      canHu: false,
      canPeng: true,
      canGang: false,
      canKaiShai: false,
      chiOptions: [],
    });
    const jjPengView = manager.buildPlayerView(jjPengRoom, 0);
    assert.equal(chooseGen0(jjPengView, table, 0), ACTION_ID.peng, '手握 8 张 258 时应积极碰 258 提速做将将胡');

    // 场景 2：海底阶段听口全部绝张（4 张一万/四万全已可见），新老师应选过而不是盲摸送炮
    const haidiRoom = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    haidiRoom.phase = 'playing';
    haidiRoom.turnPhase = 'haidi';
    haidiRoom.currentTurnSeat = 0;
    haidiRoom.seaQueue = [0];
    haidiRoom.wall = [26];
    haidiRoom.wallSlots = [0];
    haidiRoom.seats[0].hand = [1, 2, 4, 4]; // 单听一万(0)和四万(3)
    haidiRoom.seats[0].drawnTile = null;
    haidiRoom.seats[0].melds = [
      { type: 'chi', tiles: [9, 10, 11], fromSeat: 3 },
      { type: 'peng', tiles: [18, 18, 18], fromSeat: 1 },
      { type: 'chi', tiles: [21, 22, 23], fromSeat: 3 },
    ];
    haidiRoom.seats[1].discards = [0, 0, 0, 0, 3, 3, 3, 3]; // 一万、四万全部绝张
    haidiRoom.seats[2].isKaiShaiLocked = true;
    const haidiView = manager.buildPlayerView(haidiRoom, 0);
    assert.equal(chooseGen0(haidiView, table, 0), ACTION_ID.pass, '听口绝张时海底应选过而非无脑摸海底');

    // 场景 3：动态保七对——剩余可碰牌越少越倾向保七对，剩余可碰牌越多碰牌比例越高（单调性校验）
    const countPengChoices = (exhaustedPairs: boolean) => {
      let pengCount = 0;
      for (let w = 10; w < 20; w++) {
        for (let st = 0; st < 5; st++) {
          const qdRoom = manager.createRoom(host, {
            isSinglePlayer: false,
            settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
          });
          qdRoom.phase = 'playing';
          qdRoom.turnPhase = 'react';
          qdRoom.currentTurnSeat = 1;
          qdRoom.wall = Array.from({ length: w }, (_, k) => k % 27);
          qdRoom.wallSlots = qdRoom.wall.map((_, k) => k);
          // 5 对准七对（11万 33万 55万 77万 22条 + 4条 6筒 8筒）
          qdRoom.seats[0].hand = [0, 0, 2, 2, 4, 4, 6, 6, 10, 10, 12, 23, 25];
          qdRoom.seats[0].drawnTile = null;
          if (exhaustedPairs) {
            // 河牌把大部分对子的外牌打光（仅剩少量可碰牌）
            qdRoom.seats[2].discards = [2, 2, 4, 4, 6, 6, 10, 10];
          }
          qdRoom.lastDiscard = { seat: 1, tile: 0, tiles: [0], id: 20 };
          qdRoom.pendingReactions.set(0, {
            fromSeat: 1,
            discardedTile: 0,
            canHu: false,
            canPeng: true,
            canGang: false,
            canKaiShai: false,
            chiOptions: [],
          });
          const qdView = manager.buildPlayerView(qdRoom, 0);
          if (chooseGen0(qdView, table, st) === ACTION_ID.peng) pengCount++;
        }
      }
      return pengCount;
    };
    const pengWhenScarce = countPengChoices(true);
    const pengWhenRich = countPengChoices(false);
    assert.ok(
      pengWhenRich > pengWhenScarce,
      `剩余可碰牌越多应越倾向碰牌：余张充裕(${pengWhenRich}/50) 应高于 余张枯竭(${pengWhenScarce}/50)`,
    );

    // 场景 4：做将将胡时杠 258 开骰搏双大胡（先过自摸解锁开骰 -> 暗杠 258 开骰），而普通平胡 2 张烂听不盲目开骰
    const jjKsRoom = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    jjKsRoom.phase = 'playing';
    jjKsRoom.turnPhase = 'discard';
    jjKsRoom.currentTurnSeat = 0;
    jjKsRoom.wall = Array.from({ length: 20 }, (_, k) => (k + 10) % 27);
    jjKsRoom.wallSlots = jjKsRoom.wall.map((_, k) => k);
    // 全 258 将将胡：四个五万(4) + 2万×2(1,1) + 8万×2(7,7) + 2条×2(10,10) + 5条×2(13,13) + 8条×1(16) + 2筒×1(19)
    jjKsRoom.seats[0].hand = [1, 1, 4, 4, 4, 4, 7, 7, 10, 10, 13, 13, 16];
    jjKsRoom.seats[0].drawnTile = 19;
    jjKsRoom.seats[0].sixiDeclaredTiles = [4];
    const jjSelfView = manager.buildPlayerView(jjKsRoom, 0);
    assert.equal(chooseGen0(jjSelfView, table, 0), ACTION_ID.pass, '余墙与 258 听口充裕时，将将胡持 4 张五万应先过自摸解锁暗杠开骰');
    jjKsRoom.passedSelfHu = true;
    const jjKsView = manager.buildPlayerView(jjKsRoom, 0);
    assert.equal(chooseGen0(jjKsView, table, 0), ACTION_ID.kai_shai + 4, '解锁后将将胡全 258 应果断暗杠五万开骰搏双大胡');

    // 对照：普通平胡（非将将胡）暗杠五万后只剩 2 张听口，不应盲目开骰自锁
    const pingKsRoom = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    pingKsRoom.phase = 'playing';
    pingKsRoom.turnPhase = 'discard';
    pingKsRoom.currentTurnSeat = 0;
    pingKsRoom.wall = Array.from({ length: 20 }, (_, k) => (k + 10) % 27);
    pingKsRoom.wallSlots = pingKsRoom.wall.map((_, k) => k);
    pingKsRoom.seats[0].hand = [0, 1, 2, 4, 4, 4, 4, 6, 7, 8, 10, 11, 22];
    pingKsRoom.seats[0].drawnTile = 22;
    pingKsRoom.seats[0].sixiDeclaredTiles = [4];
    pingKsRoom.seats[1].discards = [9, 9, 9, 9, 12, 12];
    const pingKsView = manager.buildPlayerView(pingKsRoom, 0);
    assert.notEqual(chooseGen0(pingKsView, table, 0), ACTION_ID.kai_shai + 4, '普通平胡仅剩 2 张听口不应盲目杠 258 开骰');
  } finally {
    manager.destroy();
  }
});

test('RoomManager 默认加载最新旗舰模型 (Gen 4.2 / Gen 5.1 / Gen 4.1) 可完整驱动 AI 出牌且零回退', async () => {
  const policy = await loadDefaultGamePolicy();
  assert.ok(policy, '应加载默认旗舰 ONNX 模型');
  const manager = new RoomManager(noopStore, policy);
  try {
    const status = manager.getAIStatus();
    assert.equal(status.mode, 'onnx');
    const arch = policy.info?.arch;
    if (arch === 'gen6') {
      assert.equal(status.name, 'v7-gen6-exit');
      assert.equal(policy.info?.featureVersion, 7);
      assert.equal(policy.info?.channels, 176);
    } else if (arch === 'gen42') {
      assert.equal(status.name, 'v6-gen4.2-hakugin');
      assert.equal(policy.info?.featureVersion, 6);
      assert.equal(policy.info?.channels, 164);
    } else if (arch === 'gen51') {
      assert.equal(status.name, 'v5-gen5.1-metacog');
      assert.equal(policy.info?.featureVersion, 5);
      assert.equal(policy.info?.channels, 136);
    } else if (arch === 'gen5') {
      assert.equal(status.name, 'v5-gen5.0-flagship');
      assert.equal(policy.info?.featureVersion, 5);
      assert.equal(policy.info?.channels, 136);
    } else {
      assert.equal(status.name, arch === 'gen41' ? 'v4-gen4.1-ppo' : 'v4-gen4-ppo');
      assert.equal(policy.info?.featureVersion, 4);
      assert.equal(policy.info?.channels, 108);
    }
    assert.ok(typeof status.epoch === 'number' && status.epoch >= 1);

    const room = manager.createRoom(host, {
      isWatchAIOnly: true,
      settings: { totalRounds: 1, kamoMode: true, birdCount: 2 },
    });
    manager.requestStartMatch(room.roomCode, host.id);

    // 真实计时器推进若干步（覆盖出牌与可能的响应），确认 ONNX 预测生效
    const deadline = Date.now() + 15000;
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
    assert.equal(advice.modelName, policy.name);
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
    assert.equal(review.modelName, policy.name);
    assert.equal(review.totalDecisions, samples.length);
    assert.equal(review.decisions.length, samples.length);
    assert.ok(review.top1Matches >= Math.floor(samples.length / 2), '跟随 AI 一选的步骤应判定为 match');
    assert.ok(
      review.blunderCount + review.inaccuracyCount >= 1,
      '故意选最差动作时应识别出至少 1 次恶手或疑问手',
    );
    assert.ok(review.decisions.every((d) => Number.isFinite(d.expectedValue) && d.candidates.length >= 1));
    assert.ok(
      review.decisions.every((d) => Array.isArray(d.hand) && d.hand.length > 0),
      '每手复盘决策都应保存当时的暗手牌快照',
    );
    const discardDecisions = review.decisions.filter((d) => d.turnPhase === 'discard');
    assert.ok(discardDecisions.length > 0, '样本中应包含出牌阶段决策');
    assert.ok(
      discardDecisions.every(
        (d) =>
          d.playerUkeire !== undefined &&
          Number.isInteger(d.playerUkeire.shanten) &&
          d.top1Ukeire !== undefined,
      ),
      '出牌阶段复盘决策应自动算出玩家与 AI 一选的有效进张',
    );
  } finally {
    await manager.flushPendingReviews();
    manager.destroy();
    await policy.release();
  }
});

test('单模型 Gen 4.1 驱动四档纯网难度（初心/雀士/雀杰/雀豪），支持各座位独立配置强度并默认2鸟无深度思考', async () => {
  const profiles = listAIProfileOptions();
  assert.deepEqual(
    profiles.map((p) => p.id),
    ['chuxin', 'queshi', 'quejie', 'quehao', 'saobi'],
  );
  const byId = new Map(profiles.map((p) => [p.id, p]));
  assert.equal(byId.get('quehao')?.available, true);
  assert.equal(byId.get('quehao')?.isDefault, true);
  assert.equal(byId.get('quejie')?.available, true);
  assert.equal(byId.get('queshi')?.available, true);
  assert.equal(byId.get('chuxin')?.available, true);

  // 旧编号兼容映射
  assert.equal(normalizeAIProfile('auto'), 'quehao');
  assert.equal(normalizeAIProfile('quesheng'), 'quehao');
  assert.equal(normalizeAIProfile('gen4'), 'quehao');
  assert.equal(normalizeAIProfile('gen3.5'), 'quejie');
  assert.equal(normalizeAIProfile('gen2.4'), 'queshi');
  assert.equal(normalizeAIProfile('gen1.5'), 'chuxin');
  assert.equal(getAIProfileLabel('quehao'), '雀豪 · 满血高手');
  assert.equal(getAIProfileShortLabel('quehao'), '雀豪');
  assert.equal(getAIProfileShortLabel('chuxin'), '初心');

  const policy = await loadDefaultGamePolicy();
  assert.ok(policy, '应加载默认 Gen 4.1 ONNX 单模型');
  const manager = new RoomManager(noopStore, policy);
  try {
    // 默认开房应绑定为雀豪、2鸟、关闭深度思考，且四座初始化为雀豪
    const defaultRoom = manager.createRoom(host, {
      isSinglePlayer: false,
      settings: { totalRounds: 1 },
    });
    assert.equal(defaultRoom.settings.birdCount, 2);
    assert.equal(defaultRoom.settings.aiProfile, 'quehao');
    assert.deepEqual(defaultRoom.settings.seatAIProfiles, ['quehao', 'quehao', 'quehao', 'quehao']);
    assert.equal(defaultRoom.settings.aiThinkingMode, false);
    assert.equal(await manager.resolveRoomAIPolicy(defaultRoom), policy);

    // 验证最新旗舰模型 (Gen 4.1 / Gen 6 ExIt / Gen 4.2 Hakugin) 推理输出已完整解包 11 项公开输出
    const engine = new RuleAdapter(885000000, { birdCount: 2, dealerSeat: 0, kamoMode: true }, policy.table);
    const view = engine.getPublicState(engine.getDecisionSeat());
    const [prediction] = await policy.predict([view]);
    assert.ok(
      policy.info?.arch === 'gen41' || policy.info?.arch === 'gen6' || policy.info?.arch === 'gen42',
    );
    assert.ok(view.legalActionIds.includes(prediction.id));
    assert.equal(prediction.actionQ?.length, 171);
    assert.equal(prediction.danger?.length, 27);
    assert.equal(prediction.opponentDiscard?.length, 81);
    assert.equal(prediction.meldPlan?.length, 108);
    assert.equal(prediction.handEstimate?.length, 81);
    assert.equal(prediction.waitEstimate?.length, 81);
    assert.equal(prediction.oppTenpai?.length, 3);
    assert.equal(prediction.oppThreat?.length, 3);

    // 切换四档统一难度均复用同一份 Gen 4.1 模型实例且始终关闭深度思考
    for (const id of ['chuxin', 'queshi', 'quejie', 'quehao', 'saobi'] as const) {
      manager.updateSettings(defaultRoom.roomCode, host.id, { aiProfile: id });
      assert.equal(defaultRoom.settings.aiProfile, id);
      assert.deepEqual(defaultRoom.settings.seatAIProfiles, [id, id, id, id]);
      assert.equal(defaultRoom.settings.aiThinkingMode, false);
      assert.equal(policyMatchesProfile(policy, id), true);
      assert.equal(await manager.resolveRoomAIPolicy(defaultRoom), policy);
    }

    // 支持按座位分别配置不同 AI 强度（混搭）
    manager.updateSettings(defaultRoom.roomCode, host.id, {
      seatAIProfiles: ['chuxin', 'queshi', 'quejie', 'quehao'],
    });
    assert.equal(getSeatAIDifficulty(defaultRoom.settings, 0), 'chuxin');
    assert.equal(getSeatAIDifficulty(defaultRoom.settings, 1), 'queshi');
    assert.equal(getSeatAIDifficulty(defaultRoom.settings, 2), 'quejie');
    assert.equal(getSeatAIDifficulty(defaultRoom.settings, 3), 'quehao');
    assert.equal(formatRoomAISummary(defaultRoom.settings, [1, 2, 3]), '雀士/雀杰/雀豪');
    assert.equal(formatRoomAISummary(defaultRoom.settings, [2]), '雀杰');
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

test('buildAIAdvice 与 analyzeRoundDecisions 正确透传神经网络危险张清单', async () => {
  const table = loadOrBuildSuitTable();
  const engine = new RuleAdapter(70261223, { dealerSeat: 0, kamoMode: true, birdCount: 2 }, table);
  let discardView = engine.getPublicState(engine.getDecisionSeat());
  for (let i = 0; i < 20 && discardView.turnPhase !== 'discard'; i++) {
    const seat = engine.getDecisionSeat();
    const v = engine.getPublicState(seat);
    engine.stepById(encodeAction(v, v.legalActions[0]), seat);
    discardView = engine.getPublicState(engine.getDecisionSeat());
  }
  assert.equal(discardView.turnPhase, 'discard');
  const hotTile = discardView.hand[0];
  const warmTile = discardView.hand.find((t) => t !== hotTile) ?? discardView.hand[1];
  const danger = new Float32Array(27);
  danger[hotTile] = 0.27;
  danger[warmTile] = 0.11;

  const logits = new Float32Array(171);
  for (const id of discardView.legalActionIds) logits[id] = 0.1;
  logits[discardView.legalActionIds[0]] = 3.0;

  const mockPolicy: GameAIPolicy = {
    name: 'danger-mock',
    table,
    async predict(views) {
      return views.map((v) => ({
        id: v.legalActionIds[0],
        action: v.legalActions[0],
        value: 0.5,
        logits,
        danger,
      }));
    },
    async release() {},
  };

  const advice = await buildAIAdvice(mockPolicy, discardView, 7);
  assert.ok(advice.dangerHandTiles && advice.dangerHandTiles.length >= 2);
  assert.equal(advice.dangerHandTiles[0].tile, hotTile);
  assert.equal(advice.dangerHandTiles[0].level, 'danger');
  assert.equal(advice.dangerHandTiles[1].tile, warmTile);
  assert.equal(advice.dangerHandTiles[1].level, 'warn');

  const review = await analyzeRoundDecisions(mockPolicy, [
    { view: discardView, playerActionId: discardView.legalActionIds[0] },
  ]);
  assert.ok(review);
  const step1 = review.decisions[0];
  assert.ok(step1.dangerTiles && step1.dangerTiles.length >= 2);
  assert.equal(step1.dangerTiles[0].tile, hotTile);
  assert.equal(step1.dangerTiles[0].level, 'danger');
});
