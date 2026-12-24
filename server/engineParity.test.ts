import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test, { type TestContext } from 'node:test';
import {
  ACTION_COUNT, ACTION_ID, decodeAction, encodeAction, RuleAdapter, type Action, type OracleState,
} from '../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState, nextRandom } from '../src/mahjong-core/engine/state.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import { calculateDiscardTingOptions, countTiles, sortTiles } from '../src/shared/mahjongRules.ts';
import type { UserProfile } from '../src/shared/types.ts';
import { RoomManager } from './roomManager.ts';

const host: UserProfile = {
  id: 'p0', username: '差分验证', catConfig: createDefaultCatConfig(), createdAt: '',
  stats: { gamesPlayed: 0, wins: 0, daHuWins: 0, totalScore: 0, fightsStarted: 0, parriesWon: 0 },
};

/** 四人均经房间公开接口操作，隔离账号存档与计时器。 */
function fixture(t: TestContext) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const manager = new RoomManager({ recordRoundStats() {}, recordFightStat() {} });
  t.after(() => manager.destroy());
  const room = manager.createRoom(host, { settings: { totalRounds: 1 } });
  for (const seat of room.seats) {
    seat.isAI = false;
    seat.userId = 'p' + seat.seatIndex;
  }

  // 房间与内核各有独立随机流，任一端多消耗一次随机数都能被检测到。
  const random = { rng: 0 };
  t.mock.method(Math, 'random', () => nextRandom(random));
  t.mock.method(crypto, 'randomInt', (min: number, max: number) => min + Math.floor(nextRandom(random) * (max - min)));
  return { manager, room, random, engine: new RuleAdapter(), t };
}

type Fixture = ReturnType<typeof fixture>;

/** 把房间返回的按钮及可选牌转换为动作集合，独立验证每一步可选动作。 */
function roomActions({ manager, room }: Fixture, seat: number): Action[] {
  if (room.settlement) return [];
  const view = manager.buildSnapshotForUser(room, 'p' + seat);
  const actions: Action[] = [];
  if (room.turnPhase === 'react') {
    const r = view.myReaction;
    if (!r) return [];
    actions.push({ seat, type: 'pass' });
    if (r.canHu) actions.push({ seat, type: 'hu' });
    if (r.canGang) actions.push({ seat, type: 'gang' });
    if (r.canKaiShai) actions.push({ seat, type: 'kai_shai', tile: r.discardedTile });
    if (r.canPeng) actions.push({ seat, type: 'peng' });
    for (const chiPair of r.chiOptions) actions.push({ seat, type: 'chi', chiPair });
    return actions;
  }
  if (room.currentTurnSeat !== seat) return [];
  if (view.myQishouTypes) return [{ seat, type: 'qishou_hu' }, { seat, type: 'pass' }];
  if (room.turnPhase === 'haidi') return [{ seat, type: 'haidi' }, { seat, type: 'pass' }];

  const p = view.players[seat];
  const self = view.mySelfActions!;
  const hand = p.drawnTile === null ? p.hand! : [...p.hand!, p.drawnTile];
  if (self.canMidwaySiXi) {
    countTiles(hand).forEach((n, tile) => {
      if (n === 4 && !room.seats[seat].sixiDeclaredTiles.includes(tile)) actions.push({ seat, type: 'midway_sixi', tile });
    });
  }
  if (self.canHu) return [...actions, { seat, type: 'hu' }, { seat, type: 'pass' }];
  if (p.mustDiscardDrawnTile) return [{ seat, type: 'discard', tile: p.drawnTile! }];
  for (const tile of self.anGangTiles) actions.push({ seat, type: 'an_gang', tile });
  for (const tile of self.buGangTiles) actions.push({ seat, type: 'bu_gang', tile });
  for (const tile of self.kaiShaiTiles) actions.push({ seat, type: 'kai_shai', tile });
  for (const tile of new Set(hand)) actions.push({ seat, type: 'discard', tile });
  return actions;
}

/** 核对完整实体牌、询问、分数、随机流和结算，排除网络专用字段。 */
function compare(f: Fixture) {
  const { manager, room, engine, random } = f;
  const state = engine.getOracleState();
  auditState(state);
  assert.ok(manager.auditRoomTileConservation(room).valid, '房间实体牌不守恒');
  assert.equal(state.rng, random.rng);
  assert.equal(engine.isTerminal(), !!room.settlement);
  assert.deepEqual([...state.submittedReactions.keys()], [...room.submittedReactions.keys()]);
  if (room.lastDiscard) {
    const { id, ...discard } = room.lastDiscard;
    assert.deepEqual(state.lastDiscard, discard);
  } else assert.equal(state.lastDiscard, null);
  for (const key of ['turnPhase', 'currentTurnSeat', 'wall', 'wallSlots', 'dice', 'seaTile', 'seaQueue',
    'pendingBuGang', 'pendingReactions', 'qishouQueue', 'qishouRecords', 'discardHistory'] as const) {
    assert.deepEqual(state[key], room[key], key);
  }
  for (const player of state.seats) {
    const actor = room.seats[player.seatIndex];
    for (const key of Object.keys(player) as (keyof typeof player)[]) {
      assert.deepEqual(player[key], actor[key], '座位 ' + player.seatIndex + ' 的 ' + key);
    }
    const seat = actor.seatIndex;
    const expected = room.turnPhase === 'react' || seat === room.currentTurnSeat ? roomActions(f, seat) : [];
    const space = engine.getActionSpace(seat);
    assert.deepEqual(space.legalActions, expected);
    assert.deepEqual(space, manager.getSeatActionSpace(room, seat));
    assert.equal(space.legal_action_mask.length, ACTION_COUNT);
    assert.equal(space.legal_action_mask.reduce((n, bit) => n + bit, 0), expected.length);

    // 直接用房间听牌辅助算法独立核对每一种自由打张，含过胡和副露局面。
    const free = !actor.isKaiShaiLocked && room.seaTile === undefined;
    const full = actor.drawnTile === null ? actor.hand : [...actor.hand, actor.drawnTile];
    const waits = free && expected.some(a => a.type === 'discard')
      ? calculateDiscardTingOptions(full, actor.melds, [], room.settings.kamoMode) : [];
    for (const action of expected) {
      const id = encodeAction(space, action);
      assert.equal(space.legal_action_mask[id], 1);
      assert.deepEqual(decodeAction(space, id), action);
      if (action.type === 'discard') {
        const ting = waits.some(o => o.discardTile === action.tile);
        assert.equal(id, (ting ? ACTION_ID.ting : ACTION_ID.discard) + action.tile);
      }
    }
  }
  if (room.settlement) {
    const result = engine.getResult()!;
    for (const key of ['wins', 'winSource', 'loserSeat', 'scoreDeltas', 'winScoreDeltas', 'bonusScoreDeltas'] as const) {
      assert.deepEqual(result[key], room.settlement[key], key);
    }
    assert.equal(result.nextDealerSeat, room.dealerSeat);
  }
}

/** 执行相同的决定。只在房间端跳过摇骰动画，其他决定均实时提交。 */
function play(f: Fixture, action: Action) {
  const { engine, manager, room, t } = f;
  const { type, seat } = action;
  const user = 'p' + seat;
  // 模型侧走固定编号，房间侧继续用原始动作，比较两条路径的实际结果。
  engine.stepById(encodeAction(engine.getActionSpace(seat), action), seat);
  if (type === 'discard') manager.handlePlayerDiscard(room.roomCode, user, action.tile);
  else if (room.turnPhase === 'react') {
    if (type === 'chi' || type === 'peng' || type === 'gang' || type === 'kai_shai' || type === 'pass' || type === 'hu') {
      manager.handlePlayerReaction(room.roomCode, user, type, type === 'chi' ? action.chiPair : undefined);
    }
  } else if (type !== 'chi' && type !== 'peng' && type !== 'gang') {
    manager.handlePlayerSelfAction(room.roomCode, user, type, 'tile' in action ? action.tile : undefined);
    if (type === 'qishou_hu') t.mock.timers.tick(2200);
  }
  compare(f);
}

test('64 个固定种子逐步对照房间，覆盖四座庄位、卡摸开关和四档抓鸟', t => {
  const f = fixture(t);
  const { room, manager, engine, random } = f;
  const policy = { rng: 729 };
  const types = new Set<string>();
  let steps = 0;
  for (let seed = 0; seed < 64; seed++) {
    room.phase = 'lobby';
    room.roundNumber = 0;
    room.dealerSeat = seed % 4;
    room.settings.kamoMode = Boolean(seed & 4);
    room.settings.birdCount = ([0, 2, 4, 6] as const)[(seed >> 3) % 4];
    random.rng = seed;
    engine.reset(seed, {
      dealerSeat: room.dealerSeat, ...room.settings, scores: room.seats.map(p => p.score) as OracleState['startScores'],
    });
    manager.requestStartMatch(room.roomCode, host.id);
    compare(f);
    let turn = 0;
    while (!engine.isTerminal()) {
      assert.ok(++turn <= 256, '未能结束的种子 ' + seed);
      const actions = engine.getLegalActions();
      const action = actions.find(a => a.type === 'hu' || a.type === 'kai_shai' || a.type === 'midway_sixi') ??
        actions.find(a => a.type === 'gang' || a.type === 'bu_gang' || a.type === 'an_gang') ??
        actions[Math.floor(nextRandom(policy) * actions.length)];
      types.add(action.type);
      steps++;
      try {
        play(f, action);
      } catch (cause) {
        t.diagnostic('种子 ' + seed + ' 第 ' + turn + ' 步 ' + JSON.stringify(action));
        throw cause;
      }
    }
  }
  t.diagnostic('逐步对照 ' + steps + ' 个决定，动作包括 ' + [...types].join('、'));
});

const ready = [0,0,0,9,10,11,18,19,20,13,14,4,4];
const catchHand = [1,2,3,6,7,8,9,10,11,22,23,7,7];
const loose = [1,2,5,6,8,10,12,14,17,19,21,23,26];

/** 构造边界局面，先从整副牌扣除四家手牌与指定墙牌，剩余实体牌放入牌河。 */
function setup(f: Fixture, hands: number[][], drawn: number, wall: number[], rng: number, peng?: number) {
  const s = f.engine.getOracleState();
  s.rng = f.random.rng = rng;
  s.turnPhase = 'discard';
  s.currentTurnSeat = 0;
  s.qishouQueue = [];
  s.wall = wall;
  s.wallSlots = wall.map((_, i) => 108 - wall.length + i);
  s.seats.forEach((p, i) => {
    p.hand = sortTiles(hands[i]);
    p.drawnTile = i === 0 ? drawn : null;
    p.hadFirstTurn = true;
  });
  if (peng !== undefined) s.seats[0].melds.push({ type: 'peng', tiles: [peng, peng, peng], fromSeat: 3 });
  const occupied = countTiles([...hands.flat(), drawn, ...wall, ...s.seats[0].melds.flatMap(m => m.tiles)]);
  occupied.forEach((count, tile) => {
    assert.ok(count <= 4, '牌码超过四张 ' + tile);
    for (let i = count; i < 4; i++) s.seats[tile % 4].discards.push(tile);
  });

  // 两个实现各持一份深拷贝，确保一步修改不会污染对照组。
  f.engine = new RuleAdapter(s);
  const { room } = f;
  room.phase = 'playing';
  room.roundNumber = 1;
  room.settings.kamoMode = s.settings.kamoMode;
  room.settings.birdCount = s.settings.birdCount;
  room.wall = wall.slice();
  room.wallSlots = s.wallSlots.slice();
  room.dice = [...s.dice];
  room.seats.forEach((p, i) => Object.assign(p, structuredClone(s.seats[i])));
  compare(f);
}

test('抢杠胡只转移一张实体牌，保留原碰且不补张', t => {
  const f = fixture(t);
  setup(f, [[2,3,5,6,8,10,12,16,17,19], ready, loose, loose], 15, [4,7,9,18,21,23], 18, 15);
  play(f, { seat: 0, type: 'bu_gang', tile: 15 });
  play(f, { seat: 1, type: 'hu' });
  assert.equal(f.engine.getResult()?.winSource, 'rob');
  assert.equal(f.room.seats[0].melds[0].type, 'peng');
  assert.equal(f.room.seats[0].drawnTile, null);
});

const secondReady = [1,2,3,6,7,8,21,22,23,13,14,25,25];

test('手持第四张牌加杠，逆序提交双响只移除一次，原摸牌并回暗手', t => {
  const f = fixture(t);
  setup(f, [[2,3,5,6,8,10,12,15,17,19], ready, secondReady, loose], 16, [4,7,9,18,21,23], 18, 15);
  play(f, { seat: 0, type: 'bu_gang', tile: 15 });
  play(f, { seat: 2, type: 'hu' });
  assert.equal(f.engine.isTerminal(), false);
  assert.deepEqual(f.engine.getLegalActions(2), []);
  assert.throws(() => f.engine.step({ seat: 2, type: 'pass' }), /非法动作/);
  play(f, { seat: 1, type: 'hu' });
  assert.deepEqual(f.engine.getResult()?.wins.map(w => w.winnerSeat), [1, 2]);
  assert.ok(f.room.seats[0].hand.includes(16));
  assert.ok(!f.room.seats[0].hand.includes(15));
});

test('抢杠全部过后才升级原碰并从尾墩补张', t => {
  const f = fixture(t);
  setup(f, [[2,3,5,6,8,10,12,16,17,19], ready, loose, loose], 15, [4,7,9,18,21,23], 18, 15);
  play(f, { seat: 0, type: 'bu_gang', tile: 15 });
  play(f, { seat: 1, type: 'pass' });
  assert.equal(f.room.seats[0].melds[0].type, 'bu_gang');
  assert.equal(f.room.seats[0].drawnTile, 21);
});

for (const takeWin of [true, false]) {
  test('暗杠开骰同时提供杠开与杠上炮，选择' + (takeWin ? '胡' : '过'), t => {
    const f = fixture(t);
    setup(f, [ready, catchHand, [...catchHand.slice(0, 11), 19, 19], loose], 0, [16,17,21,15,5,6], 7);
    play(f, { seat: 0, type: 'kai_shai', tile: 0 });
    assert.deepEqual(f.room.seats[0].gangRevealTiles, [21,15,16,17]);
    if (takeWin) {
      play(f, { seat: 0, type: 'hu' });
      assert.equal(f.engine.getResult()?.winSource, 'flower');
      assert.equal(f.engine.getResult()?.wins[0].winningTile, 15);
    } else {
      play(f, { seat: 0, type: 'pass' });
      play(f, { seat: 2, type: 'hu' });
      play(f, { seat: 1, type: 'hu' });
      assert.equal(f.engine.getResult()?.winSource, 'gang_pao');
      assert.equal(f.engine.getResult()?.wins.length, 2);
    }
  });
}

test('明杠开骰短墙零张，锁听且不重复落河', t => {
  const f = fixture(t);
  setup(f, [loose, ready, loose, loose], 0, [3,5,7], 30);
  play(f, { seat: 0, type: 'discard', tile: 0 });
  play(f, { seat: 1, type: 'kai_shai', tile: 0 });
  assert.equal(f.room.seats[1].isKaiShaiLocked, true);
  assert.equal(f.room.seats[2].drawnTile, 3);
});

for (const source of ['haidi_self', 'haidi_pao', 'draw']) {
  test('海底按听牌顺序轮询，核验' + source, t => {
    const f = fixture(t);
    setup(f, [loose, loose, ready, secondReady], 25, [15], 7);
    play(f, { seat: 0, type: 'discard', tile: 25 });
    while (f.room.turnPhase === 'react') play(f, { seat: f.engine.getLegalActions()[0].seat, type: 'pass' });
    assert.equal(f.room.currentTurnSeat, 2);
    if (source === 'draw') {
      play(f, { seat: 2, type: 'pass' });
      play(f, { seat: 3, type: 'pass' });
    } else {
      play(f, { seat: 2, type: 'haidi' });
      play(f, { seat: 2, type: source === 'haidi_self' ? 'hu' : 'pass' });
      if (source === 'haidi_pao') play(f, { seat: 3, type: 'hu' });
      assert.equal(f.engine.getResult()?.wins[0].birds[0].times, 2);
    }
    assert.equal(f.engine.getResult()?.winSource, source);
  });
}

test('自摸未决定时拒绝直接加杠，过胡后恢复加杠资格', t => {
  const f = fixture(t);
  setup(f, [[1,2,3,9,10,11,12,14,4,4], loose, loose, loose], 13, [0,6,7,9,18,22], 7, 13);
  assert.ok(f.engine.getLegalActions().some(a => a.type === 'hu'));
  assert.throws(() => f.engine.step({ seat: 0, type: 'bu_gang', tile: 13 }), /非法动作/);
  f.manager.handlePlayerSelfAction(f.room.roomCode, host.id, 'bu_gang', 13);
  compare(f);
  play(f, { seat: 0, type: 'pass' });
  assert.ok(f.engine.getLegalActions().some(a => a.type === 'bu_gang'));
  play(f, { seat: 0, type: 'bu_gang', tile: 13 });
  assert.equal(f.room.seats[0].melds[0].type, 'bu_gang');
});

test('同时可吃可碰，等待中的响应保密，复制后能独立选择碰或过', t => {
  const f = fixture(t);
  setup(f, [loose, [1,2,5,6,8,10,12,14,17,19,21,23,26], [3,3,5,6,8,10,12,14,17,19,21,23,26], loose],
    3, [0,4,7,9,18,22], 7);
  play(f, { seat: 0, type: 'discard', tile: 3 });
  const before = f.engine.getPublicState(2);
  play(f, { seat: 1, type: 'chi', chiPair: [2,1] });
  assert.deepEqual(f.engine.getPublicState(2), before);
  const branch = f.engine.clone();
  branch.step({ seat: 2, type: 'pass' });
  assert.equal(branch.getOracleState().seats[1].melds[0].type, 'chi');
  play(f, { seat: 2, type: 'peng' });
  assert.equal(f.room.seats[2].melds[0].type, 'peng');
  assert.equal(f.room.seats[1].melds.length, 0);
});

test('同一弃牌的上中下三种吃搭各有独立编号，反序编码仍唯一', t => {
  const f = fixture(t);
  setup(f, [loose, [2,3,5,6,8,10,12,14,17,19,21,23,26], loose, loose], 4, [0,7,9,11,18,22], 7);
  play(f, { seat: 0, type: 'discard', tile: 4 });
  const space = f.engine.getActionSpace(1);
  const pairs: [number, number][] = [[5,6], [3,5], [2,3]];
  for (const [index, chiPair] of pairs.entries()) {
    const id = ACTION_ID.chi_low + index;
    assert.equal(encodeAction(space, { seat: 1, type: 'chi', chiPair: [chiPair[1],chiPair[0]] }), id);
    const branch = f.engine.clone();
    branch.stepById(id, 1);
    assert.deepEqual(branch.getPublicState(1).players[1].melds[0].tiles, sortTiles([4, ...chiPair]));
  }
});

test('打后听牌独占一个策略编号，实际只出一张，不额外锁听', t => {
  const f = fixture(t);
  setup(f, [ready, loose, loose, loose], 24, [2,4,7,9,18,22], 7);
  const view = f.engine.getPublicState(0);
  assert.equal(view.legal_action_mask[ACTION_ID.ting + 24], 1);
  assert.equal(view.legal_action_mask[ACTION_ID.discard + 24], 0);
  assert.throws(() => f.engine.stepById(ACTION_ID.discard + 24, 0), /掩码/);
  play(f, { seat: 0, type: 'discard', tile: 24 });
  assert.equal(f.room.seats[0].isKaiShaiLocked, false);
  assert.deepEqual(f.room.seats[0].hand, sortTiles(ready));
});

test('同一座位可选暗杠补张、暗杠开骰或申报四喜，三者编号互斥', t => {
  const f = fixture(t);
  setup(f, [ready, loose, loose, loose], 0, [3,5,7,9,18,22], 7);
  const space = f.engine.getActionSpace(0);
  for (const type of ['an_gang', 'kai_shai', 'midway_sixi'] as const) {
    assert.equal(space.legal_action_mask[ACTION_ID[type]], 1);
    assert.deepEqual(decodeAction(space, ACTION_ID[type]), { seat: 0, type, tile: 0 });
  }
  assert.equal(space.legal_action_mask[ACTION_ID.bu_gang], 0);
  assert.equal(space.legal_action_mask[ACTION_ID.gang], 0);
});

test('开骰锁听后即使摸切仍有听口，也只开放唯一的强制切牌编号', t => {
  const f = fixture(t);
  setup(f, [ready, loose, loose, loose], 24, [2,4,7,9,18,22], 7);
  const state = f.engine.getOracleState();
  state.seats[0].isKaiShaiLocked = f.room.seats[0].isKaiShaiLocked = true;
  f.engine = new RuleAdapter(state);
  compare(f);
  assert.deepEqual(f.engine.getActionSpace(0).legalActionIds, [ACTION_ID.discard + 24]);
  assert.throws(() => f.engine.stepById(ACTION_ID.ting + 24, 0), /掩码/);
  play(f, { seat: 0, type: 'discard', tile: 24 });
});
