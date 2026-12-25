import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import type { WebSocket } from 'ws';
import { RoomManager } from './roomManager.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import { createShuffledDeck, isTing } from '../src/shared/mahjongRules.ts';
import type { FightEvent, LastActionAnim, PaipuRecord, UserProfile } from '../src/shared/types.ts';
import type { GameAIPolicy, GameAIPrediction } from './aiPolicy.ts';
import { computeMood, type SeatEmotion } from '../src/shared/catEmotion.ts';

const ready = [0,0,0,9,10,11,18,19,20,13,14,4,4];
const catchHand = [1,2,3,6,7,8,9,10,11,22,23,7,7];
const loose = [1,2,5,6,8,10,12,14,17,19,21,23,26];
const host: UserProfile = {
  id: 'test-0', username: '测试', catConfig: createDefaultCatConfig(), createdAt: '',
  stats: { gamesPlayed: 0, wins: 0, daHuWins: 0, totalScore: 0, fightsStarted: 0, parriesWon: 0 },
};

/** 构造四位真人，使用公开请求驱动状态，测试结束释放所有计时器。 */
function fixture(t: TestContext) {
  const manager = new RoomManager();
  const room = manager.createRoom(host, { settings: { birdCount: 0 } });
  for (const s of room.seats) {
    s.userId = 'test-' + s.seatIndex;
    s.isAI = false;
    s.hadFirstTurn = true;
    s.hand = [...loose];
  }
  room.phase = 'playing';
  room.wall = [16,17,18,19,20,21];
  room.wallSlots = [0,1,2,3,4,5];
  const view = (i: number) => manager.buildSnapshotForUser(room, 'test-' + i);
  t.after(() => {
    manager.destroy();
  });
  return { manager, room, code: room.roomCode, view };
}

/** 固定骰子和真实的 108 张牌，令第二、三家能同时胡四张中的第一张。 */
function gangFixture(t: TestContext, batch = [21,5,16,17]) {
  const game = fixture(t);
  const { room, manager } = game;
  const deck = createShuffledDeck(() => 0.37);
  const hands = [ready, catchHand, [...catchHand.slice(0,11),19,19], loose];
  for (const tile of [...hands.flat(), 0, ...batch]) {
    const idx = deck.indexOf(tile);
    assert.ok(idx >= 0, '牌数超出四张 ' + tile);
    deck.splice(idx,1);
  }
  room.seats.forEach((s,i) => { s.hand = [...hands[i]]; });
  room.seats[0].drawnTile = 0;
  room.wall = [...deck.slice(0,39), batch[2], batch[3], batch[0], batch[1], ...deck.slice(39)];
  room.wallSlots = room.wall.map((_,i) => 53 + i);
  let n = 0;
  t.mock.method(crypto, 'randomInt', () => n++ % 2 === 0 ? 3 : 4);
  assert.ok(manager.auditRoomTileConservation(room).valid);
  return game;
}

function listenForGangs(game: ReturnType<typeof fixture>, id: string, watchedSeat = 0) {
  const actions: LastActionAnim[] = [];
  const ws = {
    readyState: 1,
    send(raw: string) {
      const msg = JSON.parse(raw);
      if (msg.type === 'game:action' && msg.action.type === 'gang') actions.push(msg.action);
    },
  } as WebSocket;
  game.manager.joinRoom(ws, { ...host, id }, game.code, true, watchedSeat);
  return actions;
}

test('暗杠牌码和普通补张仅本人及允许看本家手牌的观众可见，广播与快照一致', t => {
  const game = fixture(t);
  const { manager, code, room } = game;
  room.settings.spectatorCanPeek = true;
  room.seats[0].hand = [...ready];
  room.seats[0].drawnTile = 0;
  room.wall[4] = 15;
  const viewers = [
    { id: host.id, watched: 0, allowed: true },
    { id: 'test-1', watched: 0, allowed: false },
    { id: 'watch-0', watched: 0, allowed: true },
    { id: 'watch-1', watched: 1, allowed: false },
  ].map(v => ({ ...v, actions: listenForGangs(game, v.id, v.watched) }));
  manager.handlePlayerSelfAction(code, host.id, 'an_gang', 0);
  for (const { id, allowed, actions } of viewers) {
    assert.equal(actions.length, 1);
    for (const action of [actions[0], manager.buildSnapshotForUser(room, id).lastAnim]) {
      assert.equal(action?.type, 'gang');
      assert.equal(action.tile, allowed ? 0 : undefined);
      assert.deepEqual(action.gangTiles, allowed ? [15] : undefined);
    }
  }
});

test('开骰四张立即落河也保留亮牌事件，未授权观众不可见暗杠牌码', t => {
  const game = gangFixture(t);
  game.room.settings.spectatorCanPeek = false;
  const own = listenForGangs(game, host.id);
  const other = listenForGangs(game, 'test-1');
  const spectator = listenForGangs(game, 'watch-0');
  game.manager.handlePlayerSelfAction(game.code, host.id, 'kai_shai', 0);
  assert.equal(own[0].tile, 0);
  assert.equal(other[0].tile, undefined);
  assert.equal(spectator[0].tile, undefined);
  for (const [action] of [own, other, spectator]) {
    assert.deepEqual(action.gangTiles, [21, 5, 16, 17]);
    assert.deepEqual(action.dice, [3, 4]);
  }
  assert.equal(game.view(1).lastAnim?.type, 'discard');
});

test('开骰未胡立即四张落河，只能抢炮；过后不再弹窗，轮到下家', t => {
  const { room, manager, code, view } = gangFixture(t);
  manager.handlePlayerSelfAction(code, host.id, 'kai_shai', 0);
  const s = room.seats[0];
  assert.deepEqual(s.discards, [21,5,16,17]);
  assert.equal(s.hand.length,10);
  assert.equal(s.isKaiShaiLocked,true);
  assert.equal(room.wall.length,51);
  assert.equal(view(1).myReaction?.canHu,true);
  assert.equal(view(1).myReaction?.canPeng,false);
  assert.deepEqual(view(1).myReaction?.chiOptions,[]);
  manager.handlePlayerReaction(code,'test-1','pass');
  assert.equal(view(1).myReaction,null);
  manager.handlePlayerReaction(code,'test-1','hu');
  for (const seat of room.pendingReactions.keys()) manager.handlePlayerReaction(code,'test-'+seat,'pass');
  assert.equal(room.currentTurnSeat,1);
  assert.equal(room.wall.length,50);
  assert.equal(view(0).lastAnim?.tile,undefined);
  assert.equal(view(1).players[1].handCount,14);
  assert.ok(manager.auditRoomTileConservation(room).valid);
});

test('开骰者选择过，杠上炮一炮双响，共用一张弃牌且总分守恒', t => {
  const { room, manager, code, view } = gangFixture(t,[21,15,16,17]);
  manager.handlePlayerSelfAction(code,host.id,'kai_shai',0);
  assert.equal(view(0).mySelfActions?.gangHuTile,15);
  assert.equal(room.seats[0].discards.length,0);
  manager.handlePlayerSelfAction(code,host.id,'pass');
  manager.handlePlayerReaction(code,'test-2','hu');
  manager.handlePlayerReaction(code,'test-1','hu');
  manager.handlePlayerReaction(code,'test-3','pass');
  assert.deepEqual(room.settlement?.wins.map(w => w.winnerSeat),[1,2]);
  assert.ok(room.settlement?.wins.every(w => w.fanNames.includes('杠上炮')));
  assert.deepEqual(room.settlement?.scoreDeltas,[-8,4,4,0]);
  assert.ok(manager.auditRoomTileConservation(room).valid);
});

test('杠上开花须主动选择胡；补张取一张允许改打且不加杠番', t => {
  const { room, manager, code } = gangFixture(t,[21,15,16,17]);
  manager.handlePlayerSelfAction(code,host.id,'kai_shai',0);
  manager.handlePlayerSelfAction(code,host.id,'hu');
  assert.ok(room.settlement?.fanNames.includes('杠上开花'));
  assert.ok(manager.auditRoomTileConservation(room).valid);
  const g = fixture(t);
  g.room.seats[0].hand = [...ready];
  g.room.seats[0].drawnTile = 0;
  g.room.wall[4] = 15;
  g.manager.handlePlayerSelfAction(g.code,host.id,'an_gang',0);
  assert.equal(g.room.seats[0].drawnTile,15);
  assert.deepEqual(g.view(0).mySelfActions?.huFans,['平胡']);
  g.manager.handlePlayerSelfAction(g.code,host.id,'pass');
  g.manager.handlePlayerDiscard(g.code,host.id,9);
  assert.deepEqual(g.room.seats[0].discards,[9]);
  assert.equal(g.room.seats[0].isKaiShaiLocked,false);
});

test('普通自摸过后可选打，锁牌时禁止换打、杠牌和吃碰，过胡只打摸入牌', t => {
  for (const locked of [true,false]) {
    const { room, manager, code, view } = fixture(t);
    const s = room.seats[0];
    s.hand = [...ready];
    s.drawnTile = 15;
    s.isKaiShaiLocked = locked;
    assert.equal(view(0).mySelfActions?.canHu,true);
    manager.handlePlayerDiscard(code,host.id,4);
    assert.equal(s.discards.length,0);
    manager.handlePlayerSelfAction(code,host.id,'pass');
    manager.handlePlayerSelfAction(code,host.id,'hu');
    assert.equal(room.settlement,null);
    if (!locked) {
      assert.equal(view(0).mySelfActions?.canHu,false);
      manager.handlePlayerDiscard(code,host.id,4);
    }
    assert.deepEqual(s.discards,[locked ? 15 : 4]);
  }
  const {room,manager,code,view} = fixture(t);
  const s = room.seats[0];
  s.isKaiShaiLocked = true;
  s.hand = [...ready];
  s.drawnTile = 0;
  manager.handlePlayerSelfAction(code,host.id,'an_gang',0);
  manager.handlePlayerDiscard(code,host.id,9);
  assert.deepEqual(s.hand,ready);
  assert.equal(s.drawnTile,0);
  manager.handlePlayerDiscard(code,host.id,0);
  assert.deepEqual(s.discards,[0]);
  room.currentTurnSeat = 3;
  room.turnPhase = 'discard';
  room.seats[3].drawnTile = 4;
  manager.handlePlayerDiscard(code,'test-3',4);
  assert.ok(!view(0).myReaction?.canPeng && !view(0).myReaction?.chiOptions.length);
});

test('吃碰后加杠或持第四张摸进听张时，排除开杠牌听牌允许开骰并完成杠开/锁听', t => {
  const { room, manager, code, view } = fixture(t);
  room.seats[0].melds = [
    { type: 'peng', tiles: [0, 0, 0], fromSeat: 1 },
    { type: 'peng', tiles: [8, 8, 8], fromSeat: 2 },
    { type: 'chi', tiles: [9, 10, 11], fromSeat: 3 },
    { type: 'chi', tiles: [3, 4, 5], fromSeat: 3 },
  ];
  // 场景 1：刚吃/碰出第四组副露（drawnTile=null），手牌 [七万, 九万]，加杠九万后全球人单吊七万
  room.seats[0].hand = [6, 8];
  room.seats[0].drawnTile = null;
  assert.deepEqual(view(0).mySelfActions?.buGangTiles, [8]);
  assert.deepEqual(view(0).mySelfActions?.kaiShaiTiles, [8]);

  // 场景 2：原本手握第四张九万，新摸七万，同样应排除开杠牌九万并允许开骰
  room.seats[0].hand = [8];
  room.seats[0].drawnTile = 6;
  assert.deepEqual(view(0).mySelfActions?.kaiShaiTiles, [8]);

  // 执行加杠开骰（亮牌含七万 6 时直接可杠上开花 + 全球人）
  room.wall = [20, 21, 6, 17, 18, 19];
  room.wallSlots = [0, 1, 2, 3, 4, 5];
  t.mock.method(crypto, 'randomInt', () => 1);
  manager.handlePlayerSelfAction(code, host.id, 'kai_shai', 8);
  assert.equal(room.seats[0].melds[1].type, 'bu_gang');
  assert.equal(view(1).lastAnim?.tile, 8);
  assert.deepEqual(view(1).lastAnim?.gangTiles, room.seats[0].gangRevealTiles);
  assert.deepEqual(room.seats[0].hand, [6]);
  assert.equal(view(0).mySelfActions?.canHu, true);
  assert.equal(view(0).mySelfActions?.gangHuTile, 6);
  assert.ok(view(0).mySelfActions?.huFans?.includes('全球人'));
  assert.ok(view(0).mySelfActions?.huFans?.includes('杠上开花'));
});

test('未听不得开骰，点炮过后其他家仍可碰', t => {
  const {room,manager,code,view} = fixture(t);
  room.seats[0].hand = [0,0,0,...loose.slice(3)];
  room.seats[0].drawnTile = 0;
  manager.handlePlayerSelfAction(code,host.id,'kai_shai',0);
  assert.equal(room.wall.length,6);
  room.seats[0].drawnTile = 15;
  room.seats[1].hand = [...ready];
  room.seats[2].hand = [15,15,...loose.slice(2)];
  manager.handlePlayerDiscard(code,host.id,15);
  assert.ok(view(1).myReaction?.canHu);
  manager.handlePlayerReaction(code,'test-2','peng');
  manager.handlePlayerReaction(code,'test-1','pass');
  manager.handlePlayerReaction(code,'test-3','pass');
  assert.equal(room.currentTurnSeat,2);
  assert.equal(room.seats[2].melds[0].type,'peng');
});

test('海底跳过未听，轮询到第二位听家，七条自摸双鸟或强打海底炮', t => {
  for (const answer of ['hu','pass','skip'] as const) {
    const {room,manager,code,view} = fixture(t);
    room.wall = [15];
    room.wallSlots = [107];
    room.settings.kamoMode = true;
    room.seats[2].hand = [...ready];
    room.seats[3].hand = [...ready];
    assert.equal(isTing(loose,[]),false);
    room.seats[0].drawnTile = 25;
    manager.handlePlayerDiscard(code,host.id,25);
    assert.equal(room.turnPhase,'haidi');
    assert.equal(room.currentTurnSeat,2);
    manager.handlePlayerSelfAction(code,'test-1','haidi');
    assert.equal(room.wall.length,1);
    manager.handlePlayerSelfAction(code,'test-2','pass');
    assert.equal(room.currentTurnSeat,3);
    if (answer === 'skip') {
      manager.handlePlayerSelfAction(code,'test-3','pass');
      assert.equal(room.settlement?.winnerSeat,null);
      assert.equal(room.wall.length,1);
      continue;
    }
    manager.handlePlayerSelfAction(code,'test-3','haidi');
    assert.equal(view(3).mySelfActions?.canHu,true);
    manager.handlePlayerDiscard(code,'test-3',9);
    assert.equal(room.seats[3].drawnTile,15);
    manager.handlePlayerSelfAction(code,'test-3',answer);
    if (answer === 'hu') assert.deepEqual(room.settlement?.scoreDeltas,[-4,-16,-4,24]);
    else {
      assert.deepEqual(room.seats[3].discards,[15]);
      assert.deepEqual(view(2).myReaction?.huFans,['海底炮']);
      manager.handlePlayerReaction(code,'test-2','hu');
      assert.deepEqual(room.settlement?.scoreDeltas,[0,0,4,-4]);
    }
    assert.equal(room.settlement?.birdHits,2);
  }
});

test('真人操作超时按过处理，自摸回到出牌阶段，开骰过胡立即落河', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const normal = fixture(t);
  normal.room.seats[0].hand = [...ready];
  normal.room.seats[0].drawnTile = 15;
  normal.manager['beginDiscardPhase'](normal.room);
  t.mock.timers.tick(15800);
  assert.equal(normal.view(0).mySelfActions?.canHu, false);
  assert.equal(normal.room.seats[0].drawnTile, 15);
  const { manager, room, code } = gangFixture(t, [21,15,16,17]);
  manager.handlePlayerSelfAction(code, host.id, 'kai_shai', 0);
  t.mock.timers.tick(15800);
  assert.equal(room.seats[0].isKaiShaiLocked, true);
  assert.equal(room.turnPhase, 'react');
  t.mock.timers.tick(10800);
  assert.equal(room.currentTurnSeat, 1);
  assert.equal(room.settlement, null);
});

test('明杠开骰不足小点数时零张锁定，牌河不重复入牌', t => {
  const game = fixture(t);
  const {manager, room, code, view} = game;
  const events = listenForGangs(game, host.id);
  room.wall = [3,4,5];
  room.wallSlots = [3,4,5];
  room.seats[0].drawnTile = 0;
  room.seats[1].hand = [...ready];
  t.mock.method(crypto, 'randomInt', () => 6);
  manager.handlePlayerDiscard(code, host.id, 0);
  assert.ok(view(1).myReaction?.canKaiShai);
  manager.handlePlayerReaction(code, 'test-1', 'kai_shai');
  assert.equal(room.currentTurnSeat,2);
  assert.equal(room.seats[1].isKaiShaiLocked,true);
  assert.equal(room.seats[1].hand.length,10);
  assert.deepEqual(room.seats[1].discards,[]);
  assert.deepEqual(room.seats[0].discards,[]);
  assert.equal(events[0].tile, 0);
  assert.deepEqual(events[0].gangTiles, []);
  assert.equal(room.seats[2].drawnTile,3);
  assert.deepEqual(room.wallSlots,[4,5]);
});

test('固定随机序列运行五十局，逐步核对牌数、槽位、分数和终局', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let seed = 42;
  t.mock.method(Math, 'random', () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  });
  t.mock.method(crypto, 'randomInt', (min: number, max: number) => min + Math.floor(Math.random() * (max - min)));
  const { manager, room, code } = fixture(t);
  for (const s of room.seats) {
    s.isAI = true;
    s.userId = null;
  }
  room.phase = 'lobby';
  for (let round = 0; round < 50; round++) {
    manager.requestStartMatch(code, host.id);
    assert.equal(room.wall.length,55);
    assert.ok(room.seats.every(s => !s.isKaiShaiLocked));
    let steps = 0;
    while (!room.settlement && steps++ < 250) {
      assert.ok(manager.auditRoomTileConservation(room).valid);
      assert.equal(room.wall.length, room.wallSlots.length);
      assert.equal(new Set(room.wallSlots).size, room.wall.length);
      for (const seat of room.seats) {
        const n = seat.hand.length + 3 * seat.melds.length + Number(seat.drawnTile !== null);
        assert.equal(
          n,
          (room.turnPhase === 'discard' && room.currentTurnSeat === seat.seatIndex &&
            !seat.gangRevealTiles.length) ||
            (room.turnPhase === 'qishou' && seat.seatIndex === room.dealerSeat) ||
            room.pendingBuGang?.seat === seat.seatIndex
            ? 14
            : 13,
        );
      }
      t.mock.timers.tick(700);
    }
    assert.ok(room.settlement);
    assert.ok(manager.auditRoomTileConservation(room).valid);
    assert.equal(room.seats.reduce((total,s) => total+s.score,0),400);
    assert.equal(room.settlement.scoreDeltas.reduce((a,b) => a+b),0);
  }
});

test('真实轮转回到开骰者后，摸到非胡牌自动打出，仍保留原听口', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const {manager,room,code,view} = gangFixture(t);
  manager.handlePlayerSelfAction(code,host.id,'kai_shai',0);
  const oldHand = [...room.seats[0].hand];
  const expected = room.wall.findIndex((tile,i) => i >= 3 && tile === 5);
  assert.ok(expected >= 3);
  [room.wall[3],room.wall[expected]] = [room.wall[expected],room.wall[3]];

  for (let i = 1; i <= 4; i++) {
    for (const seat of [...room.pendingReactions.keys()]) manager.handlePlayerReaction(code,'test-'+seat,'pass');
    assert.equal(room.currentTurnSeat,i%4);
    if (i === 4) break;
    if (view(i).mySelfActions?.canHu) manager.handlePlayerSelfAction(code,'test-'+i,'pass');
    manager.handlePlayerDiscard(code,'test-'+i,room.seats[i].drawnTile!);
  }
  assert.equal(room.seats[0].drawnTile,5);
  manager.handlePlayerDiscard(code,host.id,9);
  assert.equal(room.seats[0].drawnTile,5);
  t.mock.timers.tick(1200);
  assert.equal(room.seats[0].discards.at(-1),5);
  assert.deepEqual(room.seats[0].hand,oldHand);
  assert.ok(room.seats[0].isKaiShaiLocked);
  assert.ok(manager.auditRoomTileConservation(room).valid);
});

test('海底未胡自动打出，禁止换牌和吃碰，无人胡则流局', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const {manager,room,code} = fixture(t);
  room.wall = [6];
  room.wallSlots = [107];
  room.seats[1].hand = [...ready];
  room.seats[2].hand = [6,6,...loose.slice(2)];
  room.seats[0].drawnTile = 25;
  manager.handlePlayerDiscard(code,host.id,25);
  manager.handlePlayerSelfAction(code,'test-1','haidi');
  manager.handlePlayerDiscard(code,'test-1',9);
  assert.equal(room.seats[1].drawnTile,6);
  t.mock.timers.tick(1200);
  assert.deepEqual(room.seats[1].discards,[6]);
  assert.equal(room.settlement?.winnerSeat,null);
  assert.equal(room.settlement?.winSource,'draw');
  assert.equal(room.settlement?.playerSnapshots?.length,4);
  assert.ok((room.settlement?.playerSnapshots?.[1].tingWaits?.length ?? 0) > 0);
  assert.equal(room.settlement?.playerSnapshots?.[1].winningTile,null);
});

test('结算牌局快照独立不可变，分离胡牌张且记录副露与海底七条双鸟', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const {manager,room,code} = fixture(t);
  room.wall = [15];
  room.wallSlots = [107];
  room.seats[1].hand = [0,1,2,13,14,22,22];
  room.seats[1].melds = [
    { type: 'chi', tiles: [18,19,20], fromSeat: 0 },
    { type: 'ming_gang', tiles: [6,6,6,6], fromSeat: 3, actionTag: 'bu_zhang' },
  ];
  room.seats[0].drawnTile = 25;
  manager.handlePlayerDiscard(code,host.id,25);
  manager.handlePlayerSelfAction(code,'test-1','haidi');
  manager.handlePlayerSelfAction(code,'test-1','hu');

  const st = room.settlement;
  assert.ok(st);
  assert.equal(st.winSource,'haidi_self');
  assert.equal(st.seaTile,15);
  assert.equal(st.birds.length,1);
  assert.equal(st.birds[0].times,2);
  assert.deepEqual(st.scoreDeltas,[-4,24,-4,-16]);

  const winSnap = st.playerSnapshots![1];
  assert.equal(winSnap.winningTile,15);
  assert.equal(winSnap.roleTag,'self_draw');
  assert.equal(winSnap.concealedHand.length,7);
  assert.equal(winSnap.melds.length,2);
  assert.equal(winSnap.melds[1].actionTag,'bu_zhang');
  assert.equal(winSnap.melds[1].tiles.length,4);

  // 开启下一局后，上一局的快照数据不可被篡改
  const snapBefore = JSON.stringify(st.playerSnapshots);
  manager.requestStartMatch(code,host.id);
  assert.equal(JSON.stringify(st.playerSnapshots),snapBefore);
});

test('四喜须主动点击触发并摇两粒骰子按抓鸟计分，不点不计分，且完整记入结算', t => {
  const { manager, room, code, view } = fixture(t);
  room.roundStartScores = [100, 100, 100, 100];

  // 0 号位有四张同牌但不点四喜直接出牌 -> 不计算任何四喜分
  room.currentTurnSeat = 0;
  room.seats[0].hand = [0, 0, 0, 9, 10, 11, 18, 19, 20, 4, 4, 2, 3];
  room.seats[0].drawnTile = 0;
  assert.equal(view(0).mySelfActions?.canMidwaySiXi, true);
  manager.handlePlayerDiscard(code, host.id, 3);
  assert.deepEqual(room.seats.map((s) => s.score), [100, 100, 100, 100]);
  assert.equal(room.qishouRecords.length, 0);

  // 1 号位持有四张七万，主动点击四喜并固定骰子为 [1, 2]（命中本家 1 与下家 2）
  // 2 号位双中 -4，3 号位与 0 号位各中 1 次 -2，1 号位 +8
  room.turnPhase = 'discard';
  room.currentTurnSeat = 1;
  room.seats[1].hand = [6, 6, 6, 9, 10, 11, 18, 19, 20, 4, 4, 2, 3];
  room.seats[1].drawnTile = 6;
  let rollIdx = 0;
  t.mock.method(crypto, 'randomInt', () => (rollIdx++ === 0 ? 1 : 2));
  assert.equal(view(1).mySelfActions?.canMidwaySiXi, true);
  manager.handlePlayerSelfAction(code, 'test-1', 'midway_sixi');
  assert.deepEqual(room.seats.map((s) => s.score), [98, 108, 96, 98]);
  assert.equal(room.qishouRecords.length, 1);
  assert.deepEqual(room.qishouRecords[0].tiles, [6, 6, 6, 6]);
  assert.deepEqual(room.qishouRecords[0].dice, [1, 2]);
  assert.deepEqual(room.qishouRecords[0].scoreDeltas, [-2, 8, -4, -2]);
  // 同一组四张不可重复点击四喜
  assert.equal(view(1).mySelfActions?.canMidwaySiXi, false);
  manager.handlePlayerSelfAction(code, 'test-1', 'midway_sixi');
  assert.deepEqual(room.seats.map((s) => s.score), [98, 108, 96, 98]);

  // 随后流局，结算仍应完整记录四喜摇骰总变化 [-2, 8, -4, -2]
  room.wall = [25];
  room.wallSlots = [107];
  manager['finalizeDrawRound'](room);
  assert.ok(room.settlement);
  assert.deepEqual(room.settlement.scoreDeltas, [-2, 8, -4, -2]);
  assert.deepEqual(room.settlement.winScoreDeltas, [0, 0, 0, 0]);
  assert.deepEqual(room.settlement.bonusScoreDeltas, [-2, 8, -4, -2]);
  assert.deepEqual(room.settlement.qishouRecords[0].dice, [1, 2]);
  assert.equal(room.settlement.playerSnapshots![1].bonusDelta, 8);
  assert.equal(room.settlement.playerSnapshots![1].scoreDelta, 8);
});

test('打完开局设定的局数后自动生成终局总账（排名/输赢/战绩/各局明细），再来一场重置', t => {
  const { manager, room, code } = fixture(t);
  room.settings.totalRounds = 4;
  room.roundNumber = 0;

  const strips = (id: string) => manager.buildSnapshotForUser(room, id).players.map(p => p.paperStripCount);
  const expected = [[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 2, 2], [2, 1, 2, 2], [2, 1, 2, 2]];

  // 连续打完 4 局：前 3 局不触发终局总账，第 4 局自动生成 matchSummary
  for (let r = 1; r <= 4; r++) {
    room.phase = 'round_end';
    manager.requestStartMatch(code, host.id);
    assert.equal(room.roundNumber, r);
    assert.deepEqual(strips(host.id), expected[r - 1]);
    // 消除随机发牌自带的起手胡与天胡干扰，保证四局剧本确定可验证
    if (room.turnPhase === 'qishou') {
      room.qishouQueue = [];
      room.currentTurnSeat = room.dealerSeat;
      manager['beginDiscardPhase'](room);
    }
    room.qishouRecords = [];
    for (let i = 0; i < 4; i++) {
      room.seats[i].score = room.roundStartScores[i];
      room.seats[i].hadFirstTurn = true;
      room.seats[i].hand = [...loose];
      room.seats[i].drawnTile = null;
    }

    if (r === 1) {
      // 第 1 局：0 号位平胡自摸（1 分，0 鸟 -> +3 / -1 / -1 / -1）
      room.currentTurnSeat = 0;
      room.seats[0].hand = [...ready];
      room.seats[0].drawnTile = 15;
      manager.handlePlayerSelfAction(code, host.id, 'hu');
      assert.equal(room.settlement?.isMatchOver, false);
      assert.equal(room.settlement?.matchSummary, undefined);
    } else if (r === 2) {
      // 第 2 局：1 号位荒庄流局前先点击四喜（骰子 [1, 5] -> 1 号位 +12，其余各 -4）
      room.currentTurnSeat = 1;
      room.seats[1].hand = [6, 6, 6, 9, 10, 11, 18, 19, 20, 4, 4, 2, 3];
      room.seats[1].drawnTile = 6;
      let idx = 0;
      const diceMock = t.mock.method(crypto, 'randomInt', () => (idx++ === 0 ? 1 : 5));
      manager.handlePlayerSelfAction(code, 'test-1', 'midway_sixi');
      diceMock.mock.restore();
      manager['finalizeDrawRound'](room);
      assert.equal(room.settlement?.isMatchOver, false);
      assert.equal(room.settlement?.matchSummary, undefined);
    } else if (r === 3) {
      // 第 3 局：0 号位放炮给 2 号位清一色大胡（基础 4 分 -> 0 号位 -4，2 号位 +4）
      room.currentTurnSeat = 0;
      room.seats[0].drawnTile = 5;
      room.seats[2].hand = [0, 1, 2, 3, 4, 6, 7, 8, 3, 4, 5, 1, 1];
      manager.handlePlayerDiscard(code, host.id, 5);
      manager.handlePlayerReaction(code, 'test-2', 'hu');
      assert.equal(room.settlement?.isMatchOver, false);
      assert.equal(room.settlement?.matchSummary, undefined);
    } else {
      // 第 4 局（终局）：流局收尾 -> 自动生成终局输赢总账
      manager['finalizeDrawRound'](room);
      assert.equal(room.settlement?.isMatchOver, true);
      const summary = room.settlement?.matchSummary;
      assert.ok(summary);
      assert.equal(summary.totalRounds, 4);
      assert.equal(summary.completedRounds, 4);
      assert.equal(summary.drawRounds, 2);
      assert.equal(summary.rounds.length, 4);
      // 最终净输赢：0 号位 (+3-4-4=-5, 输), 1 号位 (-1+12=+11, 赢), 2 号位 (-1-4+4=-1, 输), 3 号位 (-1-4=-5, 输)
      assert.deepEqual(summary.championSeats, [1]);
      assert.equal(summary.players[0].seatIndex, 1);
      assert.equal(summary.players[0].rank, 1);
      assert.equal(summary.players[0].netDelta, 11);
      assert.equal(summary.players[0].outcome, 'win');
      assert.equal(summary.players[0].sixiCount, 1);
      const p2 = summary.players.find((p) => p.seatIndex === 2)!;
      assert.equal(p2.rank, 2);
      assert.equal(p2.daHuCount, 1);
      assert.equal(p2.outcome, 'loss');
      const p0 = summary.players.find((p) => p.seatIndex === 0)!;
      const p3 = summary.players.find((p) => p.seatIndex === 3)!;
      assert.equal(p0.rank, 3);
      assert.equal(p3.rank, 3); // 同分并列第 3 名
      assert.equal(p0.dianPaoCount, 1);
      assert.equal(summary.players.reduce((sum, p) => sum + p.netDelta, 0), 0);
    }
    assert.deepEqual(strips(host.id), expected[r]);
    assert.deepEqual(strips('test-2'), expected[r]);
    assert.deepEqual(strips('viewer'), expected[r]);
  }

  // 点击「再来一场」后局数、局初基准分和总榜历史重置
  manager.requestStartMatch(code, host.id);
  assert.equal(room.roundNumber, 1);
  assert.deepEqual(room.roundStartScores, [100, 100, 100, 100]);
  assert.deepEqual(room.matchStartScores, [100, 100, 100, 100]);
  assert.equal(room.matchRoundHistory.length, 0);
  assert.deepEqual(strips(host.id), expected[0]);
});

test('单人和纯 AI 局不贴纸条', t => {
  const { manager, code, room, view } = fixture(t);
  room.currentTurnSeat = 0;
  room.seats[0].hand = [...ready];
  room.seats[0].drawnTile = 15;
  manager.handlePlayerSelfAction(code, host.id, 'hu');
  assert.equal(view(0).players[1].paperStripCount, 1);
  room.isSinglePlayer = true;
  assert.ok(view(0).players.every(p => p.paperStripCount === undefined));
  room.isSinglePlayer = false;
  room.isWatchAIOnly = true;
  assert.ok(view(0).players.every(p => p.paperStripCount === undefined));
});

test('每局结束自动为真人玩家保存完整牌谱（含起手牌、终局快照与行牌流水）', t => {
  const saved: PaipuRecord[] = [];
  const manager = new RoomManager({
    recordRoundStats: () => {},
    recordFightStat: () => {},
    savePaipuRecord: (rec) => saved.push(rec),
  });
  t.after(() => manager.destroy());

  const room = manager.createRoom(host, { isSinglePlayer: true, settings: { birdCount: 0, totalRounds: 4 } });
  manager.requestStartMatch(room.roomCode, host.id);
  // 固定起手后，记录出牌并触发 0 号位自摸胡牌
  room.qishouRecords = [];
  for (let i = 0; i < 4; i++) {
    room.seats[i].score = 100;
    room.seats[i].hadFirstTurn = true;
  }
  room.seats[0].hand = [...ready];
  room.seats[0].drawnTile = 25;
  room.currentTurnSeat = 0;
  room.turnPhase = 'discard';
  manager.handlePlayerDiscard(room.roomCode, host.id, 25);

  room.turnPhase = 'discard';
  room.currentTurnSeat = 0;
  room.seats[0].hand = [...ready];
  room.seats[0].drawnTile = 15;
  manager.handlePlayerSelfAction(room.roomCode, host.id, 'hu');

  // 仅真人座位（0 号位）保存牌谱，AI 座位不入库
  assert.equal(saved.length, 1);
  const rec = saved[0];
  assert.equal(rec.userId, host.id);
  assert.equal(rec.mySeat, 0);
  assert.equal(rec.myOutcome, 'win');
  assert.equal(rec.myScoreDelta, 3);
  assert.equal(rec.openingHands.length, 4);
  assert.equal(rec.playerSnapshots.length, 4);
  assert.ok(rec.actions.some((a) => a.type === 'discard' && a.tile === 25));
  assert.ok(rec.actions.some((a) => a.type === 'hu' && a.tile === 15));
});

test('所有起手胡均可选择胡或不胡：点不胡不摇骰不计分，点胡才摇两粒骰子按抓鸟计分', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { manager, room, code, view } = fixture(t);
  room.roundStartScores = [100, 100, 100, 100];
  room.dealerSeat = 0;

  // 0 号位缺一色，1 号位板板胡：依次进入起手胡询问队列
  room.seats[0].hand = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
  room.seats[0].drawnTile = 13;
  room.seats[1].hand = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18];
  room.seats[1].drawnTile = null;
  room.qishouQueue = [
    { seat: 0, types: ['缺一色'] },
    { seat: 1, types: ['板板胡'] },
  ];
  manager['askQishou'](room);

  // 0 号位看到起手胡选项并点「不胡（pass）」-> 不摇骰、不算分，立刻轮到 1 号位
  assert.equal(room.turnPhase, 'qishou');
  assert.deepEqual(view(0).myQishouTypes, ['缺一色']);
  manager.handlePlayerSelfAction(code, host.id, 'pass');
  assert.deepEqual(room.seats.map((s) => s.score), [100, 100, 100, 100]);
  assert.equal(room.qishouRecords.length, 0);

  // 1 号位看到板板胡并点击「起手胡（qishou_hu）」-> 摇两粒骰子 [2, 3] 按抓鸟计分
  assert.equal(room.turnPhase, 'qishou');
  assert.deepEqual(view(1).myQishouTypes, ['板板胡']);
  let rollIdx = 0;
  t.mock.method(crypto, 'randomInt', () => (rollIdx++ === 0 ? 2 : 3));
  manager.handlePlayerSelfAction(code, 'test-1', 'qishou_hu');
  // 1 号位摇出 2(下家2号位) 与 3(对家3号位)：2号位 -2，3号位 -2，0号位 -1，1号位 +5
  assert.deepEqual(room.seats.map((s) => s.score), [99, 105, 98, 98]);
  assert.equal(room.qishouRecords.length, 1);
  assert.deepEqual(room.qishouRecords[0].dice, [2, 3]);
  assert.equal(view(1).myQishouTypes, null);

  // 摇骰动画缓冲（2200ms）结束后自动进入庄家（0 号位）出牌阶段
  t.mock.timers.tick(2250);
  assert.equal(room.turnPhase, 'discard');
  assert.equal(room.currentTurnSeat, 0);
});

test('托管真人拥有自摸或点炮胡机会时保留完整倒计时，绝不被提前自动过胡', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { manager, room, code, view } = fixture(t);
  room.seats[1].isManaged = true;
  room.seats[1].hand = [...ready];
  room.seats[0].drawnTile = 15;
  manager.handlePlayerDiscard(code, host.id, 15);
  assert.equal(room.turnPhase, 'react');
  assert.equal(view(1).myReaction?.canHu, true);

  // 超过普通 AI 反应时长（2000ms），托管真人仍不得被自动 pass
  t.mock.timers.tick(2500);
  assert.equal(room.turnPhase, 'react');
  assert.equal(room.submittedReactions.has(1), false);

  // 直到超时上限（10450ms）才超时流转
  t.mock.timers.tick(8200);
  assert.notEqual(room.turnPhase, 'react');
  assert.equal(room.settlement, null);
});

test('AI 公开观测严格隐藏对手暗手与暗杠牌码', t => {
  const { manager, room } = fixture(t);
  room.seats[1].hand = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  room.seats[1].drawnTile = 11;
  room.seats[1].melds = [
    { type: 'an_gang', tiles: [0, 0, 0, 0] },
    { type: 'peng', tiles: [18, 18, 18], fromSeat: 2 },
  ];
  const obs = manager['buildAIObservation'](room, 0);
  const opp1 = obs.opponents.find((o) => o.seatIndex === 1)!;
  assert.equal('hand' in opp1, false);
  assert.equal('drawnTile' in opp1, false);
  assert.deepEqual(opp1.melds[0].tiles, []);
  assert.deepEqual(opp1.melds[1].tiles, [18, 18, 18]);
});

test('起手胡仅亮出参与成型的牌一回合（4手后自动翻回暗牌，打出同步扣减）', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { manager, room, code, view } = fixture(t);
  // 1 号位持有纯六六顺（2万×3 + 5条×3 + 杂牌），不含板板胡/缺一色/大四喜
  room.seats[0].hand = [0, 1, 2, 3, 4, 5, 9, 10, 11, 18, 19, 20, 22];
  room.seats[0].drawnTile = 25;
  room.seats[1].hand = [1, 1, 1, 13, 13, 13, 0, 3, 10, 19, 20, 22, 26];
  room.seats[2].hand = [0, 2, 3, 4, 6, 7, 9, 11, 12, 14, 18, 21, 24];
  room.seats[3].hand = [2, 3, 4, 5, 6, 8, 10, 12, 14, 15, 19, 21, 23];
  room.wall = [24, 23, 21, 17, 16, 15, 14, 12];
  room.wallSlots = [0, 1, 2, 3, 4, 5, 6, 7];

  room.qishouQueue = [{ seat: 1, types: ['六六顺'] }];
  manager['askQishou'](room);
  assert.equal(room.turnPhase, 'qishou');

  manager.handlePlayerSelfAction(code, 'test-1', 'qishou_hu');
  // 0 号位看 1 号位：暗手仍隐藏，但参与六六顺的 6 张牌亮出，剩余 4 手
  const snapAfterClaim = view(0);
  const p1View = snapAfterClaim.players[1];
  assert.equal(p1View.hand, null);
  assert.deepEqual(p1View.qishouRevealTiles, [1, 1, 1, 13, 13, 13]);
  assert.deepEqual(p1View.qishouRevealTypes, ['六六顺']);
  assert.equal(p1View.qishouRevealTurnsLeft, 4);

  t.mock.timers.tick(2250);
  assert.equal(room.turnPhase, 'discard');
  assert.equal(room.currentTurnSeat, 0);

  // 第 1 手：0 号位打出 25（无人吃碰杠）-> 1 号位亮牌剩余 3 手
  manager.handlePlayerDiscard(code, host.id, 25);
  for (const s of [...room.pendingReactions.keys()]) {
    manager.handlePlayerReaction(code, s === 0 ? host.id : `test-${s}`, 'pass');
  }
  assert.equal(view(0).players[1].qishouRevealTurnsLeft, 3);
  assert.deepEqual(view(0).players[1].qishouRevealTiles, [1, 1, 1, 13, 13, 13]);

  // 第 2 手：1 号位手切打出亮牌中的 1 张 2万（code 1）-> 亮牌扣减为 5 张，剩余 2 手
  assert.equal(room.currentTurnSeat, 1);
  manager.handlePlayerDiscard(code, 'test-1', 1);
  for (const s of [...room.pendingReactions.keys()]) {
    manager.handlePlayerReaction(code, s === 0 ? host.id : `test-${s}`, 'pass');
  }
  assert.deepEqual(view(0).players[1].qishouRevealTiles, [1, 1, 13, 13, 13]);
  assert.equal(view(0).players[1].qishouRevealTurnsLeft, 2);

  // 第 3 手：2 号位打出摸牌 -> 剩余 1 手
  assert.equal(room.currentTurnSeat, 2);
  manager.handlePlayerDiscard(code, 'test-2', room.seats[2].drawnTile!);
  for (const s of [...room.pendingReactions.keys()]) {
    manager.handlePlayerReaction(code, s === 0 ? host.id : `test-${s}`, 'pass');
  }
  assert.equal(view(0).players[1].qishouRevealTurnsLeft, 1);
  assert.deepEqual(view(0).players[1].qishouRevealTiles, [1, 1, 13, 13, 13]);

  // 第 4 手：3 号位打出摸牌 -> 满一回合，亮牌自动清空翻回暗牌
  assert.equal(room.currentTurnSeat, 3);
  manager.handlePlayerDiscard(code, 'test-3', room.seats[3].drawnTile!);
  for (const s of [...room.pendingReactions.keys()]) {
    manager.handlePlayerReaction(code, s === 0 ? host.id : `test-${s}`, 'pass');
  }
  assert.equal(view(0).players[1].qishouRevealTiles, undefined);
  assert.equal(view(0).players[1].qishouRevealTurnsLeft, undefined);
});

test('中途四喜亮出四张参与牌一回合，暗杠立即清除且 4 手后自动翻回暗牌', t => {
  // 场景 A：中途四喜后不杠，正常轮转 4 手后自动翻回暗牌
  {
    const { manager, room, code, view } = fixture(t);
    room.seats[0].hadFirstTurn = true;
    room.seats[0].hand = [0, 0, 0, 2, 3, 4, 10, 11, 12, 19, 20, 22, 26];
    room.seats[0].drawnTile = 0;
    room.seats[1].hand = [1, 2, 4, 5, 6, 7, 9, 12, 14, 15, 18, 21, 24];
    room.seats[2].hand = [1, 3, 5, 6, 7, 8, 9, 13, 15, 16, 18, 23, 25];
    room.seats[3].hand = [2, 4, 5, 6, 7, 8, 11, 13, 16, 17, 21, 23, 24];
    room.wall = [25, 17, 16, 14, 12, 8];
    room.wallSlots = [0, 1, 2, 3, 4, 5];

    assert.equal(view(0).mySelfActions?.canMidwaySiXi, true);
    manager.handlePlayerSelfAction(code, host.id, 'midway_sixi', 0);

    // 对手视角仅见 0 号位亮出的 4 张一万，暗手其余牌严格隐藏
    const oppView = view(1);
    assert.equal(oppView.players[0].hand, null);
    assert.deepEqual(oppView.players[0].qishouRevealTiles, [0, 0, 0, 0]);
    assert.deepEqual(oppView.players[0].qishouRevealTypes, ['中途四喜']);
    assert.equal(oppView.players[0].qishouRevealTurnsLeft, 4);

    // 0 号位打出一张非亮牌 26 -> 4 张一万仍全亮，余 3 手
    manager.handlePlayerDiscard(code, host.id, 26);
    for (const s of [...room.pendingReactions.keys()]) {
      manager.handlePlayerReaction(code, s === 0 ? host.id : `test-${s}`, 'pass');
    }
    assert.deepEqual(view(1).players[0].qishouRevealTiles, [0, 0, 0, 0]);
    assert.equal(view(1).players[0].qishouRevealTurnsLeft, 3);

    // 1、2、3 号位依次摸打 -> 回到 0 号位时满一回合自动翻回暗牌
    for (const seatIdx of [1, 2, 3]) {
      assert.equal(room.currentTurnSeat, seatIdx);
      manager.handlePlayerDiscard(code, `test-${seatIdx}`, room.seats[seatIdx].drawnTile!);
      for (const s of [...room.pendingReactions.keys()]) {
        manager.handlePlayerReaction(code, s === 0 ? host.id : `test-${s}`, 'pass');
      }
    }
    assert.equal(room.currentTurnSeat, 0);
    assert.equal(view(1).players[0].qishouRevealTiles, undefined);
    assert.equal(view(1).players[0].qishouRevealTurnsLeft, undefined);
  }

  // 场景 B：中途四喜后立刻暗杠该四张牌 -> 亮牌立即清空，不留幽灵牌
  {
    const { manager, room, code, view } = fixture(t);
    room.seats[0].hadFirstTurn = true;
    room.seats[0].hand = [0, 0, 0, 2, 3, 4, 10, 11, 12, 19, 20, 22, 26];
    room.seats[0].drawnTile = 0;
    room.wall = [25, 17, 16, 14];
    room.wallSlots = [0, 1, 2, 3];

    manager.handlePlayerSelfAction(code, host.id, 'midway_sixi', 0);
    assert.deepEqual(view(1).players[0].qishouRevealTiles, [0, 0, 0, 0]);

    manager.handlePlayerSelfAction(code, host.id, 'an_gang', 0);
    assert.equal(view(1).players[0].qishouRevealTiles, undefined);
    assert.equal(view(1).players[0].qishouRevealTurnsLeft, undefined);
  }
});


/** 截获房间广播里的狗叫事件 */
function captureDogBarks(manager: RoomManager): FightEvent[] {
  const events: FightEvent[] = [];
  const m = manager as unknown as { broadcastEvent: (room: unknown, payload: { type: string; fight?: FightEvent }) => void };
  m.broadcastEvent = (_room, payload) => {
    if (payload.type === 'fight:start' && payload.fight?.move === 'dog_bark') events.push(payload.fight);
  };
  return events;
}

test('点击狗叫：被点的座位广播狗叫，围观猫不能被选为目标', t => {
  const { manager, code } = fixture(t);
  const events = captureDogBarks(manager);
  manager.triggerFight(code, 'test-0', 'dog_bark', 'spectator', 'someone');
  assert.equal(events.length, 0);
  manager.triggerFight(code, 'test-0', 'dog_bark', 'seat', '2');
  assert.deepEqual(events.map((e) => [e.targetId, e.dogReason]), [['2', undefined]]);
});

test('打出后听牌型大胡自动狗叫，每局只叫一次；普通手牌不叫', t => {
  const { room, manager, code } = fixture(t);
  const events = captureDogBarks(manager);
  const s = room.seats[0];
  s.hand = [0,0,0,1,2,3,4,5,6,7,8,8,8];
  s.drawnTile = 26;
  manager.handlePlayerDiscard(code, host.id, 26);
  assert.deepEqual(events.map((e) => [e.targetId, e.dogReason]), [['0', 'big_hand']]);
  manager['checkDogBigHand'](room, 0);
  assert.equal(events.length, 1);

  const plain = fixture(t);
  const plainEvents = captureDogBarks(plain.manager);
  plain.room.seats[0].drawnTile = 26;
  plain.manager.handlePlayerDiscard(plain.code, host.id, 26);
  assert.equal(plain.room.seats[0].discards.length, 1);
  assert.equal(plainEvents.length, 0);
});

test('自摸后输分的三家等胡牌动画后一起狗叫', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { room, manager, code } = fixture(t);
  const events = captureDogBarks(manager);
  room.seats[0].hand = [...ready];
  room.seats[0].drawnTile = 15;
  manager.handlePlayerSelfAction(code, host.id, 'hu');
  assert.ok(room.settlement);
  assert.equal(events.length, 0);
  t.mock.timers.tick(1500);
  assert.deepEqual(events.map((e) => [e.targetId, e.dogReason]), [['1', 'lose'], ['2', 'lose'], ['3', 'lose']]);
});

/** 假模型：按座位返回固定的 value，危险度全 0.12（恐惧 40），可手动卡住推理模拟慢返回 */
function emotionPolicy(values: number[], gate?: Promise<void>): GameAIPolicy {
  return {
    name: 'emotion-test',
    async predict(views) {
      await gate;
      return views.map((v): GameAIPrediction => ({
        id: 0, action: { type: 'pass' } as GameAIPrediction['action'], value: values[v.seatIndex],
        danger: new Float32Array(27).fill(0.12),
      }));
    },
    async release() {},
  };
}

function captureEmotions(manager: RoomManager): (SeatEmotion | null)[][] {
  const events: (SeatEmotion | null)[][] = [];
  const m = manager as unknown as { broadcastEvent: (room: unknown, payload: { type: string; emotions?: (SeatEmotion | null)[] }) => void };
  m.broadcastEvent = (_room, payload) => {
    if (payload.type === 'seat:emotion' && payload.emotions) events.push(payload.emotions.map((e) => e && { ...e }));
  };
  return events;
}

const settle = () => new Promise((r) => setImmediate(r));

test('出牌阶段只刷新轮到的那家，其余座位保留上次情绪；广播并写进快照；摸牌后心情计入 value 变化', async t => {
  const values = [2.5 / 0.6, 0, -2.5 / 0.6, 0];
  const { room, manager, view } = fixture(t);
  manager.setAIPolicy(emotionPolicy(values));
  const events = captureEmotions(manager);
  room.seats.forEach((s) => { s.drawnTile = 26; });
  manager['beginDiscardPhase'](room);
  await settle(); await settle();
  assert.equal(events.length, 1);
  assert.deepEqual(events[0].map((e) => e?.mood ?? null), [88, null, null, null]);
  assert.equal(events[0][0]?.fear, 40);

  room.currentTurnSeat = 2;
  manager['beginDiscardPhase'](room);
  await settle(); await settle();
  assert.deepEqual(events[1].map((e) => e?.mood ?? null), [88, null, 12, null]);
  assert.deepEqual(view(1).players[2].emotion, events[1][2]);

  // 0 号位再摸一张，value 上升 1 → 心情计入 0.4 * 1 * 2
  values[0] += 1;
  room.currentTurnSeat = 0;
  manager['beginDiscardPhase'](room);
  await settle(); await settle();
  assert.equal(events[2][0]?.mood, computeMood(values[0], 1));
  assert.equal(events[2][2]?.mood, 12);
});

test('情绪推理返回时已进入下一巡就丢弃；没装神经网络策略时不刷新', async t => {
  let release!: () => void;
  const gate = new Promise<void>((r) => { release = r; });
  const { room, manager } = fixture(t);
  manager.setAIPolicy(emotionPolicy([0, 0, 0, 0], gate));
  const events = captureEmotions(manager);
  manager['beginDiscardPhase'](room);
  await settle();
  room.turnId++;
  release();
  await settle(); await settle();
  assert.equal(events.length, 0);
  assert.deepEqual(room.seatEmotions, [null, null, null, null]);

  const plain = fixture(t);
  const plainEvents = captureEmotions(plain.manager);
  plain.manager['beginDiscardPhase'](plain.room);
  await settle(); await settle();
  assert.equal(plainEvents.length, 0);
});
