import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { RoomManager } from './roomManager.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import { createShuffledDeck, isTing } from '../src/shared/mahjongRules.ts';
import type { UserProfile } from '../src/shared/types.ts';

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
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    clearInterval(manager['watchdogInterval']);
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
  assert.deepEqual(room.settlement?.scoreDeltas,[-12,6,6,0]);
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
  t.mock.timers.tick(15500);
  assert.equal(normal.view(0).mySelfActions?.canHu, false);
  assert.equal(normal.room.seats[0].drawnTile, 15);
  const { manager, room, code } = gangFixture(t, [21,15,16,17]);
  manager.handlePlayerSelfAction(code, host.id, 'kai_shai', 0);
  t.mock.timers.tick(15500);
  assert.equal(room.seats[0].isKaiShaiLocked, true);
  assert.equal(room.turnPhase, 'react');
  t.mock.timers.tick(10500);
  assert.equal(room.currentTurnSeat, 1);
  assert.equal(room.settlement, null);
});

test('明杠开骰不足小点数时零张锁定，牌河不重复入牌', t => {
  const {manager, room, code, view} = fixture(t);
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
        assert.equal(n, (room.turnPhase === 'discard' && room.currentTurnSeat === seat.seatIndex &&
          !seat.gangRevealTiles.length) || room.pendingBuGang?.seat === seat.seatIndex ? 14 : 13);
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
  t.mock.timers.tick(800);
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
  t.mock.timers.tick(800);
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
