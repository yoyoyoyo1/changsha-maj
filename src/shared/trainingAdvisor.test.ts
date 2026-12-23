import test from 'node:test';
import assert from 'node:assert/strict';
import { createDefaultCatConfig } from './catBreeds.ts';
import { chooseAIDiscardEx } from './mahjongAI.ts';
import {
  analyzeTrainingTurn,
  estimateDiscardWinProbability,
  formatShantenLabel,
} from './trainingAdvisor.ts';
import type { ClientPlayerView, RoomStateSnapshot, TileCode } from './types.ts';

function makePlayer(seatIndex: number, hand: TileCode[] | null, drawnTile: TileCode | null): ClientPlayerView {
  return {
    seatIndex,
    userId: seatIndex === 0 ? 'u0' : null,
    username: `猫${seatIndex}`,
    isAI: seatIndex !== 0,
    isConnected: true,
    isManaged: false,
    catConfig: createDefaultCatConfig('orange', `猫${seatIndex}`),
    score: 100,
    handCount: (hand?.length ?? 13) + (drawnTile !== null ? 1 : 0),
    hand,
    drawnTile,
    hasDrawnTile: drawnTile !== null,
    melds: [],
    discards: [],
    qishouDeclared: [],
    isKaiShaiLocked: false,
    mustDiscardDrawnTile: false,
  };
}

function makeRoom(myHand: TileCode[], drawnTile: TileCode, wallRemaining = 40): RoomStateSnapshot {
  const players = [
    makePlayer(0, myHand, drawnTile),
    makePlayer(1, null, null),
    makePlayer(2, null, null),
    makePlayer(3, null, null),
  ];
  return {
    roomCode: 'TRAIN1',
    hostUserId: 'u0',
    isSinglePlayer: true,
    isWatchAIOnly: false,
    phase: 'playing',
    settings: { birdCount: 4, kamoMode: true, spectatorCanPeek: false, totalRounds: 4 },
    roundNumber: 1,
    dealerSeat: 0,
    dice: [3, 4],
    wallRemaining,
    wallSlots: [],
    turnId: 1,
    totalWall: 108,
    currentTurnSeat: 0,
    turnPhase: 'discard',
    turnDeadline: Date.now() + 15000,
    turnDurationSec: 15,
    players,
    spectators: [],
    viewerRole: 'player',
    viewerSeat: 0,
    lastDiscard: null,
    myReaction: null,
    mySelfActions: null,
    myQishouTypes: null,
    lastAnim: null,
    settlement: null,
  };
}

test('estimateDiscardWinProbability 满足听牌、向听、余墙与放炮危险度单调性', () => {
  const calmOpponents = [
    { melds: [], isKaiShaiLocked: false },
    { melds: [], isKaiShaiLocked: false },
    { melds: [], isKaiShaiLocked: false },
  ];

  // 死听（0 张余牌）严格返回 0
  const deadTenpai = estimateDiscardWinProbability({
    shanten: 0,
    ukeireCount: 0,
    catchableCount: 0,
    daHuUkeireCount: 0,
    danger: 0,
    wallRemaining: 36,
    kamoMode: false,
    opponents: calmOpponents,
  });
  assert.equal(deadTenpai, 0);

  // 两面听（8张）严格高于单吊窄听（2张）
  const wideTenpai = estimateDiscardWinProbability({
    shanten: 0,
    ukeireCount: 8,
    catchableCount: 8,
    daHuUkeireCount: 0,
    danger: 0,
    wallRemaining: 36,
    kamoMode: false,
    opponents: calmOpponents,
  });
  const narrowTenpai = estimateDiscardWinProbability({
    shanten: 0,
    ukeireCount: 2,
    catchableCount: 2,
    daHuUkeireCount: 0,
    danger: 0,
    wallRemaining: 36,
    kamoMode: false,
    opponents: calmOpponents,
  });
  assert.ok(wideTenpai > narrowTenpai, `expected ${wideTenpai} > ${narrowTenpai}`);
  assert.ok(wideTenpai <= 0.94 && narrowTenpai > 0);

  // 同余墙同安全度下：听牌 > 1向听 > 2向听
  const oneShanten = estimateDiscardWinProbability({
    shanten: 1,
    ukeireCount: 16,
    catchableCount: 0,
    daHuUkeireCount: 0,
    danger: 0,
    wallRemaining: 36,
    kamoMode: false,
    opponents: calmOpponents,
  });
  const twoShanten = estimateDiscardWinProbability({
    shanten: 2,
    ukeireCount: 24,
    catchableCount: 0,
    daHuUkeireCount: 0,
    danger: 0,
    wallRemaining: 36,
    kamoMode: false,
    opponents: calmOpponents,
  });
  assert.ok(wideTenpai > oneShanten, `expected tenpai ${wideTenpai} > 1-shanten ${oneShanten}`);
  assert.ok(oneShanten > twoShanten, `expected 1-shanten ${oneShanten} > 2-shanten ${twoShanten}`);

  // 牌墙充足时和牌率高于残局余 6 张
  const lateTenpai = estimateDiscardWinProbability({
    shanten: 0,
    ukeireCount: 8,
    catchableCount: 8,
    daHuUkeireCount: 0,
    danger: 0,
    wallRemaining: 6,
    kamoMode: false,
    opponents: calmOpponents,
  });
  assert.ok(wideTenpai > lateTenpai);

  // 高放炮风险打张会显著拉低综合和牌率
  const riskyTenpai = estimateDiscardWinProbability({
    shanten: 0,
    ukeireCount: 8,
    catchableCount: 8,
    daHuUkeireCount: 0,
    danger: 45,
    wallRemaining: 36,
    kamoMode: false,
    opponents: calmOpponents,
  });
  assert.ok(wideTenpai > riskyTenpai);
  assert.equal(formatShantenLabel(0), '听牌');
  assert.equal(formatShantenLabel(2), '2向听');
});

test('analyzeTrainingTurn 输出与内置 AI 一致的 AI 一选，并覆盖手牌全部候选牌与锁听屏蔽', () => {
  // 123万 + 456万 + 123条 + 55筒(258将) + 56筒(两面搭) + 孤张 9筒(26) -> 打 9筒 立即听 4/7筒（8张两面）
  const hand = [0, 1, 2, 3, 4, 5, 9, 10, 11, 22, 22, 23, 24];
  const drawn = 26;
  const room = makeRoom(hand, drawn, 42);

  const advice = analyzeTrainingTurn(room, 0);
  assert.ok(advice);
  assert.equal(advice.best.tile, 26);
  assert.equal(advice.best.shanten, 0);
  assert.equal(advice.best.rank, 1);
  assert.equal(advice.best.verdict, 'AI 一选');
  assert.equal(advice.best.winProbDiff, 0);

  // 与 chooseAIDiscardEx 一选完全一致
  const aiPick = chooseAIDiscardEx({
    seatIndex: 0,
    hand,
    drawnTile: drawn,
    melds: [],
    discards: [],
    opponents: [1, 2, 3].map((seatIndex) => ({
      seatIndex,
      discards: [],
      melds: [],
      isKaiShaiLocked: false,
      gangRevealTiles: [],
    })),
    wallRemaining: 42,
    kamoMode: true,
    breed: 'orange',
  });
  assert.equal(advice.best.tile, aiPick.tile);

  // 手牌每一张唯一牌都必须有评估结果（即使用户点击拆顺子的 1万）
  const uniqueInHand = new Set([...hand, drawn]);
  assert.equal(advice.candidates.length, uniqueInHand.size);
  const badPick = advice.byTile.get(0);
  assert.ok(badPick);
  assert.ok(badPick.shanten > 0);
  assert.ok(badPick.winProb < advice.best.winProb);
  assert.ok(badPick.winProbDiff < 0);
  assert.match(badPick.verdict, /退 \d+ 向听/);

  // 锁听 / 强制出摸牌阶段不弹出训练建议
  room.players[0].isKaiShaiLocked = true;
  assert.equal(analyzeTrainingTurn(room, 0), null);
});
