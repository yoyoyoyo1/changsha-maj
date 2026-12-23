import test from 'node:test';
import assert from 'node:assert/strict';
import {
  chooseAIDiscardEx,
  chooseAIReaction,
  chooseAISelfGang,
  computeAIThinkDelayMs,
  shouldAIDrawSea,
  type AIObservation,
} from './mahjongAI.ts';
import { getChiOptions } from './mahjongRules.ts';

function baseObs(partial: Partial<AIObservation> = {}): AIObservation {
  return {
    seatIndex: 0,
    hand: [],
    drawnTile: null,
    melds: [],
    discards: [],
    opponents: [
      { seatIndex: 1, discards: [], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
      { seatIndex: 2, discards: [], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
      { seatIndex: 3, discards: [], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
    ],
    wallRemaining: 30,
    kamoMode: false,
    breed: 'orange',
    ...partial,
  };
}

test('AI 根据向听与有效进张弃牌：宁留双面搭(4-5筒)不留边孤张，且避开已见死张', () => {
  // 三副顺子+5条对+两面搭(4-5筒=21,22) vs 边张九条(17) -> 必须打出 17 听 3/6筒
  const res1 = chooseAIDiscardEx(
    baseObs({
      hand: [0, 1, 2, 3, 4, 5, 9, 10, 11, 13, 13, 21, 22],
      drawnTile: 17,
    }),
  );
  assert.equal(res1.tile, 17);
  assert.equal(res1.shanten, 0);
  assert.ok(res1.ukeireCount >= 6);

  // 二选择搭子时：2副顺子(6)+5条对(2)+[1-2万(2),5-6万(2),4-5筒(2)]=14张，必须拆掉一组搭子
  // 若 3万(2) 已被公开打出3张（几乎绝张），AI 应拆掉死搭 0 或 1 并保留活跃两面 4-5万 与 4-5筒
  const resDeadWait = chooseAIDiscardEx(
    baseObs({
      hand: [0, 1, 4, 5, 9, 10, 11, 13, 13, 18, 19, 20, 21],
      drawnTile: 22,
      extraVisibleTiles: [2, 2, 2],
    }),
  );
  assert.ok(resDeadWait.tile === 0 || resDeadWait.tile === 1);
});

test('AI 枚举全部吃牌组合并择优，而不是盲取 chiOptions[0]', () => {
  // 上家打出 五万(4)：手牌中有 3万(2)、4万(3)、6万(5)、7万(6) 等
  // 验证几种吃牌组合中选出保留进张更多的一组：
  // 手牌：[2, 3, 5, 6, 7, 9, 10, 11, 18, 19, 20, 13, 13] (13张)
  // 吃五万(4) 后剩下 11 张要打 1 张进入 10 张：
  // 选 [5,6] 吃四五六万还是 [2,3] 吃三四五万还是 [3,5] 吃四五六万？
  // 实际：若 hand=[2,3,5,6, 0,1, 9,10,11, 18,19,20, 13] 对5万(4)可 [2,3]、[3,5]、[5,6]：
  // 注意 2,5,8 将要求：若 13(5条) 为单张而已有 4-4 无、且手中 [0,1,2,3,5,6, 9,10,11, 13,13, 18,19]：
  // 若 hand=[0,1,2,3,5,6, 9,10,11, 18,19,20, 13] + 5万(4):
  // - 用 [2,3]+4 吃成三四五万 -> 剩 0,1 (边搭) + 5,6 (两面) + 13(将候选) -> 打0/1留5-6?
  // 构造明确差异的 3 种吃组合：hand=[2,3,5,6, 1,1, 9,10,11, 18,19,20, 22] 接 5万(4)
  // 吃 [5,6] -> 剩 [2,3]两面 + 22孤张 -> 打22立刻两面听 1/4万 (8张)!
  // 吃 [3,5] -> 剩 [2,6]不搭 -> 烂！
  // 吃 [2,3] -> 剩 [5,6]两面 -> 与吃[5,6]相同，若加上公开牌 1万(0) 已见 3 张，则 2,3 进张仅1万(1)+4万(4)，不如 5,6 进张4万(4)+7万(6=8)！
  const hand = [2, 3, 5, 6, 1, 1, 9, 10, 11, 18, 19, 20, 22];
  const chiOpts = getChiOptions(hand, 4);
  assert.equal(chiOpts.length, 3);
  assert.deepEqual(chiOpts[0], [2, 3]); // 若用旧逻辑 chiOptions[0] 会错误选择 [2,3]！

  const decision = chooseAIReaction(
    baseObs({
      hand,
      opponents: [
        { seatIndex: 1, discards: [0, 0, 0], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
        { seatIndex: 2, discards: [0], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
        { seatIndex: 3, discards: [], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
      ],
    }),
    {
      canHu: false,
      canPeng: false,
      canGang: false,
      chiOptions: chiOpts,
      discardedTile: 4,
      fromSeat: 3,
    },
  );
  assert.equal(decision.action, 'chi');
  // 应该舍弃 chiOptions[0] ([2,3])，而选更优的 [2,3] vs [5,6] -> 吃 [2,3] 留 [5,6]（进张 4万3张+7万4张=7张 > 吃[5,6]留[2,3]仅进张1万0张+4万3张=3张）!
  assert.deepEqual(decision.chiPair, [2, 3]);

  // 若 8万(7) 已被打光（导致吃 [2,3] 留 [5,6] 仅听 5万 3张），则必须选 [5,6] 留下 [2,3]（听 2/5万 共5张）！
  // 注意此时 chiOptions[0] 仍然是 [2,3]，彻底拒绝旧逻辑固定取 chiOptions[0]！
  const handRev = [2, 3, 5, 6, 1, 1, 9, 10, 11, 18, 19, 20, 22];
  const decRev = chooseAIReaction(
    baseObs({
      hand: handRev,
      opponents: [
        { seatIndex: 1, discards: [7, 7, 7], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
        { seatIndex: 2, discards: [7], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
        { seatIndex: 3, discards: [], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
      ],
    }),
    {
      canHu: false,
      canPeng: false,
      canGang: false,
      chiOptions: chiOpts,
      discardedTile: 4,
      fromSeat: 3,
    },
  );
  assert.equal(decRev.action, 'chi');
  assert.deepEqual(decRev.chiPair, [5, 6]);
});

test('AI 不无脑吃碰：已听高进张或接近七小对时拒绝无效吃碰', () => {
  // 接近豪华/七小对（5对 + 1单张），上家打 二万(1) 可吃但吃了破坏七小对且拉远向听
  const qiduiHand = [0, 0, 2, 2, 4, 4, 9, 9, 15, 15, 19, 19, 25];
  const chiRes = chooseAIReaction(
    baseObs({ hand: qiduiHand }),
    {
      canHu: false,
      canPeng: false,
      canGang: false,
      chiOptions: [[0, 2]],
      discardedTile: 1,
      fromSeat: 3,
    },
  );
  assert.equal(chiRes.action, 'pass');

  // 已听优质 2/5/8 将听牌：5条(13) 为唯一 258 将对且 2-3条(10,11) 两面听 1/4条(8张)
  // 若碰 5条(13) 会拆掉唯一 258 将对导致退回不听，必须选择过！
  const goodTingHand = [0, 1, 2, 3, 4, 5, 10, 11, 13, 13, 19, 20, 21];
  const pengRes = chooseAIReaction(
    baseObs({ hand: goodTingHand }),
    {
      canHu: false,
      canPeng: true,
      canGang: false,
      chiOptions: [],
      discardedTile: 13,
      fromSeat: 1,
    },
  );
  assert.equal(pengRes.action, 'pass');
});

test('AI 残局根据公开信息识别锁听与清一色威胁并执行防守舍安全牌', () => {
  // 我方手牌仍 3 向听且余 6 张牌，对手1 已经开骰锁听 + 2组万字碰牌，对手1 刚打过 9筒(26)
  // 我方多余散牌中有现物 9筒(26) 与危险中张 五万(4)
  const resDefense = chooseAIDiscardEx(
    baseObs({
      hand: [0, 4, 7, 9, 12, 16, 18, 21, 23, 25, 11, 14, 15],
      drawnTile: 26,
      wallRemaining: 6,
      opponents: [
        {
          seatIndex: 1,
          discards: [26, 18, 9],
          melds: [
            { type: 'peng', tiles: [1, 1, 1], fromSeat: 0 },
            { type: 'peng', tiles: [6, 6, 6], fromSeat: 2 },
          ],
          isKaiShaiLocked: true,
          gangRevealTiles: [],
        },
        { seatIndex: 2, discards: [26, 17], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
        { seatIndex: 3, discards: [26, 0], melds: [], isKaiShaiLocked: false, gangRevealTiles: [] },
      ],
    }),
  );
  // 绝不能在残局给清一色锁听对手点炮生张五万(4)，应安全打出现物 26
  assert.notEqual(resDefense.tile, 4);
  assert.equal(resDefense.tile, 26);
});

test('AI 暗杠与开骰决策：大胡听口宽余时选择开骰，破坏七对/无听时不乱杠', () => {
  // 已听牌且杠完仍听多张：应主动 kai_shai
  const gangDecision = chooseAISelfGang(
    baseObs({
      hand: [0, 0, 0, 3, 4, 5, 9, 10, 11, 13, 13, 19, 20],
      drawnTile: 0,
    }),
    {
      canHu: false,
      anGangTiles: [0],
      buGangTiles: [],
      canMidwaySiXi: true,
      kaiShaiTiles: [0],
    },
  );
  assert.ok(gangDecision);
  assert.equal(gangDecision.type, 'an_gang');
  assert.equal(gangDecision.kaiShai, true);

  // 六对 + 1暗杠（7对听牌）：严禁暗杠破坏七小对！
  const qidui4 = chooseAISelfGang(
    baseObs({
      hand: [0, 0, 0, 2, 2, 4, 4, 9, 9, 13, 13, 19, 22],
      drawnTile: 0,
    }),
    {
      canHu: false,
      anGangTiles: [0],
      buGangTiles: [],
      canMidwaySiXi: true,
      kaiShaiTiles: [],
    },
  );
  assert.equal(qidui4, null);
});

test('AI 海底摸牌与动态思考时间 + 计算耗时性能验证', () => {
  const tingReady = [0, 0, 0, 9, 10, 11, 18, 19, 20, 13, 14, 4, 4];
  assert.equal(shouldAIDrawSea(baseObs({ hand: tingReady, wallRemaining: 1 })), true);

  const loose = [0, 3, 6, 9, 12, 15, 18, 21, 24, 1, 10, 19, 25];
  assert.equal(shouldAIDrawSea(baseObs({ hand: loose, wallRemaining: 1 })), false);

  const simpleDelay = computeAIThinkDelayMs(1, 40, false, false);
  const complexDelay = computeAIThinkDelayMs(9, 10, false, false);
  assert.ok(complexDelay > simpleDelay);

  // 性能校验：100 次完整 14 张弃牌评估总耗时应远低于 250ms（单步 < 2.5ms）
  const t0 = performance.now();
  const sampleHand = [0, 2, 3, 5, 7, 9, 11, 13, 14, 18, 20, 22, 24];
  for (let i = 0; i < 100; i++) {
    chooseAIDiscardEx(baseObs({ hand: sampleHand, drawnTile: i % 27, wallRemaining: 20 }));
  }
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 250, `AI 100 turns took ${elapsed.toFixed(2)}ms (expected < 250ms)`);
});
