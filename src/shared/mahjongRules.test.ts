import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createShuffledDeck,
  scoreBirds,
  scoreQishouDice,
  scoreSiXiDice,
  canKaiShai,
  validateTileConservation,
  evaluateHu,
  evaluateQishouHu,
  getQishouRevealTiles,
  mergeRevealTiles,
  consumeRevealTiles,
  calculateTingInfo,
  calculateDiscardTingOptions,
  getChiOptions,
  canPeng,
  canMingGang,
  getSelfGangOptions,
  evaluateZhaNiao,
  chooseAIDiscard,
  hasJiangJiangHu,
  TOTAL_TILES,
} from './mahjongRules';
import { drawGangReplacementTiles, openWall, dealOpening } from './wall.ts';
import type { Meld } from './types';

// Tile codes:
// Wan (万): 0..8  (1万=0, 2万=1, 5万=4, 8万=7, 9万=8)
// Tiao (条): 9..17 (1条=9, 2条=10, 5条=13, 8条=16, 9条=17)
// Tong (筒): 18..26 (1筒=18, 2筒=19, 5筒=22, 8筒=25, 9筒=26)

test('108-tile deck contains exactly 4 copies of 27 suit tiles', () => {
  const deck = createShuffledDeck();
  assert.equal(deck.length, TOTAL_TILES);
  const counts = new Map<number, number>();
  for (const t of deck) counts.set(t, (counts.get(t) ?? 0) + 1);
  assert.equal(counts.size, 27);
  for (let i = 0; i < 27; i++) {
    assert.equal(counts.get(i), 4);
  }
});

test('Xiao-Hu (平胡) requires 2, 5, or 8 as the pair', () => {
  // 123万, 456万, 123条, 456筒 + pair 5万 (code 4 -> rank 5)
  const validXiaoHu = [0, 1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 23, 4, 4];
  const resValid = evaluateHu(validXiaoHu, [], { isSelfDraw: true, kamoMode: false });
  assert.equal(resValid.canHu, true);
  assert.equal(resValid.isDaHu, false);
  assert.deepEqual(resValid.fanNames, ['平胡']);

  // Same hand but pair is 3万 (code 2 -> rank 3) -> NOT allowed for Xiao-Hu
  const invalidPairXiaoHu = [0, 1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 23, 2, 2];
  const resInvalid = evaluateHu(invalidPairXiaoHu, [], { isSelfDraw: true, kamoMode: false });
  assert.equal(resInvalid.canHu, false);
});

test('KaMo Mode forbids catching Xiao-Hu on discard, allows self-draw and Da-Hu catch', () => {
  const xiaoHuHand = [0, 1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 23, 4, 4];

  // Normal mode: catching discard for Xiao-Hu is ALLOWED
  const normalCatch = evaluateHu(xiaoHuHand, [], { isSelfDraw: false, kamoMode: false });
  assert.equal(normalCatch.canHu, true);

  // KaMo mode: catching discard for Xiao-Hu is FORBIDDEN
  const kamoCatch = evaluateHu(xiaoHuHand, [], { isSelfDraw: false, kamoMode: true });
  assert.equal(kamoCatch.canHu, false);
  assert.equal(kamoCatch.blockedByKaMo, true);

  // KaMo mode: self-draw Xiao-Hu is ALLOWED
  const kamoSelf = evaluateHu(xiaoHuHand, [], { isSelfDraw: true, kamoMode: true });
  assert.equal(kamoSelf.canHu, true);
  assert.equal(kamoSelf.isDaHu, false);

  // KaMo mode: catching discard with 抢杠胡 is ALLOWED even on Xiao-Hu shape
  const kamoQiangGang = evaluateHu(xiaoHuHand, [], {
    isSelfDraw: false,
    kamoMode: true,
    isQiangGangHu: true,
  });
  assert.equal(kamoQiangGang.canHu, true);
  assert.equal(kamoQiangGang.isDaHu, true);
  assert.ok(kamoQiangGang.fanNames.includes('抢杠胡'));
});

test('Da-Hu (清一色, 碰碰胡, 将将胡, 七小对, 豪华七小对) do NOT require 2/5/8 pair and bypass KaMo catch restriction', () => {
  // 清一色 with pair 1万 (not 2/5/8)
  const qingYiSe = [0, 0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 2, 3, 4];
  const resQYS = evaluateHu(qingYiSe, [], { isSelfDraw: false, kamoMode: true });
  assert.equal(resQYS.canHu, true);
  assert.equal(resQYS.isDaHu, true);
  assert.ok(resQYS.fanNames.includes('清一色'));

  // 碰碰胡 with pair 9筒 (code 26)
  const pengPeng = [0, 0, 0, 9, 9, 9, 18, 18, 18, 12, 12, 12, 26, 26];
  const resPP = evaluateHu(pengPeng, [], { isSelfDraw: false, kamoMode: true });
  assert.equal(resPP.canHu, true);
  assert.ok(resPP.fanNames.includes('碰碰胡'));

  // 将将胡 (all 2/5/8 tiles, arbitrary mix with no standard melds!)
  const jiangJiang = [1, 1, 4, 7, 10, 10, 13, 16, 19, 22, 22, 25, 25, 4];
  const resJJ = evaluateHu(jiangJiang, [], { isSelfDraw: false, kamoMode: true });
  assert.equal(resJJ.canHu, true);
  assert.ok(resJJ.fanNames.includes('将将胡'));

  // 豪华七小对 (has 4-of-a-kind)
  const haoHuaQiDui = [0, 0, 0, 0, 3, 3, 10, 10, 15, 15, 20, 20, 26, 26];
  const resHQD = evaluateHu(haoHuaQiDui, [], { isSelfDraw: false, kamoMode: true });
  assert.equal(resHQD.canHu, true);
  assert.ok(resHQD.fanNames.includes('豪华七小对'));
});

test('Qishou Hu detects 大四喜, 板板胡, 缺一色, 六六顺', () => {
  // 大四喜 + 板板胡 + 缺一色 + 六六顺: 4x1万, 3x3万, 3x9万, 3x1条 (no 2/5/8, no tong)
  const superOpening = [0, 0, 0, 0, 2, 2, 2, 8, 8, 8, 9, 9, 9];
  const res = evaluateQishouHu(superOpening);
  assert.ok(res.includes('大四喜'));
  assert.ok(res.includes('板板胡'));
  assert.ok(res.includes('缺一色'));
  assert.ok(res.includes('六六顺'));
});

test('Ting-Pai correctly labels self_draw_only vs dahu_can_catch in KaMo mode', () => {
  // 13 tiles: 123万, 456万, 123条, 45筒 + 5万,5万 -> waiting on 3筒 (20) and 6筒 (23) for Xiao-Hu
  const hand13 = [0, 1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 4, 4];
  const tingKamo = calculateTingInfo(hand13, [], [], true);
  assert.equal(tingKamo.length, 2);
  assert.ok(tingKamo.every((t) => t.modeTag === 'self_draw_only'));

  // 13 tiles all Wan -> waiting on Wan gives 清一色 -> dahu_can_catch
  const qys13 = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
  const tingQYS = calculateTingInfo(qys13, [], [], true);
  assert.ok(tingQYS.length > 0);
  assert.ok(tingQYS.every((t) => t.isDaHu && t.modeTag === 'dahu_can_catch'));
});

test('Chi, Peng, MingGang, Zha-Niao and AI discard work accurately', () => {
  const hand = [0, 1, 3, 4, 10, 10, 10];
  assert.deepEqual(getChiOptions(hand, 2), [
    [0, 1],
    [1, 3],
    [3, 4],
  ]);
  assert.equal(canPeng(hand, 10), true);
  assert.equal(canMingGang(hand, 10), true);
  assert.equal(canPeng(hand, 0), false);

  const birds = evaluateZhaNiao([0, 13, 26, 2, 5], 4, 0);
  assert.deepEqual(birds.map(b => b.targetSeat), [0, 0, 0, 2]);
  assert.deepEqual(scoreBirds(1, 0, null, birds), [32, -8, -16, -8]);

  // AI discard on 14 tiles returns a tile in hand
  const hand14 = [0, 1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 4, 4, 17];
  const discard = chooseAIDiscard(hand14, [], [], true);
  assert.ok(hand14.includes(discard));
  assert.equal(discard, 17); // isolated 9条 should be discarded to enter Ting-Pai!
});

test('将将胡 (all 2/5/8 tiles): wins without any standard melds/pairs, with melds, and bypasses KaMo catch restriction', () => {
  // 1. Arbitrary 14 all-2/5/8 tiles (no pairs, no triplets, no sequences — each appears 1-2 times, zero standard shape!)
  const pureNoShape = [1, 4, 7, 1, 4, 7, 10, 13, 16, 10, 13, 16, 19, 22];
  assert.equal(hasJiangJiangHu(pureNoShape, []), true);
  const selfWin = evaluateHu(pureNoShape, [], { isSelfDraw: true, kamoMode: true });
  assert.equal(selfWin.canHu, true);
  assert.equal(selfWin.isDaHu, true);
  assert.deepEqual(selfWin.fanNames, ['将将胡']);
  assert.equal(selfWin.multiplier, 4);

  const catchWinKaMo = evaluateHu(pureNoShape, [], { isSelfDraw: false, kamoMode: true });
  assert.equal(catchWinKaMo.canHu, true);
  assert.equal(catchWinKaMo.isDaHu, true);
  assert.ok(catchWinKaMo.fanNames.includes('将将胡'));

  // 2. With exposed Peng & MingGang & AnGang melds (all 2/5/8) and non-pair remaining hand (2万 + 8筒)
  const melds258: Meld[] = [
    { type: 'peng', tiles: [4, 4, 4], fromSeat: 1 },
    { type: 'ming_gang', tiles: [10, 10, 10, 10], fromSeat: 2 },
    { type: 'an_gang', tiles: [13, 13, 13, 13] },
    { type: 'bu_gang', tiles: [22, 22, 22, 22], fromSeat: 3 },
  ];
  assert.equal(hasJiangJiangHu([1, 25], melds258), true);
  const meldWin = evaluateHu([1, 25], melds258, { isSelfDraw: false, kamoMode: true });
  assert.equal(meldWin.canHu, true);
  assert.equal(meldWin.isDaHu, true);
  assert.deepEqual(meldWin.fanNames, ['将将胡']);

  // 3. Stacks with 碰碰胡 + 全球人 when remaining 2 tiles form a 2/5/8 pair
  const stackWin = evaluateHu([25, 25], melds258, { isSelfDraw: false, kamoMode: true });
  assert.equal(stackWin.canHu, true);
  assert.ok(stackWin.fanNames.includes('将将胡'));
  assert.ok(stackWin.fanNames.includes('碰碰胡'));
  assert.ok(stackWin.fanNames.includes('全球人'));
  assert.equal(stackWin.multiplier, 12);

  // 4. Rejected if even ONE tile in hand or meld is not 2/5/8
  const oneNon258 = [1, 4, 7, 1, 4, 7, 10, 13, 16, 10, 13, 16, 19, 0]; // 1万 (0) breaks 将将胡
  assert.equal(hasJiangJiangHu(oneNon258, []), false);
  assert.equal(evaluateHu(oneNon258, [], { isSelfDraw: true, kamoMode: false }).canHu, false);

  const badMeld: Meld[] = [{ type: 'chi', tiles: [0, 1, 2], fromSeat: 3 }];
  const hand11All258 = [4, 7, 10, 13, 16, 19, 22, 25, 4, 13, 22];
  assert.equal(hasJiangJiangHu(hand11All258, badMeld), false);
  assert.equal(evaluateHu(hand11All258, badMeld, { isSelfDraw: true, kamoMode: false }).canHu, false);
});

test('将将胡 Ting-Pai returns all valid 2/5/8 waits, excludes 5th copy, and AI discards last non-2/5/8 tile', () => {
  // 13 tiles all 2/5/8 (none at 4 copies) -> waits on ALL nine 2/5/8 tiles!
  const jj13 = [1, 1, 4, 7, 10, 13, 16, 19, 22, 25, 4, 13, 22];
  const ting = calculateTingInfo(jj13, [], [], true);
  assert.deepEqual(
    ting.map((t) => t.tile),
    [1, 4, 7, 10, 13, 16, 19, 22, 25],
  );
  assert.ok(ting.every((t) => t.isDaHu && t.fanNames.includes('将将胡') && t.modeTag === 'dahu_can_catch'));

  // If player already holds 4 copies of 2万(1), cannot wait on a 5th 2万
  const jj13Four2Wan = [1, 1, 1, 1, 4, 7, 10, 13, 16, 19, 22, 25, 4];
  const tingNo5th = calculateTingInfo(jj13Four2Wan, [], [], true);
  assert.equal(
    tingNo5th.some((t) => t.tile === 1),
    false,
  );
  assert.equal(tingNo5th.length, 8);

  // AI holding 13 all-2/5/8 + one 3万(2) must discard 3万(2) to enter 将将胡 Ting-Pai
  const aiJJ14 = [...jj13, 2];
  assert.equal(chooseAIDiscard(aiJJ14, [], [], true), 2);
});

test('Changsha Mahjong Hou-Gang (后杠) detects delayed Bu-Gang and An-Gang from held tiles', () => {
  // Player previously Peng'd 5万 (4), later Peng'd 2条 (10) (so drawnTile is null!),
  // and holds the 4th 5万 (4) plus 4x 8筒 (25) from earlier turns -> BOTH 后杠 options available!
  const melds: Meld[] = [
    { type: 'peng', tiles: [4, 4, 4], fromSeat: 1 },
    { type: 'peng', tiles: [10, 10, 10], fromSeat: 2 },
  ];
  const handAfterPeng = [4, 25, 25, 25, 25, 1, 2, 3]; // 8 tiles (3n+2)
  const opts = getSelfGangOptions(handAfterPeng, melds);
  assert.deepEqual(opts.buGang, [4]);
  assert.deepEqual(opts.anGang, [25]);
});

test('All Da-Hu patterns (全球人, 杠上开花, 抢杠胡, 海底捞月, 天胡, 地胡) win without a 2/5/8 pair', () => {
  // 1. 全球人 with 4 exposed melds + non-2/5/8 pair (1万, code 0)
  const melds4: Meld[] = [
    { type: 'chi', tiles: [0, 1, 2], fromSeat: 3 },
    { type: 'chi', tiles: [3, 4, 5], fromSeat: 3 },
    { type: 'peng', tiles: [9, 9, 9], fromSeat: 1 },
    { type: 'peng', tiles: [18, 18, 18], fromSeat: 2 },
  ];
  const qqr = evaluateHu([8, 8], melds4, { isSelfDraw: false, kamoMode: true });
  assert.equal(qqr.canHu, true);
  assert.equal(qqr.isDaHu, true);
  assert.ok(qqr.fanNames.includes('全球人'));

  // 2. Standard hand with non-2/5/8 pair (3万, code 2): fails Xiao-Hu, succeeds on any Da-Hu event!
  const non258Standard = [0, 1, 2, 3, 4, 5, 9, 10, 11, 21, 22, 23, 2, 2];
  assert.equal(evaluateHu(non258Standard, [], { isSelfDraw: true, kamoMode: false }).canHu, false);
  assert.equal(
    evaluateHu(non258Standard, [], { isSelfDraw: true, kamoMode: true, isGangShangKaiHua: true }).canHu,
    true,
  );
  assert.equal(
    evaluateHu(non258Standard, [], { isSelfDraw: false, kamoMode: true, isQiangGangHu: true }).canHu,
    true,
  );
  assert.equal(
    evaluateHu(non258Standard, [], { isSelfDraw: true, kamoMode: true, isHaiDi: true }).canHu,
    true,
  );
  assert.equal(
    evaluateHu(non258Standard, [], { isSelfDraw: true, kamoMode: true, isTianHu: true }).canHu,
    true,
  );
  assert.equal(
    evaluateHu(non258Standard, [], { isSelfDraw: false, kamoMode: true, isDiHu: true }).canHu,
    true,
  );
  // 杠上炮 is also a Da-Hu: wins without 2/5/8 pair and bypasses KaMo catch restriction!
  const gsp = evaluateHu(non258Standard, [], { isSelfDraw: false, kamoMode: true, isGangShangPao: true });
  assert.equal(gsp.canHu, true);
  assert.equal(gsp.isDaHu, true);
  assert.ok(gsp.fanNames.includes('杠上炮'));
});

test('开门后顺时针先上后下，庄家跳抓，尾部补牌不移动墙头', () => {
  for (let dealer = 0; dealer < 4; dealer++) {
    const slots = openWall(dealer, [3, 4]);
    assert.equal(new Set(slots).size, 108);
    assert.equal(slots[0] % 2, 0);
    for (let i = 1; i < 108; i++) assert.equal(slots[i], (slots[i - 1] + 1) % 108);
    const deal = dealOpening(slots, dealer);
    assert.deepEqual(deal.hands[dealer].slice(0, 4), slots.slice(0, 4));
    assert.equal(deal.hands[(dealer + 1) % 4][0], slots[4]);
    assert.equal(deal.drawnTile, slots[52]);
    const tail = drawGangReplacementTiles(deal.wall, false, undefined, slots.slice(53))!;
    assert.deepEqual(tail.pickedSlots, [slots[106]]);
    assert.equal(tail.remainingSlots[0], slots[53]);
    assert.equal(tail.remainingSlots.at(-1), slots[107]);
    assert.deepEqual(tail.remainingSlots, tail.remainingWall);
  }
});

test('开骰按墩定位，短墙改小点数，允许零至三张，保留海底', () => {
  const wall = Array.from({ length: 16 }, (_, i) => i);
  assert.deepEqual(drawGangReplacementTiles(wall, true, [3,4])!.tiles, [2,3,0,1]);
  const short = drawGangReplacementTiles(wall.slice(0, 10), true, [3,4])!;
  assert.equal(short.distance, 3);
  assert.deepEqual(short.tiles, [4,5,2,3]);
  assert.deepEqual(short.remainingSlots, [0,1,6,7,8,9]);
  for (const [n, dice, count] of [[4,[6,6],0], [2,[1,1],1], [6,[1,2],2], [4,[1,3],3]] as const) {
    const r = drawGangReplacementTiles(wall.slice(0,n), true, [...dice])!;
    assert.equal(r.tiles.length, count);
    assert.equal(r.remainingWall.length, n - count);
  }
  assert.equal(drawGangReplacementTiles([1], false), null);
});

test('开骰按排除开杠牌后的杠后听牌判定，兼容吃碰后加杠与滞后暗杠', () => {
  const ready = [0,0,0,9,10,11,18,19,20,13,14,4,4];
  assert.equal(canKaiShai(ready, 0, [], 0, 'an_gang'), true);
  // 杠前一万兼作顺子，摸进九筒后若暗杠会拆掉听口。
  const broken = [0,0,0,0,1,2,3,4,5,13,14,7,7];
  assert.ok(calculateTingInfo(broken, [], [], false).length);
  assert.equal(canKaiShai(broken, 26, [], 0, 'an_gang'), false);
  assert.equal(canKaiShai(ready, null, [], 0, 'ming_gang'), true);
  assert.equal(canKaiShai(ready, 0, [], 0, 'ming_gang'), false);
  // 手中早有四张一万，摸进六条后排除暗杠牌即成听牌，允许开骰。
  assert.equal(canKaiShai([0,0,0,0,9,10,11,18,19,20,13,4,4], 14, [], 0, 'an_gang'), true);
  // 吃碰后未摸牌（drawn=null），手牌含七万与九万且副露已有九万碰，排除加杠九万后全球人单吊七万。
  const fourMelds: Meld[] = [
    { type: 'peng', tiles: [0, 0, 0], fromSeat: 1 },
    { type: 'peng', tiles: [8, 8, 8], fromSeat: 2 },
    { type: 'chi', tiles: [9, 10, 11], fromSeat: 3 },
    { type: 'chi', tiles: [3, 4, 5], fromSeat: 3 },
  ];
  assert.equal(canKaiShai([6, 8], null, fourMelds, 8, 'bu_gang'), true);
  // 原本手里握着第四张九万，新摸七万后加杠九万同样成立。
  assert.equal(canKaiShai([8], 6, fourMelds, 8, 'bu_gang'), true);
  // 吃碰后暗杠（drawn=null）且杠后听牌，允许开骰。
  const oneMeld: Meld[] = [{ type: 'chi', tiles: [9, 10, 11], fromSeat: 3 }];
  assert.equal(canKaiShai([0,0,0,0,18,19,20,13,14,4,4], null, oneMeld, 0, 'an_gang'), true);
  // 若杠后唯一听口只剩已占满四张的开杠牌本身，仍不得开骰。
  const threeMeldsWith3Wan: Meld[] = [
    { type: 'peng', tiles: [2, 2, 2], fromSeat: 1 },
    { type: 'chi', tiles: [9, 10, 11], fromSeat: 3 },
    { type: 'chi', tiles: [12, 13, 14], fromSeat: 3 },
  ];
  assert.equal(canKaiShai([0, 1, 2, 4, 4], null, threeMeldsWith3Wan, 2, 'bu_gang'), false);
});

test('calculateDiscardTingOptions 枚举 14 张可听打张并按总余张排序', () => {
  // 手牌含 123万、123条、123筒、55万 + 5条、6条 + 9筒(26)
  // 打 9筒(26) -> 听 4条(12)/7条(15) 两门（共 8 张）；打 5条/6条 均无法听牌
  const hand14 = [0, 1, 2, 9, 10, 11, 18, 19, 20, 4, 4, 13, 14, 26];
  const opts = calculateDiscardTingOptions(hand14, [], [], true);
  assert.equal(opts.length, 1);
  assert.equal(opts[0].discardTile, 26);
  assert.deepEqual(
    opts[0].waits.map((w) => w.tile),
    [12, 15],
  );
  assert.equal(opts[0].totalRemaining, 8);
  assert.equal(opts[0].waits.every((w) => w.modeTag === 'self_draw_only'), true);

  // 全球人：4组副露 + [七万(6), 九万(8)]，两张各自打出都能单吊另一张，公开池已现 3 张九万时优先推荐打九万听七万
  const fourMelds: Meld[] = [
    { type: 'peng', tiles: [0, 0, 0], fromSeat: 1 },
    { type: 'peng', tiles: [8, 8, 8], fromSeat: 2 },
    { type: 'chi', tiles: [9, 10, 11], fromSeat: 3 },
    { type: 'chi', tiles: [3, 4, 5], fromSeat: 3 },
  ];
  const visible = [0, 0, 0, 8, 8, 8, 9, 10, 11, 3, 4, 5];
  const qqrOpts = calculateDiscardTingOptions([6, 8], fourMelds, visible, true);
  // 打七万(6) 后手里剩第四张九万(8)，无法再听第五张九万 -> 仅打九万(8) 可听七万(6)
  assert.equal(qqrOpts.length, 1);
  assert.equal(qqrOpts[0].discardTile, 8);
  assert.deepEqual(qqrOpts[0].waits.map((w) => w.tile), [6]);
  assert.equal(qqrOpts[0].waits[0].remaining, 3);
  assert.equal(qqrOpts[0].hasDaHu, true);

  // 非 14 张手牌返回空
  assert.deepEqual(calculateDiscardTingOptions(hand14.slice(0, 13), [], [], false), []);
});

test('四喜摇两粒骰子按小胡基础分 1 分与抓鸟方位规则计分', () => {
  // 0 号位摇出 1+5：两粒均命中本家，三家各翻 2 次（-4），本家 +12
  assert.deepEqual(scoreSiXiDice(0, [1, 5]).deltas, [12, -4, -4, -4]);
  // 0 号位摇出 2+3：分别命中下家(1)与对家(2)，各 -2，上家(3) -1，本家 +5
  assert.deepEqual(scoreSiXiDice(0, [2, 3]).deltas, [5, -2, -2, -1]);
  // 0 号位摇出 1+2：命中本家(0)与下家(1)，下家双中 -4，对家与上家各中 1 次 -2，本家 +8
  assert.deepEqual(scoreSiXiDice(0, [1, 2]).deltas, [8, -4, -2, -2]);
  // 2 号位摇出 4+4：两粒均命中 2 号位的上家(1 号位)，1 号位 -4，其余两家各 -1，2 号位 +6
  assert.deepEqual(scoreSiXiDice(2, [4, 4]).deltas, [-1, -4, 6, -1]);
  // 起手胡叠加两项（如板板胡+缺一色，每项基础 1 分 -> base=2），0 号位摇出 2+3 -> +10/-4/-4/-2
  assert.deepEqual(scoreQishouDice(0, [2, 3], 2).deltas, [10, -4, -4, -2]);
  // 小胡基础 1 分、大胡基础 4 分
  const xiaoHu = evaluateHu([0, 1, 2, 9, 10, 11, 18, 19, 20, 12, 13, 14, 4, 4], [], {
    isSelfDraw: true,
    kamoMode: false,
  });
  assert.equal(xiaoHu.multiplier, 1);
  const daHu = evaluateHu([0, 1, 2, 9, 10, 11, 18, 19, 20, 12, 13, 14, 4, 4], [], {
    isSelfDraw: true,
    kamoMode: false,
    isGangShangKaiHua: true,
  });
  assert.equal(daHu.multiplier, 4);
});

test('海底七条双鸟，各方位与连中按赢家旋转', () => {
  for (let winner = 0; winner < 4; winner++) {
    const birds = evaluateZhaNiao([], 0, winner, 15);
    const delta = scoreBirds(4, winner, null, birds);
    assert.deepEqual([0,1,2,3].map(i => delta[(winner+i)%4]), [24,-4,-16,-4]);
    const ranks = evaluateZhaNiao([0,1,2,3,4,5,6,7,8], 9, winner);
    assert.deepEqual(ranks.map(b => b.targetSeat), [0,1,2,3,0,1,2,3,0].map(i => (winner+i)%4));
  }
});

test('validateTileConservation detects 5-copy bugs (e.g. 五张六条) and passes across 50 simulated deals + gang draws', () => {
  const deck = createShuffledDeck();
  const okCheck = validateTileConservation([deck]);
  assert.equal(okCheck.valid, true);
  assert.equal(okCheck.total, 108);
  assert.deepEqual(okCheck.violations, []);

  // Inject an artificial 5th 6-Tiao (code 14) replacing a 1-Wan (code 0) -> must immediately fail!
  const corrupted = deck.slice();
  const firstZeroIdx = corrupted.indexOf(0);
  corrupted[firstZeroIdx] = 14; // 6条 = 9 + 5 = 14
  const badCheck = validateTileConservation([corrupted]);
  assert.equal(badCheck.valid, false);
  assert.ok(badCheck.violations.some((v) => v.tile === 14 && v.count === 5));

  // Simulate 50 full deals + repeated draws, discards, 4-tile gang draws, and batch discards
  for (let round = 0; round < 50; round++) {
    let wall = createShuffledDeck();
    const hands: number[][] = [[], [], [], []];
    const discards: number[][] = [[], [], [], []];
    const melds: number[][] = [[], [], [], []];

    for (let s = 0; s < 4; s++) {
      hands[s] = wall.splice(0, 13);
    }
    hands[0].push(wall.shift()!);

    // Run until only 1 HaiDi tile remains, mixing regular draws and 4-tile gang draws
    let turn = 0;
    let steps = 0;
    while (wall.length > 1 && steps < 40) {
      steps++;
      const seat = turn % 4;
      if (steps % 7 === 0 && wall.length > 5 && hands[seat].length >= 4) {
        // Simulate 4-tile gang reveal + batch discard (no hand swap!)
        const res = drawGangReplacementTiles(wall, true, [3, 4]);
        assert.ok(res);
        wall = res.remainingWall;
        // Reveal 4 tiles -> check conservation while revealed -> discard all 4 -> check again!
        const duringReveal = validateTileConservation([wall, ...hands, ...discards, ...melds, res.tiles]);
        assert.equal(duringReveal.valid, true, `Reveal invariant failed: ${duringReveal.violations.join('; ')}`);
        discards[seat].push(...res.tiles);
      } else {
        // Discard 1 from current seat, next seat draws 1
        const out = hands[seat].pop()!;
        discards[seat].push(out);
        turn++;
        const nextSeat = turn % 4;
        const drawn = wall.shift()!;
        hands[nextSeat].push(drawn);
      }
      const check = validateTileConservation([wall, ...hands, ...discards, ...melds]);
      assert.equal(check.valid, true, `Round ${round} step ${steps} failed: ${check.violations.join('; ')}`);
      assert.equal(check.total, 108);
    }
  }
});

test('getQishouRevealTiles 精准提取起手胡与中途四喜的参与亮牌', () => {
  // 单大四喜：仅亮出 4 张同牌
  const singleSixi = [0, 0, 0, 0, 1, 2, 10, 11, 13, 19, 20, 22, 25];
  assert.deepEqual(getQishouRevealTiles(singleSixi, ['大四喜']), [0, 0, 0, 0]);

  // 双大四喜：亮出 8 张
  const doubleSixi = [0, 0, 0, 0, 13, 13, 13, 13, 1, 2, 19, 22, 25];
  assert.deepEqual(getQishouRevealTiles(doubleSixi, ['大四喜']), [0, 0, 0, 0, 13, 13, 13, 13]);

  // 纯六六顺：仅亮出参与的刻子（6 张）
  const liuLiuShun = [1, 1, 1, 13, 13, 13, 0, 2, 10, 19, 20, 22, 25];
  assert.deepEqual(getQishouRevealTiles(liuLiuShun, ['六六顺']), [1, 1, 1, 13, 13, 13]);

  // 大四喜 + 六六顺复合：四喜取 4 张，另一刻子取 3 张，共 7 张
  const sixiAndLiu = [0, 0, 0, 0, 13, 13, 13, 1, 2, 10, 19, 22, 25];
  assert.deepEqual(getQishouRevealTiles(sixiAndLiu, ['大四喜', '六六顺']), [0, 0, 0, 0, 13, 13, 13]);

  // 板板胡与缺一色：整手参与验证，全部亮出
  const banban = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 18, 20, 21];
  assert.deepEqual(getQishouRevealTiles(banban, ['板板胡']), banban);
  const queYiSe = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14];
  assert.deepEqual(getQishouRevealTiles(queYiSe, ['缺一色']), queYiSe);

  // 中途四喜：仅亮出指定四喜牌 4 张
  const midwayHand = [1, 2, 3, 10, 11, 12, 18, 18, 18, 18, 22, 23, 24, 25];
  assert.deepEqual(getQishouRevealTiles(midwayHand, ['中途四喜'], 18), [18, 18, 18, 18]);

  // 合并与扣除：始终受当前暗手上限约束，不出现幽灵牌
  const merged = mergeRevealTiles([1, 1, 1, 13, 13, 13], [13, 13, 13, 13], [1, 1, 1, 13, 13, 13, 13, 25]);
  assert.deepEqual(merged, [1, 1, 1, 13, 13, 13, 13]);
  assert.deepEqual(consumeRevealTiles([18, 18, 18, 18], [18], [18, 18, 18, 22]), [18, 18, 18]);
  assert.deepEqual(consumeRevealTiles([18, 18, 18, 18], [18, 18, 18, 18], [22]), []);
});

