import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createShuffledDeck,
  drawGangReplacementTile,
  drawGangReplacementTiles,
  validateTileConservation,
  evaluateHu,
  evaluateQishouHu,
  calculateTingInfo,
  getChiOptions,
  canPeng,
  canMingGang,
  getSelfGangOptions,
  evaluateZhaNiao,
  chooseAIDiscard,
  hasJiangJiangHu,
  TOTAL_TILES,
} from './mahjongRules';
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

  // Zha-Niao: 1万(0)=hit, 5条(13)=hit, 9筒(26)=hit, 3万(2)=miss
  const { birds, hits } = evaluateZhaNiao([0, 13, 26, 2, 5], 4);
  assert.equal(birds.length, 4);
  assert.equal(hits, 3);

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
  assert.equal(selfWin.multiplier, 6);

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
  assert.equal(stackWin.multiplier, 18);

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

test('Changsha Mahjong Ting-dice gang replacement rule (听牌才能掷骰 + 保留海底牌)', () => {
  // Wall of 10 tiles; index 9 (tile 26 = 9筒) is the reserved final HaiDi tile
  const wall = [0, 1, 2, 3, 4, 5, 6, 7, 8, 26];

  // 1. 未听牌: CANNOT roll dice -> rolledDice is null, draws fixed tail of non-HaiDi pool (index 8 -> tile 8), HaiDi preserved!
  const nonTingRes = drawGangReplacementTile(wall, false, [3, 4]);
  assert.ok(nonTingRes);
  assert.equal(nonTingRes.rolledDice, null);
  assert.equal(nonTingRes.tile, 8);
  assert.equal(nonTingRes.pickedIndex, 8);
  assert.equal(nonTingRes.remainingWall.length, 9);
  assert.equal(nonTingRes.remainingWall[nonTingRes.remainingWall.length - 1], 26); // HaiDi preserved!

  // 2. 已听牌: CAN roll dice -> sum = 2+3 = 5 -> counts back 5 from non-HaiDi tail (index 8 - 4 = 4 -> tile 4), HaiDi preserved!
  const tingRes = drawGangReplacementTile(wall, true, [2, 3]);
  assert.ok(tingRes);
  assert.deepEqual(tingRes.rolledDice, [2, 3]);
  assert.equal(tingRes.tile, 4);
  assert.equal(tingRes.pickedIndex, 4);
  assert.equal(tingRes.remainingWall.length, 9);
  assert.equal(tingRes.remainingWall[tingRes.remainingWall.length - 1], 26); // HaiDi preserved!

  // 3. Only 1 HaiDi tile left -> returns null so HaiDi tile is NEVER consumed by gang replacement!
  assert.equal(drawGangReplacementTile([26], true, [1, 1]), null);
  assert.equal(drawGangReplacementTile([26], false), null);
  assert.equal(drawGangReplacementTile([], true, [2, 2]), null);
});

test('Changsha Mahjong 4-tile Ting gang dice draw (开杠掷骰摸 4 张 + 保留海底牌 + 牌数守恒)', () => {
  // Wall of 10 tiles; index 9 (tile 26 = 9筒) is the reserved final HaiDi tile
  const wall = [0, 1, 2, 3, 4, 5, 6, 7, 8, 26];

  // 1. 已听牌: rolls dice and draws 4 tiles while preserving final HaiDi tile (26)
  const ting4 = drawGangReplacementTiles(wall, true, [2, 3], 4);
  assert.ok(ting4);
  assert.deepEqual(ting4.rolledDice, [2, 3]);
  assert.equal(ting4.tiles.length, 4);
  assert.equal(ting4.remainingWall.length, 6);
  assert.equal(ting4.remainingWall[ting4.remainingWall.length - 1], 26); // HaiDi preserved!
  // Conservation check: drawn 4 + remaining 6 == original 10 with exact same multiset
  assert.deepEqual([...ting4.tiles, ...ting4.remainingWall].sort((a, b) => a - b), [...wall].sort((a, b) => a - b));

  // 2. 已听牌 when only 3 tiles left (2 non-HaiDi + 1 HaiDi): draws 2 and STILL preserves HaiDi!
  const shortWall = [11, 12, 26];
  const tingShort = drawGangReplacementTiles(shortWall, true, [4, 5], 4);
  assert.ok(tingShort);
  assert.equal(tingShort.tiles.length, 2);
  assert.deepEqual(tingShort.remainingWall, [26]);

  // 3. 未听牌: cannot roll dice -> draws strictly 1 fixed tile from non-HaiDi tail
  const nonTing1 = drawGangReplacementTiles(wall, false, [6, 6], 4);
  assert.ok(nonTing1);
  assert.equal(nonTing1.rolledDice, null);
  assert.deepEqual(nonTing1.tiles, [8]);
  assert.equal(nonTing1.remainingWall.length, 9);
  assert.equal(nonTing1.remainingWall[nonTing1.remainingWall.length - 1], 26);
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
        const res = drawGangReplacementTiles(wall, true, [3, 4], 4);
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
