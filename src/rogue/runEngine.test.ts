import test from 'node:test';
import assert from 'node:assert/strict';
import { act, newRun } from './runEngine.ts';
import { analyzeHand } from './huAdapter.ts';
import { bluffChance, previewChance } from './bluff.ts';
import { BOSSES } from './config.ts';
import { looseTiles, RELICS, type RelicId } from './relics.ts';
import { openShop } from './shop.ts';
import { is159 } from '../shared/mahjongRules.ts';
import type { RunState } from './types.ts';

/** 固定发牌顺序，让每轮回归可重现。 */
export function fixed() { return 0.42; }

/** 构造指定牌型，从母牌库取实体牌以保留编号唯一性。 */
export function fixture(codes = [0,1,2,3,4,5,9,10,11,21,22,23,4,4]): RunState {
  const run = newRun(fixed);
  run.pile = run.masterDeck.slice();
  run.hand = [];
  for (const code of codes) {
    const index = run.pile.findIndex(t => t.code === code);
    assert.ok(index >= 0);
    run.hand.push({ ...run.pile.splice(index, 1)[0] });
  }
  run.currentScore = 0;
  run.phase = 'play';
  return run;
}

test('单手恰好十五摸，连续点击不产生第十五张牌，最后可出牌', () => {
  let run = newRun(fixed);
  assert.equal(run.upcomingBoss?.name, '严打审计');
  for (let left = 14; left >= 0; left--) {
    assert.equal(run.hand.length, 13);
    run = act(run, { type: 'draw' });
    assert.equal(run.drawsLeft, left);
    assert.equal(run.hand.length, 14);
    assert.equal(act(run, { type: 'draw' }), run);
    run = act(run, { type: 'discard', id: run.hand[13].id });
  }
  assert.equal(run.phase, 'lost');
  assert.equal(new Set([...run.hand, ...run.pile, ...run.discards].map(t => t.id)).size, 108);
});

test('暗杠单独计组，免费补张后仍按十四张验胡', () => {
  const run = fixture([0,0,0,0,3,4,5,9,10,11,21,22,23,4]);
  run.pile.push(...run.pile.splice(run.pile.findIndex(t => t.code === 4), 1));
  const next = act(run, { type: 'gang', id: run.hand[1].id });
  assert.equal(next.hand.length, 11);
  assert.equal(next.drawsLeft, run.drawsLeft);
  assert.equal(next.melds.length, 1);
  assert.equal(analyzeHand(next).hu.canHu, true);
});

test('同关胡后重发保留次数，过关只折算一次金币', () => {
  const run = fixture();
  run.drawsLeft = 7;
  const next = act(act(run, { type: 'hu' }), { type: 'stand' }, fixed);
  assert.equal(next.currentScore, 200);
  assert.equal(next.hand.length, 13);
  assert.equal(next.drawsLeft, 7);
  run.currentScore = 100;
  const shop = act(act(run, { type: 'hu' }), { type: 'stand' }, fixed);
  assert.equal(shop.phase, 'shop');
  assert.equal(shop.currentScore, 300);
  assert.equal(shop.gold, 34);
  assert.equal(act(shop, { type: 'hu' }), shop);
  const stage = act(shop, { type: 'next' }, fixed);
  assert.equal(stage.stage, 2);
  assert.equal(stage.targetScore, 800);
  assert.equal(stage.boss?.name, '严打审计');
  assert.equal(stage.drawsLeft, 15);
});

test('最后一摸达标仍能完成第六关', () => {
  const run = fixture();
  run.stage = 6;
  run.drawsLeft = 0;
  run.targetScore = 9000;
  run.currentScore = 8800;
  assert.equal(act(act(run, { type: 'hu' }), { type: 'stand' }).phase, 'won');
});

/** 固定命中与未命中的随机边界。 */
function low() { return 0; }
/** 固定触雷与诈胡失败。 */
function high() { return .999; }

test('真胡在遗物结算后翻四倍，平胡、单项和多项大胡保留各自的牌型倍率', () => {
  const small = fixture();
  const pure = fixture([0,1,2,0,1,2,3,4,5,6,7,8,4,4]);
  const stacked = fixture([0,0,0,1,1,1,2,2,2,3,3,3,4,4]);
  assert.equal(act(small, { type: 'hu' }).bird?.base, 200);
  assert.equal(act(pure, { type: 'hu' }).bird?.base, 800);
  assert.equal(act(stacked, { type: 'hu' }).bird?.base, 1600);

  // 平胡手中有六张将牌，铁将令的加分也应受海底和真胡加成。
  small.relics = ['铁将令', '海底捞月'];
  small.drawsLeft = 3;
  const scored = act(small, { type: 'hu' });
  assert.equal(scored.bird?.trueHuMultiplier, 4);
  assert.equal(scored.bird?.base, (50 + 6 * 30) * 3 * 4);
  assert.equal(scored.bird?.multiplier, 1);
});

test('扎鸟可直接收手，命中连乘，踩雷不能再翻且只清空本次得分', () => {
  const run = fixture();
  run.currentScore = 7;
  run.drawsLeft = 0;
  const first = act(run, { type: 'hu' });
  assert.equal(first.bird?.birds, 4);
  assert.equal(first.bird?.mines, 2);
  assert.equal(act(first, { type: 'stand' }).currentScore, 207);
  let hit = act(first, { type: 'hit' }, low);
  hit = act(hit, { type: 'hit' }, fixed);
  assert.equal(hit.bird?.multiplier, 4);
  assert.equal(hit.bird?.birds, 2);
  assert.ok(hit.bird?.history.every(c => typeof c === 'number' && is159(c)));
  const mine = act(hit, { type: 'hit' }, high);
  assert.equal(mine.bird?.end, 'mine');
  assert.equal(act(mine, { type: 'hit' }), mine);
  assert.equal(act(mine, { type: 'stand' }).currentScore, 7);
  hit = act(act(hit, { type: 'hit' }, low), { type: 'hit' }, low);
  assert.equal(hit.bird?.end, 'full');
  assert.equal(hit.bird?.multiplier, 16);
});

test('马克笔不能跨色、改出第五张同牌或污染母牌库', () => {
  const run = fixture([0,1,1,1,1,3,4,5,8,9,10,11,21,22]);
  const id = run.hand[0].id;
  assert.equal(act(run, { type: 'item', id, slot: 0, change: -1 }), run);
  assert.equal(act(run, { type: 'item', id, slot: 0, change: 1 }), run);
  assert.equal(act(run, { type: 'item', id: run.hand[8].id, slot: 0, change: 1 }), run);
  const next = act(run, { type: 'item', id: run.hand[5].id, slot: 0, change: -1 });
  assert.equal(next.hand[5].code, 2);
  assert.deepEqual(next.masterDeck, run.masterDeck);
  assert.equal(next.consumables.length, 2);
});

test('涂改液补成胡牌，拒绝第四张赖子，禁止普通胡按钮诈胡', () => {
  const run = fixture([0,1,2,3,4,5,9,10,11,21,22,23,4,26]);
  assert.equal(act(run, { type: 'hu' }), run);
  const wild = act(run, { type: 'item', id: run.hand[13].id, slot: 1 });
  assert.equal(analyzeHand(wild).shanten, -1);
  assert.ok(analyzeHand(wild).hu.canHu);
  wild.hand[0].isWild = wild.hand[1].isWild = true;
  wild.consumables = ['wild'];
  assert.equal(analyzeHand(wild).wilds, 3);
  assert.ok(analyzeHand(wild).hu.canHu);
  assert.equal(act(wild, { type: 'item', id: wild.hand[3].id, slot: 0 }), wild);
});

test('诈胡上下限、大红包逆转、金币下限、锁牌和每摸一次', () => {
  assert.equal(bluffChance(2, 1), 50);
  assert.equal(bluffChance(6, 0), 5);
  assert.equal(bluffChance(0, 1), 95);
  const run = fixture();
  const success = act(run, { type: 'bluff' }, low);
  assert.equal(success.gold, 25);
  assert.equal(success.bird?.trueHuMultiplier, 1);
  assert.equal(success.bird?.base, 200);
  const saved = act(run, { type: 'bluff' }, high);
  assert.equal(saved.gold, 10);
  assert.equal(saved.bird?.base, 200);
  assert.ok(!saved.consumables.includes('envelope'));
  run.consumables = [];
  run.gold = 7;
  const failed = act(run, { type: 'bluff' }, high);
  assert.equal(failed.gold, 2);
  assert.equal(failed.lockedIds.length, 1);
  assert.equal(act(failed, { type: 'discard', id: failed.lockedIds[0] }), failed);
  assert.equal(act(failed, { type: 'bluff' }, low), failed);
});

test('防弹背心只保护首雷，直通车、贪婪、多鸟效果可以叠加', () => {
  const run = fixture();
  run.targetScore = 800;
  run.relics = ['防弹背心', '小胡直通车', '贪婪翻倍', '多塞一只鸟'];
  const bird = act(run, { type: 'hu' }, low);
  assert.equal(bird.bird?.birds, 5);
  assert.equal(bird.bird?.mines, 2);
  assert.equal(bird.bird?.history.length, 1);
  assert.equal(bird.bird?.multiplier, 3);
  const saved = act(bird, { type: 'hit' }, high);
  assert.equal(saved.bird?.end, 'protected');
  assert.equal(saved.bird?.multiplier, 3);
  const next = act(saved, { type: 'stand' }, fixed);
  assert.equal(next.currentScore, 600);
  assert.equal(next.phase, 'draw');
  assert.ok(next.protectedOnce);
  next.hand = run.hand;
  next.phase = 'play';
  const mine = act(act(next, { type: 'hu' }), { type: 'hit' }, high);
  assert.equal(mine.bird?.end, 'mine');
  assert.equal(mine.bird?.multiplier, 0);
  const bluff = act(run, { type: 'bluff' }, low);
  assert.equal(bluff.bird?.multiplier, 1);
});

test('严打和惯犯先加减再限制概率，失败遗物替换扣款，红包优先逆转', () => {
  const run = fixture();
  run.boss = BOSSES[2]!;
  run.relics = ['老千惯犯', '死猪不怕开水烫'];
  assert.equal(previewChance(run, 1, 0), 55);
  assert.equal(previewChance(run, 5, 0), 5);
  const saved = act(run, { type: 'bluff' }, high);
  assert.equal(saved.drawsLeft, 15);
  assert.equal(saved.gold, 10);
  run.consumables = [];
  const failed = act(run, { type: 'bluff' }, high);
  assert.equal(failed.drawsLeft, 12);
  assert.equal(failed.gold, 20);
  assert.equal(failed.lockedIds.length, 1);
  run.drawsLeft = 2;
  assert.equal(act(run, { type: 'bluff' }, high).drawsLeft, 0);
});

test('铁将令先加分，海底和墨镜后乘算，重排遗物结果一致', () => {
  const run = fixture([0,1,2,3,4,5,9,10,11,21,22,23,7,26]);
  assert.equal(looseTiles(run.hand), 2);
  run.relics = ['海底捞月', '盲人裁判墨镜', '铁将令'];
  run.drawsLeft = 3;
  const expected = (200 + 30 * 5) * 3 * 1.5 ** 2;
  assert.equal(act(run, { type: 'bluff' }, low).bird?.base, expected);
  run.relics.reverse();
  assert.equal(act(run, { type: 'bluff' }, low).bird?.base, expected);
  run.hand[13].isWild = true;
  assert.equal(looseTiles(run.hand), 0);
});

test('墨镜从三张散牌起封顶三倍，海底和扎鸟仍可叠加', () => {
  const run = fixture([0,1,2,3,4,5,9,10,11,18,18,20,22,24]);
  assert.equal(looseTiles(run.hand), 3);
  run.relics = ['海底捞月', '盲人裁判墨镜'];
  run.drawsLeft = 3;
  const bluff = act(run, { type: 'bluff' }, low);
  assert.equal(bluff.bird?.base, 200 * 3 * 3);
  const hit = act(bluff, { type: 'hit' }, low);
  assert.equal(act(hit, { type: 'stand' }, fixed).currentScore, 3600);

  // 更多散牌、颠倒购买顺序且由红包逆转，仍按同一上限结算。
  const scattered = fixture([0,2,4,6,8,9,11,13,15,17,18,20,22,24]);
  assert.equal(looseTiles(scattered.hand), 14);
  scattered.relics = [...run.relics].reverse();
  scattered.drawsLeft = 3;
  assert.equal(act(scattered, { type: 'bluff' }, high).bird?.base, 1800);
});

test('连续缺一色最多重发五次，跨手累计不超限，换关复位', () => {
  const run = fixture();
  run.phase = 'shop';
  run.stage = 4;
  run.relics = ['躁郁洗牌机'];
  // 两门牌保证每次都能触发缺一色，检验最坏情况下也能退出。
  run.masterDeck = run.masterDeck.filter(t => t.code < 18);
  let next = act(run, { type: 'next' }, fixed);
  assert.equal(next.redeals, 5);
  assert.equal(next.currentScore, 6 * 30);
  assert.equal(next.hand.length, 13);
  next = act(next, { type: 'draw' });
  next = act(next, { type: 'bluff' }, low);
  assert.equal(next.bird?.base, 1200);
  const before = next.currentScore;
  next = act(next, { type: 'stand' }, fixed);
  assert.equal(next.redeals, 5);
  assert.ok(next.currentScore - before <= 1200 + 120);
  next.phase = 'shop';
  next.relics = [];
  assert.equal(act(next, { type: 'next' }, fixed).redeals, 0);
});

test('批发、压缩、指定删牌、母牌库跨关、商品库存和容量', () => {
  const shop = fixture();
  shop.phase = 'shop';
  shop.gold = 120;
  shop.relics = ['极简压缩', '批发货源'];
  openShop(shop, fixed);
  assert.equal(shop.freeDeletes, 2);
  assert.equal(shop.giftPending, true);
  assert.equal(shop.consumables.length, 3);
  assert.equal(act(shop, { type: 'buyItem', item: 'marker' }), shop);
  let next = act(shop, { type: 'dropItem', slot: 0 });
  assert.deepEqual(next.consumables, ['wild', 'envelope', 'wild']);
  next = act(next, { type: 'dropItem', slot: 0 });
  next = act(next, { type: 'buyItem', item: 'marker' });
  assert.equal(next.gold, 115);
  assert.equal(next.stock.includes('marker'), false);
  for (let i = 0; i < 4; i++) next = act(next, { type: 'removeTile', code: 9 });
  assert.equal(next.gold, 105);
  assert.equal(next.freeDeletes, 0);
  assert.equal(next.masterDeck.length, 104);
  assert.equal(act(next, { type: 'removeTile', code: 9 }), next);
  assert.equal(new Set(next.offers).size, 3);
  for (const relic of next.offers) {
    next = act(next, { type: 'buyRelic', relic });
    assert.equal(act(next, { type: 'buyRelic', relic }), next);
  }
  assert.equal(next.relics.length, 5);
  openShop(next, low);
  assert.equal(act(next, { type: 'buyRelic', relic: next.offers[0] }), next);
  next = act(next, { type: 'next' }, low);
  assert.equal(next.freeDeletes, 0);
  assert.ok([...next.hand, ...next.pile].every(t => t.code !== 9));
  assert.equal(shop.masterDeck.length, 108);
});

test('六关完整流转，第二、四、六关首领生效，最后一关直接通关', () => {
  let run = newRun(fixed);
  const targets = [300, 800, 2000, 2975, 6000, 9000];
  assert.equal((Object.keys(RELICS) as RelicId[]).length, 12);
  for (let stage = 1; stage <= 6; stage++) {
    assert.equal(run.stage, stage);
    assert.equal(run.targetScore, targets[stage - 1]);
    assert.equal(run.drawsLeft, stage === 4 ? 10 : 15);
    assert.equal(Boolean(run.boss), stage % 2 === 0);
    assert.equal(Boolean(run.upcomingBoss), stage % 2 === 1);
    assert.equal(run.protectedOnce, false);
    assert.equal(run.lockedIds.length, 0);
    while (run.phase === 'draw') {
      run = act(run, { type: 'draw' }, fixed);
      run = act(run, { type: 'bluff' }, low);
      assert.equal(run.bird?.mines, stage === 6 ? 3 : 2);
      assert.equal(run.bird?.birds, stage === 6 ? 3 : 4);
      assert.equal(run.bird?.factor, stage === 6 ? 3 : 2);
      while (run.bird && !run.bird.end) run = act(run, { type: 'hit' }, low);
      run = act(run, { type: 'stand' }, fixed);
    }
    assert.equal(run.phase, stage === 6 ? 'won' : 'shop');
    assert.ok(run.currentScore >= run.targetScore);
    if (stage !== 6) run = act(run, { type: 'next' }, fixed);
  }
});

test('改出第四张后跳过牌墙里的同码牌，手牌、弃牌与牌墙的实体编号守恒', () => {
  let run = fixture([0,1,1,1,3,4,5,8,9,10,11,21,22,23]);
  const id = run.hand[0].id;
  run = act(run, { type: 'item', id, slot: 0, change: 1 });
  run = act(run, { type: 'discard', id: run.hand[7].id });
  run.pile.push(...run.pile.splice(run.pile.findIndex(t => t.code === 1), 1));
  run = act(run, { type: 'draw' });
  assert.notEqual(run.hand[13].code, 1);
  assert.equal(run.hand.filter(t => t.code === 1).length, 4);
  assert.equal(run.pile.at(-1)?.code, 1);
  assert.equal(new Set([...run.pile, ...run.hand, ...run.discards].map(t => t.id)).size, 108);
});

test('同关重发保留实体锁，换关重置保护及锁定，母牌库不变', () => {
  const run = newRun(fixed);
  run.phase = 'play';
  run.hand.push(run.pile.pop()!);
  run.drawsLeft--;
  run.consumables = [];
  run.protectedOnce = true;
  const failed = act(run, { type: 'bluff' }, high);
  const locked = failed.lockedIds[0];
  const discarded = act(failed, { type: 'discard', id: failed.hand[0].id });
  const drawn = act(discarded, { type: 'draw' });
  const bluff = act(drawn, { type: 'bluff' }, low);
  const redeal = act(bluff, { type: 'stand' }, fixed);
  assert.ok([...redeal.pile, ...redeal.hand].find(t => t.id === locked)?.isLocked);
  assert.ok(redeal.masterDeck.every(t => !t.isLocked));
  redeal.phase = 'shop';
  const next = act(redeal, { type: 'next' }, fixed);
  assert.ok([...next.pile, ...next.hand].every(t => !t.isLocked));
  assert.equal(next.protectedOnce, false);
});

test('毒鸟与多鸟、贪婪、免费鸟同时触发，倍率不会二次覆盖', () => {
  const run = fixture();
  run.boss = BOSSES[6]!;
  run.relics = ['多塞一只鸟', '小胡直通车', '贪婪翻倍'];
  const bird = act(run, { type: 'hu' }, high);
  assert.equal(bird.bird?.birds, 4);
  assert.equal(bird.bird?.mines, 3);
  assert.equal(bird.bird?.multiplier, 3);
  assert.equal(act(bird, { type: 'hit' }, low).bird?.multiplier, 9);
});
