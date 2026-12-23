import assert from 'node:assert/strict';
import test from 'node:test';
import { HandDistance } from '../../shared/handDistance.ts';
import { countTiles, createShuffledDeck, evaluateHu } from '../../shared/mahjongRules.ts';
import type { Meld } from '../../shared/types.ts';
import { nextRandom } from '../engine/state.ts';
import { FastHand, countEffective } from './fastHand.ts';
import { buildSuitTable, verifySuitTable } from './suitTable.ts';

const table = buildSuitTable();

test('所有单门编码的距离与原动态规划一致，每种进张都正确', () => {
  assert.equal(verifySuitTable(table), 405350);
});

test('三门合并、特殊大胡、副露和每种进张逐项对照独立试摸', () => {
  const random = { rng: 31 };
  const rng = () => nextRandom(random);
  for (let i = 0; i < 5000; i++) {
    const melds: Meld[] = [];
    const deck = createShuffledDeck(rng);
    // 在真实牌库中取出 0～4 副牌，覆盖吃碰杠和全球人。
    for (let j = 0; j < i % 5; j++) {
      const tile = j * 6;
      const type = (i + j) % 3;
      const tiles = type === 0 ? [tile, tile + 1, tile + 2] : Array<number>(type === 1 ? 3 : 4).fill(tile);
      melds.push({ type: type === 0 ? 'chi' : type === 1 ? 'peng' : 'an_gang', tiles });
      for (const t of tiles) deck.splice(deck.indexOf(t), 1);
    }
    const hand = deck.splice(0, 13 - melds.length * 3);
    const counts = countTiles(hand);
    const known = countTiles([...hand, ...melds.flatMap(m => m.tiles), ...deck.slice(0, i % 32)]);
    const ref = new HandDistance(melds);
    const original = ref.evaluateDetailed(counts);
    const actual = new FastHand(table, melds).evaluate(counts);
    assert.equal(actual.shanten, original.shanten);
    assert.equal(actual.normal, original.normal);
    assert.equal(actual.big, original.big);
    let types = 0, total = 0;
    for (let t = 0; t < 27; t++) {
      if (counts[t] === 4) continue;
      counts[t]++;
      const after = ref.evaluateDetailed(counts);
      counts[t]--;
      const improves = after.shanten < original.shanten;
      assert.equal(!!(actual.mask & (1 << t)), improves, '样本 ' + i + ' 摸 ' + t);
      assert.equal(!!(actual.bigMask & (1 << t)), after.big < original.big, '大胡样本 ' + i + ' 摸 ' + t);
      if (known[t] >= 4) continue;
      if (original.shanten === 0) {
        assert.equal(improves, evaluateHu([...hand, t], melds, { isSelfDraw: true, kamoMode: false }).canHu);
      }
      if (improves) {
        types++;
        total += 4 - known[t];
      }
    }
    assert.deepEqual(countEffective(actual.mask, known), { total, types });
  }
});
