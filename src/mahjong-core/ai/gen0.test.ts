import test from 'node:test';
import assert from 'node:assert/strict';
import { RuleAdapter, decodeAction } from '../engine/RuleAdapter.ts';
import { auditState } from '../engine/state.ts';
import { buildSuitTable } from '../lookup/suitTable.ts';
import { chooseGen0, knownTiles } from './gen0.ts';

const table = buildSuitTable();

test('本人副露、手牌、已打牌各计一次，对手暗杠牌码不可见', () => {
  const engine = new RuleAdapter(387, {}, table);
  engine.step({ seat: 0, type: 'pass' });
  engine.step({ seat: 0, type: 'an_gang', tile: 21 });
  assert.equal(knownTiles(engine.getPublicState(0))[21], 4);
  assert.equal(knownTiles(engine.getPublicState(1))[21], 0);
  const view = engine.getPublicState(0);
  view.hand = [3, 3, 7, 8];
  view.drawnTile = 6;
  view.players[0].melds = [{ type: 'peng', tiles: [2,2,2] }];
  view.players[1].discards = [3, 6, 6];
  const visible = knownTiles(view);
  assert.equal(visible[2], 3);
  assert.equal(visible[3], 3);
  assert.equal(visible[6], 3);
});

test('Gen 0 全阶段合法，快表动作掩码与实战判听逐步一致', () => {
  const fast = new RuleAdapter(0, {}, table);
  const reference = new RuleAdapter();
  for (let seed = 0; seed < 64; seed++) {
    const options = { kamoMode: !!(seed & 4), dealerSeat: seed % 4 };
    fast.reset(seed, options);
    reference.reset(seed, options);
    let steps = 0;
    while (!fast.isTerminal()) {
      assert.ok(++steps < 256);
      const seat = fast.getDecisionSeat();
      const view = fast.getPublicState(seat);
      assert.deepEqual(view.legal_action_mask, reference.getLegalActionMask(seat));
      const id = chooseGen0(view, table, (seed + seat) % 5);
      assert.equal(view.legal_action_mask[id], 1);
      fast.step(decodeAction(view, id));
      reference.stepById(id, seat);
    }
    auditState(fast.getOracleState());
    assert.deepEqual(fast.getResult(), reference.getResult());
  }
});
