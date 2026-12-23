import assert from 'node:assert/strict';
import test from 'node:test';
import { RuleAdapter, type Action } from './RuleAdapter.ts';
import { auditState } from './state.ts';

/** 用固定动作顺序推进到终局，逐步核验实体牌、牌墙槽位与收支。 */
function finishRound(engine: RuleAdapter) {
  for (let n = 0; n < 256 && !engine.isTerminal(); n++) {
    const actions = engine.getLegalActions();
    assert.ok(actions.length);
    engine.step(actions.find(a => a.type === 'hu') ?? actions[0]);
    auditState(engine.getOracleState());
  }
  assert.ok(engine.isTerminal());
  return engine.getResult()!;
}

test('同种子重置保留规则、庄家和起分，终局拒绝所有动作', () => {
  const engine = new RuleAdapter(17, { dealerSeat: 2, kamoMode: false, birdCount: 6, scores: [130,80,90,100] });
  const initial = engine.getOracleState();
  const first = finishRound(engine);
  assert.deepEqual(engine.getLegalActions(), []);
  assert.throws(() => engine.step({ seat: 2, type: 'pass' }), /非法动作/);
  engine.reset(17);
  assert.equal(engine.getResult(), null);
  assert.deepEqual(engine.getOracleState(), initial);
  assert.deepEqual(finishRound(engine), first);
  first.scoreDeltas[0] = 987654;
  assert.notEqual(engine.getResult()!.scoreDeltas[0], first.scoreDeltas[0]);
});

test('局面克隆复制随机流，另一分支可独立放弃起手四喜且不会重复申报', () => {
  const engine = new RuleAdapter(387);
  const twin = engine.clone();
  const skip = engine.clone();
  assert.deepEqual(engine.getPublicState(0).myQishouTypes, ['大四喜']);
  assert.deepEqual(engine.getPublicState(1).myQishouTypes, []);
  const before = skip.getOracleState();
  engine.step({ seat: 0, type: 'qishou_hu' });
  assert.deepEqual(skip.getOracleState(), before);
  twin.step({ seat: 0, type: 'qishou_hu' });
  assert.deepEqual(twin.getOracleState(), engine.getOracleState());
  skip.step({ seat: 0, type: 'pass' });
  assert.equal(skip.getOracleState().qishouRecords.length, 0);
  assert.ok(!skip.getLegalActions().some(a => a.type === 'midway_sixi'));
  const record = engine.getOracleState().qishouRecords[0];
  assert.deepEqual(record.tiles, [21,21,21,21]);
  assert.deepEqual(finishRound(engine).bonusScoreDeltas, record.scoreDeltas);
});

test('暗杠只向本人公开牌码，其他视角和返回快照均与引擎隔离', () => {
  const engine = new RuleAdapter(387);
  engine.step({ seat: 0, type: 'pass' });
  engine.step({ seat: 0, type: 'an_gang', tile: 21 });
  const view = engine.getPublicState(1);
  assert.deepEqual(engine.getPublicState(0).players[0].melds[0].tiles, [21,21,21,21]);
  assert.equal(view.players[0].melds[0].tiles.length, 0);
  assert.ok(!('hand' in view.players[0]) && !('drawnTile' in view.players[0]));
  for (const key of ['wall', 'rng', 'qishouRecords', 'pendingReactions', 'submittedReactions']) {
    assert.ok(!(key in view));
  }

  // 偷换一张对手暗牌和一张未来牌，观察者能看到的数据应完全相同。
  const changed = engine.getOracleState();
  const hand = changed.seats[2].hand;
  const index = changed.wall.findIndex(t => t !== hand[0]);
  [hand[0], changed.wall[index]] = [changed.wall[index], hand[0]];
  assert.deepEqual(new RuleAdapter(changed).getPublicState(1), view);
  view.hand.length = 0;
  view.players[0].melds[0].tiles.push(12);
  assert.equal(engine.getPublicState(1).hand.length, 13);
  assert.deepEqual(engine.getPublicState(1).players[0].melds[0].tiles, []);
});

test('无效种子、配置和损坏的快照均被拒绝', () => {
  assert.throws(() => new RuleAdapter(-1), RangeError);
  assert.throws(() => new RuleAdapter(2 ** 32), RangeError);
  assert.throws(() => new RuleAdapter(0, { dealerSeat: 4 }), RangeError);
  const state = new RuleAdapter(0).getOracleState();
  state.wallSlots[1] = state.wallSlots[0];
  assert.throws(() => new RuleAdapter(state), /不守恒/);
  const unbalanced = new RuleAdapter(1).getOracleState();
  unbalanced.seats[0].score += 10;
  assert.throws(() => new RuleAdapter(unbalanced), /不守恒/);
});

test('越权出牌、非法杠和不存在的牌都不能改变局面', () => {
  const engine = new RuleAdapter(0);
  const before = engine.getOracleState();
  const actions: Action[] = [
    { seat: 0, type: 'discard', tile: 27 }, { seat: 1, type: 'discard', tile: 1 },
    { seat: 0, type: 'kai_shai', tile: 0 }, { seat: 0, type: 'hu' }, { seat: 0, type: 'pass' },
    { seat: 0, type: 'chi', chiPair: [1,2] },
  ];
  for (const action of actions) {
    assert.throws(() => engine.step(action), /非法动作/);
    assert.deepEqual(engine.getOracleState(), before);
  }
});

test('动作空间 v1 编号稳定，非行动座位和终局没有可采样的动作', () => {
  const engine = new RuleAdapter(387);
  const space = engine.getActionSpace();
  assert.equal(space.action_space_version, 1);
  assert.deepEqual(space.legalActionIds, [169, 168]);
  assert.deepEqual(engine.getLegalActionMask(1), new Uint8Array(171));
  const before = engine.getOracleState();
  for (const id of [-1, 0.1, 0, 167, 170, 171, NaN]) {
    assert.throws(() => engine.stepById(id, 0), /掩码/);
  }
  assert.throws(() => engine.stepById(169, 1), /掩码/);
  assert.deepEqual(engine.getOracleState(), before);

  // 修改对外掩码不能伪造合法操作。
  space.legal_action_mask[167] = 1;
  assert.throws(() => engine.stepById(167), /掩码/);
  engine.stepById(169);
  assert.throws(() => engine.stepById(169), /掩码/);
  finishRound(engine);
  assert.deepEqual(engine.getLegalActionMask(), new Uint8Array(171));
  assert.throws(() => engine.stepById(168), /掩码/);
});
