import assert from 'node:assert/strict';
import test from 'node:test';
import {
  standoffGulpStarts,
  standoffPose,
  standoffYowlStarts,
  STANDOFF_HOLD,
  STANDOFF_TOTAL,
} from './catStandoff';

test('对峙：被冤枉的猫先困惑再进入对峙，双方保持 30 秒后慢慢恢复', () => {
  // 被砸的猫立即进入，被冤枉的猫先困惑
  assert.ok(standoffPose(0.8, 'accuser').k > 0.9);
  const early = standoffPose(0.6, 'accused');
  assert.ok(early.confused > 0.9 && early.k === 0);
  assert.ok(standoffPose(2, 'accused').k > 0.99);
  // 保持阶段姿态满强度，恢复阶段逐渐减弱，耳朵比身体晚放松
  for (const role of ['accuser', 'accused'] as const) {
    assert.equal(standoffPose(STANDOFF_HOLD - 0.01, role).k, 1);
    const recovering = standoffPose(STANDOFF_HOLD + 1.5, role);
    assert.ok(recovering.k > 0 && recovering.k < 1);
    assert.ok(recovering.ears > recovering.k);
    const end = standoffPose(STANDOFF_TOTAL, role);
    assert.equal(end.k, 0);
    assert.equal(end.ears, 0);
    assert.equal(end.mouth, 0);
  }
});

test('对峙：两只猫轮流嚎叫互不重叠，嚎叫与咽口水也不重叠', () => {
  const all = [...standoffYowlStarts('accuser'), ...standoffYowlStarts('accused')].sort((a, b) => a - b);
  for (let i = 1; i < all.length; i++) assert.ok(all[i] - all[i - 1] >= 1.3);
  for (const role of ['accuser', 'accused'] as const) {
    for (const g of standoffGulpStarts(role)) {
      for (const y of standoffYowlStarts(role)) assert.ok(g >= y + 1.3 || g + 0.45 <= y);
    }
    assert.ok(Math.max(...standoffYowlStarts(role)) + 1.3 <= STANDOFF_HOLD);
  }
  // 嚎叫时张嘴，“啊”比“呜”张得大
  const aa = standoffPose(1.3, 'accuser');
  const uu = standoffPose(1.9, 'accuser');
  assert.ok(aa.mouth > 0.6 && uu.mouth > 0.15 && uu.mouth < aa.mouth);
});
