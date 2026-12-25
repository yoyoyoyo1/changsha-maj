/// <reference types="node" />
import test from 'node:test';
import assert from 'node:assert/strict';
import { formatPolicyPreference } from './aiPreference';

test('保留动作偏好的百分比精度，区分高度集中的候选', () => {
  assert.equal(formatPolicyPreference(0.9986), '99.86%');
  assert.equal(formatPolicyPreference(0.0004), '0.04%');
  assert.equal(formatPolicyPreference(0.995), '99.5%');
  assert.equal(formatPolicyPreference(0.5), '50%');
});

test('兼容历史复盘中已舍入的端点和最小非零精度', () => {
  assert.equal(formatPolicyPreference(0), '<0.01%');
  assert.equal(formatPolicyPreference(0.0001), '0.01%');
  assert.equal(formatPolicyPreference(0.9999), '99.99%');
  assert.equal(formatPolicyPreference(1), '>99.99%');
});

test('非法数值不显示为极端偏好', () => {
  for (const prob of [NaN, Infinity, -0.1, 1.1]) {
    assert.equal(formatPolicyPreference(prob), '—');
  }
});
