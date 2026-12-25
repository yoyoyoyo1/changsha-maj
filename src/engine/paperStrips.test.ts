import assert from 'node:assert/strict';
import test from 'node:test';
import { CAT_BREEDS, normalizeCatConfig } from '../shared/catBreeds';
import { PAPER_STRIPS } from '../shared/paperStrips';
import { sculptHead } from './catFace';
import { paperGeometry } from './paperStrips';

test('所有猫的纸条都在脸面之外，额头纸条可跨过镜架', () => {
  assert.equal(PAPER_STRIPS.length, 16);
  for (const breed of CAT_BREEDS) {
    const head = sculptHead(breed);
    const frame = head.rz + 0.09;
    const strips = paperGeometry(head, () => frame);
    const p = strips.attributes.position;
    for (let i = 0; i < p.count; i++) {
      assert.ok(p.getZ(i) > head.surfaceZ(p.getX(i), p.getY(i)), breed.id);
      const strip = PAPER_STRIPS[Math.floor(i * PAPER_STRIPS.length / p.count)];
      if (strip[1] > 0 && Math.abs(p.getY(i)) < head.ry * 0.1) {
        assert.ok(p.getZ(i) > frame);
      }
    }
    strips.dispose();
    head.geometry.dispose();
  }
});

test('旧照片和对局纸条都不进入猫咪配置', () => {
  const config = normalizeCatConfig({ name: '团子', avatar: 'legacy', paperStripCount: 3 });
  assert.equal(config.name, '团子');
  assert.ok(!('avatar' in config) && !('paperStripCount' in config));
});
