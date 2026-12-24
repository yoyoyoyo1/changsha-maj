import assert from 'node:assert/strict';
import test from 'node:test';
import type { BufferGeometry } from 'three/webgpu';
import { CAT_BREEDS } from '../shared/catBreeds';
import { createEyes, sculptEar, sculptHead } from './catFace';

function checkMesh(geometry: BufferGeometry) {
  const count = geometry.getAttribute('position').count;
  assert.ok(count > 0);
  for (const [name, attr] of Object.entries(geometry.attributes)) {
    assert.equal(attr.count, count, name);
    assert.ok(attr.array.every(Number.isFinite), name);
  }
  if (geometry.index) assert.ok(geometry.index.array.every(i => i >= 0 && i < count));
}

for (const breed of CAT_BREEDS) {
  test(`${breed.id}：正面涂装居中，五官定位曲面与头部顶点吻合`, () => {
    const { geometry, surfaceZ } = sculptHead(breed);
    checkMesh(geometry);
    const { position: p, uv } = geometry.attributes;
    let foundCenter = false;
    for (let i = 0; i < p.count; i++) {
      const u = uv.getX(i), v = uv.getY(i);
      // 排除球面两极和侧面轮廓，那里正反面相接。
      if (u <= 0.25 || u >= 0.75 || v === 0 || v === 1) continue;
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
      assert.ok(z > 0 && Math.abs(z - surfaceZ(x, y)) < 1e-5);
      if (u === 0.5 && v === 0.5) foundCenter = Math.hypot(x, y) < 1e-6;
      if (u !== 0.5) assert.equal(Math.sign(x), Math.sign(u - 0.5));
      if (v !== 0.5) assert.equal(Math.sign(y), Math.sign(v - 0.5));
    }
    assert.ok(foundCenter);
  });

  test(`${breed.id}：两眼逐渐合拢、隐藏虹膜并恢复原始曲面`, () => {
    const head = sculptHead(breed);
    const { geometry, blink } = createEyes(head);
    const { position, uv, normal } = geometry.attributes;
    const original = [position, uv, normal].map(attr => attr.array.slice());
    const previous = [Infinity, Infinity];
    for (const amount of [0, 0.5, 1]) {
      blink(amount);
      checkMesh(geometry);
      const bounds = [-1, 1].map(() => ({ min: Infinity, max: -Infinity, iris: false }));
      for (let i = 0; i < position.count; i++) {
        const x = position.getX(i), y = position.getY(i);
        assert.ok(position.getZ(i) > head.surfaceZ(x, y));
        const eye = bounds[x < 0 ? 0 : 1];
        eye.min = Math.min(eye.min, y);
        eye.max = Math.max(eye.max, y);
        // 闭合后整只眼只采样眼线色，睁开时每只眼都应有虹膜纹理。
        eye.iris ||= uv.getX(i) !== uv.getX(0) || uv.getY(i) !== uv.getY(0);
      }
      bounds.forEach(({ min, max, iris }, side) => {
        assert.ok(max > min && max - min < previous[side]);
        assert.equal(iris, amount < 1);
        previous[side] = max - min;
      });
    }
    blink(0);
    assert.deepEqual([position.array, uv.array, normal.array], original);
  });

  test(`${breed.id}：左右耳镜像，耳背和耳廓外侧的法线均朝外`, () => {
    const { ears, innerEars } = breed.defaultColors;
    const left = sculptEar(breed, -1, ears, innerEars);
    const right = sculptEar(breed, 1, ears, innerEars);
    checkMesh(left);
    checkMesh(right);
    const { position: p, normal: n } = right.attributes;
    let front = 0, back = 0;
    for (let i = 0; i < p.count; i++) {
      if (p.getZ(i) > p.getZ(front)) front = i;
      if (p.getZ(i) < p.getZ(back)) back = i;
      for (const key of ['position', 'normal']) {
        const a = left.getAttribute(key), b = right.getAttribute(key);
        assert.ok(Math.abs(a.getX(i) + b.getX(i)) < 1e-6);
        assert.ok(Math.abs(a.getY(i) - b.getY(i)) < 1e-6);
        assert.ok(Math.abs(a.getZ(i) - b.getZ(i)) < 1e-6);
      }
    }
    assert.ok(n.getZ(front) > 0 && n.getZ(back) < 0);
  });
}
