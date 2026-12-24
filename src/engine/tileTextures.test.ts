import test from 'node:test';
import assert from 'node:assert/strict';
import { Vector3, type BufferGeometry } from 'three/webgpu';
import { createTileGeometry } from './tileTextures';

function sectionAt(mesh: BufferGeometry, z: number) {
  const pos = mesh.attributes.position;
  const points: [number, number][] = [];
  for (let i = 0; i < pos.count; i++) {
    if (Math.abs(pos.getZ(i) - z) < 1e-7) points.push([pos.getX(i), pos.getY(i)]);
  }
  assert.ok(points.length > 4);
  return points.sort(([x, y], [u, v]) => x - u || y - v);
}

test('牌身和背板共边，牌面贴合倒角，实体大小符合牌墙布局', () => {
  const { body, back, face } = createTileGeometry();
  body.computeBoundingBox();
  back.computeBoundingBox();
  const { min, max } = body.boundingBox!;
  assert.deepEqual(sectionAt(body, min.z), sectionAt(back, min.z));
  assert.deepEqual(sectionAt(body, max.z), sectionAt(face, 0));
  const bounds = body.boundingBox!.clone().union(back.boundingBox!);
  const size = bounds.getSize(new Vector3()).toArray().map(n => Number(n.toFixed(6)));
  assert.deepEqual(size, [0.136, 0.184, 0.092]);
});

test('翻面后网格朝向与法线一致，正反面都能显示完整纹理', () => {
  for (const [part, geometry] of Object.entries(createTileGeometry())) {
    const { position, normal, uv } = geometry.attributes;
    const index = geometry.index!;
    for (let i = 0; i < index.count; i += 3) {
      const [a, b, c] = [0, 1, 2].map(k => new Vector3().fromBufferAttribute(position, index.getX(i + k)));
      const cross = b.sub(a).cross(c.sub(a));
      assert.ok(cross.dot(new Vector3().fromBufferAttribute(normal, index.getX(i))) > 0);
    }
    if (part === 'body') continue;
    const sign = part === 'face' ? 1 : -1;
    const cap = sectionAt(geometry, part === 'face' ? 0 : -0.046);
    const width = Math.max(...cap.map(([x]) => x)) * 2;
    const height = Math.max(...cap.map(([, y]) => y)) * 2;
    for (let i = 0; i < position.count; i++) {
      if (normal.getZ(i) !== sign) continue;
      assert.ok(Math.abs(uv.getX(i) - 0.5 - sign * position.getX(i) / width) < 1e-6);
      assert.ok(Math.abs(uv.getY(i) - 0.5 - position.getY(i) / height) < 1e-6);
    }
  }
});
