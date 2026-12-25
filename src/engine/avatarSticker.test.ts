import test from 'node:test';
import assert from 'node:assert/strict';
import { CAT_BREEDS, normalizeCatConfig } from '../shared/catBreeds';
import { isCatAvatar } from '../shared/avatar';
import { sculptHead } from './catFace';
import { avatarGeometry } from './avatarSticker';

test('每个品种的整张正脸都显示头像，后脑保留毛色，涂鸦坐标不变', () => {
  for (const breed of CAT_BREEDS) {
    const { geometry } = sculptHead(breed);
    const avatar = avatarGeometry(geometry);
    assert.deepEqual(avatar.attributes.uv.array, geometry.attributes.uv.array);
    assert.deepEqual(avatar.attributes.position.array, geometry.attributes.position.array);
    const index = avatar.getIndex()!;
    assert.equal(index.count, geometry.getIndex()!.count);
    const p = avatar.attributes.position;
    const uv = avatar.attributes.uv1;
    const [back, front] = avatar.groups;
    assert.equal(front.count, back.count);
    for (const group of avatar.groups) {
      for (let i = group.start; i < group.start + group.count; i++) {
        const j = index.getX(i);
        assert.ok(group.materialIndex === 1 ? p.getZ(j) >= -1e-6 : p.getZ(j) <= 1e-6, breed.id);
        assert.ok(uv.getX(j) >= 0 && uv.getX(j) <= 1);
        assert.ok(uv.getY(j) >= 0 && uv.getY(j) <= 1);
      }
    }
    avatar.dispose();
    geometry.dispose();
  }
});

test('猫咪配置保留小图，兼容老存档，拒绝外链、格式异常、超尺寸和超长头像', () => {
  // 只构造尺寸校验所需的 JPEG 段，实际图片解码由浏览器完成。
  const jpeg = (height: number, width = height) => 'data:image/jpeg;base64,' +
    Buffer.from([255, 216, 255, 192, 0, 11, 8, height >> 8, height & 255, width >> 8, width & 255, 1, 1, 17, 0, 255, 217]).toString('base64');
  const avatar = jpeg(96);
  for (const size of [256, 192, 144, 96]) {
    assert.equal(normalizeCatConfig({ avatar: jpeg(size) }).avatar, jpeg(size));
  }
  for (const value of [undefined, null, 1, '', 'https://example.invalid/avatar', 'data:image/svg+xml;base64,AA==',
    jpeg(255), jpeg(512), jpeg(256, 96), avatar.slice(0, -1), avatar + 'A'.repeat(8192)]) {
    assert.equal(isCatAvatar(value), false);
    assert.ok(!('avatar' in normalizeCatConfig({ avatar: value })));
  }
});
