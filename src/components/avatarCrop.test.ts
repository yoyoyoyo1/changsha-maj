import assert from 'node:assert/strict';
import test from 'node:test';
import { centerCrop, MAX_ZOOM, transformCrop } from './avatarCrop';

const portrait = { naturalWidth: 800, naturalHeight: 1000 };
const landscape = { naturalWidth: 1000, naturalHeight: 800 };

test('按原图短边居中，默认取景可移动到长边的两端', () => {
  for (const photo of [portrait, landscape]) {
    const initial = centerCrop(photo);
    assert.equal(initial.side, 800);
    assert.equal(initial.x + initial.side / 2, photo.naturalWidth / 2);
    assert.equal(initial.y + initial.side / 2, photo.naturalHeight / 2);
    const a = { x: 0, y: 0 }, b = { x: 2, y: 2 };
    assert.deepEqual(transformCrop(photo, initial, 1, a, b), { x: 0, y: 0, side: 800 });
    assert.deepEqual(transformCrop(photo, initial, 1, b, a), {
      x: photo.naturalWidth - 800, y: photo.naturalHeight - 800, side: 800,
    });
  }
});

test('滑杆居中缩放，拖图方向与手势一致，双指移动时跟随缩放中心', () => {
  const start = centerCrop(portrait);
  const zoomed = transformCrop(portrait, start, 2);
  assert.deepEqual(zoomed, { x: 200, y: 300, side: 400 });
  const a = { x: 0.25, y: 0.5 }, b = { x: 0.5, y: 0.75 };
  assert.deepEqual(transformCrop(portrait, zoomed, 1, a, b), { x: 100, y: 200, side: 400 });
  const pinch = transformCrop(portrait, zoomed, 2, a, b);
  assert.equal(pinch.x + b.x * pinch.side, zoomed.x + a.x * zoomed.side);
  assert.equal(pinch.y + b.y * pinch.side, zoomed.y + a.y * zoomed.side);
  assert.deepEqual(transformCrop(portrait, pinch, 0.5, b, a), zoomed);
});

test('极限缩放和越界拖动不会露出空白', () => {
  const max = transformCrop(landscape, centerCrop(landscape), 100);
  assert.equal(max.side, 800 / MAX_ZOOM);
  const corner = transformCrop(landscape, max, 1, { x: 0, y: 0 }, { x: 50, y: -50 });
  assert.equal(corner.x, 0);
  assert.equal(corner.y + corner.side, landscape.naturalHeight);
  const min = transformCrop(landscape, corner, 0.001);
  assert.equal(min.side, 800);
  assert.equal(min.y, 0);
});
