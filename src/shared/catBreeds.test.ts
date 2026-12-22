import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CAT_BREEDS,
  DEFAULT_CAT_BREED,
  applyCoreColorChange,
  createDefaultCatConfig,
  createRandomAICat,
  isValidCatBreed,
  normalizeCatConfig,
} from './catBreeds';

test('CAT_BREEDS contains strictly the 5 retained breeds in exact order', () => {
  assert.deepEqual(
    CAT_BREEDS.map((b) => b.id),
    ['orange', 'siamese', 'ragdoll', 'american_shorthair', 'sphynx'],
  );

  for (const removed of ['calico', 'bombay', 'british_blue', 'scottish_fold', 'maine_coon']) {
    assert.equal(isValidCatBreed(removed), false);
  }
});

test('normalizeCatConfig falls back removed legacy breeds to default breed without throwing', () => {
  for (const legacyBreed of ['calico', 'bombay', 'british_blue', 'scottish_fold', 'maine_coon', 'unknown_cat']) {
    const normalized = normalizeCatConfig({
      name: '茶馆老客',
      breed: legacyBreed,
      pattern: 'tabby',
      blush: true,
      colors: {
        body: '#112233',
      },
      paintStrokes: [{ x: 0.5, y: 0.5, color: '#ff0000', radius: 0.05, part: 'head' }],
    });
    assert.equal(normalized.breed, DEFAULT_CAT_BREED);
    assert.equal(normalized.name, '茶馆老客');
    assert.equal(normalized.colors.body, '#112233');
    assert.equal(normalized.paintStrokes.length, 1);
    assert.match(normalized.colors.outfitTrim, /^#[0-9a-fA-F]{6}$/);
  }
});

test('applyCoreColorChange links accent to belly/limbs/ears/tail and auto-derives paws, innerEars, pads, and outfitTrim', () => {
  const base = createDefaultCatConfig('orange', '测试橘座');

  const accentUpdated = applyCoreColorChange(base.colors, 'orange', 'accent', '#3a6688');
  assert.equal(accentUpdated.belly, '#3a6688');
  assert.equal(accentUpdated.limbs, '#3a6688');
  assert.notEqual(accentUpdated.ears, base.colors.ears);
  assert.notEqual(accentUpdated.tail, base.colors.tail);
  assert.match(accentUpdated.paws, /^#[0-9a-fA-F]{6}$/);
  assert.match(accentUpdated.innerEars, /^#[0-9a-fA-F]{6}$/);
  assert.match(accentUpdated.pads, /^#[0-9a-fA-F]{6}$/);

  const eyeUpdated = applyCoreColorChange(base.colors, 'orange', 'eyes', '#22aa88');
  assert.equal(eyeUpdated.eyes, '#22aa88');

  const goldOutfit = applyCoreColorChange(base.colors, 'orange', 'outfitPrimary', '#f2cf5b');
  assert.equal(goldOutfit.outfitPrimary, '#f2cf5b');
  assert.equal(goldOutfit.outfitTrim, '#8c2c22');

  const darkOutfit = applyCoreColorChange(base.colors, 'orange', 'outfitPrimary', '#1d2d44');
  assert.equal(darkOutfit.outfitPrimary, '#1d2d44');
  assert.equal(darkOutfit.outfitTrim, base.colors.outfitTrim);
});

test('createRandomAICat only generates breeds from the 5 retained breeds', () => {
  for (let i = 0; i < 40; i++) {
    const ai = createRandomAICat(['orange']);
    assert.equal(isValidCatBreed(ai.breed), true);
    assert.notEqual(ai.breed, 'orange');
  }
});
