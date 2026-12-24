import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CAT_BREEDS,
  DEFAULT_CAT_BREED,
  applyCoreColorChange,
  createDefaultCatConfig,
  createRandomAICat,
  createWhiteMoldConfig,
  getBreedSpec,
  isTabbyWhite,
  isValidCatBreed,
  normalizeCatConfig,
  resolveCatAppearance,
} from './catBreeds';
import type { CatConfig } from './types';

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

// 直接复现旧存档，避免用新版默认值构造迁移样本。
function legacyCalico(): CatConfig {
  return {
    breed: 'ragdoll', name: '三花掌柜', pattern: 'calico', blush: true, isWhiteMold: false,
    colors: {
      body: '#f6f4ee', belly: '#ffffff', ears: '#f4f1ea', innerEars: '#f0b6b2',
      limbs: '#f5f2ec', paws: '#ffffff', pads: '#f1a3ad', tail: '#f4f2ec',
      eyes: '#486d5c', outfitPrimary: '#2d7a72', outfitTrim: '#e6c877',
    },
    paintStrokes: [],
  };
}

test('狸花加白沿用原品种和花纹编号，默认金眼、白袜和明黄唐装', () => {
  const cat = createDefaultCatConfig('ragdoll', '小花');
  assert.equal(getBreedSpec(cat.breed).name, '狸花加白');
  assert.equal(cat.breed, 'ragdoll');
  assert.equal(cat.pattern, 'calico');
  assert.equal(isTabbyWhite(cat), true);
  assert.equal(cat.blush, false);
  assert.equal(cat.colors.eyes, '#dda12a');
  assert.equal(cat.colors.limbs, '#a99a88');
  assert.equal(cat.colors.paws, '#fffdf6');
  assert.equal(cat.colors.outfitPrimary, '#ffda32');
  assert.deepEqual(normalizeCatConfig(cat), cat);
});

test('其他品种的三花、其他花纹和白模均不启用狸花加白或迁移旧配色', () => {
  const old = legacyCalico();
  const excluded: CatConfig[] = [
    ...CAT_BREEDS.filter(({ id }) => id !== 'ragdoll').map(({ id }) => ({ ...old, breed: id })),
    { ...old, pattern: 'tabby' },
    { ...old, isWhiteMold: true },
    createWhiteMoldConfig('ragdoll', '白模'),
  ];
  for (const cat of excluded) {
    assert.equal(isTabbyWhite(cat), false);
    assert.deepEqual(resolveCatAppearance(cat), cat);
    assert.deepEqual(normalizeCatConfig(cat), cat);
  }
});

test('旧三花默认存档在房间和工坊中都升级为同名狸花加白', () => {
  const old = legacyCalico();
  const expected = createDefaultCatConfig('ragdoll', old.name);
  assert.deepEqual(resolveCatAppearance(old), expected);
  assert.deepEqual(normalizeCatConfig(old), expected);
});

test('升级保留自选眼色、衣色、滚边和三处涂鸦，归一化不修改输入且重复执行结果一致', () => {
  const old = legacyCalico();
  const custom = { eyes: '#5599bb', outfitPrimary: '#de7041', outfitTrim: '#501928' };
  Object.assign(old.colors, custom);
  old.paintStrokes = [
    { part: 'head', x: 0.24, y: 0.32, color: '#803123', radius: 0.03 },
    { part: 'body', x: 0.51, y: 0.7, color: '#347082', radius: 0.06 },
    { part: 'tail', x: 0.91, y: 0.4, color: '#c37c48', radius: 0.1 },
  ];
  const before = structuredClone(old);
  const expected = createDefaultCatConfig('ragdoll', old.name);
  Object.assign(expected.colors, custom);
  expected.paintStrokes = before.paintStrokes;
  const normalized = normalizeCatConfig(old);
  assert.deepEqual(old, before);
  assert.deepEqual(normalized, expected);
  assert.deepEqual(normalizeCatConfig(normalized), expected);
  assert.deepEqual(resolveCatAppearance(old), expected);
  assert.deepEqual(old, before);
});

test('旧三花只要有单独修改过的毛色就保留整套玩家配色', () => {
  const old = legacyCalico();
  old.colors.tail = '#50382b';
  const before = structuredClone(old);
  assert.deepEqual(normalizeCatConfig(old), before);
  assert.deepEqual(resolveCatAppearance(old), before);
});
