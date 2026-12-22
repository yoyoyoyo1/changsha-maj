import type { CatBreedId, CatColorPalette, CatConfig, CatPaintStroke, CatPattern } from './types.ts';

export type CoreColorKey = 'body' | 'accent' | 'eyes' | 'outfitPrimary';

export interface CatBreedSpec {
  id: CatBreedId;
  name: string;
  subtitle: string;
  description: string;
  defaultPattern: CatPattern;
  defaultBlush: boolean;
  defaultColors: CatColorPalette;
  // Procedural 3D silhouette morphology ratios
  morphology: {
    headScale: [number, number, number];
    bodyScale: [number, number, number];
    earHeight: number;
    earWidth: number;
    earTuft: boolean; // Ragdoll delicate ear tips
    earFlare: number; // Sphynx wide-set radar ears
    neckFluff: number; // 0..1 Ragdoll fluffy ruff
    tailLength: number;
    tailThickness: number;
    limbThickness: number;
    hairless: boolean;
  };
}

export const DEFAULT_CAT_BREED: CatBreedId = 'orange';

export const CAT_BREEDS: CatBreedSpec[] = [
  {
    id: 'orange',
    name: '橘猫',
    subtitle: '圆脸胖墩 · 十橘九胖',
    description: '圆润饱满的茶馆大当家身材，橘白相间条纹，喜气洋洋。',
    defaultPattern: 'tabby',
    defaultBlush: true,
    defaultColors: {
      body: '#e59442',
      belly: '#faf1e1',
      ears: '#d87d2e',
      innerEars: '#f3b0a6',
      limbs: '#e59442',
      paws: '#fbf5ea',
      pads: '#f29ea3',
      tail: '#d67c2c',
      eyes: '#c87a1d',
      outfitPrimary: '#9e2622',
      outfitTrim: '#d8b05c',
    },
    morphology: {
      headScale: [1.12, 1.04, 1.06],
      bodyScale: [1.18, 1.04, 1.15],
      earHeight: 0.25,
      earWidth: 0.19,
      earTuft: false,
      earFlare: 0.15,
      neckFluff: 0.25,
      tailLength: 0.85,
      tailThickness: 0.12,
      limbThickness: 1.12,
      hairless: false,
    },
  },
  {
    id: 'siamese',
    name: '暹罗猫',
    subtitle: '尖耳修长 · 挖煤贵族',
    description: '线条修长优雅，重点色面罩与深邃蓝宝石眼眸，精于算牌。',
    defaultPattern: 'point',
    defaultBlush: false,
    defaultColors: {
      body: '#ebe0cc',
      belly: '#f5ede0',
      ears: '#3a2c26',
      innerEars: '#8b7068',
      limbs: '#4a3830',
      paws: '#332520',
      pads: '#5b4540',
      tail: '#352722',
      eyes: '#3a8ad9',
      outfitPrimary: '#253d63',
      outfitTrim: '#d9b96f',
    },
    morphology: {
      headScale: [0.9, 1.02, 1.08],
      bodyScale: [0.86, 1.08, 0.88],
      earHeight: 0.34,
      earWidth: 0.21,
      earTuft: false,
      earFlare: 0.32,
      neckFluff: 0,
      tailLength: 1.05,
      tailThickness: 0.075,
      limbThickness: 0.84,
      hairless: false,
    },
  },
  {
    id: 'ragdoll',
    name: '布偶猫',
    subtitle: '蓬松围脖 · 仙气大尾',
    description: '拥有华丽长毛颈围与大羽毛尾巴，温润贵气但打起架绝不手软。',
    defaultPattern: 'point',
    defaultBlush: true,
    defaultColors: {
      body: '#f6f2eb',
      belly: '#ffffff',
      ears: '#7f6d60',
      innerEars: '#e5bab6',
      limbs: '#efe9df',
      paws: '#ffffff',
      pads: '#f2a5b0',
      tail: '#867365',
      eyes: '#4fa3e8',
      outfitPrimary: '#5e3554',
      outfitTrim: '#e5c67a',
    },
    morphology: {
      headScale: [1.06, 1.02, 1.02],
      bodyScale: [1.08, 1.04, 1.08],
      earHeight: 0.26,
      earWidth: 0.19,
      earTuft: true,
      earFlare: 0.18,
      neckFluff: 0.92,
      tailLength: 1.05,
      tailThickness: 0.17,
      limbThickness: 1.06,
      hairless: false,
    },
  },
  {
    id: 'american_shorthair',
    name: '美短虎斑',
    subtitle: '健美体态 · 银黑虎纹',
    description: '标准匀称运动身材，银灰底色搭俊朗虎斑，反应敏捷擅长格挡。',
    defaultPattern: 'tabby',
    defaultBlush: false,
    defaultColors: {
      body: '#b9bec2',
      belly: '#e7e9eb',
      ears: '#8e9499',
      innerEars: '#e0aeb0',
      limbs: '#b2b8bc',
      paws: '#e6e8ea',
      pads: '#705e64',
      tail: '#878d92',
      eyes: '#68a347',
      outfitPrimary: '#284a3c',
      outfitTrim: '#d8b664',
    },
    morphology: {
      headScale: [1.03, 1.0, 1.0],
      bodyScale: [1.02, 1.02, 1.0],
      earHeight: 0.25,
      earWidth: 0.18,
      earTuft: false,
      earFlare: 0.16,
      neckFluff: 0.15,
      tailLength: 0.9,
      tailThickness: 0.105,
      limbThickness: 1.02,
      hairless: false,
    },
  },
  {
    id: 'sphynx',
    name: '斯芬克斯无毛猫',
    subtitle: '大招风耳 · 丝滑霸总',
    description: '极具辨识度的超大招风耳与纤细光滑身段，茶馆最潮玩家。',
    defaultPattern: 'solid',
    defaultBlush: false,
    defaultColors: {
      body: '#dfb8a8',
      belly: '#e9c9bb',
      ears: '#cf9e8e',
      innerEars: '#c98982',
      limbs: '#d9ae9d',
      paws: '#d6a897',
      pads: '#b87b75',
      tail: '#cfa08e',
      eyes: '#5ca998',
      outfitPrimary: '#36264d',
      outfitTrim: '#e5c16a',
    },
    morphology: {
      headScale: [0.92, 1.04, 1.06],
      bodyScale: [0.82, 1.05, 0.84],
      earHeight: 0.42,
      earWidth: 0.27,
      earTuft: false,
      earFlare: 0.56,
      neckFluff: 0,
      tailLength: 1.02,
      tailThickness: 0.06,
      limbThickness: 0.8,
      hairless: true,
    },
  },
];

export const BREED_MAP: Record<CatBreedId, CatBreedSpec> = Object.fromEntries(
  CAT_BREEDS.map((b) => [b.id, b]),
) as Record<CatBreedId, CatBreedSpec>;

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;
const VALID_PATTERNS = new Set<CatPattern>(['solid', 'tabby', 'calico', 'cow', 'point', 'tuxedo']);

export function isValidCatBreed(breed: unknown): breed is CatBreedId {
  return typeof breed === 'string' && Object.prototype.hasOwnProperty.call(BREED_MAP, breed);
}

export function resolveCatBreedId(breed: unknown): CatBreedId {
  return isValidCatBreed(breed) ? breed : DEFAULT_CAT_BREED;
}

export function getBreedSpec(breed: unknown): CatBreedSpec {
  return BREED_MAP[resolveCatBreedId(breed)];
}

function parseHexRgb(hex: string): [number, number, number] {
  const clean = HEX_COLOR_RE.test(hex) ? hex.slice(1) : 'd89048';
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (n: number) => Math.max(0, Math.min(255, Math.round(n)));
  return `#${[clamp(r), clamp(g), clamp(b)].map((c) => c.toString(16).padStart(2, '0')).join('')}`;
}

function mixHex(hexA: string, hexB: string, t: number): string {
  const [r1, g1, b1] = parseHexRgb(hexA);
  const [r2, g2, b2] = parseHexRgb(hexB);
  const k = Math.max(0, Math.min(1, t));
  return rgbToHex(r1 + (r2 - r1) * k, g1 + (g2 - g1) * k, b1 + (b2 - b1) * k);
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = parseHexRgb(hex);
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

function deriveDetailColors(
  body: string,
  accent: string,
  outfitPrimary: string,
  spec: CatBreedSpec,
): Pick<CatColorPalette, 'innerEars' | 'paws' | 'pads' | 'outfitTrim'> {
  const coatLum = relativeLuminance(body) * 0.65 + relativeLuminance(accent) * 0.35;
  const isDarkCoat = coatLum < 0.32;

  const innerEars = isDarkCoat
    ? mixHex(accent, '#9d7c79', 0.52)
    : spec.morphology.hairless
      ? mixHex(body, '#c6827c', 0.45)
      : mixHex(spec.defaultColors.innerEars, '#f2b2ac', 0.35);

  const pads = isDarkCoat
    ? mixHex(accent, '#73585b', 0.5)
    : spec.morphology.hairless
      ? mixHex(body, '#b0726c', 0.55)
      : mixHex(spec.defaultColors.pads, '#f09fa8', 0.3);

  const paws = spec.morphology.hairless
    ? mixHex(accent, body, 0.35)
    : isDarkCoat
      ? mixHex(accent, '#dcd4c8', 0.18)
      : mixHex(accent, '#fcf7ef', 0.32);

  // Choose Tang-suit trim gold or antique crimson-bronze so buttons & collar always contrast cleanly
  const [or, og, ob] = parseHexRgb(outfitPrimary);
  const outfitLum = relativeLuminance(outfitPrimary);
  const isGoldenFabric = outfitLum > 0.62 && or > 185 && og > 150 && ob < 130;
  const outfitTrim = isGoldenFabric
    ? '#8c2c22'
    : outfitLum > 0.72
      ? '#b38332'
      : spec.defaultColors.outfitTrim;

  return { innerEars, paws, pads, outfitTrim };
}

/**
 * Update one of the 4 streamlined Workshop core colors and automatically derive harmonious
 * secondary details (belly/ears/limbs/tail linkage + inner ears, paws, pads, Tang trim).
 */
export function applyCoreColorChange(
  current: CatColorPalette,
  breed: CatBreedId,
  key: CoreColorKey,
  value: string,
): CatColorPalette {
  const safeVal = HEX_COLOR_RE.test(value) ? value : current.body;
  const spec = getBreedSpec(breed);
  const next: CatColorPalette = { ...current };

  if (key === 'body') {
    next.body = safeVal;
    const derived = deriveDetailColors(next.body, next.belly, next.outfitPrimary, spec);
    next.innerEars = derived.innerEars;
    next.pads = derived.pads;
    next.paws = derived.paws;
  } else if (key === 'accent') {
    next.belly = safeVal;
    next.limbs = safeVal;
    next.ears = mixHex(safeVal, '#241812', 0.1);
    next.tail = mixHex(safeVal, '#241812', 0.08);
    const derived = deriveDetailColors(next.body, safeVal, next.outfitPrimary, spec);
    next.innerEars = derived.innerEars;
    next.pads = derived.pads;
    next.paws = derived.paws;
  } else if (key === 'eyes') {
    next.eyes = safeVal;
  } else if (key === 'outfitPrimary') {
    next.outfitPrimary = safeVal;
    const derived = deriveDetailColors(next.body, next.belly, safeVal, spec);
    next.outfitTrim = derived.outfitTrim;
  }

  return next;
}

export function createDefaultCatConfig(breed: CatBreedId = DEFAULT_CAT_BREED, name = '岳麓橘座'): CatConfig {
  const spec = getBreedSpec(breed);
  return {
    name,
    breed: spec.id,
    pattern: spec.defaultPattern,
    blush: spec.defaultBlush,
    isWhiteMold: false,
    colors: { ...spec.defaultColors },
    paintStrokes: [],
  };
}

export function createWhiteMoldConfig(breed: CatBreedId, name: string): CatConfig {
  const spec = getBreedSpec(breed);
  return {
    name,
    breed: spec.id,
    pattern: 'solid',
    blush: false,
    isWhiteMold: true,
    colors: {
      body: '#eceae4',
      belly: '#f4f2ec',
      ears: '#e8e5de',
      innerEars: '#dedad2',
      limbs: '#eae7e0',
      paws: '#f1efe9',
      pads: '#d8d3c9',
      tail: '#e9e6df',
      eyes: '#484540',
      outfitPrimary: '#ddd8ce',
      outfitTrim: '#c5beb2',
    },
    paintStrokes: [],
  };
}

/**
 * Safely normalize any persisted/cached CatConfig.
 * Automatically falls back removed legacy breeds (calico, bombay, british_blue, scottish_fold, maine_coon)
 * to DEFAULT_CAT_BREED ('orange') without throwing or breaking rendering.
 */
export function normalizeCatConfig(input: unknown, fallbackName = '岳麓橘座'): CatConfig {
  const obj = (input && typeof input === 'object' ? input : {}) as Partial<CatConfig>;
  const breedValid = isValidCatBreed(obj.breed);
  const breed: CatBreedId = breedValid ? (obj.breed as CatBreedId) : DEFAULT_CAT_BREED;
  const def = createDefaultCatConfig(breed, fallbackName);

  const rawName = typeof obj.name === 'string' ? obj.name.trim() : '';
  const name = (rawName || fallbackName).slice(0, 14);
  const pattern: CatPattern =
    typeof obj.pattern === 'string' && VALID_PATTERNS.has(obj.pattern as CatPattern)
      ? (obj.pattern as CatPattern)
      : def.pattern;

  const rawColors = (obj.colors && typeof obj.colors === 'object' ? obj.colors : {}) as Partial<
    CatColorPalette
  >;
  const pickHex = (val: unknown, fallback: string) =>
    typeof val === 'string' && HEX_COLOR_RE.test(val) ? val : fallback;

  const rawStrokes = Array.isArray(obj.paintStrokes) ? obj.paintStrokes.slice(0, 220) : [];
  const paintStrokes: CatPaintStroke[] = [];
  for (const s of rawStrokes) {
    if (!s || typeof s !== 'object') continue;
    const x = Number((s as CatPaintStroke).x);
    const y = Number((s as CatPaintStroke).y);
    const radius = Number((s as CatPaintStroke).radius);
    const part = (s as CatPaintStroke).part;
    if (
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      Number.isFinite(radius) &&
      x >= 0 &&
      x <= 1 &&
      y >= 0 &&
      y <= 1 &&
      (part === 'head' || part === 'body' || part === 'tail')
    ) {
      paintStrokes.push({
        x,
        y,
        color: pickHex((s as CatPaintStroke).color, '#333333'),
        radius: Math.max(0.01, Math.min(0.16, radius)),
        part,
      });
    }
  }

  return {
    name,
    breed,
    pattern,
    blush: typeof obj.blush === 'boolean' ? obj.blush : def.blush,
    isWhiteMold: Boolean(obj.isWhiteMold),
    colors: {
      body: pickHex(rawColors.body, def.colors.body),
      belly: pickHex(rawColors.belly, def.colors.belly),
      ears: pickHex(rawColors.ears, def.colors.ears),
      innerEars: pickHex(rawColors.innerEars, def.colors.innerEars),
      limbs: pickHex(rawColors.limbs, def.colors.limbs),
      paws: pickHex(rawColors.paws, def.colors.paws),
      pads: pickHex(rawColors.pads, def.colors.pads),
      tail: pickHex(rawColors.tail, def.colors.tail),
      eyes: pickHex(rawColors.eyes, def.colors.eyes),
      outfitPrimary: pickHex(rawColors.outfitPrimary, def.colors.outfitPrimary),
      outfitTrim: pickHex(rawColors.outfitTrim, def.colors.outfitTrim),
    },
    paintStrokes,
  };
}

const AI_CAT_NAMES: Record<CatBreedId, string[]> = {
  orange: ['橘座阿胖', '坡子街大橘', '橘老板'],
  siamese: ['煤球公子', '暹罗墨墨', '岳麓挖煤'],
  ragdoll: ['布偶仙女', '云朵茶客', '绒球小主'],
  american_shorthair: ['银渐虎子', '虎斑阿虎', '潇湘虎将'],
  sphynx: ['光头潮猫', '招风霸总', '无毛大圣'],
};

export function createRandomAICat(excludeBreeds: CatBreedId[] = []): CatConfig {
  const pool = CAT_BREEDS.filter((b) => !excludeBreeds.includes(b.id));
  const list = pool.length > 0 ? pool : CAT_BREEDS;
  const spec = list[Math.floor(Math.random() * list.length)];
  const names = AI_CAT_NAMES[spec.id];
  const name = names[Math.floor(Math.random() * names.length)];
  return createDefaultCatConfig(spec.id, name);
}
