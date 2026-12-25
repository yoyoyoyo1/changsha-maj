import { isCatAvatar } from './avatar.ts';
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
  /** 是否默认佩戴细金丝圆框眼镜（暹罗款标志造型） */
  hasGlasses?: boolean;
  /** 独立领口撞色（如黑礼服猫米白唐装配朱红立领） */
  collarColor?: string;
  /** 3D 轮廓比例参数 */
  morphology: {
    headScale: [number, number, number];
    bodyScale: [number, number, number];
    earHeight: number;
    earWidth: number;
    earTuft: boolean;
    earFlare: number;
    neckFluff: number;
    tailLength: number;
    tailThickness: number;
    limbThickness: number;
    hairless: boolean;
  };
}

export const DEFAULT_CAT_BREED: CatBreedId = 'orange';

/**
 * 保留既有 5 大品种 ID（兼容云端存档），第 6 位缅因为新增（Firestore 规则已同步放行），
 * 前四位按参考图打造四只茶馆招牌猫咪：
 * 1. orange：大橘猫（朱红铜钱团纹唐装）
 * 2. ragdoll：狸花加白（金眼、白鼻梁、明黄铜钱唐装）
 * 3. siamese：暹罗茶客（暖奶重点色 + 贴面金丝圆框眼镜 + 紫罗兰唐装）
 * 4. american_shorthair：黑礼服猫（炭黑配白嘴套与白胡须 + 米白唐装朱红领）
 * 5. sphynx：斯芬克斯无毛猫（招风大耳 + 靛青锦缎唐装）
 * 6. maine_coon：缅因猫（棕虎斑大体型 + 猞猁耳簇 + 狮子鬃领 + 墨绿唐装）
 */
export const CAT_BREEDS: CatBreedSpec[] = [
  {
    id: 'orange',
    name: '橘猫',
    subtitle: '暖金圆脸 · 朱红唐装',
    description: '茶馆圆润大橘，暖金虎斑短毛配大红铜钱团纹唐装与鎏金盘扣，喜气十足。',
    defaultPattern: 'tabby',
    defaultBlush: true,
    defaultColors: {
      body: '#f0a64c',
      belly: '#faf0de',
      ears: '#e08b32',
      innerEars: '#f4b7ae',
      limbs: '#f0a64c',
      paws: '#fcf8f0',
      pads: '#f0a1a7',
      tail: '#e8963d',
      // 真实橘猫多为琥珀/铜色眼，深棕眼配黑瞳远看像鼠类
      eyes: '#c4842c',
      outfitPrimary: '#c6362b',
      outfitTrim: '#e4c269',
    },
    morphology: {
      headScale: [1.06, 1.0, 1.0],
      bodyScale: [1.08, 1.0, 1.06],
      earHeight: 0.24,
      earWidth: 0.175,
      earTuft: false,
      earFlare: 0.16,
      neckFluff: 0,
      tailLength: 0.88,
      tailThickness: 0.068,
      limbThickness: 1.0,
      hairless: false,
    },
  },
  {
    id: 'siamese',
    name: '暹罗猫',
    subtitle: '文雅金丝镜 · 紫缎唐装',
    description: '暖奶底色搭柔和巧克力重点面罩，架一副贴面圆框金丝眼镜，紫罗兰唐装尽显算牌气度。',
    defaultPattern: 'point',
    defaultBlush: false,
    hasGlasses: true,
    defaultColors: {
      body: '#efe6d8',
      belly: '#f7f1e6',
      ears: '#46352d',
      innerEars: '#8b7168',
      limbs: '#59453b',
      paws: '#4b3830',
      pads: '#674e47',
      tail: '#45342c',
      eyes: '#3c7ec2',
      outfitPrimary: '#6d3b66',
      outfitTrim: '#e0be6d',
    },
    morphology: {
      headScale: [0.98, 0.98, 1.0],
      bodyScale: [0.96, 1.02, 0.96],
      earHeight: 0.27,
      earWidth: 0.18,
      earTuft: false,
      earFlare: 0.22,
      neckFluff: 0,
      tailLength: 0.96,
      tailThickness: 0.06,
      limbThickness: 0.92,
      hairless: false,
    },
  },
  {
    id: 'ragdoll',
    name: '狸花加白',
    subtitle: '金眼白鼻梁 · 明黄唐装',
    description: '从额头延伸到鼻尖的白纹，鼻子两旁各有一小撮棕毛。穿着明黄唐装，仰着脸好奇地看你。',
    defaultPattern: 'calico',
    defaultBlush: false,
    defaultColors: {
      body: '#fcfaf4',
      belly: '#fffdf6',
      // 照片里是偏冷的灰棕狸花
      ears: '#6f6861',
      innerEars: '#d6af96',
      limbs: '#a69d93',
      paws: '#fffdf6',
      pads: '#bc765c',
      tail: '#5d5751',
      eyes: '#dda12a',
      outfitPrimary: '#ffda32',
      outfitTrim: '#97421e',
    },
    morphology: {
      headScale: [0.98, 1, 1.01],
      bodyScale: [1, 1, 1],
      earHeight: 0.308,
      earWidth: 0.195,
      earTuft: true,
      earFlare: 0.126,
      neckFluff: 0.12,
      tailLength: 0.92,
      // 蓬松的粗尾巴
      tailThickness: 0.074,
      limbThickness: 0.98,
      hairless: false,
    },
  },
  {
    id: 'american_shorthair',
    name: '黑礼服猫',
    subtitle: '炭黑雪嘴 · 米白红领唐装',
    description: '哑光炭黑短毛配精致倒V雪白嘴套与白胡须，米白唐装镶朱红立领，精明利落。',
    defaultPattern: 'tuxedo',
    defaultBlush: false,
    collarColor: '#b03025',
    defaultColors: {
      body: '#353439',
      belly: '#f5f3ee',
      ears: '#2c2b30',
      innerEars: '#8b7376',
      limbs: '#343338',
      paws: '#f6f4ef',
      pads: '#6d585e',
      tail: '#2e2d32',
      eyes: '#d49a3a',
      // 米白衣身配朱红领，滚边用暖金压住浅色布面
      outfitPrimary: '#ede4d0',
      outfitTrim: '#b38332',
    },
    morphology: {
      headScale: [1.02, 1.0, 1.0],
      bodyScale: [1.02, 1.01, 1.0],
      earHeight: 0.25,
      earWidth: 0.175,
      earTuft: false,
      earFlare: 0.16,
      neckFluff: 0,
      tailLength: 0.92,
      tailThickness: 0.062,
      limbThickness: 0.96,
      hairless: false,
    },
  },
  {
    id: 'sphynx',
    name: '斯芬克斯无毛猫',
    subtitle: '大招风耳 · 靛青潮猫',
    description: '标志性招风大耳与灵巧身段，靛青团纹唐装加身，茶馆最潮牌手。',
    defaultPattern: 'solid',
    defaultBlush: false,
    defaultColors: {
      body: '#e0baa8',
      belly: '#ebd0c2',
      ears: '#d1a190',
      innerEars: '#c98b83',
      limbs: '#dab19f',
      paws: '#d7aa98',
      pads: '#b87c76',
      tail: '#d0a290',
      eyes: '#5ca998',
      outfitPrimary: '#304369',
      outfitTrim: '#e5c16a',
    },
    morphology: {
      headScale: [0.95, 1.0, 1.02],
      bodyScale: [0.88, 1.03, 0.88],
      earHeight: 0.36,
      earWidth: 0.24,
      earTuft: false,
      earFlare: 0.44,
      neckFluff: 0,
      tailLength: 0.98,
      tailThickness: 0.052,
      limbThickness: 0.84,
      hairless: true,
    },
  },
  {
    id: 'maine_coon',
    name: '缅因猫',
    subtitle: '猞猁耳簇 · 墨绿唐装',
    description: '茶馆里个头最大的棕虎斑长毛猫，竖着猞猁耳簇、围一圈狮子鬃领，拖着蓬松大尾巴，墨绿唐装稳坐主位。',
    defaultPattern: 'tabby',
    defaultBlush: false,
    defaultColors: {
      body: '#9a7350',
      // 下巴、胸口和四只脚是奶白色
      belly: '#efe3cc',
      ears: '#6e5038',
      innerEars: '#d6a98f',
      limbs: '#8d6847',
      paws: '#f2e8d4',
      pads: '#8a5e50',
      tail: '#7d5c40',
      eyes: '#c9a43a',
      outfitPrimary: '#2f5a48',
      outfitTrim: '#e0be6d',
    },
    morphology: {
      // 方下巴宽脸、最大号身形
      headScale: [1.08, 1.02, 1.03],
      bodyScale: [1.12, 1.05, 1.1],
      earHeight: 0.31,
      earWidth: 0.2,
      earTuft: true,
      earFlare: 0.12,
      neckFluff: 0.19,
      tailLength: 1.0,
      tailThickness: 0.088,
      limbThickness: 1.08,
      hairless: false,
    },
  },
];

export const BREED_MAP: Record<CatBreedId, CatBreedSpec> = Object.fromEntries(
  CAT_BREEDS.map((b) => [b.id, b]),
) as Record<CatBreedId, CatBreedSpec>;

// 沿用存档和房间协议里的品种、花纹编号；其他品种仍能选择普通三花。
export function isTabbyWhite(cat: Pick<CatConfig, 'breed' | 'pattern' | 'isWhiteMold'>): boolean {
  return cat.breed === 'ragdoll' && cat.pattern === 'calico' && !cat.isWhiteMold;
}

/** 旧版房间和存档可能仍带着原三花的整套底色。保留名字、画笔和单独选配的衣服及眼色。 */
export function resolveCatAppearance(cat: CatConfig): CatConfig {
  const c = cat.colors;
  if (!isTabbyWhite(cat) || c.body !== '#f6f4ee' || c.belly !== '#ffffff'
    || c.ears !== '#f4f1ea' || c.innerEars !== '#f0b6b2' || c.limbs !== '#f5f2ec'
    || c.paws !== '#ffffff' || c.pads !== '#f1a3ad' || c.tail !== '#f4f2ec') return cat;
  const colors = BREED_MAP.ragdoll.defaultColors;
  const defaultSuit = c.outfitPrimary === '#2d7a72' && c.outfitTrim === '#e6c877';
  return {
    ...cat, blush: false,
    colors: {
      ...colors, eyes: c.eyes === '#486d5c' ? colors.eyes : c.eyes,
      outfitPrimary: defaultSuit ? colors.outfitPrimary : c.outfitPrimary,
      outfitTrim: defaultSuit ? colors.outfitTrim : c.outfitTrim,
    },
  };
}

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

  return resolveCatAppearance({
    ...(isCatAvatar(obj.avatar) ? { avatar: obj.avatar } : {}),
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
  });
}

const AI_CAT_NAMES: Record<CatBreedId, string[]> = {
  orange: ['橘座阿胖', '坡子街大橘', '岳麓橘爷'],
  siamese: ['暹罗墨墨', '煤球公子', '岳麓书生'],
  ragdoll: ['花花掌柜', '狸花茶客', '湘江小花'],
  american_shorthair: ['黑猫警长', '墨羽大当家', '潇湘黑喵'],
  sphynx: ['无毛大圣', '招风霸总', '光头潮猫'],
  maine_coon: ['缅因大掌柜', '鬃毛舵爷', '橘洲缅爷'],
};

/** 招牌四猫顺序：优先凑齐橘猫、狸花加白、暹罗、黑礼服四位经典茶馆牌搭子。 */
const FEATURED_AI_ORDER: CatBreedId[] = ['ragdoll', 'siamese', 'american_shorthair', 'orange'];

export function createRandomAICat(excludeBreeds: CatBreedId[] = []): CatConfig {
  const featured = FEATURED_AI_ORDER.filter((id) => !excludeBreeds.includes(id));
  const pool =
    featured.length > 0
      ? featured.map((id) => BREED_MAP[id])
      : CAT_BREEDS.filter((b) => !excludeBreeds.includes(b.id));
  const list = pool.length > 0 ? pool : CAT_BREEDS;
  const spec = list[0];
  const names = AI_CAT_NAMES[spec.id];
  const name = names[Math.floor(Math.random() * names.length)];
  return createDefaultCatConfig(spec.id, name);
}
