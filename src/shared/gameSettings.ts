import type { CameraPreset, TileBackStyle } from './types';
import { DEFAULT_CAMERA_25D_HEIGHT, clampCamera25dHeight } from './camera25d';

export type GraphicsQuality = 'low' | 'medium' | 'high';
export type HandScalePreset = 'compact' | 'standard' | 'large';
export type VoiceDialect = 'changsha' | 'mandarin';

export interface GameSettings {
  masterVolume: number; // 0..1
  sfxVolume: number; // 0..1
  voiceVolume: number; // 0..1
  muted: boolean;
  dialect: VoiceDialect;
  showDiscardPreview: boolean;
  showTingHelper: boolean;
  trainingMode: boolean;
  revealOpponentHands: boolean;
  sameTileHighlight: boolean;
  handScale: HandScalePreset;
  quality: GraphicsQuality;
  animationsEnabled: boolean;
  cameraPreset: CameraPreset;
  camera25dHeight: number; // 0..1（0=低角度贴桌近景，0.5=默认清晰近景，1=高空全景）
  tileBackStyle: TileBackStyle;
  showPerfOverlay: boolean;
}

const STORAGE_KEY = 'yuelu_teahouse_settings_v1';
const SETTINGS_VERSION = 5;
// 各开关的迁移版本：早于该版本的存档按新默认值迁移一次，之后尊重玩家自己的选择
const TING_HELPER_VERSION = 2;
const DISCARD_PREVIEW_VERSION = 3;
const CAMERA_25D_VERSION = 4;
const PERF_OVERLAY_OFF_VERSION = 5;

/** 根据当前设备性能智能选择首开画质，均衡档兼顾高清手牌与 60 帧流畅度（高画质留作设置页手动切换，避免核显多核笔记本误开 2.5× DPR + 实时阴影）。 */
export function detectRecommendedQuality(): GraphicsQuality {
  if (typeof navigator === 'undefined') return 'medium';
  const cores = navigator.hardwareConcurrency ?? 8;
  const mem = (navigator as { deviceMemory?: number }).deviceMemory ?? 8;
  if (cores <= 2 || mem <= 2) return 'low';
  return 'medium';
}

export const DEFAULT_GAME_SETTINGS: GameSettings = {
  masterVolume: 0.85,
  sfxVolume: 0.85,
  voiceVolume: 0.9,
  muted: false,
  dialect: 'changsha',
  showDiscardPreview: true,
  showTingHelper: true,
  trainingMode: false,
  revealOpponentHands: false,
  sameTileHighlight: true,
  handScale: 'standard',
  quality: 'medium',
  animationsEnabled: true,
  cameraPreset: 'table25d',
  camera25dHeight: DEFAULT_CAMERA_25D_HEIGHT,
  tileBackStyle: 'jade',
  showPerfOverlay: false,
};

const VALID_QUALITY = new Set<GraphicsQuality>(['low', 'medium', 'high']);
const VALID_HAND_SCALE = new Set<HandScalePreset>(['compact', 'standard', 'large']);
const VALID_DIALECT = new Set<VoiceDialect>(['changsha', 'mandarin']);
const VALID_BACK = new Set<TileBackStyle>(['jade', 'amber', 'azure']);
const VALID_CAMERA = new Set<CameraPreset>(['table25d', 'classic', 'spectator_follow']);

function clamp01(val: unknown, fallback: number): number {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(1, Math.max(0, n));
}

export function loadGameSettings(): GameSettings {
  if (typeof window === 'undefined' || !window.localStorage) {
    return { ...DEFAULT_GAME_SETTINGS };
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return {
        ...DEFAULT_GAME_SETTINGS,
        quality: detectRecommendedQuality(),
      };
    }
    const parsed = JSON.parse(raw) as Partial<GameSettings> & { settingsVersion?: number };
    const savedSince = (version: number) =>
      typeof parsed.settingsVersion === 'number' && parsed.settingsVersion >= version;
    const migratedTingHelper = savedSince(TING_HELPER_VERSION)
      ? typeof parsed.showTingHelper === 'boolean'
        ? parsed.showTingHelper
        : DEFAULT_GAME_SETTINGS.showTingHelper
      : true;
    // 出牌提示原先默认关闭，老存档里都存着 false；升级时统一打开一次
    const migratedDiscardPreview = savedSince(DISCARD_PREVIEW_VERSION)
      ? typeof parsed.showDiscardPreview === 'boolean'
        ? parsed.showDiscardPreview
        : DEFAULT_GAME_SETTINGS.showDiscardPreview
      : true;
    // 老存档默认使用低角度 classic 视角，升级到 v4 时切至牌河更清晰的 2.5D 雀桌视角一次，之后尊重玩家自选
    const rawCamera = VALID_CAMERA.has(parsed.cameraPreset as CameraPreset)
      ? (parsed.cameraPreset as CameraPreset)
      : DEFAULT_GAME_SETTINGS.cameraPreset;
    const migratedCamera: CameraPreset =
      !savedSince(CAMERA_25D_VERSION) && rawCamera === 'classic' ? 'table25d' : rawCamera;
    const rawQuality = VALID_QUALITY.has(parsed.quality as GraphicsQuality)
      ? (parsed.quality as GraphicsQuality)
      : detectRecommendedQuality();
    const migratedQuality: GraphicsQuality =
      !savedSince(CAMERA_25D_VERSION) && rawQuality === 'high' ? detectRecommendedQuality() : rawQuality;
    return {
      masterVolume: clamp01(parsed.masterVolume, DEFAULT_GAME_SETTINGS.masterVolume),
      sfxVolume: clamp01(parsed.sfxVolume, DEFAULT_GAME_SETTINGS.sfxVolume),
      voiceVolume: clamp01(parsed.voiceVolume, DEFAULT_GAME_SETTINGS.voiceVolume),
      muted: typeof parsed.muted === 'boolean' ? parsed.muted : DEFAULT_GAME_SETTINGS.muted,
      dialect: VALID_DIALECT.has(parsed.dialect as VoiceDialect)
        ? (parsed.dialect as VoiceDialect)
        : DEFAULT_GAME_SETTINGS.dialect,
      showDiscardPreview: migratedDiscardPreview,
      showTingHelper: migratedTingHelper,
      trainingMode:
        typeof parsed.trainingMode === 'boolean'
          ? parsed.trainingMode
          : DEFAULT_GAME_SETTINGS.trainingMode,
      revealOpponentHands:
        typeof parsed.revealOpponentHands === 'boolean'
          ? parsed.revealOpponentHands
          : DEFAULT_GAME_SETTINGS.revealOpponentHands,
      sameTileHighlight:
        typeof parsed.sameTileHighlight === 'boolean'
          ? parsed.sameTileHighlight
          : DEFAULT_GAME_SETTINGS.sameTileHighlight,
      handScale: VALID_HAND_SCALE.has(parsed.handScale as HandScalePreset)
        ? (parsed.handScale as HandScalePreset)
        : DEFAULT_GAME_SETTINGS.handScale,
      quality: migratedQuality,
      animationsEnabled:
        typeof parsed.animationsEnabled === 'boolean'
          ? parsed.animationsEnabled
          : DEFAULT_GAME_SETTINGS.animationsEnabled,
      cameraPreset: migratedCamera,
      camera25dHeight: clampCamera25dHeight(
        parsed.camera25dHeight,
        DEFAULT_CAMERA_25D_HEIGHT,
      ),
      tileBackStyle: VALID_BACK.has(parsed.tileBackStyle as TileBackStyle)
        ? (parsed.tileBackStyle as TileBackStyle)
        : DEFAULT_GAME_SETTINGS.tileBackStyle,
      showPerfOverlay: savedSince(PERF_OVERLAY_OFF_VERSION)
        ? typeof parsed.showPerfOverlay === 'boolean'
          ? parsed.showPerfOverlay
          : DEFAULT_GAME_SETTINGS.showPerfOverlay
        : false,
    };
  } catch {
    return { ...DEFAULT_GAME_SETTINGS };
  }
}

export function saveGameSettings(settings: GameSettings): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ ...settings, settingsVersion: SETTINGS_VERSION }),
    );
  } catch {
    // 隐私模式或空间不足时静默忽略
  }
}
