import type { CameraPreset, TileBackStyle } from './types';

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
  sameTileHighlight: boolean;
  handScale: HandScalePreset;
  quality: GraphicsQuality;
  animationsEnabled: boolean;
  cameraPreset: CameraPreset;
  tileBackStyle: TileBackStyle;
  showPerfOverlay: boolean;
}

const STORAGE_KEY = 'yuelu_teahouse_settings_v1';
const SETTINGS_VERSION = 3;
// 各开关的迁移版本：早于该版本的存档按新默认值打开一次，之后尊重玩家自己的选择
const TING_HELPER_VERSION = 2;
const DISCARD_PREVIEW_VERSION = 3;
const IS_DEV_ENV = Boolean((import.meta as { env?: { DEV?: boolean } }).env?.DEV);

/** 根据当前设备性能智能选择首开画质，高性能设备维持高清，老旧设备适当降特效保 60 帧。 */
export function detectRecommendedQuality(): GraphicsQuality {
  if (typeof navigator === 'undefined') return 'high';
  const cores = navigator.hardwareConcurrency ?? 8;
  const mem = (navigator as { deviceMemory?: number }).deviceMemory ?? 8;
  if (cores <= 2 || mem <= 2) return 'low';
  if (cores <= 4 || mem <= 4) return 'medium';
  return 'high';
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
  sameTileHighlight: true,
  handScale: 'standard',
  quality: 'high',
  animationsEnabled: true,
  cameraPreset: 'classic',
  tileBackStyle: 'jade',
  showPerfOverlay: IS_DEV_ENV,
};

const VALID_QUALITY = new Set<GraphicsQuality>(['low', 'medium', 'high']);
const VALID_HAND_SCALE = new Set<HandScalePreset>(['compact', 'standard', 'large']);
const VALID_DIALECT = new Set<VoiceDialect>(['changsha', 'mandarin']);
const VALID_BACK = new Set<TileBackStyle>(['jade', 'amber', 'azure']);
const VALID_CAMERA = new Set<CameraPreset>([
  'classic',
  'panoramic',
  'topdown',
  'closeup',
  'spectator_follow',
  'spectator_overview',
]);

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
      sameTileHighlight:
        typeof parsed.sameTileHighlight === 'boolean'
          ? parsed.sameTileHighlight
          : DEFAULT_GAME_SETTINGS.sameTileHighlight,
      handScale: VALID_HAND_SCALE.has(parsed.handScale as HandScalePreset)
        ? (parsed.handScale as HandScalePreset)
        : DEFAULT_GAME_SETTINGS.handScale,
      quality: VALID_QUALITY.has(parsed.quality as GraphicsQuality)
        ? (parsed.quality as GraphicsQuality)
        : DEFAULT_GAME_SETTINGS.quality,
      animationsEnabled:
        typeof parsed.animationsEnabled === 'boolean'
          ? parsed.animationsEnabled
          : DEFAULT_GAME_SETTINGS.animationsEnabled,
      cameraPreset: VALID_CAMERA.has(parsed.cameraPreset as CameraPreset)
        ? (parsed.cameraPreset as CameraPreset)
        : DEFAULT_GAME_SETTINGS.cameraPreset,
      tileBackStyle: VALID_BACK.has(parsed.tileBackStyle as TileBackStyle)
        ? (parsed.tileBackStyle as TileBackStyle)
        : DEFAULT_GAME_SETTINGS.tileBackStyle,
      showPerfOverlay:
        typeof parsed.showPerfOverlay === 'boolean'
          ? parsed.showPerfOverlay
          : DEFAULT_GAME_SETTINGS.showPerfOverlay,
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
