import {
  AI_DIFFICULTY_LIST,
  AI_DIFFICULTY_ORDER,
  DEFAULT_AI_DIFFICULTY,
  getDifficultyConfig,
  isDifficultyMCEnabledByDefault,
  normalizeAIDifficulty,
} from './difficultyConfig.ts';
import type {
  AIDifficultyId,
  AIProfileId,
  AIProfileOption,
  MatchRoundLimit,
  RoomSettings,
  SeatAIDifficulties,
} from './types.ts';

export {
  AI_DIFFICULTY_LIST,
  AI_DIFFICULTY_ORDER,
  DEFAULT_AI_DIFFICULTY,
  getDifficultyConfig,
  isDifficultyMCEnabledByDefault,
  normalizeAIDifficulty,
};

export const VALID_TOTAL_ROUNDS: readonly MatchRoundLimit[] = [1, 4, 8, 16] as const;
export const DEFAULT_TOTAL_ROUNDS: MatchRoundLimit = 4;

export const VALID_AI_PROFILES: readonly AIDifficultyId[] = AI_DIFFICULTY_ORDER;
export const DEFAULT_AI_PROFILE: AIDifficultyId = DEFAULT_AI_DIFFICULTY;

export const AI_PROFILE_CATALOG: readonly Omit<AIProfileOption, 'available' | 'isDefault'>[] =
  AI_DIFFICULTY_LIST.map((spec) => ({
    id: spec.id,
    label: spec.label,
    shortLabel: spec.shortLabel,
    description: spec.description,
    badge: spec.badge,
  }));

/** 兼容旧房间存档编号（auto/quesheng/gen4/gen3.5/gen2.4/gen1.5），统一映射到 4 档难度。 */
export function normalizeAIProfile(raw: unknown): AIDifficultyId {
  return normalizeAIDifficulty(raw);
}

/** 规范化 4 座位独立 AI 难度数组（东/南/西/北），缺失项回退到房间默认难度。 */
export function normalizeSeatAIProfiles(
  raw: unknown,
  fallbackProfile?: AIProfileId,
): SeatAIDifficulties {
  const fb = normalizeAIDifficulty(fallbackProfile);
  if (!Array.isArray(raw)) {
    return [fb, fb, fb, fb];
  }
  return [
    raw[0] !== undefined ? normalizeAIDifficulty(raw[0]) : fb,
    raw[1] !== undefined ? normalizeAIDifficulty(raw[1]) : fb,
    raw[2] !== undefined ? normalizeAIDifficulty(raw[2]) : fb,
    raw[3] !== undefined ? normalizeAIDifficulty(raw[3]) : fb,
  ];
}

/** 读取指定座位的 AI 难度（优先独立座位配置，回退房间统一难度）。 */
export function getSeatAIDifficulty(
  settings: Pick<RoomSettings, 'aiProfile' | 'seatAIProfiles'>,
  seatIndex: number,
): AIDifficultyId {
  const idx = Math.floor(seatIndex);
  if (Array.isArray(settings.seatAIProfiles) && idx >= 0 && idx < 4) {
    return normalizeAIDifficulty(settings.seatAIProfiles[idx]);
  }
  return normalizeAIDifficulty(settings.aiProfile);
}

/** 判断指定座位列表是否全部使用相同 AI 难度。 */
export function isUniformSeatAIProfiles(
  profiles: readonly AIDifficultyId[],
  seats: readonly number[] = [0, 1, 2, 3],
): boolean {
  if (seats.length <= 1) return true;
  const first = profiles[seats[0]];
  return seats.every((s) => profiles[s] === first);
}

/** 生成牌桌顶栏紧凑 AI 难度展示文案（同档显示段位名，混搭显示各档去重列表）。 */
export function formatRoomAISummary(
  settings: Pick<RoomSettings, 'aiProfile' | 'seatAIProfiles'>,
  aiSeats: readonly number[],
): string {
  if (aiSeats.length === 0) return getAIProfileShortLabel(settings.aiProfile);
  const tiers = aiSeats.map((s) => getSeatAIDifficulty(settings, s));
  const unique = Array.from(new Set(tiers));
  if (unique.length === 1) {
    return getAIProfileShortLabel(unique[0]);
  }
  return unique.map((t) => getAIProfileShortLabel(t)).join('/');
}

/** 获取牌桌使用的简短段位名称，兼容旧房间存档。 */
export function getAIProfileShortLabel(profile?: AIProfileId): string {
  return getDifficultyConfig(profile).shortLabel;
}

/** 获取房间显示的完整段位名称。 */
export function getAIProfileLabel(profile?: AIProfileId): string {
  return getDifficultyConfig(profile).title;
}

export function normalizeTotalRounds(raw: unknown): MatchRoundLimit {
  const n = Number(raw);
  if (n === 1 || n === 4 || n === 8 || n === 16) return n;
  return DEFAULT_TOTAL_ROUNDS;
}

export function normalizeWatchedSeat(raw: unknown): number {
  const n = Math.floor(Number(raw));
  if (Number.isFinite(n) && n >= 0 && n <= 3) return n;
  return 0;
}

/**
 * Determine whether a given seat's concealed hand should be revealed to the viewer.
 * - Round end: reveal all 4 hands for settlement.
 * - Seated player: only see own seat's hand.
 * - Spectator: strictly single-seat peek! Can ONLY see the hand of the seat they are sitting behind
 *   (when room allows spectator peeking or in watch-AI mode), NEVER the other 3 seats.
 */
export function shouldRevealSeatHand(params: {
  phase: 'lobby' | 'playing' | 'round_end';
  viewerRole: 'player' | 'spectator';
  viewerSeat: number;
  targetSeat: number;
  spectatorCanPeek: boolean;
  isWatchAIOnly: boolean;
  isSinglePlayer?: boolean;
  revealOpponentHands?: boolean;
}): boolean {
  if (params.phase === 'round_end') return true;
  if (params.viewerRole === 'player') {
    if (params.isSinglePlayer === true && params.revealOpponentHands === true) {
      return true;
    }
    return params.targetSeat === params.viewerSeat;
  }
  const allowPeek = params.spectatorCanPeek || params.isWatchAIOnly;
  return allowPeek && params.targetSeat === params.viewerSeat;
}

export interface SpectatorSeatPose {
  x: number;
  y: number;
  z: number;
  rotY: number;
}

/**
 * Compute the fixed side-rear viewing stool pose (侧后方固定观战位) for a spectator
 * watching `localSeat` (0=Bottom, 1=Right, 2=Top, 3=Left).
 * Multiple spectators behind the same seat neatly alternate right-rear / left-rear slots.
 */
export function getSpectatorSeatPose(localSeat: number, slotIndex = 0): SpectatorSeatPose {
  const seat = ((Math.floor(localSeat) % 4) + 4) % 4;
  // 侧后观战小凳略向后外延，彻底避免三花长白尾扫过方凳边缘
  const localSlots: [number, number][] = [
    [1.26, 2.94],
    [-1.26, 2.94],
    [1.76, 3.04],
    [-1.76, 3.04],
  ];
  const [lx, lz] = localSlots[slotIndex % localSlots.length];

  // Rotate around Y by localSeat * (PI / 2) to match Three.js seatFrame convention:
  // x' = x * cos(a) + z * sin(a), z' = -x * sin(a) + z * cos(a)
  const angle = seat * (Math.PI / 2);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const x = Number((lx * cos + lz * sin).toFixed(3));
  const z = Number((-lx * sin + lz * cos).toFixed(3));
  // Face toward the watched player & table center
  const rotY = Number(Math.atan2(-x * 0.85, -z * 0.85).toFixed(4));

  // 与看客方凳的软垫上表面齐平。
  return { x, y: 0.562 + 0.042 / 2, z, rotY };
}
