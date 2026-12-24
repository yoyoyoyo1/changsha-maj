import type { AIProfileId, AIProfileOption, MatchRoundLimit } from './types.ts';

export const VALID_TOTAL_ROUNDS: readonly MatchRoundLimit[] = [1, 4, 8, 16] as const;
export const DEFAULT_TOTAL_ROUNDS: MatchRoundLimit = 4;

export const VALID_AI_PROFILES: readonly AIProfileId[] = [
  'auto',
  'gen4',
  'gen3.5',
  'gen3.4',
  'v2-gen3',
  'gen1',
  'rule',
] as const;
export const DEFAULT_AI_PROFILE: AIProfileId = 'auto';

export const AI_PROFILE_CATALOG: readonly Omit<AIProfileOption, 'available' | 'isDefault'>[] = [
  {
    id: 'gen4',
    label: 'V4 Gen 4 · 雀圣',
    shortLabel: 'Gen4',
    description: '108通道读河猜牌+分布价值 · 强敌半换混训终极版 PPO',
    badge: 'V4',
  },
  {
    id: 'gen3.5',
    label: 'V3 Gen 3.5 · 雀豪',
    shortLabel: 'Gen3.5',
    description: '92通道全求人/将将胡/动态七对/筋壁 · 117万局 PPO',
    badge: 'V3',
  },
  {
    id: 'gen3.4',
    label: 'V3 Gen 3.4',
    shortLabel: 'Gen3.4',
    description: '92 通道 · 约 547 万参数 · 110 万局 PPO 训练',
    badge: 'V3',
  },
  {
    id: 'v2-gen3',
    label: 'V2 Gen 3 · 大师',
    shortLabel: 'Gen3',
    description: '80通道 · 120万局 PPO 铁壁防守派',
    badge: '防守',
  },
  {
    id: 'gen1',
    label: 'V1 Gen 1 · 进阶',
    shortLabel: 'Gen1',
    description: '64通道 ResNet · 监督学习棋手',
    badge: '神经网',
  },
  {
    id: 'rule',
    label: '经典规则 · 休闲',
    shortLabel: '规则AI',
    description: '茶馆启发式传统算法（Gen 0 陪练）',
    badge: '休闲',
  },
] as const;

/** 将旧房间和旧客户端使用的 gen3.8 映射到同一模型的正式编号。 */
export function normalizeAIProfile(raw: unknown): AIProfileId {
  if (raw === 'gen3.8') return 'gen3.4';
  return VALID_AI_PROFILES.find((id) => id === raw) ?? DEFAULT_AI_PROFILE;
}

/** 获取牌桌使用的简短名称，兼容旧房间存档。 */
export function getAIProfileShortLabel(profile?: AIProfileId): string {
  const id = normalizeAIProfile(profile);
  return AI_PROFILE_CATALOG.find((item) => item.id === id)?.shortLabel ?? '最强AI';
}

/** 获取房间显示的完整模型名。 */
export function getAIProfileLabel(profile?: AIProfileId): string {
  const id = normalizeAIProfile(profile);
  return AI_PROFILE_CATALOG.find((item) => item.id === id)?.label ?? '最强神经网（自动）';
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
}): boolean {
  if (params.phase === 'round_end') return true;
  if (params.viewerRole === 'player') {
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
