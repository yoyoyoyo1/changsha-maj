import type { MatchRoundLimit } from './types.ts';

export const VALID_TOTAL_ROUNDS: readonly MatchRoundLimit[] = [1, 4, 8, 16] as const;
export const DEFAULT_TOTAL_ROUNDS: MatchRoundLimit = 4;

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
  // Base offsets in Seat 0's local coordinate frame (player sits at x=0, z=1.98 facing -Z):
  // Side-rear viewing stool sits cleanly behind & slightly to the side at (±0.92, z=2.56)
  const localSlots: [number, number][] = [
    [0.92, 2.56],
    [-0.92, 2.56],
    [1.56, 2.74],
    [-1.56, 2.74],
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

  return { x, y: 0.56, z, rotY };
}
