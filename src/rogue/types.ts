import type { Meld, TileInstance } from '../shared/types.ts';
import type { RelicId } from './relics.ts';

export interface RogueTile extends TileInstance {
  isWild?: boolean;
  isLocked?: boolean;
}

export type Stage = 1 | 2 | 3 | 4 | 5 | 6;
export type Item = 'marker' | 'wild' | 'envelope';
export type Rng = () => number;

export interface BirdState {
  label: string;
  trueHuMultiplier: number; // 真胡加成已计入扎鸟前分数，诈胡为 1。
  base: number;
  birds: number;
  mines: number;
  factor: number;
  multiplier: number;
  history: (number | 'mine')[];
  end?: 'mine' | 'protected' | 'full';
}

export interface Boss {
  name: string;
  effect: string;
  chance?: number;
  draws?: number;
  targetRate?: number;
  pool?: { birds: number; mines: number; factor: number };
}

export interface RunState {
  stage: Stage;
  targetScore: number;
  currentScore: number;
  drawsLeft: number;
  gold: number;
  masterDeck: RogueTile[];
  relics: RelicId[];
  offers: RelicId[];
  stock: Item[];
  freeDeletes: number;
  giftPending: boolean;
  redeals: number;
  protectedOnce: boolean;
  consumables: Item[];
  upcomingBoss: Boss | null;
  boss: Boss | null;

  phase: 'draw' | 'play' | 'bird' | 'shop' | 'lost' | 'won';
  bird: BirdState | null;
  bluffUsed: boolean;
  lockedIds: number[];
  hand: RogueTile[];
  pile: RogueTile[];
  discards: RogueTile[];
  melds: Meld[];
  message: string;
  reward: number;
}

export type Action =
  | { type: 'buyRelic'; relic: RelicId }
  | { type: 'buyItem'; item: Item }
  | { type: 'removeTile'; code: number }
  | { type: 'dropItem'; slot: number }
  | { type: 'draw' | 'hu' | 'next' | 'bluff' | 'hit' | 'stand' }
  | { type: 'item'; id: number; slot: number; change?: -1 | 1 }
  | { type: 'discard' | 'gang'; id: number };
