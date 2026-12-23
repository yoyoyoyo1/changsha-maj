export type Suit = 'wan' | 'tiao' | 'tong';

// 0..8 = 1-9万, 9..17 = 1-9条, 18..26 = 1-9筒
export type TileCode = number;

export interface TileInstance {
  id: number;
  code: TileCode;
}

export type MeldType = 'chi' | 'peng' | 'ming_gang' | 'an_gang' | 'bu_gang';

export interface Meld {
  type: MeldType;
  tiles: TileCode[];
  fromSeat?: number;
}

export type CatBreedId =
  | 'orange'
  | 'siamese'
  | 'ragdoll'
  | 'american_shorthair'
  | 'sphynx';

export type CatPattern = 'solid' | 'tabby' | 'calico' | 'cow' | 'point' | 'tuxedo';

export interface CatPaintStroke {
  x: number; // 0..1 texture UV X
  y: number; // 0..1 texture UV Y
  color: string;
  radius: number; // 0.01..0.15
  part: 'head' | 'body' | 'tail';
}

export interface CatColorPalette {
  body: string;
  belly: string;
  ears: string;
  innerEars: string;
  limbs: string;
  paws: string;
  pads: string;
  tail: string;
  eyes: string;
  outfitPrimary: string;
  outfitTrim: string;
}

export interface CatConfig {
  name: string;
  breed: CatBreedId;
  pattern: CatPattern;
  blush: boolean;
  isWhiteMold?: boolean;
  colors: CatColorPalette;
  paintStrokes: CatPaintStroke[];
}

export type TileBackStyle = 'jade' | 'amber' | 'azure';

export type CameraPreset =
  | 'classic'
  | 'panoramic'
  | 'topdown'
  | 'closeup'
  | 'spectator_follow'
  | 'spectator_overview';

export type FightMoveId =
  | 'table_punch'
  | 'throw_mouse'
  | 'tea_splash'
  | 'dust_brawl';

export type TauntId =
  | 'wiggle_butt'
  | 'hiss_arch'
  | 'laugh_cover'
  | 'tap_table'
  | 'yawn_eyeroll'
  | 'sip_tea'
  | 'scorn_paws'
  | 'cry_crouch'
  | 'win_spin'
  | 'lick_innocent'
  | 'heart_pose'
  | 'cheer_confetti'
  | 'whistle_hype';

export type MatchRoundLimit = 1 | 4 | 8 | 16;

export interface RoomSettings {
  birdCount: 0 | 2 | 4 | 6;
  kamoMode: boolean;
  spectatorCanPeek: boolean;
  totalRounds: MatchRoundLimit;
}

export interface UserStats {
  gamesPlayed: number;
  wins: number;
  daHuWins: number;
  totalScore: number;
  fightsStarted: number;
  parriesWon: number;
}

export interface UserProfile {
  id: string;
  username: string;
  catConfig: CatConfig;
  stats: UserStats;
  createdAt: string;
  isAdmin?: boolean;
}

export interface InviteCodeInfo {
  code: string;
  used: boolean;
  usedBy?: string;
  usedAt?: string;
  isPreset?: boolean;
}

export interface SeatSlot {
  seatIndex: number; // 0..3 (East, South, West, North)
  userId: string | null;
  username: string;
  isAI: boolean;
  isConnected: boolean;
  isManaged: boolean; // auto-play when disconnected
  catConfig: CatConfig;
  score: number;
  ready: boolean;
}

export interface SpectatorEntity {
  id: string;
  username: string;
  catConfig: CatConfig;
  watchedSeat: number; // 0..3 fixed seat whose side-rear viewing stool this spectator sits on
  x: number;
  z: number;
  rotY: number;
  jumping: boolean;
  action?: 'punch' | 'flurry' | 'cheer' | 'whistle' | 'tease' | 'brawl' | null;
  actionUntil?: number;
  tauntId?: TauntId | null;
  bubbleText?: string | null;
  bubbleUntil?: number;
}

export interface QishouHuClaim {
  seat: number;
  types: string[]; // 大四喜, 板板胡, 缺一色, 六六顺
  tiles: TileCode[];
}

export interface TingCandidate {
  tile: TileCode;
  remaining: number;
  isDaHu: boolean;
  fanNames: string[];
  modeTag: 'self_draw_only' | 'dahu_can_catch' | 'any';
}

export type SelfAction = 'hu' | 'pass' | 'an_gang' | 'bu_gang' | 'kai_shai' | 'midway_sixi' | 'haidi';
export type ReactionAction = 'hu' | 'gang' | 'kai_shai' | 'peng' | 'chi' | 'pass';

export interface PendingReaction {
  canKaiShai?: boolean;
  canHu: boolean;
  huFans?: string[];
  canPeng: boolean;
  canGang: boolean;
  chiOptions: [TileCode, TileCode][];
  discardedTile: TileCode;
  fromSeat: number;
}

export interface SelfActionOptions {
  canHu: boolean;
  huFans?: string[];
  gangHuTile?: TileCode;
  anGangTiles: TileCode[];
  buGangTiles: TileCode[];
  canMidwaySiXi: boolean;
  kaiShaiTiles: TileCode[];
}

export interface LastActionAnim {
  id: number;
  type: 'draw' | 'discard' | 'chi' | 'peng' | 'gang' | 'hu' | 'qishou';
  seat: number;
  fromSeat?: number;
  tile?: TileCode;
  wallSlots?: number[];
  gangTiles?: TileCode[];
  dice?: [number, number];
  label?: string;
  timestamp: number;
}

export interface Bird {
  tile: TileCode;
  targetSeat: number;
  times: number;
}

export interface WinDetail {
  winnerSeat: number;
  winningTile: TileCode;
  fanNames: string[];
  basePoints: number;
  birds: Bird[];
  scoreDeltas: [number, number, number, number];
}

export interface RoundSettlement {
  wins: WinDetail[];
  winnerSeat: number | null; // null = 荒庄 (draw)
  loserSeat: number | null; // null if self-draw
  isSelfDraw: boolean;
  winningTile: TileCode | null;
  fanNames: string[];
  isDaHu: boolean;
  basePoints: number;
  birds: Bird[];
  birdHits: number;
  scoreDeltas: [number, number, number, number];
  allHands: TileCode[][];
  allMelds: Meld[][];
  qishouRecords: QishouHuClaim[];
  isMatchOver?: boolean;
}

export interface ClientPlayerView {
  seatIndex: number;
  userId: string | null;
  username: string;
  isAI: boolean;
  isConnected: boolean;
  isManaged: boolean;
  catConfig: CatConfig;
  score: number;
  handCount: number;
  hand: TileCode[] | null; // null if hidden from this viewer
  drawnTile: TileCode | null; // separated right-hand tile!
  hasDrawnTile: boolean;
  melds: Meld[];
  discards: TileCode[];
  qishouDeclared: string[];
  isKaiShaiLocked: boolean;
  mustDiscardDrawnTile: boolean;
  gangRevealTiles?: TileCode[];
}

export interface RoomStateSnapshot {
  roomCode: string;
  hostUserId: string;
  isSinglePlayer: boolean;
  isWatchAIOnly: boolean;
  phase: 'lobby' | 'playing' | 'round_end';
  settings: RoomSettings;
  roundNumber: number;
  dealerSeat: number;
  dice: [number, number];
  wallRemaining: number;
  wallSlots: number[];
  turnId: number;
  totalWall: number;
  currentTurnSeat: number;
  turnPhase: 'discard' | 'react' | 'haidi';
  turnDeadline: number; // epoch ms
  turnDurationSec: number;
  players: ClientPlayerView[];
  spectators: SpectatorEntity[];
  viewerRole: 'player' | 'spectator';
  viewerSeat: number; // 0..3 for players, or focused seat for spectator
  myReaction: PendingReaction | null;
  mySelfActions: SelfActionOptions | null;
  lastDiscard: { seat: number; tile: TileCode; id: number; tiles: TileCode[]; dice?: [number, number] } | null;
  lastAnim: LastActionAnim | null;
  settlement: RoundSettlement | null;
}

export interface FightEvent {
  id: string;
  move: FightMoveId;
  attackerType: 'seat' | 'spectator';
  attackerId: string; // seatIndex string '0'..'3' or spectator userId
  targetType: 'seat' | 'spectator';
  targetId: string;
  startedAt: number;
  parryWindowMs: number;
  outcome: 'pending' | 'hit' | 'blocked' | 'brawl';
  resolvedAt?: number;
}

export interface TauntEvent {
  id: string;
  actorType: 'seat' | 'spectator';
  actorId: string;
  tauntId: TauntId;
  bubbleText: string | null;
  timestamp: number;
}
