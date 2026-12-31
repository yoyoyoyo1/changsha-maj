import type { SeatEmotion } from './catEmotion.ts';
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
  /** 吃/碰/明杠时被鸣入副露的那张目标牌码，供 V5 特征区分吃法结构。 */
  calledTile?: TileCode;
  /** 真实杠牌操作方式记录（补张 / 开骰），供结算副露 Sub 分组准确标注 */
  actionTag?: 'bu_zhang' | 'kai_shai';
}

export type CatBreedId =
  | 'orange'
  | 'siamese'
  | 'ragdoll'
  | 'american_shorthair'
  | 'sphynx'
  | 'maine_coon';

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

export type CameraPreset = 'table25d' | 'classic' | 'spectator_follow';

export type FightMoveId =
  | 'table_punch'
  | 'throw_mouse'
  | 'tea_splash'
  | 'dust_brawl'
  | 'paper_ball'
  | 'dog_bark';

/** 服务器接受的全部互动招式（校验客户端消息用） */
export const FIGHT_MOVE_IDS: readonly FightMoveId[] = ['table_punch', 'throw_mouse', 'tea_splash', 'dust_brawl', 'paper_ball', 'dog_bark'];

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

export type AIDifficultyId = 'chuxin' | 'queshi' | 'quejie' | 'quehao' | 'saobi';

export type AIProfileId =
  | AIDifficultyId
  | 'quesheng'
  | 'auto'
  | 'gen5'
  | 'gen4'
  | 'gen3.5'
  | 'gen2.4'
  | 'gen1.5';

export type SeatAIDifficulties = [AIDifficultyId, AIDifficultyId, AIDifficultyId, AIDifficultyId];

export interface AIProfileOption {
  id: AIDifficultyId;
  label: string;
  shortLabel: string;
  description: string;
  badge: string;
  available: boolean;
  isDefault?: boolean;
}

export interface RoomSettings {
  birdCount: 0 | 2 | 4 | 6;
  kamoMode: boolean;
  spectatorCanPeek: boolean;
  totalRounds: MatchRoundLimit;
  aiProfile?: AIProfileId;
  /** 四个座位独立的 AI 难度配置（东/南/西/北），未传时默认回退到 aiProfile。 */
  seatAIProfiles?: SeatAIDifficulties;
  /** 单人练习局明牌显示对手手牌开关（仅单人练习房允许开启，好友房强制关闭）。 */
  revealOpponentHands?: boolean;
  /** @deprecated 已移除 AI 深度思考，仅保留可选字段兼容旧客户端消息。 */
  aiThinkingMode?: boolean;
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

export interface AdminUserSummary {
  id: string;
  username: string;
  catName: string;
  breed: CatBreedId;
  stats: UserStats;
  createdAt: string;
  isAdmin: boolean;
  authType: 'local' | 'firebase';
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
  types: string[]; // 大四喜, 中途四喜, 板板胡, 缺一色, 六六顺
  tiles: TileCode[];
  dice?: [number, number];
  scoreDeltas?: [number, number, number, number];
}

export interface TingCandidate {
  tile: TileCode;
  remaining: number;
  isDaHu: boolean;
  fanNames: string[];
  modeTag: 'self_draw_only' | 'dahu_can_catch' | 'any';
}

export type SelfAction = 'hu' | 'pass' | 'an_gang' | 'bu_gang' | 'kai_shai' | 'midway_sixi' | 'qishou_hu' | 'haidi';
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
  /** 响应触发来源：普通弃牌 / 开骰杠上炮 / 加杠抢杠胡 */
  reactionSource?: 'discard' | 'gang_pao' | 'rob';
  /** 杠上炮时展示本次开骰亮出的全部补张牌 */
  revealedTiles?: TileCode[];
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

export type SettlementWinSource =
  | 'self'
  | 'flower'
  | 'discard'
  | 'rob'
  | 'gang_pao'
  | 'haidi_self'
  | 'haidi_pao'
  | 'draw';

/** 结算时按玩家生成的独立不可变牌型快照，防止下一局初始化覆盖 */
export interface SettlementPlayerSnapshot {
  seatIndex: number;
  username: string;
  catConfig: CatConfig;
  isDealer: boolean;
  finalScore: number;
  scoreDelta: number;
  /** 最终纯暗手（不含已单独分离展示的胡牌张） */
  concealedHand: TileCode[];
  /** 副露深拷贝快照 */
  melds: Meld[];
  /** 最终摸牌（若有） */
  finalDrawnTile: TileCode | null;
  /** 赢家单独展示的胡牌张；非赢家为 null */
  winningTile: TileCode | null;
  /** 本局身份：自摸 / 点炮胡 / 放炮 / 普通 */
  roleTag: 'self_draw' | 'catch_hu' | 'loser' | 'none';
  fanNames: string[];
  basePoints: number;
  /** 本局纯胡牌收支（不含起手胡与中途四喜） */
  winDelta?: number;
  /** 本局起手胡与中途四喜即时净收支 */
  bonusDelta?: number;
  /** 流局时的真实听口（绝不伪造胡牌） */
  tingWaits?: TileCode[];
}

export interface MatchRoundSummary {
  roundNumber: number;
  winSource: SettlementWinSource;
  winnerSeats: number[];
  loserSeat: number | null;
  fanNames: string[];
  scoreDeltas: [number, number, number, number];
}

export interface MatchPlayerSummary {
  seatIndex: number;
  username: string;
  catConfig: CatConfig;
  rank: number;
  startScore: number;
  finalScore: number;
  netDelta: number;
  outcome: 'win' | 'loss' | 'draw';
  winsCount: number;
  selfDrawCount: number;
  daHuCount: number;
  dianPaoCount: number;
  sixiCount: number;
  maxSingleWin: number;
}

export interface MatchSummary {
  totalRounds: number;
  completedRounds: number;
  drawRounds: number;
  championSeats: number[];
  players: MatchPlayerSummary[];
  rounds: MatchRoundSummary[];
}

export interface RoundSettlement {
  /** 本次结算唯一标识，用于客户端/云端防重复入账 */
  settlementId?: string;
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
  /** 单次胡牌合计收支（流局全 0） */
  winScoreDeltas?: [number, number, number, number];
  /** 起手胡与中途四喜即时奖励净收支 */
  bonusScoreDeltas?: [number, number, number, number];
  allHands: TileCode[][];
  allMelds: Meld[][];
  qishouRecords: QishouHuClaim[];
  isMatchOver?: boolean;
  /** 本局庄家座位快照 */
  roundDealerSeat?: number;
  /** 细粒度胡牌/流局来源 */
  winSource?: SettlementWinSource;
  /** 本局相关骰子点数（含开骰） */
  dice?: [number, number];
  /** 开骰者座位（杠上开花 / 杠上炮） */
  gangRevealSeat?: number | null;
  /** 实际开骰亮出的 0~4 张牌 */
  gangRevealTiles?: TileCode[];
  /** 海底牌（海底捞月 / 海底炮） */
  seaTile?: TileCode | null;
  /** 四家独立不可变结算牌型快照 */
  playerSnapshots?: SettlementPlayerSnapshot[];
  /** 打完设定局数后的整场自动总结算（仅终局附带） */
  matchSummary?: MatchSummary;
}

export interface PaipuActionEvent {
  seq: number;
  seat: number;
  type:
    | 'discard'
    | 'chi'
    | 'peng'
    | 'an_gang'
    | 'ming_gang'
    | 'bu_gang'
    | 'kai_shai'
    | 'sixi'
    | 'qishou'
    | 'haidi'
    | 'hu';
  tile?: TileCode;
  tiles?: TileCode[];
  fromSeat?: number;
  dice?: [number, number];
  label?: string;
}

export interface AIActionCandidate {
  id: number;
  actionType:
    | 'discard'
    | 'an_gang'
    | 'bu_gang'
    | 'kai_shai'
    | 'midway_sixi'
    | 'chi'
    | 'peng'
    | 'gang'
    | 'hu'
    | 'pass'
    | 'qishou_hu'
    | 'haidi';
  label: string;
  tile?: TileCode;
  chiPair?: [TileCode, TileCode];
  isTing?: boolean;
  prob: number;
  logit: number;
  /** 模型动作期望收益（真实净分尺度，缺省为 undefined） */
  qValue?: number;
  /** 相比 AI 一选的动作期望分差（>=0，越小越好） */
  qLoss?: number;
  /** 出牌动作的点炮风险估计（0~1） */
  danger?: number;
}

export interface OpponentRadarWait {
  tile: TileCode;
  label: string;
  prob: number;
  isDaHu: boolean;
}

export interface OpponentRadarEntry {
  seatIndex: number;
  relSeat: 1 | 2 | 3;
  relLabel: '下家' | '对家' | '上家';
  handCount: number;
  meldCount: number;
  isKaiShaiLocked: boolean;
  styleTag: string;
  tenpaiProb: number;
  threatLevel: 'high' | 'medium' | 'low';
  topWaits: OpponentRadarWait[];
}

export interface HandTileRiskEntry {
  tile: TileCode;
  label: string;
  risk: number;
  level: 'danger' | 'warn' | 'safe';
}

export interface TileReadingRadar {
  turnId: number;
  modelName?: string;
  worlds: number;
  radarMs: number;
  opponents: OpponentRadarEntry[];
  dangerHandTiles: HandTileRiskEntry[];
}

export interface AIAdviceResult {
  turnId: number;
  turnPhase: RoomStateSnapshot['turnPhase'];
  seatIndex: number;
  modelName: string;
  expectedValue: number;
  candidates: AIActionCandidate[];
  /** 当前手牌的点炮危险张评估（来自模型 danger 头，仅出牌阶段且单人练习房返回）。 */
  dangerHandTiles?: HandTileRiskEntry[];
}

export type AIDecisionRating = 'match' | 'good' | 'inaccuracy' | 'blunder';

export interface ReviewUkeireTile {
  tile: TileCode;
  remaining: number;
  isDaHu?: boolean;
}

export interface ReviewRouteShanten {
  normal: number;
  qiDui: number;
  jiangJiang: number;
  qingYiSe: number;
  qingYiSeSuit: number;
  pengPeng: number;
}

export interface ReviewUkeireSummary {
  /** 动作后的向听数（0 = 听牌，1 = 1向听，...） */
  shanten: number;
  /** 有效进张门数（仍有剩余张数的牌种数） */
  types: number;
  /** 有效进张总剩余张数 */
  totalCount: number;
  /** 具体有效进张牌与各自剩余张数 */
  tiles: ReviewUkeireTile[];
  /** 吃/碰后模拟最优打出的牌（用于展示副露后牌效） */
  followupDiscard?: TileCode;
  /** 五大路线各自向听数（平胡258将/七对/将将胡/清一色/碰碰胡） */
  routes?: ReviewRouteShanten;
  /** 1向听时的二阶好形听牌率（进张后可听 >=2 门且 >=6 张的加权比例，0~1） */
  goodShapeRate?: number;
}

export interface ReviewOpponentContext {
  seatIndex: number;
  relSeat: 1 | 2 | 3;
  relLabel: '下家' | '对家' | '上家';
  score: number;
  handCount: number;
  discards: TileCode[];
  melds: Meld[];
  isKaiShaiLocked: boolean;
  /** 模型基于公开信息估计的该家听牌概率 (0~1) */
  tenpaiProb?: number;
  /** 模型基于公开信息估计的威胁等级 */
  threatLevel?: 'high' | 'medium' | 'low';
  /** 模型估计的该家最可能听口（最多 4 张，公开信息推导） */
  topWaits?: OpponentRadarWait[];
}

export interface ReviewTableContext {
  myScore: number;
  isDealer: boolean;
  dealerSeat: number;
  opponents: ReviewOpponentContext[];
}

export interface ReviewActionEval {
  id: number;
  actionType: AIActionCandidate['actionType'];
  label: string;
  tile?: TileCode;
  chiPair?: [TileCode, TileCode];
  isTing?: boolean;
  prob: number;
  qValue?: number;
  qLoss?: number;
  danger?: number;
}

export interface ReviewOracleOpponentWait {
  seatIndex: number;
  relSeat: 1 | 2 | 3;
  relLabel: '下家' | '对家' | '上家';
  isTenpai: boolean;
  waits: { tile: TileCode; isDaHu?: boolean }[];
}

export interface DeepRolloutActionStat {
  actionId: number;
  label: string;
  tile?: TileCode;
  worlds: number;
  meanNet: number;
  winRate: number;
  dealInRate: number;
  dahuRate: number;
}

export interface DeepRolloutResult {
  step: number;
  worlds: number;
  elapsedMs: number;
  actions: DeepRolloutActionStat[];
}

export interface PaipuAIDecisionReview {
  step: number;
  turnPhase: 'qishou' | 'discard' | 'react' | 'haidi';
  wallRemaining: number;
  playerActionId: number;
  playerActionLabel: string;
  playerTile?: TileCode;
  playerProb: number;
  top1: AIActionCandidate;
  candidates: AIActionCandidate[];
  expectedValue: number;
  valueDelta: number;
  logitGap: number;
  rating: AIDecisionRating;
  /** 当时的暗手牌（不含刚摸入的 drawnTile，按牌码升序） */
  hand?: TileCode[];
  /** 出牌阶段刚摸进来的那张牌（吃碰后或非摸牌阶段为 null） */
  drawnTile?: TileCode | null;
  /** 响应阶段他家打出触发吃/碰/杠/胡的牌 */
  offeredTile?: TileCode;
  /** 当时本人已有的副露 */
  melds?: Meld[];
  /** 当时四家桌面公开上下文（河牌、副露、锁听与模型威胁估计） */
  tableContext?: ReviewTableContext;
  /** 当前局面全部合法动作的 AI 偏好、Q 值差与放铳率（供手牌热力图与 What-If 探索） */
  allActions?: ReviewActionEval[];
  /** 事后上帝视角：当时三家真实暗手是否听牌及真实听口（仅复盘查看，绝不参与局内推理） */
  oracleOppWaits?: ReviewOracleOpponentWait[];
  /** 按需触发的多世界无透视深度推演验证结果 */
  deepRollout?: DeepRolloutResult;
  /** 玩家所选动作后的向听与有效进张 */
  playerUkeire?: ReviewUkeireSummary;
  /** AI 一选动作后的向听与有效进张 */
  top1Ukeire?: ReviewUkeireSummary;
  /** 相比 AI 一选的动作期望分差（正数表示少赚/多亏的真实分数，需模型提供 action_q）。 */
  qLoss?: number;
  /** 玩家所打牌的点炮风险估计（0~1，仅出牌阶段有值）。 */
  playerDanger?: number;
  /** AI 一选所打牌的点炮风险估计（0~1，仅出牌阶段有值）。 */
  top1Danger?: number;
  /** 当时手牌中的警戒/高危危险张列表（由模型 danger 头导出，仅出牌阶段）。 */
  dangerTiles?: HandTileRiskEntry[];
  /** 人话复盘教练标签（如「防炮提醒」「吃碰后患」「错失听牌」「精准防守」「关键胜负手」）。 */
  coachTags?: string[];
  /** 人话复盘教练单步点评。 */
  coachComment?: string;
}

export type AIReviewGrade = 'S+' | 'S' | 'A' | 'B' | 'C';

export interface AIReviewPhaseStat {
  phase: 'discard' | 'react' | 'special';
  label: string;
  total: number;
  matches: number;
  blunders: number;
  totalQLoss: number;
}

export interface PaipuAIReview {
  modelName: string;
  totalDecisions: number;
  top1Matches: number;
  top3Matches: number;
  agreementRate: number;
  top3Rate: number;
  blunderCount: number;
  inaccuracyCount: number;
  goodCount: number;
  /** 本局全部自由决策累计预期亏损分 */
  totalQLoss?: number;
  /** 每手平均预期亏损分 */
  avgQLoss?: number;
  /** 综合表现评级 */
  grade?: AIReviewGrade;
  /** 按决策阶段汇总的准确度与亏损分 */
  phaseStats?: AIReviewPhaseStat[];
  /** 整局人话复盘教练总评。 */
  coachSummary?: string;
  /** 本局最值得复盘的最大转折手编号（对应 decisions[i].step）。 */
  keyTurningStep?: number;
  decisions: PaipuAIDecisionReview[];
}

export interface PaipuAIReviewSummary {
  modelName: string;
  totalDecisions: number;
  top1Matches: number;
  top3Matches: number;
  agreementRate: number;
  top3Rate: number;
  blunderCount: number;
  inaccuracyCount: number;
  goodCount: number;
  totalQLoss?: number;
  avgQLoss?: number;
  grade?: AIReviewGrade;
  phaseStats?: AIReviewPhaseStat[];
  tagLosses?: Record<string, { count: number; totalQLoss: number }>;
  coachSummary?: string;
  keyTurningStep?: number;
}

export interface PaipuListSummary {
  id: string;
  userId: string;
  playedAt: string;
  roomCode: string;
  isSinglePlayer: boolean;
  roundNumber: number;
  totalRounds: number;
  mySeat: number;
  dealerSeat: number;
  settings: {
    birdCount: 0 | 2 | 4 | 6;
    kamoMode: boolean;
  };
  winSource: SettlementWinSource;
  winnerSeats: number[];
  loserSeat: number | null;
  fanNames: string[];
  myScoreDelta: number;
  myFinalScore: number;
  myOutcome: 'win' | 'loss' | 'draw';
  myDaHu: boolean;
  actionCount: number;
  aiReviewSummary?: PaipuAIReviewSummary;
}

export interface PaipuRecord {
  id: string;
  userId: string;
  playedAt: string;
  roomCode: string;
  isSinglePlayer: boolean;
  roundNumber: number;
  totalRounds: number;
  mySeat: number;
  dealerSeat: number;
  settings: {
    birdCount: 0 | 2 | 4 | 6;
    kamoMode: boolean;
  };
  winSource: SettlementWinSource;
  winnerSeats: number[];
  loserSeat: number | null;
  fanNames: string[];
  myScoreDelta: number;
  myFinalScore: number;
  myOutcome: 'win' | 'loss' | 'draw';
  scoreDeltas: [number, number, number, number];
  openingHands: [TileCode[], TileCode[], TileCode[], TileCode[]];
  playerSnapshots: SettlementPlayerSnapshot[];
  birds: Bird[];
  dice?: [number, number];
  gangRevealSeat?: number | null;
  gangRevealTiles?: TileCode[];
  seaTile?: TileCode | null;
  qishouRecords: QishouHuClaim[];
  actions: PaipuActionEvent[];
  aiReview?: PaipuAIReview;
}

export interface ClientPlayerView {
  /** 好友包厢本场净失分的局数，仅在房间内显示。 */
  paperStripCount?: number;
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
  qishouRevealTiles?: TileCode[];
  qishouRevealTypes?: string[];
  qishouRevealTurnsLeft?: number;
  isKaiShaiLocked: boolean;
  mustDiscardDrawnTile: boolean;
  gangRevealTiles?: TileCode[];
  /** 猫的情绪（恐惧/犹豫/心情 0–100），由模型每巡换算，所有人可见；还没算过时为空 */
  emotion?: SeatEmotion;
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
  turnPhase: 'qishou' | 'discard' | 'react' | 'haidi';
  turnDeadline: number; // epoch ms
  turnDurationSec: number;
  players: ClientPlayerView[];
  spectators: SpectatorEntity[];
  viewerRole: 'player' | 'spectator';
  viewerSeat: number; // 0..3 for players, or focused seat for spectator
  myReaction: PendingReaction | null;
  mySelfActions: SelfActionOptions | null;
  myQishouTypes?: string[] | null;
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
  /** 丢纸团：被砸的猫误以为是这个座位（服务器座位号）的猫干的，两只猫随后对峙 */
  blameSeat?: number;
  /** 狗叫：胡牌结算输分自动触发的原因 */
  dogReason?: 'lose';
}

export interface TauntEvent {
  id: string;
  actorType: 'seat' | 'spectator';
  actorId: string;
  tauntId: TauntId;
  bubbleText: string | null;
  timestamp: number;
}

// ==================== 长沙麻将「何切训练营」类型 ====================

export type HeqieCategory =
  | 'efficiency'
  | 'jiang258'
  | 'dahu'
  | 'kamo_compare'
  | 'defense'
  | 'calls'
  | 'mistake'
  | 'daily'
  | 'custom';

export type HeqieDifficulty = '入门' | '进阶' | '挑战';

export interface HeqieActionOption {
  id: number;
  actionType: AIActionCandidate['actionType'];
  label: string;
  tile?: TileCode;
  chiPair?: [TileCode, TileCode];
  isTing?: boolean;
  prob: number;
  qValue?: number;
  qLoss?: number;
  danger?: number;
  ukeire?: ReviewUkeireSummary;
  rating: AIDecisionRating;
  trapTag?: string;
}

export interface HeqieQuestionItem {
  id: string;
  source: 'curated' | 'mistake' | 'random' | 'daily' | 'custom';
  category: HeqieCategory;
  categoryLabel: string;
  difficulty: HeqieDifficulty;
  title: string;
  prompt: string;
  turnPhase: 'qishou' | 'discard' | 'react' | 'haidi';
  settings: {
    kamoMode: boolean;
    birdCount: 0 | 2 | 4 | 6;
  };
  wallRemaining: number;
  mySeat: number;
  dealerSeat: number;
  hand: TileCode[];
  drawnTile: TileCode | null;
  offeredTile?: TileCode;
  melds: Meld[];
  tableContext?: ReviewTableContext;
  /** 全部合法选项的完整评估（按推荐度降序） */
  options: HeqieActionOption[];
  bestActionId: number;
  expectedValue?: number;
  coachSummary: string;
  /** 可选配对题 ID（用于卡摸 vs 常规同一手牌对照题） */
  pairedQuestionId?: string;
  pairedHint?: string;
  /** 若来自牌谱错题本，记录当时玩家的原选择与牌谱信息 */
  mistakeMeta?: {
    paipuId: string;
    step: number;
    playedAt: string;
    originalActionId: number;
    originalActionLabel: string;
    originalRating: AIDecisionRating;
    originalQLoss?: number;
  };
  /** 每日一题全服选牌分布（提交后返回） */
  communityStats?: {
    totalSubmissions: number;
    byActionId: Record<string, number>;
  };
  /** 每日一题是否已答过 */
  userPreviousActionId?: number;
  /** 若可从这手接管残局试打，携带种子与视角元数据 */
  sandboxSeed?: number;
}

export interface HeqieDailyBundle {
  dateKey: string;
  questions: HeqieQuestionItem[];
  completedCount: number;
}

export interface HeqieSandboxState {
  sessionId: string;
  mode: 'player' | 'ai';
  initialActionLabel: string;
  stepsPlayed: number;
  isTerminal: boolean;
  wallRemaining: number;
  mySeat: number;
  dealerSeat: number;
  settings: { kamoMode: boolean; birdCount: 0 | 2 | 4 | 6 };
  turnPhase: 'qishou' | 'discard' | 'react' | 'haidi' | 'end';
  hand: TileCode[];
  drawnTile: TileCode | null;
  offeredTile?: TileCode;
  melds: Meld[];
  tableContext: ReviewTableContext;
  legalActions: {
    id: number;
    actionType: AIActionCandidate['actionType'];
    label: string;
    tile?: TileCode;
    chiPair?: [TileCode, TileCode];
    isTing?: boolean;
  }[];
  recentEvents: string[];
  result?: {
    myNet: number;
    winSource: string;
    fanNames: string[];
    winnerSeats: number[];
    loserSeat: number | null;
    scoreDeltas: [number, number, number, number];
  };
}
