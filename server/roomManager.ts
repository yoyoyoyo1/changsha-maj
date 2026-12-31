import crypto from 'node:crypto';
import type { WebSocket } from 'ws';
import { createRandomAICat } from '../src/shared/catBreeds.ts';
import {
  DEFAULT_AI_DIFFICULTY,
  getSeatAIDifficulty,
  getSpectatorSeatPose,
  normalizeAIProfile,
  normalizeSeatAIProfiles,
  normalizeTotalRounds,
  normalizeWatchedSeat,
  shouldRevealSeatHand,
} from '../src/shared/matchConfig.ts';
import {
  isTing,
  canKaiShai,
  calculateTingInfo,
  scoreQishouDice,
  scoreSiXiDice,
  canMingGang,
  canPeng,
  consumeRevealTiles,
  countTiles,
  createShuffledDeck,
  evaluateQishouHu,
  getQishouRevealTiles,
  mergeRevealTiles,
  sortTiles,
  validateTileConservation,
} from '../src/shared/mahjongRules.ts';
import { bestReveal, collectReactions, fullHand, scoreClaims, selfActions, takeTile } from '../src/mahjong-core/engine/roundRules.ts';
import { buildActionSpace, decodeAction, encodeAction, type ActionSpace } from '../src/mahjong-core/engine/actionSpace.ts';
import { collectSeatRevealedTiles, type Action, type DiscardHistoryEntry } from '../src/mahjong-core/engine/state.ts';
import type { PlayerView } from '../src/mahjong-core/features/encoder.ts';
import { buildTileReadingRadar } from '../src/mahjong-core/ai/monteCarlo.ts';
import { loadOrBuildSuitTable } from '../src/mahjong-core/inference/nodePolicy.ts';
import {
  analyzeRoundDecisions,
  buildAIAdvice,
  loadGamePolicyByProfile,
  policyMatchesProfile,
  predictWithThinking,
  type GameAIPolicy,
  type GameAIPrediction,
  type GameAIStatus,
  type RecordedDecisionSample,
} from './aiPolicy.ts';
import {
  chooseAIDiscardEx,
  chooseAIReaction,
  chooseAISelfGang,
  computeAIThinkDelayMs,
  shouldAIDrawSea,
  type AIObservation,
} from '../src/shared/mahjongAI.ts';
import { openWall, dealOpening, drawGangReplacementTiles, validWallSlots } from '../src/shared/wall.ts';
import type {
  AIAdviceResult,
  AIProfileId,
  ReactionAction,
  SelfAction,
  WinDetail,
  CatBreedId,
  CatConfig,
  ClientPlayerView,
  FightEvent,
  FightMoveId,
  LastActionAnim,
  MatchPlayerSummary,
  MatchRoundSummary,
  MatchSummary,
  Meld,
  PaipuActionEvent,
  PaipuRecord,
  PendingReaction,
  QishouHuClaim,
  RoomSettings,
  RoomStateSnapshot,
  RoundSettlement,
  SelfActionOptions,
  SettlementPlayerSnapshot,
  SettlementWinSource,
  SpectatorEntity,
  TauntEvent,
  TauntId,
  TileCode,
  TileReadingRadar,
  UserProfile,
} from '../src/shared/types.ts';
import { computeSeatEmotion, type SeatEmotion } from '../src/shared/catEmotion.ts';
import { teahouseStore } from './store.ts';

interface InternalSeat {
  seatIndex: number;
  userId: string | null;
  username: string;
  isAI: boolean;
  isConnected: boolean;
  isManaged: boolean;
  catConfig: CatConfig;
  score: number;
  ready: boolean;
  hand: TileCode[]; // concealed tiles EXCEPT drawnTile
  drawnTile: TileCode | null; // rightmost separated tile
  melds: Meld[];
  discards: TileCode[];
  discardTedashi: boolean[];
  qishouDeclared: string[];
  sixiDeclaredTiles: TileCode[];
  qishouRevealTiles: TileCode[];
  qishouRevealTypes: string[];
  qishouRevealTurnsLeft: number;
  hadFirstTurn: boolean;
  isKaiShaiLocked: boolean;
  gangRevealTiles: TileCode[];
}

interface PendingReactChoice {
  seat: number;
  action: ReactionAction;
  chiPair?: [TileCode, TileCode];
}

interface ClientConn {
  ws: WebSocket;
  userId: string;
  username: string;
  roomCode: string;
}

interface InternalMatchSeatStats {
  winsCount: number;
  selfDrawCount: number;
  daHuCount: number;
  dianPaoCount: number;
  sixiCount: number;
  maxSingleWin: number;
}

function createEmptyMatchSeatStats(): [
  InternalMatchSeatStats,
  InternalMatchSeatStats,
  InternalMatchSeatStats,
  InternalMatchSeatStats,
] {
  const mk = (): InternalMatchSeatStats => ({
    winsCount: 0,
    selfDrawCount: 0,
    daHuCount: 0,
    dianPaoCount: 0,
    sixiCount: 0,
    maxSingleWin: 0,
  });
  return [mk(), mk(), mk(), mk()];
}

interface InternalRoom {
  roomCode: string;
  hostUserId: string;
  isSinglePlayer: boolean;
  isWatchAIOnly: boolean;
  phase: 'lobby' | 'playing' | 'round_end';
  settings: RoomSettings;
  roundNumber: number;
  dealerSeat: number;
  dice: [number, number];
  wall: TileCode[];
  totalWall: number;
  currentTurnSeat: number;
  turnPhase: RoomStateSnapshot['turnPhase'];
  turnId: number;
  wallSlots: number[];
  passedSelfHu: boolean;
  qishouQueue: { seat: number; types: string[] }[];
  seaQueue: number[];
  seaTile?: TileCode;
  seaDrawerSeat?: number;
  turnDeadline: number;
  turnDurationSec: number;
  seats: [InternalSeat, InternalSeat, InternalSeat, InternalSeat];
  spectators: Map<string, SpectatorEntity>;
  clients: Map<string, ClientConn>;
  lastDiscard: RoomStateSnapshot['lastDiscard'];

  pendingReactions: Map<number, PendingReaction>;
  submittedReactions: Map<number, PendingReactChoice>;
  pendingBuGang: { seat: number; tile: TileCode; kaiShai: boolean } | null;

  qishouRecords: QishouHuClaim[];
  discardHistory: DiscardHistoryEntry[];
  roundStartScores: number[];
  matchStartScores: [number, number, number, number];
  matchSeatStats: [
    InternalMatchSeatStats,
    InternalMatchSeatStats,
    InternalMatchSeatStats,
    InternalMatchSeatStats,
  ];
  matchRoundHistory: MatchRoundSummary[];
  roundOpeningHands: [TileCode[], TileCode[], TileCode[], TileCode[]];
  roundActions: PaipuActionEvent[];
  roundDecisionLogs: [
    RecordedDecisionSample[],
    RecordedDecisionSample[],
    RecordedDecisionSample[],
    RecordedDecisionSample[],
  ];
  lastAnim: LastActionAnim | null;
  animSeq: number;
  settlement: RoundSettlement | null;
  turnTimer: ReturnType<typeof setTimeout> | null;
  aiTimer: ReturnType<typeof setTimeout> | null;
  cleanupTimer: ReturnType<typeof setTimeout> | null;
  offlineTimers: Map<string, ReturnType<typeof setTimeout>>;
  fightTimers: Set<ReturnType<typeof setTimeout>>;
  recentRequestIds: Set<string>;
  turnStartedAt: number;
  activeFights: Map<string, FightEvent>;
  fightCooldowns: Map<string, number>;
  /** 四个座位的情绪（恐惧/犹豫/心情），每巡由模型刷新，所有人可见 */
  seatEmotions: (SeatEmotion | null)[];
  /** 每个座位上次推理的 value，用来算摸牌前后的心情变化 */
  emotionPrevValue: (number | null)[];
  /** 每个座位最近一次摸牌带来的 value 变化（轮到别人时沿用） */
  emotionDelta: number[];
  /** 单回合神经网络推理结果与并发合并缓存（情绪/AI 决策/AI 一选/局末复盘共享，避免同回合重复前向计算） */
  turnPredCache: {
    turnId: number;
    preds: Map<number, GameAIPrediction>;
    inFlight: Map<number, Promise<GameAIPrediction | undefined>>;
  };
  /** 规则模式下 beginDiscardPhase 预计算的出牌建议，供 executeRuleDiscardTurn 复用 */
  cachedRuleDiscard: { turnId: number; seat: number; tile: TileCode } | null;
  createdAt: number;
}

const DISCARD_TIMEOUT_SEC = 15;
const REACT_TIMEOUT_SEC = 10;
const SOLO_AI_DISCARD_TIMEOUT_SEC = 25;
const SOLO_AI_REACT_TIMEOUT_SEC = 15;
// 给飞牌、伸爪及语音播报留出同步缓冲时间，避免动作过快抢跑。
const ACTION_ANIMATION_MS = 480;
/** 主动让出一次事件循环，保证 WebSocket 状态包先刷出后再跑 CPU 密集的纯 JS ONNX 推理 */
const yieldEventLoop = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

// Teahouse floor collision geometry (matches 3D scene!)
const ROOM_HALF_SIZE = 7.2;
const TABLE_KEEP_OUT = 2.95; // Keeps spectator cats strictly outside stools & mahogany table rim

function clampSpectatorPosition(x: number, z: number): { x: number; z: number } {
  let cx = Math.max(-ROOM_HALF_SIZE, Math.min(ROOM_HALF_SIZE, x));
  let cz = Math.max(-ROOM_HALF_SIZE, Math.min(ROOM_HALF_SIZE, z));
  if (Math.abs(cx) < TABLE_KEEP_OUT && Math.abs(cz) < TABLE_KEEP_OUT) {
    const dx = TABLE_KEEP_OUT - Math.abs(cx);
    const dz = TABLE_KEEP_OUT - Math.abs(cz);
    if (dx < dz) {
      cx = cx >= 0 ? TABLE_KEEP_OUT : -TABLE_KEEP_OUT;
    } else {
      cz = cz >= 0 ? TABLE_KEEP_OUT : -TABLE_KEEP_OUT;
    }
  }
  return { x: Number(cx.toFixed(3)), z: Number(cz.toFixed(3)) };
}

function generateRoomCode(existing: Set<string>): string {
  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  for (let i = 0; i < 40; i++) {
    let code = '';
    for (let j = 0; j < 6; j++) code += chars[crypto.randomInt(0, chars.length)];
    if (!existing.has(code)) return code;
  }
  return `YL${crypto.randomInt(1000, 9999)}`;
}

function createEmptySeat(seatIndex: number, excludeBreeds: CatBreedId[]): InternalSeat {
  const aiCat = createRandomAICat(excludeBreeds);
  return {
    seatIndex,
    userId: null,
    username: aiCat.name,
    isAI: true,
    isConnected: true,
    isManaged: false,
    catConfig: aiCat,
    score: 100,
    ready: true,
    hand: [],
    drawnTile: null,
    melds: [],
    discards: [],
    discardTedashi: [],
    qishouDeclared: [],
    sixiDeclaredTiles: [],
    qishouRevealTiles: [],
    qishouRevealTypes: [],
    qishouRevealTurnsLeft: 0,
    hadFirstTurn: false,
    isKaiShaiLocked: false,
    gangRevealTiles: [],
  };
}

export class RoomManager {
  private rooms = new Map<string, InternalRoom>();
  private watchdogInterval: ReturnType<typeof setInterval>;
  private store: Pick<typeof teahouseStore, 'recordRoundStats' | 'recordFightStat'> &
    Partial<Pick<typeof teahouseStore, 'savePaipuRecord' | 'updatePaipuAIReview'>>;
  private aiPolicy: GameAIPolicy | null = null;
  private defaultPolicyPromise: Promise<GameAIPolicy | null> | null = null;
  private loadedFallbackPolicy: GameAIPolicy | null = null;
  private aiPredictions = 0;
  private aiFallbacks = 0;
  private pendingReviewsByUser = new Map<string, Set<Promise<void>>>();

  /** 轮询仅兜底处理超时动作，正常推进由各房间计时器负责。 */
  constructor(
    store: Pick<typeof teahouseStore, 'recordRoundStats' | 'recordFightStat'> &
      Partial<Pick<typeof teahouseStore, 'savePaipuRecord' | 'updatePaipuAIReview'>> = teahouseStore,
    aiPolicy: GameAIPolicy | null = null,
  ) {
    this.store = store;
    this.aiPolicy = aiPolicy;
    // Periodic safety watchdog so NO active room can EVER stall in 'discard' or 'react' phase!
    this.watchdogInterval = setInterval(() => this.sweepStalledRooms(), 2500);
    if (typeof this.watchdogInterval.unref === 'function') {
      this.watchdogInterval.unref();
    }
  }

  /** 注入或切换实战 AI 神经网络策略（传 null 回退内置规则策略）。 */
  setAIPolicy(policy: GameAIPolicy | null): void {
    this.aiPolicy = policy;
  }

  getAIPolicy(): GameAIPolicy | null {
    return this.aiPolicy ?? this.loadedFallbackPolicy;
  }

  /** 按需确保神经网络策略已就绪，供复盘重算与何切训练营复用单份常驻模型。 */
  async ensureAIPolicy(): Promise<GameAIPolicy | null> {
    if (this.aiPolicy) return this.aiPolicy;
    if (this.loadedFallbackPolicy) return this.loadedFallbackPolicy;
    if (!this.defaultPolicyPromise) {
      this.defaultPolicyPromise = loadGamePolicyByProfile(DEFAULT_AI_DIFFICULTY)
        .then((loaded) => {
          if (loaded) {
            this.loadedFallbackPolicy = loaded;
          } else {
            this.defaultPolicyPromise = null;
          }
          return loaded;
        })
        .catch(() => {
          this.defaultPolicyPromise = null;
          return null;
        });
    }
    return await this.defaultPolicyPromise;
  }

  getAIStatus(): GameAIStatus {
    return {
      mode: this.aiPolicy ? 'onnx' : 'rule',
      name: this.aiPolicy?.name ?? 'rule-heuristic',
      modelPath: this.aiPolicy?.modelPath ?? null,
      epoch: this.aiPolicy?.info?.epoch ?? this.aiPolicy?.info?.iter ?? null,
      sha256: this.aiPolicy?.info?.sha256 ?? null,
      predictions: this.aiPredictions,
      fallbacks: this.aiFallbacks,
    };
  }

  /** 释放轮询、所有房间定时器及按需加载的扩展 AI 策略。 */
  destroy(): void {
    clearInterval(this.watchdogInterval);
    for (const room of Array.from(this.rooms.values())) {
      this.cleanupRoomNow(room);
    }
    const pending = this.defaultPolicyPromise;
    this.defaultPolicyPromise = null;
    this.loadedFallbackPolicy = null;
    if (pending) {
      void pending
        .then((policy) => {
          if (policy && policy !== this.aiPolicy) return policy.release();
        })
        .catch(() => {});
    }
  }

  /** 快速判断该房间当前 AI 难度是否应走神经网络推理（不再因加载失败的 null Promise 卡死为 true）。 */
  private shouldUseNeuralPolicyForRoom(_room: InternalRoom): boolean {
    return Boolean(this.aiPolicy || this.loadedFallbackPolicy);
  }

  /** 单模型各档位共享同一份常驻 Gen 4.2 策略实例（单次加载防重复，失败或禁用时不残留脏缓存）。 */
  async resolveRoomAIPolicy(room: InternalRoom): Promise<GameAIPolicy | null> {
    const profile = normalizeAIProfile(room.settings.aiProfile);
    if (this.aiPolicy && policyMatchesProfile(this.aiPolicy, profile)) return this.aiPolicy;
    if (this.loadedFallbackPolicy) return this.loadedFallbackPolicy;

    if (!this.defaultPolicyPromise) {
      this.defaultPolicyPromise = loadGamePolicyByProfile(profile)
        .then((loaded) => {
          if (loaded) {
            this.loadedFallbackPolicy = loaded;
          } else {
            this.defaultPolicyPromise = null;
          }
          return loaded;
        })
        .catch((err) => {
          this.defaultPolicyPromise = null;
          console.error(`[RoomManager] Failed to load AI profile ${profile}:`, err);
          return null;
        });
    }
    const loaded = await this.defaultPolicyPromise;
    return loaded ?? this.aiPolicy;
  }

  /** 按 (turnId, seatIdx) 复用或合并并发 ONNX 前向计算，消除情绪/决策/AI一选/复盘的重复推理。 */
  private async predictSeatsForTurn(
    room: InternalRoom,
    policy: GameAIPolicy,
    turnId: number,
    seats: number[],
    views: PlayerView[],
  ): Promise<(GameAIPrediction | undefined)[]> {
    if (turnId !== room.turnId || turnId < room.turnPredCache.turnId) {
      return new Array(seats.length);
    }
    if (room.turnPredCache.turnId !== turnId) {
      room.turnPredCache = { turnId, preds: new Map(), inFlight: new Map() };
    }
    const cache = room.turnPredCache;
    const results: (GameAIPrediction | undefined)[] = new Array(seats.length);
    const waitList: Array<{ idx: number; promise: Promise<GameAIPrediction | undefined> }> = [];
    const missIndices: number[] = [];

    for (let i = 0; i < seats.length; i++) {
      const seat = seats[i];
      const hit = cache.preds.get(seat);
      if (hit) {
        results[i] = hit;
        continue;
      }
      const flying = cache.inFlight.get(seat);
      if (flying) {
        waitList.push({ idx: i, promise: flying });
        continue;
      }
      missIndices.push(i);
    }

    if (missIndices.length > 0) {
      const batchViews = missIndices.map((idx) => views[idx]);
      const batchPromise = policy.predict(batchViews);
      for (let k = 0; k < missIndices.length; k++) {
        const idx = missIndices[k];
        const seat = seats[idx];
        const perSeat = batchPromise
          .then((preds) => {
            const p = preds[k];
            if (p && room.turnPredCache === cache) cache.preds.set(seat, p);
            return p;
          })
          .catch(() => undefined)
          .finally(() => {
            if (room.turnPredCache === cache) cache.inFlight.delete(seat);
          });
        cache.inFlight.set(seat, perSeat);
      }
      // 触发批处理，错误由上层按需感知
      const settled = await batchPromise;
      for (let k = 0; k < missIndices.length; k++) {
        results[missIndices[k]] = settled[k];
      }
    }

    if (waitList.length > 0) {
      const waited = await Promise.all(waitList.map((w) => w.promise));
      for (let k = 0; k < waitList.length; k++) {
        if (results[waitList[k].idx] === undefined) {
          results[waitList[k].idx] = waited[k];
        }
      }
    }

    return results;
  }

  /** 定时防抖追踪房间内部短定时器，销毁房间时统一清理避免泄漏。 */
  private trackRoomTimer(room: InternalRoom, fn: () => void, ms: number): void {
    const timer = setTimeout(() => {
      room.fightTimers.delete(timer);
      fn();
    }, ms);
    timer.unref?.();
    room.fightTimers.add(timer);
  }

  /** 立即销毁房间并释放全部关联定时器。 */
  private cleanupRoomNow(room: InternalRoom): void {
    if (room.cleanupTimer) clearTimeout(room.cleanupTimer);
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.cleanupTimer = null;
    room.turnTimer = null;
    room.aiTimer = null;
    for (const timer of room.offlineTimers.values()) clearTimeout(timer);
    room.offlineTimers.clear();
    for (const timer of room.fightTimers) clearTimeout(timer);
    room.fightTimers.clear();
    room.activeFights.clear();
    room.fightCooldowns.clear();
    this.rooms.delete(room.roomCode);
  }

  /** 同房间同用户按 requestId 做请求幂等去重，防止弱网或双击重复提交。 */
  consumeRequestId(roomCode: string, userId: string, requestId: unknown): boolean {
    if (typeof requestId !== 'string' || !requestId || requestId.length > 80) return true;
    const room = this.getRoom(roomCode);
    if (!room) return false;
    const key = `${userId}:${requestId}`;
    if (room.recentRequestIds.has(key)) return false;
    if (room.recentRequestIds.size >= 320) {
      const oldest = room.recentRequestIds.values().next().value;
      if (oldest !== undefined) room.recentRequestIds.delete(oldest);
    }
    room.recentRequestIds.add(key);
    return true;
  }

  /** 定时兜底，确保超时或掉线不会挂起牌局。 */
  private sweepStalledRooms(): void {
    const now = Date.now();
    for (const room of this.rooms.values()) {
      if (room.phase !== 'playing') continue;
      if (room.turnPhase === 'discard') {
        const active = room.seats[room.currentTurnSeat];
        // 托管真人有胡牌机会时，保留整个倒计时供其重连。
        const isAiTurn = active.isAI || (active.isManaged && !this.computeSelfActions(room, active.seatIndex)?.canHu);
        const staleAi = isAiTurn && now - room.turnStartedAt > 8500;
        const staleHuman = !isAiTurn && now > room.turnDeadline + 2000;
        if (staleAi || staleHuman) {
          this.forceAdvanceDiscard(room, active.seatIndex);
        }
      } else if (room.turnPhase === 'qishou') {
        if (now > room.turnDeadline + 2500) this.answerQishou(room, false);
      } else if (room.turnPhase === 'haidi') {
        if (now > room.turnDeadline + 2000) this.answerSea(room, false);
      } else if (room.turnPhase === 'react') {
        const hasHuman = Array.from(room.pendingReactions.keys()).some((idx) => {
          const s = room.seats[idx];
          return !s.isAI && (!s.isManaged || room.pendingReactions.get(idx)?.canHu);
        });
        const staleAiReact = !hasHuman && now - room.turnStartedAt > 5500;
        const staleHumanReact = hasHuman && now > room.turnDeadline + 2000;
        if (staleAiReact || staleHumanReact) {
          for (const seatIdx of room.pendingReactions.keys()) {
            if (!room.submittedReactions.has(seatIdx)) {
              room.submittedReactions.set(seatIdx, { seat: seatIdx, action: 'pass' });
            }
          }
          this.resolveReactions(room);
        }
      }
    }
  }

  /** 真人超时先过胡，普通出牌阶段再次超时才代打。 */
  private forceAdvanceDiscard(room: InternalRoom, seatIdx: number): void {
    if (room.phase !== 'playing' || room.turnPhase !== 'discard' || room.currentTurnSeat !== seatIdx) {
      return;
    }
    const seat = room.seats[seatIdx];
    if (seat.gangRevealTiles.length > 0) {
      this.executeDiscardGangReveal(room, seatIdx);
      return;
    }
    if (!seat.isAI && this.computeSelfActions(room, seatIdx)?.canHu) {
      this.passSelfHu(room, seat);
      return;
    }
    const fallbackTile = seat.drawnTile ?? seat.hand[seat.hand.length - 1];
    if (fallbackTile !== undefined) {
      this.executeDiscard(room, seatIdx, fallbackTile);
    } else {
      this.finalizeDrawRound(room);
    }
  }

  /** 建房即启动空房回收，覆盖创建后从未成功连接的情况。 */
  createRoom(
    host: UserProfile,
    options: {
      isSinglePlayer?: boolean;
      isWatchAIOnly?: boolean;
      settings?: Partial<RoomSettings>;
    },
  ): InternalRoom {
    const code = generateRoomCode(new Set(this.rooms.keys()));
    const isSinglePlayer = Boolean(options.isSinglePlayer);
    const isWatchAIOnly = Boolean(options.isWatchAIOnly);

    const resolvedProfile = normalizeAIProfile(options.settings?.aiProfile);
    const resolvedSeats = normalizeSeatAIProfiles(options.settings?.seatAIProfiles, resolvedProfile);
    const settings: RoomSettings = {
      birdCount: ([0, 2, 4, 6].includes(Number(options.settings?.birdCount))
        ? Number(options.settings?.birdCount)
        : 2) as 0 | 2 | 4 | 6,
      kamoMode: Boolean(options.settings?.kamoMode),
      spectatorCanPeek: isWatchAIOnly || options.settings?.spectatorCanPeek === true,
      totalRounds: normalizeTotalRounds(options.settings?.totalRounds),
      aiProfile: resolvedProfile,
      seatAIProfiles: resolvedSeats,
      revealOpponentHands: isSinglePlayer && options.settings?.revealOpponentHands === true,
      aiThinkingMode: false,
    };

    const usedBreeds: CatBreedId[] = isWatchAIOnly ? [] : [host.catConfig.breed];
    const seats: InternalSeat[] = [];
    for (let i = 0; i < 4; i++) {
      // 非观战局中 0 号位将立即由房主入座，不提前消耗招牌 AI 品种（确保 1~3 号位配齐三花、暹罗、黑礼服猫）
      const s = createEmptySeat(i, i === 0 && !isWatchAIOnly ? [] : usedBreeds);
      if (i > 0 || isWatchAIOnly) usedBreeds.push(s.catConfig.breed);
      seats.push(s);
    }

    const room: InternalRoom = {
      roomCode: code,
      hostUserId: host.id,
      isSinglePlayer,
      isWatchAIOnly,
      phase: 'lobby',
      settings,
      roundNumber: 0,
      dealerSeat: 0,
      dice: [3, 4],
      wall: [],
      wallSlots: [],
      turnId: 0,
      passedSelfHu: false,
      qishouQueue: [],
      seaQueue: [],
      totalWall: 108,
      currentTurnSeat: 0,
      turnPhase: 'discard',
      turnDeadline: Date.now() + DISCARD_TIMEOUT_SEC * 1000,
      turnDurationSec: DISCARD_TIMEOUT_SEC,
      seats: seats as [InternalSeat, InternalSeat, InternalSeat, InternalSeat],
      spectators: new Map(),
      clients: new Map(),
      lastDiscard: null,

      pendingReactions: new Map(),
      submittedReactions: new Map(),
      pendingBuGang: null,

      qishouRecords: [],
      discardHistory: [],
      roundStartScores: seats.map(s => s.score),
      matchStartScores: [seats[0].score, seats[1].score, seats[2].score, seats[3].score],
      matchSeatStats: createEmptyMatchSeatStats(),
      matchRoundHistory: [],
      roundOpeningHands: [[], [], [], []],
      roundActions: [],
      roundDecisionLogs: [[], [], [], []],
      lastAnim: null,
      animSeq: 0,
      settlement: null,
      turnTimer: null,
      aiTimer: null,
      cleanupTimer: null,
      offlineTimers: new Map(),
      fightTimers: new Set(),
      recentRequestIds: new Set(),
      turnStartedAt: Date.now(),
      activeFights: new Map(),
      fightCooldowns: new Map(),
      seatEmotions: [null, null, null, null],
      emotionPrevValue: [null, null, null, null],
      emotionDelta: [0, 0, 0, 0],
      turnPredCache: { turnId: -1, preds: new Map(), inFlight: new Map() },
      cachedRuleDiscard: null,
      createdAt: Date.now(),
    };

    if (isWatchAIOnly) {
      // Host spawns directly as spectator cat on teahouse floor
      room.spectators.set(host.id, this.createSpectatorEntity(host, 0));
    } else {
      // Seat host in Seat 0
      room.seats[0] = {
        ...room.seats[0],
        userId: host.id,
        username: host.username,
        isAI: false,
        isConnected: true,
        isManaged: false,
        catConfig: host.catConfig,
        ready: true,
      };
    }

    this.rooms.set(code, room);
    this.scheduleRoomCleanup(room);

    if (isSinglePlayer || isWatchAIOnly) {
      this.startRound(room);
    }

    return room;
  }

  getRoom(code: string): InternalRoom | undefined {
    return this.rooms.get(code.toUpperCase());
  }

  getRoomSummary(code: string) {
    const room = this.getRoom(code);
    if (!room) return null;
    const humanCount = room.seats.filter((s) => !s.isAI && s.userId).length;
    return {
      roomCode: room.roomCode,
      phase: room.phase,
      settings: room.settings,
      humanCount,
      spectatorCount: room.spectators.size,
      isFullSeats: humanCount >= 4,
    };
  }

  private createSpectatorEntity(
    user: UserProfile,
    index: number,
    watchedSeat = 0,
  ): SpectatorEntity {
    const seat = normalizeWatchedSeat(watchedSeat);
    const pose = getSpectatorSeatPose(seat, index);
    return {
      id: user.id,
      username: user.username,
      catConfig: user.catConfig,
      watchedSeat: seat,
      x: pose.x,
      z: pose.z,
      rotY: pose.rotY,
      jumping: false,
      action: null,
    };
  }

  /** 同一账号最后一条连接接管座位，保留已提交响应、局分及原操作期限。 */
  joinRoom(
    ws: WebSocket,
    user: UserProfile,
    roomCodeRaw: string,
    preferSpectator = false,
    watchedSeat = 0,
  ): InternalRoom | { error: string } {
    const room = this.getRoom(roomCodeRaw);
    if (!room) return { error: `房间 ${roomCodeRaw} 不存在或已解散` };

    // Cancel any pending empty-room cleanup timer since a client is now active
    if (room.cleanupTimer) {
      clearTimeout(room.cleanupTimer);
      room.cleanupTimer = null;
    }

    // 先替换映射，旧连接延迟到达的 close 不能将新连接标记为离线。
    const previous = room.clients.get(user.id);
    room.clients.set(user.id, { ws, userId: user.id, username: user.username, roomCode: room.roomCode });
    if (previous && previous.ws !== ws) previous.ws.close(4001, '已在其他窗口接管');
    clearTimeout(room.offlineTimers.get(user.id));
    room.offlineTimers.delete(user.id);

    // Check if user already holds a seat
    const existingSeat = room.seats.find((s) => s.userId === user.id);
    if (existingSeat) {
      const wasManaged = existingSeat.isManaged;
      existingSeat.isConnected = true;
      existingSeat.isManaged = false;
      existingSeat.catConfig = user.catConfig;
      existingSeat.username = user.username;
      room.spectators.delete(user.id);

      // If human reconnected during their own discard turn, swap from AI auto-play cleanly back to human turn timer!
      if (
        wasManaged &&
        room.phase === 'playing' &&
        room.turnPhase === 'discard' &&
        room.currentTurnSeat === existingSeat.seatIndex
      ) {
        if (room.aiTimer) {
          clearTimeout(room.aiTimer);
          room.aiTimer = null;
        }
        this.armDiscardSafetyTimer(room, existingSeat.seatIndex);
      }
    } else if (preferSpectator || room.phase !== 'lobby' || room.isWatchAIOnly) {
      // Join as roaming spectator cat!
      if (!room.spectators.has(user.id)) {
        room.spectators.set(user.id, this.createSpectatorEntity(user, room.spectators.size, watchedSeat));
      } else {
        const sp = room.spectators.get(user.id)!;
        sp.catConfig = user.catConfig;
        sp.username = user.username;
      }
    } else {
      // Try sitting in first open seat, otherwise join as spectator
      const openSeat = room.seats.find((s) => s.isAI || !s.userId);
      if (openSeat) {
        openSeat.userId = user.id;
        openSeat.username = user.username;
        openSeat.isAI = false;
        openSeat.isConnected = true;
        openSeat.isManaged = false;
        openSeat.catConfig = user.catConfig;
        openSeat.ready = true;
        room.spectators.delete(user.id);
      } else {
        room.spectators.set(user.id, this.createSpectatorEntity(user, room.spectators.size));
      }
    }

    // 原房主离开时尚无继任者，稍后进入的人仍可启动下一局；对加入/重连本人静默下发状态，不重放旧动画
    this.transferHostIfNeeded(room);
    this.broadcastState(room, user.id);
    return room;
  }

  /** 只有已入座的真人可接任联机房主，旁观者不能借此改变规则。 */
  private transferHostIfNeeded(room: InternalRoom): void {
    if (room.clients.has(room.hostUserId) || room.offlineTimers.has(room.hostUserId)) return;
    const next = room.seats.find(s => s.userId && room.clients.has(s.userId));
    if (next?.userId) room.hostUserId = next.userId;
  }

  /** 失联时预留短暂重连窗口，避免刷新页面就被代打或自动过胡。 */
  handleDisconnect(ws: WebSocket, explicitLeave = false): void {
    for (const room of this.rooms.values()) {
      for (const [userId, client] of room.clients.entries()) {
        if (client.ws === ws) {
          room.clients.delete(userId);
          const seat = room.seats.find(s => s.userId === userId);
          if (seat) seat.isConnected = false;
          room.spectators.delete(userId);
          room.fightCooldowns.delete(userId);
          if (room.clients.size === 0) this.scheduleRoomCleanup(room);

          if (explicitLeave) {
            this.takeOverOfflineSeat(room, userId);
            if (room.clients.size === 0 && (room.isSinglePlayer || room.isWatchAIOnly)) {
              this.cleanupRoomNow(room);
            }
          } else {
            if (seat || room.hostUserId === userId) {
              const timer = setTimeout(() => this.takeOverOfflineSeat(room, userId), 5000);
              room.offlineTimers.set(userId, timer);
              timer.unref?.();
            }
            this.broadcastState(room);
          }
          return;
        }
      }
    }
  }

  /** 大厅释放空座，局内保留归属。仍有胡牌机会时等原倒计时，不代替真人过胡。 */
  private takeOverOfflineSeat(room: InternalRoom, userId: string): void {
    room.offlineTimers.delete(userId);
    if (room.clients.has(userId) || this.getRoom(room.roomCode) !== room) return;
    const seat = room.seats.find(s => s.userId === userId);
    if (seat && room.phase === 'lobby') {
      Object.assign(seat, createEmptySeat(seat.seatIndex, room.seats.map(s => s.catConfig.breed)));
    } else if (seat) {
      seat.isManaged = true;
      if (room.turnPhase === 'discard' && room.currentTurnSeat === seat.seatIndex &&
          room.phase === 'playing' && !this.computeSelfActions(room, seat.seatIndex)?.canHu &&
          !seat.isKaiShaiLocked && room.seaTile === undefined) {
        this.scheduleAIMove(room, 900);
      }
    }
    this.transferHostIfNeeded(room);
    this.broadcastState(room);
  }

  /** 短线允许原房重进，过期回收房间及其全部回合与离线任务。 */
  private scheduleRoomCleanup(room: InternalRoom): void {
    if (room.cleanupTimer) clearTimeout(room.cleanupTimer);
    // Keep even single-player rooms alive for 45s so brief WS hiccups/reloads reconnect seamlessly!
    const graceMs = room.isSinglePlayer || room.isWatchAIOnly ? 45_000 : 180_000;
    room.cleanupTimer = setTimeout(() => {
      const current = this.rooms.get(room.roomCode);
      if (current === room && current.clients.size === 0) {
        this.cleanupRoomNow(current);
      }
    }, graceMs);
    if (typeof room.cleanupTimer.unref === 'function') {
      room.cleanupTimer.unref();
    }
  }

  refreshUserCat(user: UserProfile): void {
    for (const room of this.rooms.values()) {
      let changed = false;
      for (const seat of room.seats) {
        if (seat.userId === user.id) {
          seat.catConfig = user.catConfig;
          changed = true;
        }
      }
      const sp = room.spectators.get(user.id);
      if (sp) {
        sp.catConfig = user.catConfig;
        changed = true;
      }
      if (changed) this.broadcastState(room);
    }
  }

  // Lobby actions
  selectSeat(roomCode: string, user: UserProfile, targetSeat: number | 'spectator'): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    if (room.phase !== 'lobby') return;

    const currentSeat = room.seats.find((s) => s.userId === user.id);

    if (targetSeat === 'spectator') {
      if (currentSeat && room.phase === 'lobby') {
        const usedBreeds = room.seats.map((s) => s.catConfig.breed);
        Object.assign(currentSeat, createEmptySeat(currentSeat.seatIndex, usedBreeds));
      }
      if (!room.spectators.has(user.id)) {
        room.spectators.set(user.id, this.createSpectatorEntity(user, room.spectators.size));
      }
      this.broadcastState(room);
      return;
    }

    if (!Number.isInteger(targetSeat) || targetSeat < 0 || targetSeat > 3) return;
    const dest = room.seats[targetSeat];
    if (!dest.isAI && dest.userId && dest.userId !== user.id) return;

    if (currentSeat) {
      const usedBreeds = room.seats.map((s) => s.catConfig.breed);
      Object.assign(currentSeat, createEmptySeat(currentSeat.seatIndex, usedBreeds));
    }
    room.spectators.delete(user.id);
    dest.userId = user.id;
    dest.username = user.username;
    dest.isAI = false;
    dest.isConnected = true;
    dest.isManaged = false;
    dest.catConfig = user.catConfig;
    dest.ready = true;
    this.broadcastState(room);
  }

  /** 允许房主在大厅调整本场规则；单人练习局中还允许实时切换「显示对手手牌」。 */
  updateSettings(
    roomCode: string,
    userId: string,
    patch: Partial<RoomSettings>,
    ackRequestId?: string,
  ): void {
    const room = this.getRoom(roomCode);
    if (!room || room.hostUserId !== userId) return;

    // 对局中冻结规则（鸟数/卡摸/局数/AI档位），仅单人练习房允许实时开关「显示对手手牌」
    if (room.phase !== 'lobby') {
      if (!room.isSinglePlayer || typeof patch.revealOpponentHands !== 'boolean') {
        return;
      }
      room.settings.revealOpponentHands = patch.revealOpponentHands;
      this.broadcastState(
        room,
        undefined,
        ackRequestId ? { userId, requestId: ackRequestId } : undefined,
      );
      return;
    }

    if (patch.birdCount !== undefined && [0, 2, 4, 6].includes(Number(patch.birdCount))) {
      room.settings.birdCount = Number(patch.birdCount) as 0 | 2 | 4 | 6;
    }
    if (typeof patch.kamoMode === 'boolean') {
      room.settings.kamoMode = patch.kamoMode;
    }
    if (typeof patch.spectatorCanPeek === 'boolean') {
      room.settings.spectatorCanPeek = patch.spectatorCanPeek;
    }
    if (patch.totalRounds !== undefined) {
      room.settings.totalRounds = normalizeTotalRounds(patch.totalRounds);
    }
    if (patch.aiProfile !== undefined) {
      const nextProfile = normalizeAIProfile(patch.aiProfile);
      room.settings.aiProfile = nextProfile;
      if (patch.seatAIProfiles === undefined) {
        room.settings.seatAIProfiles = [nextProfile, nextProfile, nextProfile, nextProfile];
      }
    }
    if (patch.seatAIProfiles !== undefined) {
      const nextSeats = normalizeSeatAIProfiles(patch.seatAIProfiles, room.settings.aiProfile);
      room.settings.seatAIProfiles = nextSeats;
      if (nextSeats.every((t) => t === nextSeats[0])) {
        room.settings.aiProfile = nextSeats[0];
      }
    }
    if (typeof patch.revealOpponentHands === 'boolean') {
      room.settings.revealOpponentHands = room.isSinglePlayer ? patch.revealOpponentHands : false;
    }
    room.settings.aiThinkingMode = false;
    this.broadcastState(
      room,
      undefined,
      ackRequestId ? { userId, requestId: ackRequestId } : undefined,
    );
  }

  setSpectatorSeat(roomCode: string, userId: string, seatIndex: number): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    const sp = room.spectators.get(userId);
    if (!sp) return;
    const targetSeat = normalizeWatchedSeat(seatIndex);
    sp.watchedSeat = targetSeat;

    // Count other spectators already seated behind this same seat to avoid overlap
    let slotIndex = 0;
    for (const other of room.spectators.values()) {
      if (other.id !== userId && other.watchedSeat === targetSeat) {
        slotIndex += 1;
      }
    }
    const pose = getSpectatorSeatPose(targetSeat, slotIndex);
    sp.x = pose.x;
    sp.z = pose.z;
    sp.rotY = pose.rotY;
    sp.jumping = false;
    this.broadcastState(room);
  }

  /** 只有房主能从大厅或结算页开局，防止观战连接重置计分。 */
  requestStartMatch(roomCode: string, userId: string, turnId?: number): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    if (room.phase === 'playing') return;
    if (room.hostUserId !== userId || (turnId !== undefined && room.turnId !== turnId)) return;
    // If the configured match rounds are all complete, reset cleanly for a fresh match!
    if (room.phase === 'round_end' && room.roundNumber >= room.settings.totalRounds) {
      room.roundNumber = 0;
      room.dealerSeat = 0;
      for (const s of room.seats) {
        s.score = 100;
      }
      room.matchStartScores = [100, 100, 100, 100];
      room.matchSeatStats = createEmptyMatchSeatStats();
      room.matchRoundHistory = [];
    }
    // 无实时 WS 连接但正在由测试或服务端推局时，刷新空闲清理计时避免误删进行中的模拟牌局
    if (room.clients.size === 0) {
      this.scheduleRoomCleanup(room);
    }
    this.startRound(room);
  }

  // ==================== MAHJONG ROUND ENGINE ====================

  /** 重置本局锁定与响应，按开门槽位同步发牌。 */
  private startRound(room: InternalRoom): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    // 清理上一局遗留的互动/变狗延迟计时，避免点下一局后上一局输家突然变狗狂吠
    for (const timer of room.fightTimers) clearTimeout(timer);
    room.fightTimers.clear();
    room.activeFights.clear();

    room.roundNumber += 1;
    room.phase = 'playing';
    room.settlement = null;
    room.lastDiscard = null;
    room.lastAnim = null;

    room.pendingReactions.clear();
    room.submittedReactions.clear();
    room.pendingBuGang = null;

    room.qishouRecords = [];
    room.discardHistory = [];
    room.roundDecisionLogs = [[], [], [], []];
    // 起手胡、中途四喜即时给分。另存局初分数，结算和战绩才能反映完整收支。
    room.roundStartScores = room.seats.map(s => s.score);
    room.seatEmotions = [null, null, null, null];
    room.emotionPrevValue = [null, null, null, null];
    room.emotionDelta = [0, 0, 0, 0];

    const d1 = crypto.randomInt(1, 7);
    const d2 = crypto.randomInt(1, 7);
    room.dice = [d1, d2];

    room.qishouQueue = [];
    room.seaQueue = [];
    room.seaTile = undefined;
    room.seaDrawerSeat = undefined;
    const deck = createShuffledDeck();
    const deal = dealOpening(deck, room.dealerSeat);
    const slots = openWall(room.dealerSeat, room.dice);
    room.wallSlots = slots.slice(53);
    room.totalWall = deck.length;

    for (let i = 0; i < 4; i++) {
      const seat = room.seats[i];
      seat.hand = sortTiles(deal.hands[i]);
      seat.drawnTile = null;
      seat.melds = [];
      seat.discards = [];
      seat.discardTedashi = [];
      seat.qishouDeclared = [];
      seat.sixiDeclaredTiles = [];
      seat.qishouRevealTiles = [];
      seat.qishouRevealTypes = [];
      seat.qishouRevealTurnsLeft = 0;
      seat.hadFirstTurn = false;
      seat.isKaiShaiLocked = false;
      seat.gangRevealTiles = [];
    }

    // 庄家跳抓的第十四张单独放入摸牌槽。
    const dealer = room.seats[room.dealerSeat];
    dealer.drawnTile = deal.drawnTile;
    room.wall = deal.wall;
    room.currentTurnSeat = room.dealerSeat;
    room.turnPhase = 'discard';
    room.roundOpeningHands = [0, 1, 2, 3].map((i) =>
      sortTiles(fullHand(room.seats[i])),
    ) as [TileCode[], TileCode[], TileCode[], TileCode[]];
    room.roundActions = [];

    // 所有起手胡（大四喜/板板胡/缺一色/六六顺）均由玩家主动选择胡或不胡，点击胡才摇骰算分，不点不计分。
    room.qishouQueue = [];
    for (let offset = 0; offset < 4; offset++) {
      const idx = (room.dealerSeat + offset) % 4;
      const full = fullHand(room.seats[idx]);
      const types = evaluateQishouHu(full);
      if (types.length > 0) {
        room.qishouQueue.push({ seat: idx, types });
      }
    }

    if (room.qishouQueue.length > 0) {
      this.askQishou(room);
    } else {
      this.setAnim(room, 'draw', room.dealerSeat, undefined, dealer.drawnTile, undefined, { wallSlots: [slots[52]] });
      this.beginDiscardPhase(room);
    }
  }

  /** 按庄家起逆时针逐家询问起手胡（胡则摇骰，不胡直接跳过）。 */
  private askQishou(room: InternalRoom): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    if (!room.qishouQueue.length) {
      room.currentTurnSeat = room.dealerSeat;
      this.beginDiscardPhase(room);
      return;
    }

    const next = room.qishouQueue[0];
    const seat = room.seats[next.seat];
    room.turnPhase = 'qishou';
    room.currentTurnSeat = next.seat;
    room.turnStartedAt = Date.now();
    const reactSec = this.getReactTimeoutSec(room);
    room.turnDurationSec = reactSec;
    room.turnDeadline = room.turnStartedAt + reactSec * 1000 + ACTION_ANIMATION_MS;
    const id = ++room.turnId;

    this.broadcastState(room);

    if (seat.isAI) {
      room.aiTimer = setTimeout(() => {
        room.aiTimer = null;
        if (room.turnId !== id || room.phase !== 'playing' || room.turnPhase !== 'qishou') return;
        void this.decideAIQishou(room, id, seat.seatIndex);
      }, 1150);
    } else {
      room.turnTimer = setTimeout(() => {
        if (room.turnId !== id || room.phase !== 'playing' || room.turnPhase !== 'qishou') return;
        this.answerQishou(room, false);
      }, reactSec * 1000 + ACTION_ANIMATION_MS + 50);
    }
  }

  /** 处理起手胡选择：选胡才摇两粒骰子按抓鸟计分，选不胡则不摇骰不计分。 */
  private answerQishou(room: InternalRoom, claim: boolean): void {
    if (room.phase !== 'playing' || room.turnPhase !== 'qishou' || !room.qishouQueue.length) return;
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    const current = room.qishouQueue.shift()!;
    const seat = room.seats[current.seat];
    const full = fullHand(seat);

    // 无论选择胡或不胡，起手已有大四喜的同一组四张牌均不再于首巡重复弹出四喜
    if (current.types.includes('大四喜')) {
      const counts = countTiles(full);
      for (let code = 0; code < 27; code++) {
        if (counts[code] === 4 && !seat.sixiDeclaredTiles.includes(code)) {
          seat.sixiDeclaredTiles.push(code);
        }
      }
    }

    if (!claim) {
      this.askQishou(room);
      return;
    }

    const dice: [number, number] = [crypto.randomInt(1, 7), crypto.randomInt(1, 7)];
    room.dice = dice;
    const { deltas } = scoreQishouDice(seat.seatIndex, dice, current.types.length);
    for (let i = 0; i < 4; i++) {
      room.seats[i].score += deltas[i];
    }

    const recordTiles = getQishouRevealTiles(full, current.types);

    seat.qishouDeclared = Array.from(new Set([...seat.qishouDeclared, ...current.types]));
    this.activateSeatQishouReveal(seat, recordTiles, current.types);
    room.qishouRecords.push({
      seat: seat.seatIndex,
      types: [...current.types],
      tiles: recordTiles,
      dice,
      scoreDeltas: deltas,
    });
    const gained = deltas[seat.seatIndex];
    const isPureSiXi = current.types.length === 1 && current.types[0] === '大四喜';
    this.pushPaipuAction(room, {
      seat: seat.seatIndex,
      type: isPureSiXi ? 'sixi' : 'qishou',
      tile: isPureSiXi ? recordTiles[0] : undefined,
      tiles: recordTiles.slice(0, 4),
      dice,
      label: `${isPureSiXi ? '大四喜' : `起手胡 · ${current.types.join('/')}`} +${gained}分`,
    });
    this.setAnim(
      room,
      'qishou',
      seat.seatIndex,
      undefined,
      isPureSiXi ? recordTiles[0] : undefined,
      `${isPureSiXi ? '大四喜' : `起手胡 · ${current.types.join(' / ')}`} · 骰子 ${dice[0]}+${dice[1]} · +${gained}分`,
      { dice },
    );

    const id = ++room.turnId;
    this.broadcastState(room);
    // 留出猫猫摇骰仪式与语音播报时间后再询问下一家或进入庄家出牌
    room.aiTimer = setTimeout(() => {
      if (room.turnId !== id || room.phase !== 'playing') return;
      this.askQishou(room);
    }, 2200);
  }

  /** 为起手胡 / 中途四喜激活参与牌亮牌状态（持续一回合 = 4 次完整出牌手次）。 */
  private activateSeatQishouReveal(
    seat: InternalSeat,
    revealTiles: TileCode[],
    types: string[],
  ): void {
    const merged = mergeRevealTiles(seat.qishouRevealTiles, revealTiles, fullHand(seat));
    if (merged.length === 0) return;
    seat.qishouRevealTiles = merged;
    seat.qishouRevealTypes = Array.from(new Set([...seat.qishouRevealTypes, ...types]));
    seat.qishouRevealTurnsLeft = 4;
  }

  /** 牌张离开暗手（打出/吃/碰/杠）后同步扣减亮牌子集，避免出现幽灵亮牌。 */
  private consumeSeatQishouReveal(seat: InternalSeat, removed: TileCode[]): void {
    if (seat.qishouRevealTiles.length === 0) return;
    seat.qishouRevealTiles = consumeRevealTiles(seat.qishouRevealTiles, removed, fullHand(seat));
    if (seat.qishouRevealTiles.length === 0) {
      seat.qishouRevealTypes = [];
      seat.qishouRevealTurnsLeft = 0;
    }
  }

  /** 每完成一手出牌推进一次亮牌回合倒计时，满一回合（4 手）自动翻回暗牌。 */
  private tickQishouReveals(room: InternalRoom): void {
    for (const seat of room.seats) {
      if (seat.qishouRevealTurnsLeft <= 0) continue;
      seat.qishouRevealTurnsLeft -= 1;
      if (seat.qishouRevealTurnsLeft <= 0) {
        seat.qishouRevealTiles = [];
        seat.qishouRevealTypes = [];
        seat.qishouRevealTurnsLeft = 0;
      }
    }
  }

  /** 清空全场亮牌状态（用于单局结算结束时）。 */
  private clearAllQishouReveals(room: InternalRoom): void {
    for (const seat of room.seats) {
      seat.qishouRevealTiles = [];
      seat.qishouRevealTypes = [];
      seat.qishouRevealTurnsLeft = 0;
    }
  }

  /** 同步快照动画与公开动作，摸牌内容仅对有权限的视角可见。 */
  private setAnim(
    room: InternalRoom,
    type: LastActionAnim['type'],
    seat: number,
    fromSeat?: number,
    tile?: TileCode,
    label?: string,
    extra?: { wallSlots?: number[]; gangTiles?: TileCode[]; dice?: [number, number] },
  ): void {
    room.animSeq += 1;
    room.lastAnim = {
      id: room.animSeq,
      type,
      seat,
      fromSeat,
      tile,
      wallSlots: extra?.wallSlots,
      gangTiles: extra?.gangTiles,
      dice: extra?.dice,
      label,
      timestamp: Date.now(),
    };
    // 出牌后可能立即摸牌，单独推送公开动作，避免快照合并漏报或泄露暗牌。
    if (type === 'gang') {
      for (const [uid, client] of room.clients) {
        if (client.ws.readyState !== 1) continue;
        const action = this.visibleAnim(room, this.viewerForUser(room, uid).canSeeHand);
        client.ws.send(JSON.stringify({ type: 'game:action', action }));
      }
    } else if (type !== 'draw') {
      this.broadcastEvent(room, { type: 'game:action', action: room.lastAnim });
    }
  }

  /** 按实体牌归属核验牌数，含未落河的开骰牌和唯一一张被抢的加杠牌。 */
  auditRoomTileConservation(room: InternalRoom): ReturnType<typeof validateTileConservation> {
    const groups: TileCode[][] = [room.wall];
    if (room.settlement?.winSource === 'rob' && room.settlement.winningTile !== null) {
      groups.push([room.settlement.winningTile]);
    }
    for (const s of room.seats) {
      groups.push(s.hand);
      if (s.drawnTile !== null) groups.push([s.drawnTile]);
      if (s.gangRevealTiles.length > 0) groups.push(s.gangRevealTiles);
      for (const m of s.melds) groups.push(m.tiles);
      groups.push(s.discards);
    }
    const audit = validateTileConservation(groups);
    if (!validWallSlots(room.wallSlots, room.wall.length)) audit.valid = false;
    return audit;
  }

  /** 服务端实战策略使用与离线训练一致的座位掩码，不把其他玩家的可选操作广播给客户端。 */
  getSeatActionSpace(room: InternalRoom, seat: number): ActionSpace {
    return buildActionSpace(room.phase === 'playing' ? room : null, seat, this.aiPolicy?.table);
  }

  /** 构建与 RuleAdapter.getPublicState 完全同构的公开视角，供 ONNX 神经网络推理使用。 */
  buildPlayerView(room: InternalRoom, viewer: number): PlayerView {
    const me = room.seats[viewer];
    if (!Number.isInteger(viewer) || !me) throw new RangeError('无效座位');
    const playing = room.phase === 'playing';
    const canRespond = playing && room.turnPhase === 'react' && !room.submittedReactions.has(viewer);
    const r = canRespond ? room.pendingReactions.get(viewer) : null;
    const last = room.lastDiscard;
    return {
      seatIndex: viewer,
      settings: {
        kamoMode: room.settings.kamoMode,
        birdCount: room.settings.birdCount,
      },
      dealerSeat: room.dealerSeat,
      dice: [...room.dice] as [number, number],
      turnPhase: playing ? room.turnPhase : 'end',
      currentTurnSeat: room.currentTurnSeat,
      wallRemaining: room.wall.length,
      seaTile: room.seaTile,
      lastDiscard: last
        ? {
            seat: last.seat,
            tile: last.tile,
            tiles: (last.tiles ?? [last.tile]).slice(),
            dice: last.dice?.slice() as [number, number] | undefined,
          }
        : null,
      hand: me.hand.slice(),
      drawnTile: me.drawnTile,
      ...this.getSeatActionSpace(room, viewer),
      discardHistory: room.discardHistory.map((e) => ({ ...e })),
      myReaction: r ? { ...r, chiOptions: r.chiOptions.map((pair) => pair.slice() as [TileCode, TileCode]), huFans: r.huFans?.slice() } : null,
      myQishouTypes:
        playing && room.turnPhase === 'qishou' && room.currentTurnSeat === viewer && room.qishouQueue.length
          ? room.qishouQueue[0].types.slice()
          : [],
      players: room.seats.map((p) => ({
        seatIndex: p.seatIndex,
        score: p.score,
        handCount: p.hand.length + Number(p.drawnTile !== null),
        melds: p.melds.map((m) => ({
          ...m,
          tiles: p.seatIndex !== viewer && m.type === 'an_gang' ? [] : m.tiles.slice(),
        })),
        discards: p.discards.slice(),
        discardTedashi: p.discardTedashi.slice(),
        isKaiShaiLocked: p.isKaiShaiLocked,
        gangRevealTiles: p.gangRevealTiles.slice(),
        qishouDeclared: p.qishouDeclared.slice(),
        revealedTiles: collectSeatRevealedTiles(room.qishouRecords, p.seatIndex),
      })),
    };
  }

  /** 起手胡阶段调用神经网络策略，异常或无策略时默认申报起手胡。 */
  private async decideAIQishou(room: InternalRoom, turnId: number, seatIdx: number): Promise<void> {
    if (this.shouldUseNeuralPolicyForRoom(room)) {
      try {
        const policy = await this.resolveRoomAIPolicy(room);
        if (policy && room.turnId === turnId && room.phase === 'playing' && room.turnPhase === 'qishou') {
          const view = this.buildPlayerView(room, seatIdx);
          if (view.legalActions.length > 0) {
            const [pred] = await policy.predict([view]);
            if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'qishou') return;
            const action = decodeAction(view, pred.id);
            this.aiPredictions++;
            this.answerQishou(room, action.type === 'qishou_hu');
            return;
          }
        }
      } catch (err) {
        this.aiFallbacks++;
        console.error('[RoomManager] ONNX qishou fallback:', err);
      }
    }
    if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'qishou') return;
    this.answerQishou(room, true);
  }

  /** 只为 AI 构建严格的公开观测视图：隐藏所有对手暗手、对手暗杠牌码与未来牌墙。 */
  private buildAIObservation(room: InternalRoom, seatIdx: number): AIObservation {
    const me = room.seats[seatIdx];
    const opponents = room.seats
      .filter((s) => s.seatIndex !== seatIdx)
      .map((s) => ({
        seatIndex: s.seatIndex,
        discards: [...s.discards],
        melds: s.melds.map((m) => (m.type === 'an_gang' ? { ...m, tiles: [] } : { ...m, tiles: [...m.tiles] })),
        isKaiShaiLocked: s.isKaiShaiLocked,
        gangRevealTiles: [...s.gangRevealTiles],
      }));
    return {
      seatIndex: seatIdx,
      hand: [...me.hand],
      drawnTile: me.drawnTile,
      melds: me.melds.map((m) => ({ ...m, tiles: [...m.tiles] })),
      discards: [...me.discards],
      opponents,
      wallRemaining: room.wall.length,
      kamoMode: room.settings.kamoMode,
      breed: me.catConfig.breed,
    };
  }

  /** 只统计所有人可见的弃牌和副露。 */
  private getVisibleTiles(room: InternalRoom): TileCode[] {
    const out: TileCode[] = [];
    for (const s of room.seats) {
      out.push(...s.discards);
      for (const m of s.melds) {
        if (m.type !== 'an_gang') out.push(...m.tiles);
      }
    }
    return out;
  }

  /** 仅在本人出牌阶段向客户端返回内核判定的合法选项。 */
  private computeSelfActions(room: InternalRoom, seatIdx: number): SelfActionOptions | null {
    if (room.phase !== 'playing' || room.turnPhase !== 'discard' || room.currentTurnSeat !== seatIdx) return null;
    const seat = room.seats[seatIdx];
    if (!seat.gangRevealTiles.length && (seat.hand.length + Number(seat.drawnTile !== null)) % 3 !== 2) return null;
    return selfActions(room, seat);
  }

  /** 单人对抗 AI 对局放宽真人思考时限，多人同桌保持紧凑节奏。 */
  private isSoloVsAIRoom(room: InternalRoom): boolean {
    let humans = 0;
    let ais = 0;
    for (const s of room.seats) {
      if (s.isAI) ais++;
      else humans++;
    }
    return humans === 1 && ais > 0;
  }

  private getDiscardTimeoutSec(room: InternalRoom): number {
    return this.isSoloVsAIRoom(room) ? SOLO_AI_DISCARD_TIMEOUT_SEC : DISCARD_TIMEOUT_SEC;
  }

  private getReactTimeoutSec(room: InternalRoom): number {
    return this.isSoloVsAIRoom(room) ? SOLO_AI_REACT_TIMEOUT_SEC : REACT_TIMEOUT_SEC;
  }

  /** 兜底定时器绑定具体摸打阶段，同一座位连续行动也不会继承旧回调。 */
  private armDiscardSafetyTimer(room: InternalRoom, seatIdx: number): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    const active = room.seats[seatIdx];
    const id = room.turnId;
    const isAi = active.isAI || (active.isManaged && !this.computeSelfActions(room, seatIdx)?.canHu);
    const timeoutMs = isAi ? 7500 : Math.max(1, room.turnDeadline - Date.now() + 50);
    room.turnTimer = setTimeout(() => {
      if (room.turnId !== id || room.phase !== 'playing' || room.turnPhase !== 'discard' || room.currentTurnSeat !== seatIdx) {
        return;
      }
      this.forceAdvanceDiscard(room, seatIdx);
    }, timeoutMs);
  }

  /** 新的摸打阶段重置过胡标记和操作期限。 */
  private beginDiscardPhase(room: InternalRoom, extraAiDelayMs = 0): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    room.turnPhase = 'discard';
    room.turnId++;
    room.passedSelfHu = false;
    room.pendingReactions.clear();
    room.submittedReactions.clear();
    room.turnStartedAt = Date.now();
    const discardSec = this.getDiscardTimeoutSec(room);
    room.turnDurationSec = discardSec;
    room.turnDeadline = room.turnStartedAt + discardSec * 1000 + ACTION_ANIMATION_MS;

    this.broadcastState(room);
    void this.refreshSeatEmotions(room);

    const active = room.seats[room.currentTurnSeat];
    // 电脑也有独立兜底定时器。
    this.armDiscardSafetyTimer(room, active.seatIndex);

    const waitingHumanHu =
      !active.isAI &&
      active.isManaged &&
      Boolean(this.computeSelfActions(room, active.seatIndex)?.canHu);

    if ((active.isAI || active.isManaged) && !waitingHumanHu) {
      let delayMs = room.isWatchAIOnly ? 1600 : 1450;
      const isForced =
        active.gangRevealTiles.length > 0 ||
        ((active.isKaiShaiLocked || room.seaTile !== undefined) && active.drawnTile !== null);
      if (isForced) {
        delayMs = 1050;
      } else {
        const selfOpts = this.computeSelfActions(room, active.seatIndex);
        if (active.isAI && selfOpts?.canHu) {
          delayMs = 950;
        } else if (active.isAI && this.shouldUseNeuralPolicyForRoom(room)) {
          // 拟人化明快思考波动（约 1.4s ~ 1.6s），兼顾流畅度与读牌空间
          const variedComplexity = 2 + ((room.turnId + active.seatIndex) % 4);
          delayMs = computeAIThinkDelayMs(variedComplexity, room.wall.length, room.isWatchAIOnly, false);
        } else {
          const decision = chooseAIDiscardEx(this.buildAIObservation(room, active.seatIndex));
          room.cachedRuleDiscard = {
            turnId: room.turnId,
            seat: active.seatIndex,
            tile: decision.tile,
          };
          delayMs = computeAIThinkDelayMs(decision.complexity, room.wall.length, room.isWatchAIOnly, false);
        }
      }
      this.scheduleAIMove(room, delayMs + extraAiDelayMs);
    }
  }

  /** 电脑按规则或 ONNX 策略选择操作，断线托管不替真人确认胡牌。 */
  private scheduleAIMove(room: InternalRoom, delayMs: number): void {
    if (room.aiTimer) clearTimeout(room.aiTimer);
    const turnId = room.turnId;
    room.aiTimer = setTimeout(() => {
      room.aiTimer = null;
      if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'discard') return;
      const seatIdx = room.currentTurnSeat;
      const seat = room.seats[seatIdx];
      if (!seat.isAI && !seat.isManaged) return;

      if (seat.isAI && this.shouldUseNeuralPolicyForRoom(room)) {
        void this.executePolicyDiscardTurn(room, turnId, seatIdx);
        return;
      }
      this.executeRuleDiscardTurn(room, seatIdx);
    }, delayMs);
  }

  /** 使用 ONNX 神经网络执行电脑出牌/自摸/四喜/开杠决策，过期的异步结果直接丢弃。 */
  private async executePolicyDiscardTurn(room: InternalRoom, turnId: number, seatIdx: number): Promise<void> {
    try {
      const policy = await this.resolveRoomAIPolicy(room);
      if (
        room.turnId !== turnId ||
        room.phase !== 'playing' ||
        room.turnPhase !== 'discard' ||
        room.currentTurnSeat !== seatIdx
      ) {
        return;
      }
      if (!policy) {
        this.executeRuleDiscardTurn(room, seatIdx);
        return;
      }
      const view = this.buildPlayerView(room, seatIdx);
      if (view.legalActions.length === 0) {
        this.executeRuleDiscardTurn(room, seatIdx);
        return;
      }
      const [cachedOrFresh] = await this.predictSeatsForTurn(room, policy, turnId, [seatIdx], [view]);
      if (
        room.turnId !== turnId ||
        room.phase !== 'playing' ||
        room.turnPhase !== 'discard' ||
        room.currentTurnSeat !== seatIdx
      ) {
        return;
      }
      const pred = await predictWithThinking(
        policy,
        view,
        cachedOrFresh,
        getSeatAIDifficulty(room.settings, seatIdx),
      );
      if (
        room.turnId !== turnId ||
        room.phase !== 'playing' ||
        room.turnPhase !== 'discard' ||
        room.currentTurnSeat !== seatIdx
      ) {
        return;
      }
      const seat = room.seats[seatIdx];
      if (!seat.isAI) return;
      const action = decodeAction(view, pred.id);
      this.aiPredictions++;

      let ok = false;
      if (action.type === 'hu') {
        ok = this.executeSelfHu(room, seatIdx);
      } else if (action.type === 'midway_sixi') {
        ok = this.executeSiXi(room, seatIdx, action.tile);
        if (ok) {
          room.turnStartedAt = Date.now();
          this.armDiscardSafetyTimer(room, seatIdx);
          this.scheduleAIMove(room, 2200);
        }
      } else if (action.type === 'pass') {
        this.passSelfHu(room, seat);
        ok = true;
      } else if (action.type === 'an_gang' || action.type === 'bu_gang') {
        ok = this.executeSelfGang(room, seatIdx, action.tile, action.type, false);
      } else if (action.type === 'kai_shai') {
        const selfOpts = this.computeSelfActions(room, seatIdx);
        const gangType: 'an_gang' | 'bu_gang' = selfOpts?.anGangTiles.includes(action.tile) ? 'an_gang' : 'bu_gang';
        ok = this.executeSelfGang(room, seatIdx, action.tile, gangType, true);
      } else if (action.type === 'discard') {
        ok = this.executeDiscard(room, seatIdx, action.tile);
      }

      if (!ok) {
        this.aiFallbacks++;
        this.executeRuleDiscardTurn(room, seatIdx);
      }
    } catch (err) {
      this.aiFallbacks++;
      console.error('[RoomManager] ONNX discard fallback:', err);
      if (
        room.turnId === turnId &&
        room.phase === 'playing' &&
        room.turnPhase === 'discard' &&
        room.currentTurnSeat === seatIdx
      ) {
        this.executeRuleDiscardTurn(room, seatIdx);
      }
    }
  }

  /** 内置规则 AI 出牌逻辑（同时作为断线托管与 ONNX 兜底）。 */
  private executeRuleDiscardTurn(room: InternalRoom, seatIdx: number): void {
    const seat = room.seats[seatIdx];
    try {
      const selfOpts = this.computeSelfActions(room, seatIdx);
      // 断线托管绝不替真人确认胡牌或提前自动过胡
      if (!seat.isAI && selfOpts?.canHu) {
        return;
      }
      if (seat.isAI && selfOpts?.canHu && this.executeSelfHu(room, seatIdx)) {
        return;
      }
      // AI 持有四张同暗牌时在自己回合触发四喜摇骰算分，留足摇骰仪式动画与语音播报时间后再继续打牌；绝不代真人自动点四喜。
      if (seat.isAI && selfOpts?.canMidwaySiXi && this.executeSiXi(room, seatIdx)) {
        room.turnStartedAt = Date.now();
        this.armDiscardSafetyTimer(room, seatIdx);
        this.scheduleAIMove(room, 2200);
        return;
      }
      // 托管过胡，亮牌一并落河。
      if (seat.gangRevealTiles.length > 0) {
        this.executeDiscardGangReveal(room, seatIdx);
        return;
      }
      // 海底和开骰锁听只允许摸切，普通补张仍可自由选打。
      if ((seat.isKaiShaiLocked || room.seaTile !== undefined) && seat.drawnTile !== null) {
        if (!this.executeDiscard(room, seatIdx, seat.drawnTile)) {
          this.forceAdvanceDiscard(room, seatIdx);
        }
        return;
      }
      const obs = this.buildAIObservation(room, seatIdx);
      if (selfOpts) {
        const gangPick = chooseAISelfGang(obs, selfOpts);
        if (
          gangPick &&
          this.executeSelfGang(room, seatIdx, gangPick.tile, gangPick.type, gangPick.kaiShai)
        ) {
          return;
        }
      }
      const cachedRule =
        room.cachedRuleDiscard &&
        room.cachedRuleDiscard.turnId === room.turnId &&
        room.cachedRuleDiscard.seat === seatIdx
          ? room.cachedRuleDiscard.tile
          : null;
      const discardTile = cachedRule ?? chooseAIDiscardEx(obs).tile;
      if (!this.executeDiscard(room, seatIdx, discardTile)) {
        this.forceAdvanceDiscard(room, seatIdx);
      }
    } catch (err) {
      console.error('[RoomManager] AI turn recovery:', err);
      this.forceAdvanceDiscard(room, seatIdx);
    }
  }

  /** 供前端「AI 一选」按当前回合请求旗舰模型 Top-3 推荐及预期净分（仅限单人练习房，好友开黑禁用；优先复用本回合缓存推理）。 */
  async getAIAdviceForUser(
    roomCode: string,
    userId: string,
  ): Promise<AIAdviceResult | null> {
    const room = this.getRoom(roomCode);
    if (!room || room.phase !== 'playing' || !room.isSinglePlayer) return null;
    const policy = await this.resolveRoomAIPolicy(room);
    if (!policy) return null;
    const seat = room.seats.find((s) => s.userId === userId);
    if (!seat) return null;
    const turnId = room.turnId;
    const view = this.buildPlayerView(room, seat.seatIndex);
    if (view.legalActions.length === 0) return null;
    const [pred] = await this.predictSeatsForTurn(room, policy, turnId, [seat.seatIndex], [view]);
    return await buildAIAdvice(policy, view, turnId, pred);
  }

  /** 供前端「读牌雷达」使用 Gen 4 配套公开视角推演三家听口与手牌放铳风险（仅限单人练习房，好友开黑禁用）。 */
  async getTileRadarForUser(roomCode: string, userId: string): Promise<TileReadingRadar | null> {
    const room = this.getRoom(roomCode);
    if (!room || room.phase !== 'playing' || !room.isSinglePlayer) return null;
    const seat = room.seats.find((s) => s.userId === userId);
    if (!seat) return null;
    const turnId = room.turnId;
    const view = this.buildPlayerView(room, seat.seatIndex);
    const policy = await this.resolveRoomAIPolicy(room);
    const table = policy?.table ?? this.aiPolicy?.table ?? loadOrBuildSuitTable();
    let pred: GameAIPrediction | undefined;
    if (policy && view.legalActions.length > 0) {
      try {
        [pred] = await this.predictSeatsForTurn(room, policy, turnId, [seat.seatIndex], [view]);
      } catch {
        pred = undefined;
      }
    }
    const radar = buildTileReadingRadar(view, table, {
      worlds: 16,
      turnId,
      nnDanger: pred?.danger,
      oppTenpai: pred?.oppTenpai,
      oppThreat: pred?.oppThreat,
    });
    if (!radar) return null;
    if (policy) {
      radar.modelName = policy.name;
    }
    return radar;
  }

  /** 等待异步牌谱 AI 复盘任务完成（支持按 userId 精准等待，避免无关房间的复盘拖慢其他用户读牌谱）。 */
  async flushPendingReviews(userId?: string): Promise<void> {
    if (userId) {
      const userTasks = this.pendingReviewsByUser.get(userId);
      if (!userTasks || userTasks.size === 0) return;
      await Promise.allSettled(Array.from(userTasks));
      return;
    }
    const all: Promise<void>[] = [];
    for (const set of this.pendingReviewsByUser.values()) {
      for (const task of set) all.push(task);
    }
    if (all.length === 0) return;
    await Promise.allSettled(all);
  }

  /** 在真人玩家提交决策前记录严格同构的公开视角与动作编号，并附带本回合已缓存的神经网络推理结果与事后复盘上帝视角听口。 */
  private recordHumanDecision(room: InternalRoom, seatIdx: number, action: Action): void {
    if (!this.aiPolicy && !this.loadedFallbackPolicy) return;
    const seat = room.seats[seatIdx];
    if (!seat || seat.isAI || !seat.userId) return;
    try {
      const view = this.buildPlayerView(room, seatIdx);
      if (view.legalActions.length <= 1) return;
      const playerActionId = encodeAction(view, action);
      const cachedPred =
        room.turnPredCache.turnId === room.turnId
          ? room.turnPredCache.preds.get(seatIdx)
          : undefined;
      const relLabels: Record<1 | 2 | 3, '下家' | '对家' | '上家'> = {
        1: '下家',
        2: '对家',
        3: '上家',
      };
      const oracleOppWaits = ([1, 2, 3] as const).map((rel) => {
        const oppSeat = (seatIdx + rel) % 4;
        const opp = room.seats[oppSeat];
        const waits =
          opp && opp.hand.length % 3 === 1
            ? calculateTingInfo(opp.hand, opp.melds, [], room.settings.kamoMode).map((w) => ({
                tile: w.tile,
                ...(w.isDaHu ? { isDaHu: true } : {}),
              }))
            : [];
        return {
          seatIndex: oppSeat,
          relSeat: rel,
          relLabel: relLabels[rel],
          isTenpai: waits.length > 0,
          waits,
        };
      });
      room.roundDecisionLogs[seatIdx].push({
        view,
        playerActionId,
        cachedPred,
        oracleOppWaits,
      });
    } catch {
      // 复盘采样异常不影响正常行牌
    }
  }

  /** 只允许当前玩家在不存在待确认胡牌时请求出牌。 */
  handlePlayerDiscard(roomCode: string, userId: string, tile: TileCode): void {
    const room = this.getRoom(roomCode);
    if (!room || room.phase !== 'playing' || room.turnPhase !== 'discard') return;
    const seat = room.seats[room.currentTurnSeat];
    if (seat.userId !== userId || this.computeSelfActions(room, seat.seatIndex)?.canHu) return;
    this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: 'discard', tile });
    this.executeDiscard(room, seat.seatIndex, tile);
  }

  /** 自摸过后保留普通出牌和杠权，锁定及海底直接打出新牌。 */
  private passSelfHu(room: InternalRoom, seat: InternalSeat): void {
    if (seat.gangRevealTiles.length) {
      this.executeDiscardGangReveal(room, seat.seatIndex);
      return;
    }
    if (seat.isKaiShaiLocked || room.seaTile !== undefined) {
      this.executeDiscard(room, seat.seatIndex, seat.drawnTile!);
      return;
    }
    room.passedSelfHu = true;
    room.turnId++;
    room.turnStartedAt = Date.now();
    const discardSec = this.getDiscardTimeoutSec(room);
    room.turnDurationSec = discardSec;
    room.turnDeadline = room.turnStartedAt + discardSec * 1000;
    this.armDiscardSafetyTimer(room, seat.seatIndex);
    this.broadcastState(room);
    if (seat.isAI || seat.isManaged) {
      this.scheduleAIMove(room, 1200);
    }
  }

  /** 人类自行动作必须属于当前阶段和当前座位。 */
  handlePlayerSelfAction(roomCode: string, userId: string, action: SelfAction, tile?: TileCode): void {
    const room = this.getRoom(roomCode);
    if (!room || room.phase !== 'playing') return;
    const seat = room.seats[room.currentTurnSeat];
    if (seat.userId !== userId) return;
    if (room.turnPhase === 'qishou') {
      if (room.qishouQueue[0]?.seat !== seat.seatIndex) return;
      if (action === 'qishou_hu' || action === 'pass') {
        this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: action });
        this.answerQishou(room, action === 'qishou_hu');
      }
      return;
    }
    if (room.turnPhase === 'haidi') {
      if (action === 'haidi' || action === 'pass') {
        this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: action });
        this.answerSea(room, action === 'haidi');
      }
      return;
    }

    const opts = this.computeSelfActions(room, seat.seatIndex);
    if (!opts) return;
    if (action === 'hu' && opts.canHu) {
      this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: 'hu' });
      this.executeSelfHu(room, seat.seatIndex);
    } else if (action === 'pass' && opts.canHu) {
      this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: 'pass' });
      this.passSelfHu(room, seat);
    } else if (tile !== undefined && (action === 'kai_shai' || action === 'an_gang' || action === 'bu_gang')) {
      const type = opts.anGangTiles.includes(tile) ? 'an_gang' : 'bu_gang';
      if (action !== type && action !== 'kai_shai') return;
      this.recordHumanDecision(room, seat.seatIndex, {
        seat: seat.seatIndex,
        type: action === 'kai_shai' ? 'kai_shai' : type,
        tile,
      });
      this.executeSelfGang(room, seat.seatIndex, tile, type, action === 'kai_shai');
    } else if (action === 'midway_sixi') {
      const counts = countTiles(fullHand(seat));
      let fourTile = tile;
      if (fourTile === undefined) {
        for (let c = 0; c < 27; c++) {
          if (counts[c] === 4 && !seat.sixiDeclaredTiles.includes(c)) {
            fourTile = c;
            break;
          }
        }
      }
      if (fourTile !== undefined) {
        this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: 'midway_sixi', tile: fourTile });
      }
      this.executeSiXi(room, seat.seatIndex, tile);
    }
  }

  /** 主动点击四喜触发：摇两粒骰子按小胡基础分（1分）与抓鸟规则即时算分，不点不计分。 */
  private executeSiXi(room: InternalRoom, seatIdx: number, tile?: TileCode): boolean {
    const opts = this.computeSelfActions(room, seatIdx);
    if (!opts?.canMidwaySiXi) return false;
    const seat = room.seats[seatIdx];
    const fullCounts = countTiles(fullHand(seat));
    const candidates: TileCode[] = [];
    for (let code = 0; code < 27; code++) {
      if (fullCounts[code] === 4 && !seat.sixiDeclaredTiles.includes(code)) {
        candidates.push(code);
      }
    }
    if (candidates.length === 0) return false;

    const fourTile = tile !== undefined && candidates.includes(tile) ? tile : candidates[0];
    const labelType = !seat.hadFirstTurn && seat.melds.length === 0 ? '大四喜' : '中途四喜';
    seat.sixiDeclaredTiles.push(fourTile);
    if (!seat.qishouDeclared.includes(labelType)) {
      seat.qishouDeclared.push(labelType);
    }

    const dice: [number, number] = [crypto.randomInt(1, 7), crypto.randomInt(1, 7)];
    room.dice = dice;
    const { deltas } = scoreSiXiDice(seatIdx, dice);
    for (let i = 0; i < 4; i++) {
      room.seats[i].score += deltas[i];
    }
    const gained = deltas[seatIdx];
    const revealTiles = getQishouRevealTiles(fullHand(seat), [labelType], fourTile);
    this.activateSeatQishouReveal(seat, revealTiles, [labelType]);
    room.qishouRecords.push({
      seat: seatIdx,
      types: [labelType],
      tiles: revealTiles,
      dice,
      scoreDeltas: deltas,
    });
    this.pushPaipuAction(room, {
      seat: seatIdx,
      type: 'sixi',
      tile: fourTile,
      tiles: [fourTile, fourTile, fourTile, fourTile],
      dice,
      label: `${labelType} +${gained}分`,
    });
    this.setAnim(
      room,
      'qishou',
      seatIdx,
      undefined,
      fourTile,
      `${labelType} · 骰子 ${dice[0]}+${dice[1]} · +${gained}分`,
      { dice },
    );
    // 四喜修改了 sixiDeclaredTiles 且不递增 turnId，直接替换缓存对象使四喜前在途预测失效
    if (room.turnPredCache.turnId === room.turnId) {
      room.turnPredCache = { turnId: -1, preds: new Map(), inFlight: new Map() };
    }
    this.broadcastState(room);
    return true;
  }

  /** 验证出牌来源并依次计算下家、对家、上家的可用操作。 */
  private executeDiscard(room: InternalRoom, seatIdx: number, tile: TileCode): boolean {
    if (room.phase !== 'playing' || room.turnPhase !== 'discard' || room.currentTurnSeat !== seatIdx) {
      return false;
    }

    const seat = room.seats[seatIdx];
    // 锁定时只移除独立摸牌槽，手牌里即使存在同码牌也不会被替换。
    if (!Number.isInteger(tile) || seat.gangRevealTiles.length) return false;
    if ((seat.isKaiShaiLocked || room.seaTile !== undefined) && tile !== seat.drawnTile) return false;

    // 确认牌仍在手中再清计时器，避免无效出牌打断回合。
    if (seat.drawnTile !== tile && !seat.hand.includes(tile)) return false;

    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    const isTedashi = seat.drawnTile !== tile;
    const isAfterMeld = seat.drawnTile === null;
    takeTile(seat, tile);
    this.consumeSeatQishouReveal(seat, isTedashi ? [tile] : []);
    this.tickQishouReveals(room);
    seat.discards.push(tile);
    seat.discardTedashi.push(isTedashi);
    room.discardHistory.push({ seat: seatIdx, tile, tedashi: isTedashi, afterMeld: isAfterMeld });
    seat.hadFirstTurn = true;
    this.pushPaipuAction(room, { seat: seatIdx, type: 'discard', tile });

    room.pendingBuGang = null;
    this.setAnim(room, 'discard', seatIdx, undefined, tile);
    room.lastDiscard = { seat: seatIdx, tile, id: room.animSeq, tiles: [tile] };

    room.pendingReactions = collectReactions(room, seatIdx, 'discard', [tile]);
    room.submittedReactions.clear();
    const nextSeat = (seatIdx + 1) % 4;

    if (room.pendingReactions.size === 0) {
      this.advanceToNextDraw(room, nextSeat);
      return true;
    }

    this.beginReactPhase(room);
    return true;
  }

  /**
   * 打出开杠掷骰摸出的全部补张牌（最多 4 张）：
   * - 不准换任何手牌；全部补张牌进入牌河。
   * - 其余三家只要任意 1 张补张牌可胡，即构成「杠上炮（大胡）」。
   */
  private executeDiscardGangReveal(room: InternalRoom, seatIdx: number): boolean {
    if (room.phase !== 'playing' || room.turnPhase !== 'discard' || room.currentTurnSeat !== seatIdx) {
      return false;
    }
    const seat = room.seats[seatIdx];
    if (seat.gangRevealTiles.length === 0) return false;

    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    const batch = [...seat.gangRevealTiles];
    seat.gangRevealTiles = [];
    seat.isKaiShaiLocked = true;
    seat.hadFirstTurn = true;
    this.tickQishouReveals(room);
    for (const t of batch) {
      seat.discards.push(t);
      seat.discardTedashi.push(false);
      room.discardHistory.push({ seat: seatIdx, tile: t, tedashi: false, afterMeld: false });
    }

    const lastTile = batch[batch.length - 1];

    room.pendingBuGang = null;
    room.lastDiscard = { seat: seatIdx, tile: lastTile, tiles: batch, dice: room.dice, id: room.animSeq + 1 };
    this.setAnim(room, 'discard', seatIdx, undefined, lastTile, `打出${batch.length}张开杠补张`, {
      gangTiles: batch,
    });

    room.pendingReactions = collectReactions(room, seatIdx, 'gang_pao', batch);
    room.submittedReactions.clear();
    const nextSeat = (seatIdx + 1) % 4;

    if (room.pendingReactions.size === 0) {
      this.advanceToNextDraw(room, nextSeat);
      return true;
    }

    this.beginReactPhase(room);
    return true;
  }

  /** 进入限时响应，电脑和托管座位提前提交选择。 */
  private beginReactPhase(room: InternalRoom): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    room.turnPhase = 'react';
    room.turnId++;
    room.turnStartedAt = Date.now();
    const reactSec = this.getReactTimeoutSec(room);
    room.turnDurationSec = reactSec;
    room.turnDeadline = room.turnStartedAt + reactSec * 1000 + ACTION_ANIMATION_MS;

    // 托管真人保有胡牌机会时不得替其自动点过，预留完整响应窗口等待重连
    const hasHumanReactor = Array.from(room.pendingReactions.keys()).some((idx) => {
      const s = room.seats[idx];
      return !s.isAI && (!s.isManaged || Boolean(room.pendingReactions.get(idx)?.canHu));
    });

    this.broadcastState(room);
    void this.refreshSeatEmotions(room);

    const turnId = room.turnId;
    // 统一超时按过（为飞牌动画预留 480ms 缓冲）。
    room.turnTimer = setTimeout(() => {
      if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;
      for (const seatIdx of room.pendingReactions.keys()) {
        if (!room.submittedReactions.has(seatIdx)) {
          room.submittedReactions.set(seatIdx, { seat: seatIdx, action: 'pass' });
        }
      }
      this.resolveReactions(room);
    }, (hasHumanReactor ? reactSec * 1000 + ACTION_ANIMATION_MS : 4500) + 50);

    let maxReactComplexity = 2;
    const onnxSeats: number[] = [];
    for (const [seatIdx, react] of room.pendingReactions.entries()) {
      const seat = room.seats[seatIdx];
      if (!seat.isAI && !seat.isManaged) continue;
      if (!seat.isAI && react.canHu) {
        // 断线托管且能胡牌：不写入 pass，保留至 10 秒超时才处理
        continue;
      }
      if (seat.isAI && this.shouldUseNeuralPolicyForRoom(room)) {
        onnxSeats.push(seatIdx);
        continue;
      }
      const decision = chooseAIReaction(this.buildAIObservation(room, seatIdx), react);
      maxReactComplexity = Math.max(maxReactComplexity, decision.complexity);
      room.submittedReactions.set(seatIdx, {
        seat: seatIdx,
        action: decision.action,
        chiPair: decision.chiPair,
      });
    }

    if (onnxSeats.length > 0) {
      void this.resolvePolicyReactions(room, turnId, onnxSeats, maxReactComplexity);
      return;
    }

    this.scheduleAIReactionResolution(room, turnId, maxReactComplexity);
  }

  /** 批量调用 ONNX 为响应阶段的所有电脑座位做吃/碰/杠/胡/过决策。 */
  private async resolvePolicyReactions(
    room: InternalRoom,
    turnId: number,
    seats: number[],
    baseComplexity: number,
  ): Promise<void> {
    let maxComplexity = Math.max(baseComplexity, 3);
    // 先让出一次事件循环，确保 beginReactPhase 的胡/碰/吃按钮立刻推到前端再跑 ONNX
    await yieldEventLoop();
    if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;

    const remainingSeats = seats.filter((s) => !room.submittedReactions.has(s));
    const alreadyWon = [...room.submittedReactions.values()].some((c) => c.action === 'hu');
    const needSeats = alreadyWon
      ? remainingSeats.filter((s) => Boolean(room.pendingReactions.get(s)?.canHu))
      : remainingSeats;

    if (needSeats.length === 0) {
      this.scheduleAIReactionResolution(room, turnId, maxComplexity);
      return;
    }

    try {
      const policy = await this.resolveRoomAIPolicy(room);
      if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;
      if (policy) {
        const views = needSeats.map((s) => this.buildPlayerView(room, s));
        const rawPreds = await this.predictSeatsForTurn(room, policy, turnId, needSeats, views);
        if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;
        const preds: GameAIPrediction[] = [];
        for (let i = 0; i < needSeats.length; i++) {
          if (room.submittedReactions.has(needSeats[i])) continue;
          const seatDiff = getSeatAIDifficulty(room.settings, needSeats[i]);
          preds[i] = await predictWithThinking(policy, views[i], rawPreds[i], seatDiff);
        }
        if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;
        for (let i = 0; i < needSeats.length; i++) {
          const seatIdx = needSeats[i];
          if (room.submittedReactions.has(seatIdx) || !preds[i]) continue;
          const action = decodeAction(views[i], preds[i].id);
          this.aiPredictions++;
          if (
            action.type === 'hu' ||
            action.type === 'gang' ||
            action.type === 'kai_shai' ||
            action.type === 'peng' ||
            action.type === 'pass'
          ) {
            room.submittedReactions.set(seatIdx, { seat: seatIdx, action: action.type });
          } else if (action.type === 'chi') {
            room.submittedReactions.set(seatIdx, { seat: seatIdx, action: 'chi', chiPair: action.chiPair });
          }
        }
      }
    } catch (err) {
      this.aiFallbacks++;
      console.error('[RoomManager] ONNX react fallback:', err);
    }

    if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;
    // 兜底任何未成功写入的电脑座位
    for (const seatIdx of needSeats) {
      if (room.submittedReactions.has(seatIdx)) continue;
      const react = room.pendingReactions.get(seatIdx);
      if (!react) continue;
      const decision = chooseAIReaction(this.buildAIObservation(room, seatIdx), react);
      maxComplexity = Math.max(maxComplexity, decision.complexity);
      room.submittedReactions.set(seatIdx, {
        seat: seatIdx,
        action: decision.action,
        chiPair: decision.chiPair,
      });
    }

    this.scheduleAIReactionResolution(room, turnId, maxComplexity);
  }

  /** 若响应方全为电脑（或真人已提交响应/电脑已胡且无真人胡权），按自然节奏或即时结算响应。 */
  private scheduleAIReactionResolution(
    room: InternalRoom,
    turnId: number,
    maxReactComplexity: number,
  ): void {
    const allSubmitted = room.submittedReactions.size === room.pendingReactions.size;
    const waitingForHu = [...room.pendingReactions].some(
      ([idx, r]) => r.canHu && !room.submittedReactions.has(idx),
    );
    const hasWin = [...room.submittedReactions.values()].some((c) => c.action === 'hu');
    const humanSubmitted = [...room.submittedReactions.keys()].some((idx) => {
      const s = room.seats[idx];
      return !s.isAI && !s.isManaged;
    });
    const hasUnsubmittedHuman = [...room.pendingReactions.entries()].some(([idx, r]) => {
      if (room.submittedReactions.has(idx)) return false;
      const s = room.seats[idx];
      return !s.isAI && (!s.isManaged || Boolean(r.canHu));
    });

    // 真人已主动点下胡/碰/吃/杠/过且不再需要等他人时立刻结算，绝不叠加 AI 思考延迟或漏结算
    if (humanSubmitted && (allSubmitted || (hasWin && !waitingForHu))) {
      this.resolveReactions(room);
      return;
    }

    if (!hasUnsubmittedHuman || (hasWin && !waitingForHu)) {
      const hasNonPassAction = [...room.submittedReactions.values()].some((c) => c.action !== 'pass');
      const elapsedMs = Math.max(0, Date.now() - room.turnStartedAt);
      const targetDelay = hasNonPassAction
        ? computeAIThinkDelayMs(
            maxReactComplexity,
            room.wall.length,
            room.isWatchAIOnly,
            true,
          )
        : room.isWatchAIOnly
          ? 520
          : 420;
      const reactDelay = Math.max(0, targetDelay - elapsedMs);
      if (reactDelay === 0) {
        this.resolveReactions(room);
        return;
      }
      room.aiTimer = setTimeout(() => {
        room.aiTimer = null;
        if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'react') return;
        this.resolveReactions(room);
      }, reactDelay);
    }
  }

  /** 每个座位一巡只接受一次有效响应。 */
  handlePlayerReaction(
    roomCode: string,
    userId: string,
    action: ReactionAction,
    chiPair?: [TileCode, TileCode],
  ): void {
    const room = this.getRoom(roomCode);
    if (!room || room.phase !== 'playing' || room.turnPhase !== 'react') return;
    const seat = room.seats.find((s) => s.userId === userId);
    if (!seat) return;
    const allowed = room.pendingReactions.get(seat.seatIndex);
    if (!allowed || room.submittedReactions.has(seat.seatIndex)) return;
    if (!['pass', 'hu', 'gang', 'kai_shai', 'chi', 'peng'].includes(action)) return;
    if (seat.isKaiShaiLocked && action !== 'hu' && action !== 'pass') return;
    if (action === 'kai_shai' && !allowed.canKaiShai) return;

    if (action === 'hu' && !allowed.canHu) return;
    if (action === 'gang' && !allowed.canGang) return;
    if (action === 'peng' && !allowed.canPeng) return;
    if (action === 'chi') {
      if (!chiPair) return;
      const valid = allowed.chiOptions.some(
        ([a, b]) => (a === chiPair[0] && b === chiPair[1]) || (a === chiPair[1] && b === chiPair[0]),
      );
      if (!valid) return;
      this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: 'chi', chiPair });
    } else if (action === 'kai_shai') {
      this.recordHumanDecision(room, seat.seatIndex, {
        seat: seat.seatIndex,
        type: 'kai_shai',
        tile: allowed.discardedTile,
      });
    } else {
      this.recordHumanDecision(room, seat.seatIndex, { seat: seat.seatIndex, type: action });
    }

    room.submittedReactions.set(seat.seatIndex, { seat: seat.seatIndex, action, chiPair });

    const hasWin = [...room.submittedReactions.values()].some(c => c.action === 'hu');
    const waitingForHu = [...room.pendingReactions].some(([idx, r]) => r.canHu && !room.submittedReactions.has(idx));
    if (room.submittedReactions.size === room.pendingReactions.size || (hasWin && !waitingForHu)) {
      this.resolveReactions(room);
    } else this.broadcastState(room);
  }

  /** 收齐响应再按胡、杠、碰、吃执行，提交先后不影响优先级。 */
  private resolveReactions(room: InternalRoom): void {
    // Strict re-entrancy guard so timers/disconnects can NEVER double-apply melds or duplicate tiles!
    if (room.phase !== 'playing' || room.turnPhase !== 'react') return;
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.turnTimer = null;
    room.aiTimer = null;

    const choices = Array.from(room.submittedReactions.values());
    const pendingSnapshot = new Map(room.pendingReactions);
    room.pendingReactions.clear();
    room.submittedReactions.clear();

    const fromSeat = room.pendingBuGang?.seat ?? room.lastDiscard?.seat ?? 0;

    const huChoices = choices.filter(c => c.action === 'hu' && pendingSnapshot.get(c.seat)?.canHu);
    if (huChoices.length) {
      huChoices.sort((a, b) => ((a.seat - fromSeat + 4) % 4) - ((b.seat - fromSeat + 4) % 4));
      const claims = huChoices.map(c => ({ seat: c.seat, tile: pendingSnapshot.get(c.seat)!.discardedTile }));
      this.finalizeWin(room, claims, fromSeat, room.pendingBuGang ? 'rob' : 'discard');
      return;
    }

    // If we were waiting for 抢杠胡 on a Bu-Gang and everyone passed -> complete the Bu-Gang!
    if (room.pendingBuGang) {
      const { seat, tile, kaiShai } = room.pendingBuGang;
      room.pendingBuGang = null;
      this.completeBuGang(room, seat, tile, kaiShai);
      return;
    }

    const tile = room.lastDiscard!.tile;
    const fromDiscards = room.seats[fromSeat].discards;
    const fromTedashi = room.seats[fromSeat].discardTedashi;
    const hasDiscardTop = fromDiscards.length > 0 && fromDiscards[fromDiscards.length - 1] === tile;

    // 胡牌优先，其次依次处理杠、碰、吃。
    const gangChoice = choices.find(c => c.action === 'gang' || c.action === 'kai_shai');
    if (gangChoice && room.wall.length > 1 && hasDiscardTop) {
      const actor = room.seats[gangChoice.seat];
      const kaiShai = gangChoice.action === 'kai_shai';
      if (!actor.isKaiShaiLocked && canMingGang(actor.hand, tile) &&
          (!kaiShai || canKaiShai(actor.hand, null, actor.melds, tile, 'ming_gang'))) {
        this.removeTiles(actor.hand, [tile, tile, tile]);
        this.consumeSeatQishouReveal(actor, [tile, tile, tile]);
        fromDiscards.pop();
        fromTedashi.pop();
        room.lastDiscard = null;
        actor.melds.push({
          type: 'ming_gang',
          tiles: [tile, tile, tile, tile],
          fromSeat,
          calledTile: tile,
          actionTag: kaiShai ? 'kai_shai' : 'bu_zhang',
        });
        actor.hadFirstTurn = true;

        this.executeGangReplacementDraw(room, actor.seatIndex, '明杠', tile, kaiShai, fromSeat);
        return;
      }
    }

    // 执行碰牌。
    const pengChoice = choices.find((c) => c.action === 'peng');
    if (pengChoice && hasDiscardTop) {
      const actor = room.seats[pengChoice.seat];
      if (!actor.isKaiShaiLocked && canPeng(actor.hand, tile)) {
        this.removeTiles(actor.hand, [tile, tile]);
        this.consumeSeatQishouReveal(actor, [tile, tile]);
        fromDiscards.pop();
        fromTedashi.pop();
        room.lastDiscard = null;
        actor.melds.push({ type: 'peng', tiles: [tile, tile, tile], fromSeat, calledTile: tile });
        actor.hadFirstTurn = true;
        this.pushPaipuAction(room, {
          seat: actor.seatIndex,
          type: 'peng',
          tile,
          tiles: [tile, tile, tile],
          fromSeat,
        });

        room.currentTurnSeat = actor.seatIndex;
        this.setAnim(room, 'peng', actor.seatIndex, fromSeat, tile, '碰');
        this.beginDiscardPhase(room, 380);
        return;
      }
    }

    // 执行吃牌。
    const chiChoice = choices.find((c) => c.action === 'chi' && c.chiPair);
    if (chiChoice && chiChoice.chiPair && hasDiscardTop) {
      const actor = room.seats[chiChoice.seat];
      const [c0, c1] = chiChoice.chiPair;
      if (!actor.isKaiShaiLocked && actor.hand.includes(c0) && actor.hand.includes(c1)) {
        this.removeTiles(actor.hand, chiChoice.chiPair);
        this.consumeSeatQishouReveal(actor, [c0, c1]);
        fromDiscards.pop();
        fromTedashi.pop();
        room.lastDiscard = null;
        const meldTiles = sortTiles([c0, c1, tile]);
        actor.melds.push({ type: 'chi', tiles: meldTiles, fromSeat, calledTile: tile });
        actor.hadFirstTurn = true;
        this.pushPaipuAction(room, {
          seat: actor.seatIndex,
          type: 'chi',
          tile,
          tiles: meldTiles,
          fromSeat,
        });

        room.currentTurnSeat = actor.seatIndex;
        this.setAnim(room, 'chi', actor.seatIndex, fromSeat, tile, '吃');
        this.beginDiscardPhase(room, 380);
        return;
      }
    }

    // Everyone passed -> next seat draws
    this.advanceToNextDraw(room, (fromSeat + 1) % 4);
  }

  /** 杠牌确认前检查锁定、听牌资格和可抢杠的玩家。 */
  private executeSelfGang(
    room: InternalRoom,
    seatIdx: number,
    tile: TileCode,
    type: 'an_gang' | 'bu_gang',
    kaiShai: boolean,
  ): boolean {
    const seat = room.seats[seatIdx];
    const opts = this.computeSelfActions(room, seatIdx);
    if (!opts || seat.isKaiShaiLocked || seat.gangRevealTiles.length) return false;
    const allowed = type === 'an_gang' ? opts.anGangTiles : opts.buGangTiles;
    if (!allowed.includes(tile)) return false;
    if (kaiShai && !opts.kaiShaiTiles.includes(tile)) return false;
    const full = fullHand(seat);

    if (type === 'an_gang') {
      const c = full.filter((t) => t === tile).length;
      if (c < 4 || room.wall.length <= 1) return false;
      if (seat.drawnTile !== null) {
        seat.hand.push(seat.drawnTile);
        seat.drawnTile = null;
      }
      this.removeTiles(seat.hand, [tile, tile, tile, tile]);
      seat.hand = sortTiles(seat.hand);
      this.consumeSeatQishouReveal(seat, [tile, tile, tile, tile]);
      seat.melds.push({
        type: 'an_gang',
        tiles: [tile, tile, tile, tile],
        actionTag: kaiShai ? 'kai_shai' : 'bu_zhang',
      });
      seat.hadFirstTurn = true;

      this.executeGangReplacementDraw(room, seatIdx, '暗杠', tile, kaiShai);
      return true;
    }

    // 加杠须先询问其他玩家是否抢杠胡，暗杠不进入此流程。
    const pengMeld = seat.melds.find((m) => m.type === 'peng' && m.tiles[0] === tile);
    if (!pengMeld || room.wall.length <= 1 || !full.includes(tile)) return false;

    room.pendingReactions = collectReactions(room, seatIdx, 'rob', [tile]);
    room.submittedReactions.clear();
    if (room.pendingReactions.size > 0) {
      room.pendingBuGang = { seat: seatIdx, tile, kaiShai };
      this.beginReactPhase(room);
    } else {
      this.completeBuGang(room, seatIdx, tile, kaiShai);
    }
    return true;
  }

  /** 抢杠响应结束后才将碰升级为杠。 */
  private completeBuGang(room: InternalRoom, seatIdx: number, tile: TileCode, kaiShai: boolean): void {
    const seat = room.seats[seatIdx];
    takeTile(seat, tile);
    this.consumeSeatQishouReveal(seat, [tile]);
    const meld = seat.melds.find((m) => m.type === 'peng' && m.tiles[0] === tile);
    if (meld) {
      meld.type = 'bu_gang';
      meld.tiles = [tile, tile, tile, tile];
      meld.actionTag = kaiShai ? 'kai_shai' : 'bu_zhang';
    }

    seat.hadFirstTurn = true;
    this.executeGangReplacementDraw(room, seatIdx, '补杠', tile, kaiShai);
  }

  /** 副露确定后才取牌。补张进入摸牌槽，开骰亮牌始终与手牌分离。 */
  private executeGangReplacementDraw(
    room: InternalRoom, seatIdx: number, gangLabel: string, gangTile: TileCode,
    kaiShai: boolean, fromSeat?: number,
  ): void {
    const seat = room.seats[seatIdx];
    const dice: [number, number] | undefined = kaiShai ? [crypto.randomInt(1, 7), crypto.randomInt(1, 7)] : undefined;
    const draw = drawGangReplacementTiles(room.wall, kaiShai, dice, room.wallSlots);
    if (!draw) throw new Error('杠牌时墙牌数量或槽位异常');

    room.wall = draw.remainingWall;
    room.wallSlots = draw.remainingSlots;
    room.currentTurnSeat = seatIdx;
    if (dice) room.dice = dice;
    seat.drawnTile = kaiShai ? null : draw.tiles[0];
    seat.gangRevealTiles = kaiShai ? draw.tiles : [];
    const label = dice
      ? `${gangLabel} · 开骰 ${dice.join('+')} · ${draw.tiles.length ? '倒数第' + draw.distance + '墩' : '跳过'} · 亮${draw.tiles.length}张`
      : `${gangLabel} · 补张`;
    const gangActionType =
      gangLabel === '暗杠' ? 'an_gang' : gangLabel === '明杠' ? 'ming_gang' : 'bu_gang';
    this.pushPaipuAction(room, {
      seat: seatIdx,
      type: kaiShai ? 'kai_shai' : gangActionType,
      tile: gangTile,
      tiles: kaiShai ? [...draw.tiles] : undefined,
      dice,
      fromSeat,
      label,
    });
    this.setAnim(room, 'gang', seatIdx, fromSeat, gangTile, label, {
      gangTiles: draw.tiles, dice, wallSlots: draw.pickedSlots,
    });

    // 无可胡牌立即落河，零张仍锁定并顺延。可胡时才停下来询问。
    if (kaiShai && !bestReveal(room, seat, seat.gangRevealTiles, true)) {
      room.turnPhase = 'discard';
      if (draw.tiles.length) this.executeDiscardGangReveal(room, seatIdx);
      else {
        seat.isKaiShaiLocked = true;
        this.tickQishouReveals(room);
        this.advanceToNextDraw(room, (seatIdx + 1) % 4);
      }
      return;
    }
    this.beginDiscardPhase(room, kaiShai ? 1400 : 320);
  }

  /** 胡牌请求再次通过服务端校验，过胡后同一摸牌不能再胡。 */
  private executeSelfHu(room: InternalRoom, seatIdx: number): boolean {
    const opts = this.computeSelfActions(room, seatIdx);
    if (!opts?.canHu) return false;
    const seat = room.seats[seatIdx];
    const tile = opts.gangHuTile ?? seat.drawnTile ?? seat.hand[seat.hand.length - 1];
    this.finalizeWin(room, [{ seat: seatIdx, tile }], null, opts.gangHuTile !== undefined ? 'flower' : 'self');
    return true;
  }

  /** 只在准备抓下一张时进入海底，先结清上一张的所有响应。 */
  private advanceToNextDraw(room: InternalRoom, nextSeat: number): void {
    if (!room.wall.length) return this.finalizeDrawRound(room);
    if (room.wall.length > 1) return this.drawTileForSeat(room, nextSeat);
    room.seaQueue = [];
    for (let offset = 0; offset < 4; offset++) {
      const idx = (nextSeat + offset) % 4;
      const seat = room.seats[idx];
      if (isTing(seat.hand, seat.melds)) room.seaQueue.push(idx);
    }
    this.askSea(room);
  }

  /** 海底按逆时针每位听牌者只问一次。玩家超时跳过，电脑默认摸。 */
  private askSea(room: InternalRoom): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    if (!room.seaQueue.length) return this.finalizeDrawRound(room);
    room.turnPhase = 'haidi';
    room.currentTurnSeat = room.seaQueue[0];
    room.turnStartedAt = Date.now();
    const reactSec = this.getReactTimeoutSec(room);
    room.turnDurationSec = reactSec;
    room.turnDeadline = room.turnStartedAt + reactSec * 1000 + ACTION_ANIMATION_MS;
    const id = ++room.turnId;
    const seat = room.seats[room.currentTurnSeat];
    room.turnTimer = setTimeout(() => {
      if (room.turnId !== id || room.phase !== 'playing' || room.turnPhase !== 'haidi') return;
      if (seat.isAI) {
        void this.decideAISea(room, id, seat.seatIndex);
      } else {
        this.answerSea(room, false);
      }
    }, seat.isAI ? 980 : reactSec * 1000 + ACTION_ANIMATION_MS);
    this.broadcastState(room);
  }

  /** 海底询问阶段调用神经网络策略决定是否摸海底，异常时回退规则策略。 */
  private async decideAISea(room: InternalRoom, turnId: number, seatIdx: number): Promise<void> {
    if (this.shouldUseNeuralPolicyForRoom(room)) {
      try {
        const policy = await this.resolveRoomAIPolicy(room);
        if (policy && room.turnId === turnId && room.phase === 'playing' && room.turnPhase === 'haidi') {
          const view = this.buildPlayerView(room, seatIdx);
          if (view.legalActions.length > 0) {
            const pred = await predictWithThinking(
              policy,
              view,
              undefined,
              getSeatAIDifficulty(room.settings, seatIdx),
            );
            if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'haidi') return;
            const action = decodeAction(view, pred.id);
            this.aiPredictions++;
            this.answerSea(room, action.type === 'haidi');
            return;
          }
        }
      } catch (err) {
        this.aiFallbacks++;
        console.error('[RoomManager] ONNX haidi fallback:', err);
      }
    }
    if (room.turnId !== turnId || room.phase !== 'playing' || room.turnPhase !== 'haidi') return;
    this.answerSea(room, shouldAIDrawSea(this.buildAIObservation(room, seatIdx)));
  }

  /** 阶段、听牌资格和墙长同时满足才能取走海底。 */
  private answerSea(room: InternalRoom, draw: boolean): void {
    if (room.phase !== 'playing' || room.turnPhase !== 'haidi' || room.wall.length !== 1) return;
    const seat = room.seats[room.currentTurnSeat];
    if (room.seaQueue[0] !== seat.seatIndex) return;
    room.seaQueue.shift();
    if (!draw || !isTing(seat.hand, seat.melds)) return this.askSea(room);
    room.seaTile = room.wall[0];
    room.seaDrawerSeat = seat.seatIndex;
    this.pushPaipuAction(room, {
      seat: seat.seatIndex,
      type: 'haidi',
      tile: room.seaTile,
      label: '摸海底',
    });
    this.drawTileForSeat(room, seat.seatIndex);
  }

  /** 同步移除墙头牌码和槽位，强制摸切的玩家只有胡牌时才需等待选择。 */
  private drawTileForSeat(room: InternalRoom, seatIdx: number): void {
    const seat = room.seats[seatIdx];
    seat.drawnTile = room.wall.shift()!;
    const slot = room.wallSlots.shift()!;
    room.currentTurnSeat = seatIdx;
    this.setAnim(room, 'draw', seatIdx, undefined, seat.drawnTile, undefined, { wallSlots: [slot] });
    this.beginDiscardPhase(room);
    if ((room.seaTile !== undefined || seat.isKaiShaiLocked) && !this.computeSelfActions(room, seatIdx)?.canHu) {
      const id = room.turnId;
      // 留出飞牌动画与报牌语音同步时间，旧定时器不得推进新回合。
      if (room.aiTimer) clearTimeout(room.aiTimer);
      room.aiTimer = setTimeout(() => {
        if (room.turnId === id && seat.drawnTile !== null) this.executeDiscard(room, seatIdx, seat.drawnTile);
      }, 880);
    }
  }

  /** 每位赢家独立验牌和定位鸟牌，再一次性入账。一炮多响只引用同一张实体弃牌。 */
  private finalizeWin(
    room: InternalRoom, claims: { seat: number; tile: TileCode }[], loserSeat: number | null,
    source: 'self' | 'flower' | 'discard' | 'rob',
  ): void {
    const isSelfDraw = loserSeat === null;
    const cause = source === 'discard' && room.lastDiscard?.dice ? 'gang_pao' : source;
    const { wins, deltas } = scoreClaims(room, claims, loserSeat, cause);

    // 抢杠成功后第四张牌归结算，原碰不变。多家同时胡也只移除一次。
    if (source === 'rob' && room.pendingBuGang) {
      const { seat, tile } = room.pendingBuGang;
      takeTile(room.seats[seat], tile);
    }

    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.pendingBuGang = null;
    room.phase = 'round_end';
    const first = wins[0];
    const roundDealerSeat = room.dealerSeat;
    room.dealerSeat = first.winnerSeat;
    for (let i = 0; i < 4; i++) {
      room.seats[i].score += deltas[i];
    }

    // 完整局收支 = 最终分数 - 本局初分数（准确包含起手胡与中途四喜即时奖励）
    const roundDeltas = [0, 1, 2, 3].map(
      (i) => room.seats[i].score - (room.roundStartScores[i] ?? room.seats[i].score),
    ) as [number, number, number, number];
    const bonusDeltas = [0, 1, 2, 3].map((i) => roundDeltas[i] - deltas[i]) as [
      number,
      number,
      number,
      number,
    ];

    const isGangShangPao = source === 'discard' && !!room.lastDiscard?.dice;
    const winSource: SettlementWinSource =
      room.seaTile !== undefined
        ? isSelfDraw
          ? 'haidi_self'
          : 'haidi_pao'
        : source === 'flower'
          ? 'flower'
          : isGangShangPao
            ? 'gang_pao'
            : source === 'rob'
              ? 'rob'
              : isSelfDraw
                ? 'self'
                : 'discard';

    const gangRevealSeat =
      source === 'flower'
        ? first.winnerSeat
        : isGangShangPao
          ? loserSeat
          : null;
    const gangRevealTiles =
      source === 'flower'
        ? [...room.seats[first.winnerSeat].gangRevealTiles]
        : isGangShangPao && room.lastDiscard
          ? [...room.lastDiscard.tiles]
          : [];
    const settlementDice: [number, number] =
      isGangShangPao && room.lastDiscard?.dice
        ? [room.lastDiscard.dice[0], room.lastDiscard.dice[1]]
        : [room.dice[0], room.dice[1]];

    const cloneCat = (cfg: CatConfig): CatConfig => ({
      ...cfg,
      colors: { ...cfg.colors },
      paintStrokes: cfg.paintStrokes.map((st) => ({ ...st })),
    });
    const cloneMelds = (melds: Meld[]): Meld[] => melds.map((m) => ({ ...m, tiles: [...m.tiles] }));

    // 构建四家独立不可变结算快照：正确分离暗手与胡牌张，不重复增减实体牌
    const playerSnapshots: SettlementPlayerSnapshot[] = room.seats.map((s, idx) => {
      const win = wins.find((w) => w.winnerSeat === idx);
      let concealedHand: TileCode[];
      if (win && source === 'self') {
        const full = fullHand(s);
        const rmIdx = full.lastIndexOf(win.winningTile);
        if (rmIdx !== -1) full.splice(rmIdx, 1);
        concealedHand = sortTiles(full);
      } else if (win) {
        concealedHand = sortTiles([...s.hand]);
      } else {
        concealedHand = sortTiles(fullHand(s));
      }

      const roleTag: SettlementPlayerSnapshot['roleTag'] = win
        ? isSelfDraw
          ? 'self_draw'
          : 'catch_hu'
        : loserSeat === idx
          ? 'loser'
          : 'none';

      return {
        seatIndex: idx,
        username: s.username,
        catConfig: cloneCat(s.catConfig),
        isDealer: idx === roundDealerSeat,
        finalScore: s.score,
        scoreDelta: roundDeltas[idx],
        winDelta: deltas[idx],
        bonusDelta: bonusDeltas[idx],
        concealedHand,
        melds: cloneMelds(s.melds),
        finalDrawnTile: s.drawnTile,
        winningTile: win ? win.winningTile : null,
        roleTag,
        fanNames: win ? [...win.fanNames] : [],
        basePoints: win ? win.basePoints : 0,
      };
    });

    const isMatchOver = room.roundNumber >= room.settings.totalRounds;
    const matchSummary = this.recordMatchRoundAndBuildSummary(
      room,
      {
        winSource,
        winnerSeats: wins.map((w) => w.winnerSeat),
        loserSeat,
        isSelfDraw,
        fanNames: [...first.fanNames],
        wins,
        roundDeltas,
      },
      isMatchOver,
    );

    // 结算展示虚拟胡牌手牌，不从牌河重复搬运同一张牌。
    room.settlement = {
      settlementId: `s_${room.roomCode}_r${room.roundNumber}_${crypto.randomBytes(4).toString('hex')}`,
      ...first,
      wins: wins.map((w) => ({
        ...w,
        fanNames: [...w.fanNames],
        birds: w.birds.map((b) => ({ ...b })),
        scoreDeltas: [...w.scoreDeltas] as [number, number, number, number],
      })),
      loserSeat,
      isSelfDraw,
      isDaHu: first.basePoints > 1,
      birdHits: first.birds.reduce((sum, bird) => sum + bird.times, 0),
      scoreDeltas: roundDeltas,
      winScoreDeltas: [...deltas] as [number, number, number, number],
      bonusScoreDeltas: bonusDeltas,
      allHands: room.seats.map((s, i) => {
        const win = wins.find(w => w.winnerSeat === i);
        return sortTiles(win && source !== 'self' ? [...s.hand, win.winningTile] : fullHand(s));
      }),
      allMelds: room.seats.map((s) => cloneMelds(s.melds)),
      qishouRecords: room.qishouRecords.map((q) => ({
        seat: q.seat,
        types: [...q.types],
        tiles: [...q.tiles],
        ...(q.dice ? { dice: [q.dice[0], q.dice[1]] as [number, number] } : {}),
        ...(q.scoreDeltas
          ? { scoreDeltas: [...q.scoreDeltas] as [number, number, number, number] }
          : {}),
      })),
      isMatchOver,
      roundDealerSeat,
      winSource,
      dice: settlementDice,
      gangRevealSeat,
      gangRevealTiles,
      seaTile: room.seaTile ?? null,
      playerSnapshots,
      matchSummary,
    };
    room.lastDiscard = null;
    this.clearAllQishouReveals(room);
    for (const win of wins) {
      this.pushPaipuAction(room, {
        seat: win.winnerSeat,
        type: 'hu',
        tile: win.winningTile,
        fromSeat: loserSeat ?? undefined,
        label: win.fanNames.join('·'),
      });
      this.setAnim(room, 'hu', win.winnerSeat, loserSeat ?? undefined, win.winningTile, win.fanNames.join(' · '));
    }
    room.turnId++;
    // 先把胡牌结果推送给所有客户端，再落盘战绩与牌谱、并在下一轮事件循环异步启动 AI 复盘，避免卡死胡牌响应
    this.broadcastState(room);
    for (let i = 0; i < 4; i++) {
      const player = room.seats[i];
      const win = wins.find((w) => w.winnerSeat === i);
      if (player.userId && !player.isAI) {
        this.store.recordRoundStats(player.userId, {
          won: !!win,
          daHu: !!win && win.basePoints > 1,
          scoreDelta: roundDeltas[i],
        });
      }
    }
    this.persistRoundPaipu(room, room.settlement);
  }

  /** 海底放弃或无人和牌后结束本局。 */
  private finalizeDrawRound(room: InternalRoom): void {
    if (room.turnTimer) clearTimeout(room.turnTimer);
    if (room.aiTimer) clearTimeout(room.aiTimer);
    room.pendingBuGang = null;
    room.lastDiscard = null;
    this.clearAllQishouReveals(room);

    const roundDealerSeat = room.dealerSeat;
    room.phase = 'round_end';
    // 本局若有人摸了海底则由摸海底者接任下局庄家；无人摸海底则顺延下一位
    room.dealerSeat = room.seaDrawerSeat ?? (room.dealerSeat + 1) % 4;
    const roundDeltas = [0, 1, 2, 3].map(
      (i) => room.seats[i].score - (room.roundStartScores[i] ?? room.seats[i].score),
    ) as [number, number, number, number];
    const visible = this.getVisibleTiles(room);
    const cloneCat = (cfg: CatConfig): CatConfig => ({
      ...cfg,
      colors: { ...cfg.colors },
      paintStrokes: cfg.paintStrokes.map((st) => ({ ...st })),
    });
    const cloneMelds = (melds: Meld[]): Meld[] => melds.map((m) => ({ ...m, tiles: [...m.tiles] }));

    const playerSnapshots: SettlementPlayerSnapshot[] = room.seats.map((s, idx) => {
      const concealed = sortTiles(fullHand(s));
      const tingInfo =
        concealed.length % 3 === 1
          ? calculateTingInfo(concealed, s.melds, visible, room.settings.kamoMode)
          : [];
      return {
        seatIndex: idx,
        username: s.username,
        catConfig: cloneCat(s.catConfig),
        isDealer: idx === roundDealerSeat,
        finalScore: s.score,
        scoreDelta: roundDeltas[idx],
        winDelta: 0,
        bonusDelta: roundDeltas[idx],
        concealedHand: concealed,
        melds: cloneMelds(s.melds),
        finalDrawnTile: s.drawnTile,
        winningTile: null,
        roleTag: 'none',
        fanNames: [],
        basePoints: 0,
        tingWaits: tingInfo.map((t) => t.tile),
      };
    });

    const isMatchOver = room.roundNumber >= room.settings.totalRounds;
    const matchSummary = this.recordMatchRoundAndBuildSummary(
      room,
      {
        winSource: 'draw',
        winnerSeats: [],
        loserSeat: null,
        isSelfDraw: false,
        fanNames: ['荒庄流局'],
        wins: [],
        roundDeltas,
      },
      isMatchOver,
    );

    room.settlement = {
      settlementId: `s_${room.roomCode}_r${room.roundNumber}_${crypto.randomBytes(4).toString('hex')}`,
      wins: [],
      winnerSeat: null,
      loserSeat: null,
      isSelfDraw: false,
      winningTile: null,
      fanNames: ['荒庄流局'],
      isDaHu: false,
      basePoints: 0,
      birds: [],
      birdHits: 0,
      scoreDeltas: roundDeltas,
      winScoreDeltas: [0, 0, 0, 0],
      bonusScoreDeltas: [...roundDeltas] as [number, number, number, number],
      allHands: room.seats.map((s) => sortTiles(fullHand(s))),
      allMelds: room.seats.map((s) => cloneMelds(s.melds)),
      qishouRecords: room.qishouRecords.map((q) => ({
        seat: q.seat,
        types: [...q.types],
        tiles: [...q.tiles],
        ...(q.dice ? { dice: [q.dice[0], q.dice[1]] as [number, number] } : {}),
        ...(q.scoreDeltas
          ? { scoreDeltas: [...q.scoreDeltas] as [number, number, number, number] }
          : {}),
      })),
      isMatchOver,
      roundDealerSeat,
      winSource: 'draw',
      dice: [room.dice[0], room.dice[1]],
      gangRevealSeat: null,
      gangRevealTiles: [],
      seaTile: room.seaTile ?? null,
      playerSnapshots,
      matchSummary,
    };
    room.turnId++;
    this.broadcastState(room);
    for (let i = 0; i < 4; i++) {
      const s = room.seats[i];
      if (s.userId && !s.isAI) {
        this.store.recordRoundStats(s.userId, { won: false, daHu: false, scoreDelta: roundDeltas[i] });
      }
    }
    this.persistRoundPaipu(room, room.settlement);
  }

  /** 累计本场各局战绩；达到设定局数时生成完整终局输赢总账。 */
  private recordMatchRoundAndBuildSummary(
    room: InternalRoom,
    round: {
      winSource: SettlementWinSource;
      winnerSeats: number[];
      loserSeat: number | null;
      isSelfDraw: boolean;
      fanNames: string[];
      wins: WinDetail[];
      roundDeltas: [number, number, number, number];
    },
    isMatchOver: boolean,
  ): MatchSummary | undefined {
    for (const q of room.qishouRecords) {
      if (q.types.some((t) => t.includes('四喜'))) {
        room.matchSeatStats[q.seat].sixiCount += 1;
      }
    }
    for (const w of round.wins) {
      const stat = room.matchSeatStats[w.winnerSeat];
      stat.winsCount += 1;
      if (round.isSelfDraw) stat.selfDrawCount += 1;
      if (w.basePoints > 1) stat.daHuCount += 1;
    }
    if (round.loserSeat !== null && round.wins.length > 0) {
      room.matchSeatStats[round.loserSeat].dianPaoCount += 1;
    }
    for (let i = 0; i < 4; i++) {
      if (round.roundDeltas[i] > room.matchSeatStats[i].maxSingleWin) {
        room.matchSeatStats[i].maxSingleWin = round.roundDeltas[i];
      }
    }

    room.matchRoundHistory.push({
      roundNumber: room.roundNumber,
      winSource: round.winSource,
      winnerSeats: [...round.winnerSeats],
      loserSeat: round.loserSeat,
      fanNames: [...round.fanNames],
      scoreDeltas: [...round.roundDeltas] as [number, number, number, number],
    });

    if (!isMatchOver) return undefined;

    const cloneCat = (cfg: CatConfig): CatConfig => ({
      ...cfg,
      colors: { ...cfg.colors },
      paintStrokes: cfg.paintStrokes.map((st) => ({ ...st })),
    });

    const rawPlayers: Omit<MatchPlayerSummary, 'rank'>[] = room.seats.map((s, idx) => {
      const startScore = room.matchStartScores[idx] ?? 100;
      const finalScore = s.score;
      const netDelta = finalScore - startScore;
      const outcome: MatchPlayerSummary['outcome'] =
        netDelta > 0 ? 'win' : netDelta < 0 ? 'loss' : 'draw';
      const stat = room.matchSeatStats[idx];
      return {
        seatIndex: idx,
        username: s.username,
        catConfig: cloneCat(s.catConfig),
        startScore,
        finalScore,
        netDelta,
        outcome,
        winsCount: stat.winsCount,
        selfDrawCount: stat.selfDrawCount,
        daHuCount: stat.daHuCount,
        dianPaoCount: stat.dianPaoCount,
        sixiCount: stat.sixiCount,
        maxSingleWin: stat.maxSingleWin,
      };
    });

    rawPlayers.sort(
      (a, b) =>
        b.finalScore - a.finalScore ||
        b.winsCount - a.winsCount ||
        a.seatIndex - b.seatIndex,
    );

    const players: MatchPlayerSummary[] = rawPlayers.map((p, idx) => {
      const prev = idx > 0 ? rawPlayers[idx - 1] : null;
      const rank = prev && prev.finalScore === p.finalScore ? 0 : idx + 1;
      return { ...p, rank };
    });
    for (let i = 1; i < players.length; i++) {
      if (players[i].rank === 0) players[i].rank = players[i - 1].rank;
    }

    const topScore = players[0]?.finalScore ?? 100;
    const championSeats = players.filter((p) => p.finalScore === topScore).map((p) => p.seatIndex);
    const drawRounds = room.matchRoundHistory.filter((r) => r.winSource === 'draw').length;

    return {
      totalRounds: room.settings.totalRounds,
      completedRounds: room.matchRoundHistory.length,
      drawRounds,
      championSeats,
      players,
      rounds: room.matchRoundHistory.map((r) => ({
        ...r,
        winnerSeats: [...r.winnerSeats],
        fanNames: [...r.fanNames],
        scoreDeltas: [...r.scoreDeltas] as [number, number, number, number],
      })),
    };
  }

  private pushPaipuAction(room: InternalRoom, action: Omit<PaipuActionEvent, 'seq'>): void {
    room.roundActions.push({
      seq: room.roundActions.length + 1,
      ...action,
    });
  }

  /** 每局结束时为入座的真人玩家保存一份不可变个人牌谱。 */
  private persistRoundPaipu(room: InternalRoom, st: RoundSettlement): void {
    if (!this.store.savePaipuRecord || !st.playerSnapshots) return;
    const playedAt = new Date().toISOString();
    const baseId = st.settlementId || `p_${room.roomCode}_r${room.roundNumber}_${Date.now()}`;
    const openingHands = room.roundOpeningHands.map((h) => [...h]) as [
      TileCode[],
      TileCode[],
      TileCode[],
      TileCode[],
    ];
    const actions: PaipuActionEvent[] = room.roundActions.map((a) => ({
      ...a,
      ...(a.tiles ? { tiles: [...a.tiles] } : {}),
      ...(a.dice ? { dice: [a.dice[0], a.dice[1]] as [number, number] } : {}),
    }));

    for (const seat of room.seats) {
      if (!seat.userId || seat.isAI) continue;
      const myDelta = st.scoreDeltas[seat.seatIndex] ?? 0;
      const myOutcome: PaipuRecord['myOutcome'] =
        myDelta > 0 ? 'win' : myDelta < 0 ? 'loss' : 'draw';
      const record: PaipuRecord = {
        id: `${baseId}_s${seat.seatIndex}`,
        userId: seat.userId,
        playedAt,
        roomCode: room.roomCode,
        isSinglePlayer: room.isSinglePlayer,
        roundNumber: room.roundNumber,
        totalRounds: room.settings.totalRounds,
        mySeat: seat.seatIndex,
        dealerSeat: st.roundDealerSeat ?? room.dealerSeat,
        settings: {
          birdCount: room.settings.birdCount,
          kamoMode: room.settings.kamoMode,
        },
        winSource: st.winSource ?? 'draw',
        winnerSeats: st.wins.map((w) => w.winnerSeat),
        loserSeat: st.loserSeat,
        fanNames: [...st.fanNames],
        myScoreDelta: myDelta,
        myFinalScore: seat.score,
        myOutcome,
        scoreDeltas: [...st.scoreDeltas] as [number, number, number, number],
        openingHands: openingHands.map((h) => [...h]) as [
          TileCode[],
          TileCode[],
          TileCode[],
          TileCode[],
        ],
        playerSnapshots: st.playerSnapshots.map((p) => ({
          ...p,
          catConfig: {
            ...p.catConfig,
            colors: { ...p.catConfig.colors },
            paintStrokes: p.catConfig.paintStrokes.map((pt) => ({ ...pt })),
          },
          concealedHand: [...p.concealedHand],
          melds: p.melds.map((m) => ({ ...m, tiles: [...m.tiles] })),
          fanNames: [...p.fanNames],
          ...(p.tingWaits ? { tingWaits: [...p.tingWaits] } : {}),
        })),
        birds: st.birds.map((b) => ({ ...b })),
        ...(st.dice ? { dice: [st.dice[0], st.dice[1]] as [number, number] } : {}),
        gangRevealSeat: st.gangRevealSeat ?? null,
        ...(st.gangRevealTiles ? { gangRevealTiles: [...st.gangRevealTiles] } : {}),
        seaTile: st.seaTile ?? null,
        qishouRecords: st.qishouRecords.map((q) => ({
          seat: q.seat,
          types: [...q.types],
          tiles: [...q.tiles],
          ...(q.dice ? { dice: [q.dice[0], q.dice[1]] as [number, number] } : {}),
          ...(q.scoreDeltas
            ? { scoreDeltas: [...q.scoreDeltas] as [number, number, number, number] }
            : {}),
        })),
        actions: actions.map((a) => ({
          ...a,
          ...(a.tiles ? { tiles: [...a.tiles] } : {}),
          ...(a.dice ? { dice: [a.dice[0], a.dice[1]] as [number, number] } : {}),
        })),
      };
      this.store.savePaipuRecord(record);

      // 让出事件循环后再分片执行神经网络复盘检讨，按 userId 分组追踪，绝不阻塞胡牌结算推送或无关用户。
      const policy = this.aiPolicy;
      const samples = room.roundDecisionLogs[seat.seatIndex].slice();
      if (policy && this.store.updatePaipuAIReview && samples.length > 0) {
        const uid = seat.userId;
        const recId = record.id;
        let userSet = this.pendingReviewsByUser.get(uid);
        if (!userSet) {
          userSet = new Set();
          this.pendingReviewsByUser.set(uid, userSet);
        }
        const task = yieldEventLoop()
          .then(() => analyzeRoundDecisions(policy, samples))
          .then((review) => {
            if (review) this.store.updatePaipuAIReview?.(uid, recId, review);
          })
          .catch((err) => {
            console.error('[RoomManager] Paipu AI review failed:', err);
          })
          .finally(() => {
            userSet!.delete(task);
            if (userSet!.size === 0) this.pendingReviewsByUser.delete(uid);
          });
        userSet.add(task);
      }
    }
  }

  private removeTiles(hand: TileCode[], toRemove: TileCode[]): void {
    for (const t of toRemove) {
      const idx = hand.indexOf(t);
      if (idx !== -1) hand.splice(idx, 1);
    }
  }

  // ==================== CAT FIGHTS, TAUNTS & SPECTATOR ROAMING ====================

  triggerFight(
    roomCode: string,
    userId: string,
    move: FightMoveId,
    targetType: 'seat' | 'spectator',
    targetId: string,
  ): void {
    const room = this.getRoom(roomCode);
    if (!room) return;

    const seat = room.seats.find((s) => s.userId === userId);
    const attackerType: 'seat' | 'spectator' = seat ? 'seat' : 'spectator';
    const attackerId = seat ? String(seat.seatIndex) : userId;

    if (attackerType === targetType && attackerId === targetId) return;

    // Cooldown guard (2.0s) to prevent overlapping chaos
    const now = Date.now();
    const last = room.fightCooldowns.get(attackerId) ?? 0;
    if (now - last < 1800) return;

    // Limit concurrent active fights to 2 to avoid visual pileup
    if (room.activeFights.size >= 2) return;

    // 丢纸团只能砸牌桌上的猫，被砸的猫会怪到旁边一只猫头上
    const blameSeat = move === 'paper_ball'
      ? this.pickPaperBallBlame(room, targetType, targetId, attackerType === 'seat' ? Number(attackerId) : null)
      : undefined;
    if (move === 'paper_ball' && blameSeat === undefined) return;
    // 狗叫效果已全面移除
    if (move === 'dog_bark') return;

    room.fightCooldowns.set(attackerId, now);
    this.store.recordFightStat(userId, 'started');

    if (move === 'paper_ball') {
      // 偷偷丢的纸团没有格挡环节；对峙只是表现，服务器只保留飞行期间的记录
      const fight: FightEvent = {
        id: `f_${crypto.randomBytes(4).toString('hex')}`,
        move,
        attackerType,
        attackerId,
        targetType,
        targetId,
        startedAt: now,
        parryWindowMs: 0,
        outcome: 'hit',
        blameSeat,
      };
      room.activeFights.set(fight.id, fight);
      this.broadcastEvent(room, { type: 'fight:start', fight });
      this.trackRoomTimer(room, () => {
        room.activeFights.delete(fight.id);
      }, 3000);
      return;
    }

    const parryWindowMs = move === 'dust_brawl' ? 900 : 1400;
    const fight: FightEvent = {
      id: `f_${crypto.randomBytes(4).toString('hex')}`,
      move,
      attackerType,
      attackerId,
      targetType,
      targetId,
      startedAt: now,
      parryWindowMs,
      outcome: move === 'dust_brawl' ? 'brawl' : 'pending',
    };

    room.activeFights.set(fight.id, fight);
    this.broadcastEvent(room, { type: 'fight:start', fight });

    // Check if target is an AI seat -> AI may counter/parry or trigger dust brawl!
    if (fight.outcome === 'pending') {
      const targetSeatObj =
        targetType === 'seat' ? room.seats[Number(targetId)] : undefined;
      if (targetSeatObj && (targetSeatObj.isAI || targetSeatObj.isManaged)) {
        const roll = Math.random();
        if (roll < 0.3) {
          this.trackRoomTimer(room, () => {
            this.resolveFightOutcome(room, fight.id, roll < 0.14 ? 'brawl' : 'blocked');
          }, 720);
        }
      }

      // Auto-resolve to 'hit' after parry window expires
      this.trackRoomTimer(room, () => {
        const active = room.activeFights.get(fight.id);
        if (active && active.outcome === 'pending') {
          this.resolveFightOutcome(room, fight.id, 'hit');
        }
      }, parryWindowMs);
    } else {
      this.trackRoomTimer(room, () => {
        room.activeFights.delete(fight.id);
      }, 3600);
    }
  }

  /**
   * 出牌 / 响应阶段开始时刷新情绪：只推理当下有决策的座位（模型要求有合法动作），其余座位保留上一次的情绪，
   * 所以每一圈每只猫至少更新一次。Gen4 模型批量推理，按 src/shared/catEmotion.ts 的公式换算后广播。
   * 只在服务器装了神经网络策略时运行；结果过期（已进入下一阶段）就丢弃；失败只打日志，不影响牌局。
   */
  private async refreshSeatEmotions(room: InternalRoom): Promise<void> {
    if (!this.shouldUseNeuralPolicyForRoom(room)) return;
    // 真人处于可胡响应窗口或自摸可胡阶段时跳过纯装饰性的猫情绪推理，让主线程优先响应胡牌点击
    if (
      room.turnPhase === 'react' &&
      [...room.pendingReactions.entries()].some(
        ([idx, r]) => r.canHu && !room.seats[idx].isAI && !room.submittedReactions.has(idx),
      )
    ) {
      return;
    }
    if (
      room.turnPhase === 'discard' &&
      !room.seats[room.currentTurnSeat].isAI &&
      this.computeSelfActions(room, room.currentTurnSeat)?.canHu
    ) {
      return;
    }
    const turnId = room.turnId;
    const stale = () => room.turnId !== turnId || room.phase !== 'playing';
    try {
      await yieldEventLoop();
      if (stale()) return;
      const policy = await this.resolveRoomAIPolicy(room);
      if (!policy || stale()) return;
      // 仅对当前阶段真正有合法动作的座位构建视角，不再白建其余 3 家视角
      const candidateSeats: number[] =
        room.turnPhase === 'discard'
          ? [room.currentTurnSeat]
          : room.turnPhase === 'react'
            ? [...room.pendingReactions.keys()].filter((idx) => !room.submittedReactions.has(idx))
            : [];
      const seats: number[] = [];
      const views: PlayerView[] = [];
      for (const idx of candidateSeats) {
        const s = room.seats[idx];
        if (!s || (!s.isAI && s.userId === null)) continue;
        const v = this.buildPlayerView(room, idx);
        if (v.legalActions.length > 0) {
          seats.push(idx);
          views.push(v);
        }
      }
      if (views.length === 0) return;
      const preds = await this.predictSeatsForTurn(room, policy, turnId, seats, views);
      if (stale()) return;
      seats.forEach((seat, k) => {
        const pred = preds[k];
        if (!pred) return;
        const prev = room.emotionPrevValue[seat];
        // 心情的“摸牌波动”只在刚摸牌的那家更新，其余座位沿用上一次
        if (room.turnPhase === 'discard' && seat === room.currentTurnSeat) {
          room.emotionDelta[seat] = prev === null ? 0 : pred.value - prev;
        }
        room.emotionPrevValue[seat] = pred.value;
        room.seatEmotions[seat] = computeSeatEmotion(views[k], pred, room.emotionDelta[seat]);
      });
      this.broadcastEvent(room, { type: 'seat:emotion', emotions: room.seatEmotions });
    } catch (err) {
      console.warn('[RoomManager] 刷新猫情绪失败:', err);
    }
  }

  /** 被砸的猫看向左右两侧的邻座，优先怪那只无辜的（不是真正丢纸团的） */
  private pickPaperBallBlame(
    room: InternalRoom,
    targetType: 'seat' | 'spectator',
    targetId: string,
    attackerSeat: number | null,
  ): number | undefined {
    if (targetType !== 'seat') return undefined;
    const target = Number(targetId);
    if (!Number.isInteger(target) || target < 0 || target > 3) return undefined;
    const occupied = (i: number) => room.seats[i].isAI || room.seats[i].userId !== null;
    const neighbors = [(target + 1) % 4, (target + 3) % 4].filter(occupied);
    const innocent = neighbors.filter((s) => s !== attackerSeat);
    const pool = innocent.length > 0 ? innocent : neighbors;
    if (pool.length === 0) return undefined;
    return pool[Math.floor(Math.random() * pool.length)];
  }

  parryFight(roomCode: string, userId: string, fightId: string, counterBrawl: boolean): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    const fight = room.activeFights.get(fightId);
    if (!fight || fight.outcome !== 'pending') return;

    const seat = room.seats.find((s) => s.userId === userId);
    const myType = seat ? 'seat' : 'spectator';
    const myId = seat ? String(seat.seatIndex) : userId;
    if (fight.targetType !== myType || fight.targetId !== myId) return;

    this.store.recordFightStat(userId, 'parried');
    this.resolveFightOutcome(room, fightId, counterBrawl ? 'brawl' : 'blocked');
  }

  private resolveFightOutcome(
    room: InternalRoom,
    fightId: string,
    outcome: 'hit' | 'blocked' | 'brawl',
  ): void {
    const fight = room.activeFights.get(fightId);
    if (!fight || fight.outcome !== 'pending') return;
    fight.outcome = outcome;
    fight.resolvedAt = Date.now();
    this.broadcastEvent(room, { type: 'fight:resolve', fight });
    this.trackRoomTimer(room, () => {
      room.activeFights.delete(fightId);
    }, 3200);
  }

  triggerTaunt(roomCode: string, userId: string, tauntId: TauntId, bubbleText: string | null): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    const seat = room.seats.find((s) => s.userId === userId);
    const actorType: 'seat' | 'spectator' = seat ? 'seat' : 'spectator';
    const actorId = seat ? String(seat.seatIndex) : userId;

    const safeText = bubbleText ? bubbleText.trim().slice(0, 32) : null;
    const event: TauntEvent = {
      id: `t_${crypto.randomBytes(4).toString('hex')}`,
      actorType,
      actorId,
      tauntId,
      bubbleText: safeText,
      timestamp: Date.now(),
    };

    if (actorType === 'spectator') {
      const sp = room.spectators.get(userId);
      if (sp) {
        sp.tauntId = tauntId;
        sp.bubbleText = safeText;
        sp.bubbleUntil = Date.now() + 3400;
      }
    }

    this.broadcastEvent(room, { type: 'taunt:trigger', taunt: event });
  }

  updateSpectatorMove(
    roomCode: string,
    userId: string,
    payload: { x: number; z: number; rotY: number; jumping?: boolean },
  ): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    const sp = room.spectators.get(userId);
    if (!sp) return;
    const clamped = clampSpectatorPosition(Number(payload.x) || 0, Number(payload.z) || 0);
    sp.x = clamped.x;
    sp.z = clamped.z;
    sp.rotY = Number.isFinite(Number(payload.rotY)) ? Number(payload.rotY) : sp.rotY;
    sp.jumping = Boolean(payload.jumping);

    this.broadcastEvent(room, {
      type: 'spectator:moved',
      spectator: sp,
    });
  }

  triggerSpectatorAction(
    roomCode: string,
    userId: string,
    action: 'punch' | 'flurry' | 'cheer' | 'whistle' | 'tease' | 'brawl',
    targetId?: string,
  ): void {
    const room = this.getRoom(roomCode);
    if (!room) return;
    const sp = room.spectators.get(userId);
    if (!sp) return;
    sp.action = action;
    sp.actionUntil = Date.now() + 1600;

    const targetSeatStr =
      targetId && ['0', '1', '2', '3'].includes(targetId)
        ? targetId
        : String(normalizeWatchedSeat(sp.watchedSeat));

    // Launch real physical run-out-and-hit moves so spectator interactions are lively & tangible!
    if (action === 'punch') {
      this.triggerFight(roomCode, userId, 'table_punch', 'seat', targetSeatStr);
      return;
    }
    if (action === 'flurry' || action === 'tease') {
      this.triggerFight(roomCode, userId, 'throw_mouse', 'seat', targetSeatStr);
      return;
    }
    if (action === 'brawl') {
      let peer: SpectatorEntity | undefined;
      if (targetId && room.spectators.has(targetId) && targetId !== userId) {
        peer = room.spectators.get(targetId);
      } else {
        for (const other of room.spectators.values()) {
          if (other.id !== userId) {
            peer = other;
            break;
          }
        }
      }
      if (peer) {
        this.triggerFight(roomCode, userId, 'dust_brawl', 'spectator', peer.id);
      } else {
        this.triggerFight(roomCode, userId, 'dust_brawl', 'seat', targetSeatStr);
      }
      return;
    }

    if (action === 'cheer') {
      this.triggerTaunt(roomCode, userId, 'cheer_confetti', '好牌！这把稳哒！');
      return;
    }
    if (action === 'whistle') {
      this.triggerTaunt(roomCode, userId, 'whistle_hype', '嘘——快出快出！');
      return;
    }

    this.broadcastEvent(room, {
      type: 'spectator:action',
      spectatorId: userId,
      action,
      teasedSeat: Number(targetSeatStr),
      timestamp: Date.now(),
    });
  }

  // ==================== SNAPSHOT BUILDING & BROADCASTING ====================

  private viewerForUser(room: InternalRoom, userId: string) {
    const player = room.seats.find((s) => s.userId === userId);
    const spectator = room.spectators.get(userId);
    const viewerRole: 'player' | 'spectator' = player ? 'player' : 'spectator';
    const viewerSeat = player?.seatIndex ?? normalizeWatchedSeat(spectator?.watchedSeat ?? 0);
    const canSeeHand = (targetSeat: number) => Boolean(player || spectator) && shouldRevealSeatHand({
      phase: room.phase,
      viewerRole,
      viewerSeat,
      targetSeat,
      spectatorCanPeek: room.settings.spectatorCanPeek,
      isWatchAIOnly: room.isWatchAIOnly,
      isSinglePlayer: room.isSinglePlayer,
      revealOpponentHands: Boolean(room.settings.revealOpponentHands),
    });
    return { viewerRole, viewerSeat, canSeeHand };
  }

  /** 事件和快照须保持一致。开骰亮牌公开，普通补张与暗杠牌码遵循手牌可见性。 */
  private visibleAnim(room: InternalRoom, canSeeHand: (seat: number) => boolean): LastActionAnim | null {
    const action = room.lastAnim;
    if (!action || (action.type !== 'draw' && action.type !== 'gang') || canSeeHand(action.seat)) return action;
    if (action.type === 'draw') return { ...action, tile: undefined };
    const concealed = room.seats[action.seat].melds.some(m => m.type === 'an_gang' && m.tiles[0] === action.tile);
    return {
      ...action,
      tile: concealed ? undefined : action.tile,
      gangTiles: action.dice ? action.gangTiles : undefined,
    };
  }

  /** 快照只公开墙牌槽号，过滤其他玩家的暗牌和已提交的响应。 */
  buildSnapshotForUser(room: InternalRoom, userId: string): RoomStateSnapshot {
    const { viewerRole, viewerSeat, canSeeHand } = this.viewerForUser(room, userId);
    const players: ClientPlayerView[] = room.seats.map((s) => {
      const reveal = canSeeHand(s.seatIndex);
      return {
        seatIndex: s.seatIndex,
        userId: s.userId,
        username: s.username,
        isAI: s.isAI,
        isConnected: s.isConnected,
        isManaged: s.isManaged,
        catConfig: s.catConfig,
        score: s.score,
        // 从已经结算的局次计算，补发快照、断线重连或切换观战座位都不会重复贴。
        paperStripCount: room.isSinglePlayer || room.isWatchAIOnly ? undefined :
          room.matchRoundHistory.reduce((n, round) => n + Number(round.scoreDeltas[s.seatIndex] < 0), 0),
        handCount: s.hand.length + (s.drawnTile !== null ? 1 : 0),
        hand: reveal ? [...s.hand] : null,
        drawnTile: reveal ? s.drawnTile : null,
        hasDrawnTile: s.drawnTile !== null,
        // 暗杠公开副露类型和操作方式，牌码仅对获准看手牌的视角可见。
        melds: reveal ? s.melds : s.melds.map(m => m.type === 'an_gang' ? { ...m, tiles: [] } : m),
        discards: s.discards,
        qishouDeclared: s.qishouDeclared,
        qishouRevealTiles: s.qishouRevealTiles.length > 0 ? [...s.qishouRevealTiles] : undefined,
        qishouRevealTypes: s.qishouRevealTiles.length > 0 ? [...s.qishouRevealTypes] : undefined,
        qishouRevealTurnsLeft: s.qishouRevealTiles.length > 0 ? s.qishouRevealTurnsLeft : undefined,
        isKaiShaiLocked: s.isKaiShaiLocked,
        mustDiscardDrawnTile: s.isKaiShaiLocked || (room.seaTile !== undefined && s.drawnTile !== null),
        gangRevealTiles: s.gangRevealTiles.length > 0 ? [...s.gangRevealTiles] : undefined,
        emotion: room.seatEmotions[s.seatIndex] ?? undefined,
      };
    });

    const myReaction =
      viewerRole === 'player' && room.turnPhase === 'react' && !room.submittedReactions.has(viewerSeat)
        ? room.pendingReactions.get(viewerSeat) ?? null
        : null;

    const mySelfActions =
      viewerRole === 'player' ? this.computeSelfActions(room, viewerSeat) : null;

    const myQishouTypes =
      viewerRole === 'player' &&
      room.turnPhase === 'qishou' &&
      room.qishouQueue[0]?.seat === viewerSeat
        ? [...room.qishouQueue[0].types]
        : null;

    return {
      roomCode: room.roomCode,
      hostUserId: room.hostUserId,
      isSinglePlayer: room.isSinglePlayer,
      isWatchAIOnly: room.isWatchAIOnly,
      phase: room.phase,
      settings: {
        ...room.settings,
        ...(room.settings.seatAIProfiles
          ? { seatAIProfiles: [...room.settings.seatAIProfiles] as RoomSettings['seatAIProfiles'] }
          : {}),
      },
      roundNumber: room.roundNumber,
      dealerSeat: room.dealerSeat,
      dice: room.dice,
      wallRemaining: room.wall.length,
      wallSlots: room.wallSlots,
      turnId: room.turnId,
      totalWall: room.totalWall,
      currentTurnSeat: room.currentTurnSeat,
      turnPhase: room.turnPhase,
      turnDeadline: room.turnDeadline,
      turnDurationSec: room.turnDurationSec,
      players,
      spectators: Array.from(room.spectators.values()),
      viewerRole,
      viewerSeat,
      myReaction,
      mySelfActions,
      myQishouTypes,
      lastDiscard: room.lastDiscard,
      lastAnim: this.visibleAnim(room, canSeeHand),
      settlement: room.phase === 'round_end' ? room.settlement : null,
    };
  }

  /** 仅为连接本人生成最新快照，用于恢复前台或拒绝过期提交后的校时。 */
  syncClient(roomCode: string, userId: string, ws: WebSocket): void {
    const room = this.getRoom(roomCode);
    if (!room || room.clients.get(userId)?.ws !== ws || ws.readyState !== 1) return;
    const state = this.buildSnapshotForUser(room, userId);
    ws.send(JSON.stringify({ type: 'room:state', state, serverTime: Date.now(), silent: true }));
  }

  /** 广播连接各自可见的快照，并携带服务端时钟（可指定对某重连/新入连接静默免重播动画，或回执乐观请求号）。 */
  private broadcastState(
    room: InternalRoom,
    silentUserId?: string,
    ack?: { userId: string; requestId: string },
  ): void {
    const now = Date.now();
    for (const [uid, client] of room.clients.entries()) {
      if (client.ws.readyState === 1) {
        const snapshot = this.buildSnapshotForUser(room, uid);
        const payload: Record<string, unknown> = {
          type: 'room:state',
          state: snapshot,
          serverTime: now,
        };
        if (uid === silentUserId) payload.silent = true;
        if (ack && uid === ack.userId) payload.ackRequestId = ack.requestId;
        client.ws.send(JSON.stringify(payload));
      }
    }
  }

  private broadcastEvent(room: InternalRoom, payload: unknown): void {
    const raw = JSON.stringify(payload);
    for (const client of room.clients.values()) {
      if (client.ws.readyState === 1) {
        client.ws.send(raw);
      }
    }
  }
}

export const roomManager = new RoomManager();
