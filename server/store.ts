import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { createDefaultCatConfig, normalizeCatConfig } from '../src/shared/catBreeds.ts';
import { isSqlConfigured } from '../src/db/index.ts';
import * as teahouseDb from '../src/db/teahouseDb.ts';
import type {
  AdminUserSummary,
  CatConfig,
  InviteCodeInfo,
  PaipuRecord,
  UserProfile,
  UserStats,
} from '../src/shared/types.ts';

interface StoredUser {
  id: string;
  username: string;
  passwordSalt: string;
  passwordHash: string;
  catConfig: CatConfig;
  stats: UserStats;
  createdAt: string;
  isAdmin?: boolean;
  isGuest?: boolean;
  isFirebase?: boolean;
}

interface StoredSession {
  token: string;
  userId: string;
  createdAt: number;
  expiresAt: number;
}

interface StoreData {
  users: StoredUser[];
  inviteCodes: InviteCodeInfo[];
  sessions: StoredSession[];
  paipuRecords?: PaipuRecord[];
  /** 每日何切全服作答记录：{ [dateKey]: { [questionId]: { [userId]: actionId } } } */
  heqieDailySubmissions?: Record<string, Record<string, Record<string, number>>>;
  /** 玩家错题本已掌握记录：{ [userId]: string[] } */
  heqieMasteredMistakes?: Record<string, string[]>;
}

const MAX_PAIPU_PER_USER = 50;

const DATA_DIR = path.resolve(process.cwd(), 'data');
const STORE_PATH = path.join(DATA_DIR, 'teahouse-store.json');

const PRESET_CODES: string[] = [
  'YUELU-2026',
  'CHANGSHA-888',
  'MAHJONG-CAT1',
  'MAHJONG-CAT2',
  'MAHJONG-CAT3',
  'TEAHOUSE-VIP',
];

export function sanitizeCatConfig(input: unknown, fallbackName = '岳麓茶猫'): CatConfig {
  return normalizeCatConfig(input, fallbackName);
}

function hashPassword(password: string, salt: string): string {
  return crypto.scryptSync(password, salt, 64).toString('hex');
}

function verifyPassword(password: string, salt: string, storedHash: string): boolean {
  if (!salt || !storedHash || salt === '!' || storedHash === '!') return false;
  const derived = crypto.scryptSync(password, salt, 64);
  const target = Buffer.from(storedHash, 'hex');
  if (derived.length !== target.length) return false;
  return crypto.timingSafeEqual(derived, target);
}

function toPublicProfile(u: StoredUser): UserProfile {
  return {
    id: u.id,
    username: u.username,
    catConfig: normalizeCatConfig(u.catConfig, u.username),
    stats: u.stats,
    createdAt: u.createdAt,
    isAdmin: u.isAdmin,
  };
}

function lruSet<K, V>(map: Map<K, V>, key: K, value: V, maxSize: number): void {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= maxSize) {
    const oldestKey = map.keys().next().value;
    if (oldestKey !== undefined) map.delete(oldestKey);
  }
  map.set(key, value);
}

const MAX_USER_CACHE_SIZE = 2000;
const TOKEN_CACHE_TTL_MS = 600_000;

export class TeahouseStore {
  private storePath: string;
  private dataDir: string;
  private data: StoreData;
  private readonly useSql: boolean;
  private sqlReadyPromise: Promise<void> | null = null;
  private userProfileCache = new Map<string, UserProfile>();
  private tokenUserCache = new Map<string, { user: UserProfile; expiresAt: number }>();
  private paipuWriteQueue = new Map<string, Promise<void>>();
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private saveInFlight: Promise<void> = Promise.resolve();
  private saveDirty = false;
  private saveSeq = 0;

  constructor(storePath?: string) {
    const resolvedPath = storePath || process.env.TEAHOUSE_STORE_PATH || STORE_PATH;
    this.storePath = path.resolve(resolvedPath);
    this.dataDir = path.dirname(this.storePath);
    // Tests passing an explicit temp storePath remain isolated file-backed stores.
    this.useSql = !storePath && !process.env.TEAHOUSE_STORE_PATH && isSqlConfigured();
    if (!this.useSql) {
      try {
        fs.mkdirSync(this.dataDir, { recursive: true });
      } catch {
        // 忽略目录已存在或受限权限
      }
    }
    this.data = this.useSql ? this.readSeedSnapshotOnly() : this.load();
  }

  isUsingSql(): boolean {
    return this.useSql;
  }

  private readSeedSnapshotOnly(): StoreData {
    try {
      if (fs.existsSync(this.storePath)) {
        const raw = fs.readFileSync(this.storePath, 'utf-8');
        const parsed = JSON.parse(raw) as StoreData;
        if (parsed && Array.isArray(parsed.users) && Array.isArray(parsed.inviteCodes)) {
          return parsed;
        }
      }
    } catch {
      // Ignore missing or unreadable local seed snapshot
    }
    return {
      users: [],
      inviteCodes: PRESET_CODES.map((code) => ({ code, used: false, isPreset: true })),
      sessions: [],
      paipuRecords: [],
    };
  }

  private async ensureSqlReady(): Promise<void> {
    if (!this.useSql) return;
    if (!this.sqlReadyPromise) {
      this.sqlReadyPromise = teahouseDb
        .seedInitialDataSql(PRESET_CODES, this.data.users, this.data.inviteCodes)
        .then(() => {
          // SQL 初始化完成后释放本地种子快照引用，避免常驻内存
          this.data = { users: [], inviteCodes: [], sessions: [], paipuRecords: [] };
        })
        .catch((err) => {
          this.sqlReadyPromise = null;
          throw err;
        });
    }
    await this.sqlReadyPromise;
  }

  private cacheUserProfile(user: UserProfile | null): UserProfile | null {
    if (user) {
      lruSet(this.userProfileCache, user.id, user, MAX_USER_CACHE_SIZE);
      for (const entry of this.tokenUserCache.values()) {
        if (entry.user.id === user.id) entry.user = user;
      }
    }
    return user;
  }

  private cacheTokenUser(token: string, user: UserProfile): void {
    lruSet(
      this.tokenUserCache,
      token,
      { user, expiresAt: Date.now() + TOKEN_CACHE_TTL_MS },
      MAX_USER_CACHE_SIZE,
    );
  }

  private invalidateTokensForUser(userId: string, preserveToken?: string | null): void {
    for (const [tok, entry] of this.tokenUserCache.entries()) {
      if (entry.user.id === userId && (!preserveToken || tok !== preserveToken)) {
        this.tokenUserCache.delete(tok);
      }
    }
  }

  /** 按 userId 串行化牌谱写入与 AI 复盘回填，杜绝 UPDATE 抢跑 INSERT 导致复盘丢失。 */
  private enqueuePaipuWrite(userId: string, label: string, op: () => Promise<void>): Promise<void> {
    const prev = this.paipuWriteQueue.get(userId) ?? Promise.resolve();
    const next = prev
      .catch(() => {})
      .then(() => this.ensureSqlReady())
      .then(op)
      .catch((err) => {
        console.error(`[Store] Async ${label} failed:`, err);
      });
    this.paipuWriteQueue.set(userId, next);
    void next.finally(() => {
      if (this.paipuWriteQueue.get(userId) === next) {
        this.paipuWriteQueue.delete(userId);
      }
    });
    return next;
  }

  async flushPaipuWritesAsync(userId?: string): Promise<void> {
    if (userId) {
      while (true) {
        const pending = this.paipuWriteQueue.get(userId);
        if (!pending) break;
        await pending;
      }
      return;
    }
    while (this.paipuWriteQueue.size > 0) {
      await Promise.allSettled(Array.from(this.paipuWriteQueue.values()));
    }
  }

  private pruneExpiredGuestsIn(data: StoreData, now = Date.now()): void {
    data.sessions = (data.sessions ?? []).filter((s) => s.expiresAt > now);
    const activeIds = new Set(data.sessions.map((s) => s.userId));
    data.users = data.users.filter((u) => !u.isGuest || activeIds.has(u.id));
    const survivingUsers = new Set(data.users.map((u) => u.id));
    data.paipuRecords = (data.paipuRecords ?? []).filter((r) => survivingUsers.has(r.userId));
  }

  private load(): StoreData {
    try {
      if (fs.existsSync(this.storePath)) {
        const raw = fs.readFileSync(this.storePath, 'utf-8');
        const parsed = JSON.parse(raw) as StoreData;
        if (parsed && Array.isArray(parsed.users) && Array.isArray(parsed.inviteCodes)) {
          // Ensure all preset codes exist
          for (const code of PRESET_CODES) {
            if (!parsed.inviteCodes.some((c) => c.code === code)) {
              parsed.inviteCodes.push({ code, used: false, isPreset: true });
            }
          }
          // Automatically fallback any removed legacy breeds on persisted users
          for (const user of parsed.users) {
            user.catConfig = normalizeCatConfig(user.catConfig, user.username || '岳麓茶猫');
          }
          this.pruneExpiredGuestsIn(parsed);
          return parsed;
        }
      }
    } catch {
      // Fall through to clean initialization
    }

    const initial: StoreData = {
      users: [],
      inviteCodes: PRESET_CODES.map((code) => ({ code, used: false, isPreset: true })),
      sessions: [],
      paipuRecords: [],
    };
    this.data = initial;
    this.save();
    return initial;
  }

  /** 合并防抖异步落盘（紧凑 JSON），彻底避免热路径反复 fs.writeFileSync 阻塞事件循环。 */
  private save(): void {
    if (this.useSql) return;
    this.saveDirty = true;
    if (this.saveTimer) return;
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      this.enqueueAsyncDiskWrite();
    }, 80);
    if (typeof this.saveTimer.unref === 'function') this.saveTimer.unref();
  }

  private enqueueAsyncDiskWrite(): void {
    if (!this.saveDirty || this.useSql) return;
    this.saveDirty = false;
    const payload = JSON.stringify(this.data);
    const tmp = `${this.storePath}.${process.pid}.${++this.saveSeq}.tmp`;
    this.saveInFlight = this.saveInFlight
      .catch(() => {})
      .then(async () => {
        if (!fs.existsSync(this.dataDir)) return;
        await fs.promises.writeFile(tmp, payload, 'utf-8');
        await fs.promises.rename(tmp, this.storePath);
      })
      .catch((err) => {
        try {
          if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
        } catch {
          // 忽略临时文件清理异常
        }
        if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') {
          if (fs.existsSync(this.dataDir)) this.saveDirty = true;
          console.error('Failed to persist store:', err);
        }
      });
  }

  /** 优雅退出时刷净尚未落盘的本地 JSON 数据与 SQL 牌谱写队列。 */
  async flushSaveAsync(): Promise<void> {
    while (this.saveTimer || this.saveDirty) {
      if (this.saveTimer) {
        clearTimeout(this.saveTimer);
        this.saveTimer = null;
      }
      if (this.saveDirty) {
        this.enqueueAsyncDiskWrite();
      }
      await this.saveInFlight;
      if (this.saveDirty && !this.saveTimer) break;
    }
    await this.saveInFlight;
    if (this.useSql) {
      await this.flushPaipuWritesAsync();
    }
  }

  getPresetCodes(): InviteCodeInfo[] {
    return this.data.inviteCodes.filter((c) => c.isPreset);
  }

  getAllInviteCodes(): InviteCodeInfo[] {
    return [...this.data.inviteCodes];
  }

  generateInviteCode(): InviteCodeInfo {
    const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
    let code = '';
    for (let attempt = 0; attempt < 20; attempt++) {
      let part = '';
      for (let i = 0; i < 6; i++) {
        part += alphabet[crypto.randomInt(0, alphabet.length)];
      }
      code = `YL-${part}`;
      if (!this.data.inviteCodes.some((c) => c.code === code)) break;
    }
    const entry: InviteCodeInfo = { code, used: false, isPreset: false };
    this.data.inviteCodes.unshift(entry);
    this.save();
    return entry;
  }

  register(
    usernameRaw: string,
    password: string,
    inviteCodeRaw: string,
    catNameRaw?: string,
  ): { user: UserProfile; token: string } | { error: string } {
    const username = usernameRaw.trim();
    const inviteCode = inviteCodeRaw.trim().toUpperCase();

    if (username.length < 2 || username.length > 18) {
      return { error: '用户名长度需在 2 至 18 个字符之间' };
    }
    if (!/^[\u4e00-\u9fa5a-zA-Z0-9_-]+$/.test(username)) {
      return { error: '用户名仅支持中英文、数字、下划线与连字符' };
    }
    if (password.length < 4 || password.length > 64) {
      return { error: '密码长度需在 4 至 64 位之间' };
    }
    if (!inviteCode) {
      return { error: '请填写有效的注册码' };
    }

    const codeEntry = this.data.inviteCodes.find((c) => c.code.toUpperCase() === inviteCode);
    if (!codeEntry) {
      return { error: '注册码无效，请使用下方测试注册码或向房主索取' };
    }
    if (codeEntry.used) {
      return { error: `注册码「${codeEntry.code}」已被使用，请更换其他注册码` };
    }

    if (this.data.users.some((u) => u.username.toLowerCase() === username.toLowerCase())) {
      return { error: '该用户名已存在，请直接登录或更换用户名' };
    }

    const salt = crypto.randomBytes(16).toString('hex');
    const passwordHash = hashPassword(password, salt);
    const userId = `u_${crypto.randomBytes(8).toString('hex')}`;
    const catName = (catNameRaw?.trim() || `${username}的猫`).slice(0, 14);

    const newUser: StoredUser = {
      id: userId,
      username,
      passwordSalt: salt,
      passwordHash,
      catConfig: createDefaultCatConfig('orange', catName),
      stats: {
        gamesPlayed: 0,
        wins: 0,
        daHuWins: 0,
        totalScore: 0,
        fightsStarted: 0,
        parriesWon: 0,
      },
      createdAt: new Date().toISOString(),
      isAdmin: this.data.users.length === 0,
    };

    codeEntry.used = true;
    codeEntry.usedBy = username;
    codeEntry.usedAt = new Date().toISOString();

    this.data.users.push(newUser);
    const token = this.createSession(userId);
    this.save();
    return { user: toPublicProfile(newUser), token };
  }

  login(usernameRaw: string, password: string): { user: UserProfile; token: string } | { error: string } {
    const username = usernameRaw.trim();
    if (!username || !password) {
      return { error: '请输入用户名和密码' };
    }
    const user = this.data.users.find((u) => u.username.toLowerCase() === username.toLowerCase());
    if (!user || !verifyPassword(password, user.passwordSalt, user.passwordHash)) {
      return { error: '用户名或密码错误' };
    }
    const token = this.createSession(user.id);
    this.save();
    return { user: toPublicProfile(user), token };
  }

  /**
   * 为免注册快捷体验或 ?autostart=1 签发独立访客身份，禁止多人共用同一访客账号导致互踢。
   */
  createQuickDemoUser(existingToken?: string | null): { user: UserProfile; token: string } {
    if (existingToken) {
      const existing = this.getUserByToken(existingToken);
      if (existing) {
        return { user: existing, token: existingToken };
      }
    }
    const suffix = crypto.randomBytes(2).toString('hex').toUpperCase();
    const user: StoredUser = {
      id: `u_guest_${crypto.randomBytes(6).toString('hex')}`,
      username: `岳麓茶客#${suffix}`,
      passwordSalt: '!',
      passwordHash: '!',
      catConfig: createDefaultCatConfig('orange', `茶客#${suffix}`),
      stats: {
        gamesPlayed: 0,
        wins: 0,
        daHuWins: 0,
        totalScore: 0,
        fightsStarted: 0,
        parriesWon: 0,
      },
      createdAt: new Date().toISOString(),
      isAdmin: false,
      isGuest: true,
    };
    this.data.users.push(user);
    const token = this.createSession(user.id);
    this.save();
    return { user: toPublicProfile(user), token };
  }

  /**
   * Bind a Firebase-authenticated user's cloud profile (loaded from Firestore) into an active game server session.
   */
  upsertFirebaseUser(payload: {
    uid: string;
    displayName: string;
    catConfig?: unknown;
    stats?: Partial<UserStats>;
    isAdmin?: boolean;
  }): { user: UserProfile; token: string } | { error: string } {
    const uid = String(payload.uid ?? '').trim();
    if (!/^[a-zA-Z0-9_-]{1,128}$/.test(uid)) {
      return { error: '无效的云端账号标识' };
    }
    const displayName = String(payload.displayName ?? '').trim().slice(0, 40) || '岳麓茶客';
    const existing = this.data.users.find((u) => u.id === uid);
    const safeStats: UserStats = {
      gamesPlayed: Math.max(0, Math.trunc(Number(payload.stats?.gamesPlayed) || 0)),
      wins: Math.max(0, Math.trunc(Number(payload.stats?.wins) || 0)),
      daHuWins: Math.max(0, Math.trunc(Number(payload.stats?.daHuWins) || 0)),
      totalScore: Math.trunc(Number(payload.stats?.totalScore) || 0),
      fightsStarted: Math.max(0, Math.trunc(Number(payload.stats?.fightsStarted) || 0)),
      parriesWon: Math.max(0, Math.trunc(Number(payload.stats?.parriesWon) || 0)),
    };

    if (existing) {
      existing.username = displayName;
      existing.isFirebase = true;
      if (payload.isAdmin) {
        existing.isAdmin = true;
      }
      if (payload.catConfig) {
        existing.catConfig = sanitizeCatConfig(payload.catConfig, displayName);
      }
      if (payload.stats) {
        existing.stats = safeStats;
      }
      const token = this.createSession(existing.id);
      this.save();
      return { user: toPublicProfile(existing), token };
    }

    const user: StoredUser = {
      id: uid,
      username: displayName,
      passwordSalt: '!',
      passwordHash: '!',
      catConfig: sanitizeCatConfig(payload.catConfig, displayName.slice(0, 14)),
      stats: safeStats,
      createdAt: new Date().toISOString(),
      isAdmin: Boolean(payload.isAdmin) || this.data.users.length === 0,
      isFirebase: true,
    };
    this.data.users.push(user);
    const token = this.createSession(user.id);
    this.save();
    return { user: toPublicProfile(user), token };
  }

  listManagedUsers(): AdminUserSummary[] {
    return this.data.users
      .filter((u) => !u.isGuest)
      .map((u) => {
        const cat = normalizeCatConfig(u.catConfig, u.username);
        const isFirebase = Boolean(u.isFirebase || (!u.id.startsWith('u_') && u.id.length >= 20));
        return {
          id: u.id,
          username: u.username,
          catName: cat.name,
          breed: cat.breed,
          stats: { ...u.stats },
          createdAt: u.createdAt,
          isAdmin: Boolean(u.isAdmin),
          authType: isFirebase ? 'firebase' : 'local',
        };
      });
  }

  resetUserPassword(
    userId: string,
    newPassword: string,
    preserveSessionToken?: string | null,
  ): { user: AdminUserSummary; revokedSessions: number } | { error: string } {
    if (typeof newPassword !== 'string' || newPassword.length < 4 || newPassword.length > 64) {
      return { error: '新密码长度需在 4 至 64 位之间' };
    }
    const target = this.data.users.find((u) => u.id === userId && !u.isGuest);
    if (!target) {
      return { error: '未找到该玩家账号' };
    }
    const isFirebase = Boolean(
      target.isFirebase || (!target.id.startsWith('u_') && target.id.length >= 20),
    );
    if (isFirebase) {
      return { error: '该账号通过 Google 云端登录，无需本地密码' };
    }

    const salt = crypto.randomBytes(16).toString('hex');
    target.passwordSalt = salt;
    target.passwordHash = hashPassword(newPassword, salt);

    const beforeSessions = this.data.sessions.length;
    this.data.sessions = this.data.sessions.filter(
      (s) => s.userId !== target.id || (preserveSessionToken && s.token === preserveSessionToken),
    );
    const revokedSessions = beforeSessions - this.data.sessions.length;
    this.save();

    const cat = normalizeCatConfig(target.catConfig, target.username);
    return {
      user: {
        id: target.id,
        username: target.username,
        catName: cat.name,
        breed: cat.breed,
        stats: { ...target.stats },
        createdAt: target.createdAt,
        isAdmin: Boolean(target.isAdmin),
        authType: 'local',
      },
      revokedSessions,
    };
  }

  private createSession(userId: string): string {
    const token = crypto.randomBytes(32).toString('hex');
    const now = Date.now();
    this.data.sessions.push({
      token,
      userId,
      createdAt: now,
      expiresAt: now + 1000 * 60 * 60 * 24 * 14, // 14 days
    });
    this.pruneExpiredGuestsIn(this.data, now);
    return token;
  }

  getUserByToken(token: string | null | undefined): UserProfile | null {
    if (!token) return null;
    const now = Date.now();
    const session = this.data.sessions.find((s) => s.token === token && s.expiresAt > now);
    if (!session) return null;
    const user = this.data.users.find((u) => u.id === session.userId);
    return user ? toPublicProfile(user) : null;
  }

  getUserById(userId: string): UserProfile | null {
    if (this.useSql) {
      return this.userProfileCache.get(userId) ?? null;
    }
    const user = this.data.users.find((u) => u.id === userId);
    return user ? toPublicProfile(user) : null;
  }

  revokeSession(token: string): void {
    this.data.sessions = this.data.sessions.filter((s) => s.token !== token);
    this.save();
  }

  updateCatConfig(userId: string, configInput: unknown): UserProfile | null {
    const user = this.data.users.find((u) => u.id === userId);
    if (!user) return null;
    user.catConfig = sanitizeCatConfig(configInput, user.catConfig.name);
    this.save();
    return toPublicProfile(user);
  }

  recordRoundStats(
    userId: string,
    delta: { won: boolean; daHu: boolean; scoreDelta: number },
  ): void {
    if (this.useSql) {
      const cached = this.userProfileCache.get(userId);
      if (cached) {
        cached.stats = {
          ...cached.stats,
          gamesPlayed: cached.stats.gamesPlayed + 1,
          wins: cached.stats.wins + (delta.won ? 1 : 0),
          daHuWins: cached.stats.daHuWins + (delta.daHu ? 1 : 0),
          totalScore: cached.stats.totalScore + delta.scoreDelta,
        };
      }
      void this.ensureSqlReady()
        .then(() => teahouseDb.recordRoundStatsSql(userId, delta))
        .then((nextStats) => {
          const cur = this.userProfileCache.get(userId);
          if (cur && nextStats) cur.stats = nextStats;
        })
        .catch((err) => {
          console.error('[Store] Async recordRoundStats failed:', err);
        });
      return;
    }
    const user = this.data.users.find((u) => u.id === userId);
    if (!user) return;
    user.stats.gamesPlayed += 1;
    if (delta.won) user.stats.wins += 1;
    if (delta.daHu) user.stats.daHuWins += 1;
    user.stats.totalScore += delta.scoreDelta;
    this.save();
  }

  recordFightStat(userId: string, type: 'started' | 'parried'): void {
    if (this.useSql) {
      const cached = this.userProfileCache.get(userId);
      if (cached) {
        cached.stats = {
          ...cached.stats,
          fightsStarted: cached.stats.fightsStarted + (type === 'started' ? 1 : 0),
          parriesWon: cached.stats.parriesWon + (type === 'parried' ? 1 : 0),
        };
      }
      void this.ensureSqlReady()
        .then(() => teahouseDb.recordFightStatSql(userId, type))
        .then((nextStats) => {
          const cur = this.userProfileCache.get(userId);
          if (cur && nextStats) cur.stats = nextStats;
        })
        .catch((err) => {
          console.error('[Store] Async recordFightStat failed:', err);
        });
      return;
    }
    const user = this.data.users.find((u) => u.id === userId);
    if (!user) return;
    if (type === 'started') user.stats.fightsStarted += 1;
    else user.stats.parriesWon += 1;
    this.save();
  }

  savePaipuRecord(record: PaipuRecord): void {
    if (this.useSql) {
      void this.enqueuePaipuWrite(record.userId, 'savePaipuRecord', () =>
        teahouseDb.savePaipuRecordSql(record),
      );
      return;
    }
    if (!this.data.users.some((u) => u.id === record.userId)) return;
    const list = this.data.paipuRecords ?? [];
    const deduped = list.filter((r) => !(r.userId === record.userId && r.id === record.id));
    deduped.unshift(record);
    let userCount = 0;
    this.data.paipuRecords = deduped.filter((r) => {
      if (r.userId !== record.userId) return true;
      userCount += 1;
      return userCount <= MAX_PAIPU_PER_USER;
    });
    this.save();
  }

  getUserPaipuList(userId: string, limit = MAX_PAIPU_PER_USER): PaipuRecord[] {
    const list = this.data.paipuRecords ?? [];
    return list.filter((r) => r.userId === userId).slice(0, Math.max(1, limit));
  }

  deleteUserPaipu(userId: string, recordId: string): boolean {
    const list = this.data.paipuRecords ?? [];
    const before = list.length;
    this.data.paipuRecords = list.filter((r) => !(r.userId === userId && r.id === recordId));
    if (this.data.paipuRecords.length === before) return false;
    this.save();
    return true;
  }

  updatePaipuAIReview(userId: string, recordId: string, review: PaipuRecord['aiReview']): boolean {
    if (!review) return false;
    if (this.useSql) {
      void this.enqueuePaipuWrite(userId, 'updatePaipuAIReview', async () => {
        const updated = await teahouseDb.updatePaipuAIReviewSql(userId, recordId, review);
        if (!updated) {
          console.warn(`[Store] updatePaipuAIReviewSql matched no record for ${userId}/${recordId}`);
        }
      });
      return true;
    }
    const rec = (this.data.paipuRecords ?? []).find((r) => r.userId === userId && r.id === recordId);
    if (!rec) return false;
    rec.aiReview = review;
    this.save();
    return true;
  }

  // ==================== ASYNC PERSISTENCE API (Cloud SQL or Local JSON) ====================

  async getPresetCodesAsync(): Promise<InviteCodeInfo[]> {
    if (!this.useSql) return this.getPresetCodes();
    await this.ensureSqlReady();
    return teahouseDb.getPresetCodesSql();
  }

  async getAllInviteCodesAsync(): Promise<InviteCodeInfo[]> {
    if (!this.useSql) return this.getAllInviteCodes();
    await this.ensureSqlReady();
    return teahouseDb.getAllInviteCodesSql();
  }

  async generateInviteCodeAsync(): Promise<InviteCodeInfo> {
    if (!this.useSql) return this.generateInviteCode();
    await this.ensureSqlReady();
    return teahouseDb.generateInviteCodeSql();
  }

  async registerAsync(
    usernameRaw: string,
    password: string,
    inviteCodeRaw: string,
    catNameRaw?: string,
  ): Promise<{ user: UserProfile; token: string } | { error: string }> {
    if (!this.useSql) return this.register(usernameRaw, password, inviteCodeRaw, catNameRaw);
    await this.ensureSqlReady();
    const res = await teahouseDb.registerUserSql(usernameRaw, password, inviteCodeRaw, catNameRaw);
    if ('user' in res) {
      this.cacheUserProfile(res.user);
      this.cacheTokenUser(res.token, res.user);
    }
    return res;
  }

  async loginAsync(
    usernameRaw: string,
    password: string,
  ): Promise<{ user: UserProfile; token: string } | { error: string }> {
    if (!this.useSql) return this.login(usernameRaw, password);
    await this.ensureSqlReady();
    const res = await teahouseDb.loginUserSql(usernameRaw, password);
    if ('user' in res) {
      this.cacheUserProfile(res.user);
      this.cacheTokenUser(res.token, res.user);
    }
    return res;
  }

  async createQuickDemoUserAsync(
    existingToken?: string | null,
  ): Promise<{ user: UserProfile; token: string }> {
    if (!this.useSql) return this.createQuickDemoUser(existingToken);
    await this.ensureSqlReady();
    const res = await teahouseDb.createQuickDemoUserSql(existingToken);
    this.cacheUserProfile(res.user);
    this.cacheTokenUser(res.token, res.user);
    return res;
  }

  async upsertFirebaseUserAsync(payload: {
    uid: string;
    displayName: string;
    catConfig?: unknown;
    stats?: Partial<UserStats>;
    isAdmin?: boolean;
  }): Promise<{ user: UserProfile; token: string } | { error: string }> {
    if (!this.useSql) return this.upsertFirebaseUser(payload);
    await this.ensureSqlReady();
    const res = await teahouseDb.upsertFirebaseUserSql(payload);
    if ('user' in res) {
      this.cacheUserProfile(res.user);
      this.cacheTokenUser(res.token, res.user);
    }
    return res;
  }

  async getUserByTokenAsync(token: string | null | undefined): Promise<UserProfile | null> {
    if (!token) return null;
    if (!this.useSql) return this.getUserByToken(token);
    const cached = this.tokenUserCache.get(token);
    if (cached && cached.expiresAt > Date.now()) {
      const freshProfile = this.userProfileCache.get(cached.user.id);
      if (freshProfile) {
        lruSet(this.userProfileCache, freshProfile.id, freshProfile, MAX_USER_CACHE_SIZE);
        return freshProfile;
      }
      return cached.user;
    }
    if (cached) this.tokenUserCache.delete(token);
    await this.ensureSqlReady();
    const user = await teahouseDb.getUserByTokenSql(token);
    if (user) {
      this.cacheUserProfile(user);
      this.cacheTokenUser(token, user);
    }
    return user;
  }

  async revokeSessionAsync(token: string): Promise<void> {
    const cached = this.tokenUserCache.get(token);
    if (!this.useSql) {
      this.tokenUserCache.delete(token);
      if (cached && cached.user.id.startsWith('u_guest_')) {
        this.userProfileCache.delete(cached.user.id);
      }
      this.revokeSession(token);
      return;
    }
    await this.ensureSqlReady();
    await teahouseDb.revokeSessionSql(token);
    // 数据库删除完成后再清缓存，杜绝删除窗口内的并发请求把旧会话重新写回 tokenUserCache
    this.tokenUserCache.delete(token);
    if (cached && cached.user.id.startsWith('u_guest_')) {
      this.userProfileCache.delete(cached.user.id);
    }
  }

  async listManagedUsersAsync(): Promise<AdminUserSummary[]> {
    if (!this.useSql) return this.listManagedUsers();
    await this.ensureSqlReady();
    return teahouseDb.listManagedUsersSql();
  }

  async resetUserPasswordAsync(
    userId: string,
    newPassword: string,
    preserveSessionToken?: string | null,
  ): Promise<{ user: AdminUserSummary; revokedSessions: number } | { error: string }> {
    if (!this.useSql) {
      const res = this.resetUserPassword(userId, newPassword, preserveSessionToken);
      if (!('error' in res)) this.invalidateTokensForUser(userId, preserveSessionToken);
      return res;
    }
    await this.ensureSqlReady();
    const res = await teahouseDb.resetUserPasswordSql(userId, newPassword, preserveSessionToken);
    if (!('error' in res)) {
      this.invalidateTokensForUser(userId, preserveSessionToken);
    }
    return res;
  }

  async updateCatConfigAsync(userId: string, configInput: unknown): Promise<UserProfile | null> {
    if (!this.useSql) return this.updateCatConfig(userId, configInput);
    await this.ensureSqlReady();
    const updated = await teahouseDb.updateCatConfigSql(userId, configInput);
    if (updated) this.cacheUserProfile(updated);
    return updated;
  }

  async getUserPaipuListAsync(userId: string, limit = MAX_PAIPU_PER_USER): Promise<PaipuRecord[]> {
    if (!this.useSql) return this.getUserPaipuList(userId, limit);
    await this.flushPaipuWritesAsync(userId);
    await this.ensureSqlReady();
    return teahouseDb.getUserPaipuListSql(userId, limit);
  }

  async getUserPaipuByIdAsync(userId: string, recordId: string): Promise<PaipuRecord | null> {
    if (!this.useSql) {
      return (
        (this.data.paipuRecords ?? []).find((r) => r.userId === userId && r.id === recordId) ?? null
      );
    }
    await this.flushPaipuWritesAsync(userId);
    await this.ensureSqlReady();
    return teahouseDb.getUserPaipuByIdSql(userId, recordId);
  }

  async updatePaipuAIReviewAsync(
    userId: string,
    recordId: string,
    review: PaipuRecord['aiReview'],
  ): Promise<boolean> {
    if (!review) return false;
    if (!this.useSql) {
      return this.updatePaipuAIReview(userId, recordId, review);
    }
    await this.flushPaipuWritesAsync(userId);
    await this.ensureSqlReady();
    return teahouseDb.updatePaipuAIReviewSql(userId, recordId, review);
  }

  async deleteUserPaipuAsync(userId: string, recordId: string): Promise<boolean> {
    if (!this.useSql) return this.deleteUserPaipu(userId, recordId);
    await this.flushPaipuWritesAsync(userId);
    await this.ensureSqlReady();
    return teahouseDb.deleteUserPaipuSql(userId, recordId);
  }

  // ==================== HEQIE DAILY & MISTAKE PROGRESS ====================

  recordHeqieDailySubmission(
    dateKey: string,
    questionId: string,
    userId: string,
    actionId: number,
  ): { totalSubmissions: number; byActionId: Record<string, number> } {
    if (!this.data.heqieDailySubmissions) this.data.heqieDailySubmissions = {};
    // 仅保留最近 14 天的每日一题记录，防止数据膨胀
    const allDates = Object.keys(this.data.heqieDailySubmissions).sort();
    while (allDates.length > 14) {
      const oldest = allDates.shift()!;
      if (oldest !== dateKey) delete this.data.heqieDailySubmissions[oldest];
    }
    const dayBucket = (this.data.heqieDailySubmissions[dateKey] ??= {});
    const qBucket = (dayBucket[questionId] ??= {});
    qBucket[userId] = actionId;
    this.save();
    return this.getHeqieDailyCommunityStats(dateKey, questionId);
  }

  getHeqieDailyUserSubmissions(dateKey: string, userId: string): Record<string, number> {
    const dayBucket = this.data.heqieDailySubmissions?.[dateKey];
    if (!dayBucket) return {};
    const out: Record<string, number> = {};
    for (const [qId, users] of Object.entries(dayBucket)) {
      if (users[userId] !== undefined) out[qId] = users[userId];
    }
    return out;
  }

  getHeqieDailyCommunityStats(
    dateKey: string,
    questionId: string,
  ): { totalSubmissions: number; byActionId: Record<string, number> } {
    const qBucket = this.data.heqieDailySubmissions?.[dateKey]?.[questionId];
    if (!qBucket) return { totalSubmissions: 0, byActionId: {} };
    const byActionId: Record<string, number> = {};
    let totalSubmissions = 0;
    for (const actId of Object.values(qBucket)) {
      const key = String(actId);
      byActionId[key] = (byActionId[key] ?? 0) + 1;
      totalSubmissions += 1;
    }
    return { totalSubmissions, byActionId };
  }

  getUserMasteredMistakes(userId: string): string[] {
    return [...(this.data.heqieMasteredMistakes?.[userId] ?? [])];
  }

  setUserMistakeMastered(userId: string, mistakeKey: string, mastered: boolean): string[] {
    if (!this.data.heqieMasteredMistakes) this.data.heqieMasteredMistakes = {};
    const cur = new Set(this.data.heqieMasteredMistakes[userId] ?? []);
    if (mastered) cur.add(mistakeKey);
    else cur.delete(mistakeKey);
    const list = Array.from(cur).slice(-200);
    this.data.heqieMasteredMistakes[userId] = list;
    this.save();
    return list;
  }
}

export const teahouseStore = new TeahouseStore();
