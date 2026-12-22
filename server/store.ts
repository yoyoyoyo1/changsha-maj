import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { createDefaultCatConfig, normalizeCatConfig } from '../src/shared/catBreeds.ts';
import type {
  CatConfig,
  InviteCodeInfo,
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
}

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

class TeahouseStore {
  private data: StoreData;

  constructor() {
    this.data = this.load();
  }

  private load(): StoreData {
    try {
      if (fs.existsSync(STORE_PATH)) {
        const raw = fs.readFileSync(STORE_PATH, 'utf-8');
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
          parsed.sessions = (parsed.sessions ?? []).filter((s) => s.expiresAt > Date.now());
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
    };
    this.data = initial;
    this.save();
    return initial;
  }

  private save(): void {
    try {
      fs.mkdirSync(DATA_DIR, { recursive: true });
      const tmp = `${STORE_PATH}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(this.data, null, 2), 'utf-8');
      fs.renameSync(tmp, STORE_PATH);
    } catch (err) {
      console.error('Failed to persist store:', err);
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
   * Quick demo session strictly for ?autostart=1 verification or quick guest entry without burning invite codes.
   */
  createQuickDemoUser(): { user: UserProfile; token: string } {
    const existing = this.data.users.find((u) => u.username === '岳麓茶客');
    if (existing) {
      const token = this.createSession(existing.id);
      this.save();
      return { user: toPublicProfile(existing), token };
    }
    const salt = crypto.randomBytes(16).toString('hex');
    const user: StoredUser = {
      id: `u_demo_${crypto.randomBytes(4).toString('hex')}`,
      username: '岳麓茶客',
      passwordSalt: salt,
      passwordHash: hashPassword(crypto.randomBytes(16).toString('hex'), salt),
      catConfig: createDefaultCatConfig('orange', '岳麓橘座'),
      stats: {
        gamesPlayed: 0,
        wins: 0,
        daHuWins: 0,
        totalScore: 0,
        fightsStarted: 0,
        parriesWon: 0,
      },
      createdAt: new Date().toISOString(),
      isAdmin: true,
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

    const salt = crypto.randomBytes(16).toString('hex');
    const user: StoredUser = {
      id: uid,
      username: displayName,
      passwordSalt: salt,
      passwordHash: hashPassword(crypto.randomBytes(16).toString('hex'), salt),
      catConfig: sanitizeCatConfig(payload.catConfig, displayName.slice(0, 14)),
      stats: safeStats,
      createdAt: new Date().toISOString(),
      isAdmin: this.data.users.length === 0,
    };
    this.data.users.push(user);
    const token = this.createSession(user.id);
    this.save();
    return { user: toPublicProfile(user), token };
  }

  private createSession(userId: string): string {
    const token = crypto.randomBytes(32).toString('hex');
    const now = Date.now();
    this.data.sessions = this.data.sessions.filter((s) => s.expiresAt > now);
    this.data.sessions.push({
      token,
      userId,
      createdAt: now,
      expiresAt: now + 1000 * 60 * 60 * 24 * 14, // 14 days
    });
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
    const user = this.data.users.find((u) => u.id === userId);
    if (!user) return;
    user.stats.gamesPlayed += 1;
    if (delta.won) user.stats.wins += 1;
    if (delta.daHu) user.stats.daHuWins += 1;
    user.stats.totalScore += delta.scoreDelta;
    this.save();
  }

  recordFightStat(userId: string, type: 'started' | 'parried'): void {
    const user = this.data.users.find((u) => u.id === userId);
    if (!user) return;
    if (type === 'started') user.stats.fightsStarted += 1;
    else user.stats.parriesWon += 1;
    this.save();
  }
}

export const teahouseStore = new TeahouseStore();
