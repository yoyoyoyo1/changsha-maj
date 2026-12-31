import crypto from 'node:crypto';
import { promisify } from 'node:util';
import { and, asc, desc, eq, gt, inArray, lte, sql } from 'drizzle-orm';
import { createDefaultCatConfig, normalizeCatConfig } from '../shared/catBreeds.ts';
import type {
  AdminUserSummary,
  CatConfig,
  InviteCodeInfo,
  PaipuRecord,
  UserProfile,
  UserStats,
} from '../shared/types.ts';
import { getDb } from './index.ts';
import { inviteCodes, paipuRecords, sessions, users } from './schema.ts';

const MAX_PAIPU_PER_USER = 50;
const SESSION_TTL_MS = 1000 * 60 * 60 * 24 * 14;

export interface SeedUserPayload {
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

export interface SeedInvitePayload {
  code: string;
  used: boolean;
  isPreset?: boolean;
  usedBy?: string;
  usedAt?: string;
}

const scryptAsync = promisify(crypto.scrypt) as (
  password: string | Buffer,
  salt: string | Buffer,
  keylen: number,
) => Promise<Buffer>;

async function hashPasswordAsync(password: string, salt: string): Promise<string> {
  return (await scryptAsync(password, salt, 64)).toString('hex');
}

async function verifyPasswordAsync(password: string, salt: string, storedHash: string): Promise<boolean> {
  if (!salt || !storedHash || salt === '!' || storedHash === '!') return false;
  const derived = await scryptAsync(password, salt, 64);
  const target = Buffer.from(storedHash, 'hex');
  if (derived.length !== target.length) return false;
  return crypto.timingSafeEqual(derived, target);
}

function sanitizeDbError(context: string, error: unknown): Error {
  console.error(`[CloudSQL] ${context} failed:`, error);
  return new Error('数据库服务暂时不可用，请稍后重试', { cause: error });
}

type UserRow = typeof users.$inferSelect;

function rowToPublicProfile(row: UserRow): UserProfile {
  return {
    id: row.id,
    username: row.username,
    catConfig: normalizeCatConfig(row.catConfig, row.username),
    stats: row.stats,
    createdAt: row.createdAt.toISOString(),
    isAdmin: row.isAdmin,
  };
}

function rowToAdminSummary(row: UserRow): AdminUserSummary {
  const cat = normalizeCatConfig(row.catConfig, row.username);
  return {
    id: row.id,
    username: row.username,
    catName: cat.name,
    breed: cat.breed,
    stats: { ...row.stats },
    createdAt: row.createdAt.toISOString(),
    isAdmin: Boolean(row.isAdmin),
    authType: row.isFirebase ? 'firebase' : 'local',
  };
}

function rowToInviteInfo(row: typeof inviteCodes.$inferSelect): InviteCodeInfo {
  return {
    code: row.code,
    used: row.used,
    isPreset: row.isPreset,
    ...(row.usedBy ? { usedBy: row.usedBy } : {}),
    ...(row.usedAt ? { usedAt: row.usedAt.toISOString() } : {}),
  };
}

class BusinessError extends Error {
  constructor(message: string) {
    super(message);
  }
}

export async function seedInitialDataSql(
  presetCodes: string[],
  seedUsers: SeedUserPayload[],
  seedInvites: SeedInvitePayload[],
): Promise<void> {
  try {
    const db = getDb();

    // Ensure preset invite codes always exist
    if (presetCodes.length > 0) {
      await db
        .insert(inviteCodes)
        .values(
          presetCodes.map((code) => ({
            code,
            used: false,
            isPreset: true,
          })),
        )
        .onConflictDoNothing();
    }

    // Seed non-guest accounts from local snapshot ONLY when users table has no registered users yet
    const existingUsers = await db
      .select({ id: users.id })
      .from(users)
      .where(eq(users.isGuest, false))
      .limit(1);

    if (existingUsers.length === 0 && seedUsers.length > 0) {
      const nonGuests = seedUsers.filter((u) => !u.isGuest);
      for (const u of nonGuests) {
        const isFirebase = Boolean(u.isFirebase || (!u.id.startsWith('u_') && u.id.length >= 20));
        await db
          .insert(users)
          .values({
            id: u.id,
            uid: isFirebase ? u.id : null,
            username: u.username,
            usernameLower: isFirebase ? `fb:${u.id}` : u.username.toLowerCase(),
            passwordSalt: u.passwordSalt,
            passwordHash: u.passwordHash,
            catConfig: normalizeCatConfig(u.catConfig, u.username || '岳麓茶猫'),
            stats: u.stats,
            isAdmin: Boolean(u.isAdmin),
            isGuest: false,
            isFirebase,
            createdAt: new Date(u.createdAt || Date.now()),
          })
          .onConflictDoNothing();
      }

      for (const inv of seedInvites) {
        await db
          .insert(inviteCodes)
          .values({
            code: inv.code.toUpperCase(),
            used: Boolean(inv.used),
            isPreset: Boolean(inv.isPreset),
            usedBy: inv.usedBy ?? null,
            usedAt: inv.usedAt ? new Date(inv.usedAt) : null,
          })
          .onConflictDoUpdate({
            target: inviteCodes.code,
            set: {
              used: Boolean(inv.used),
              usedBy: inv.usedBy ?? null,
              usedAt: inv.usedAt ? new Date(inv.usedAt) : null,
            },
          });
      }
    }
  } catch (error) {
    throw sanitizeDbError('seedInitialDataSql', error);
  }
}

export async function getPresetCodesSql(): Promise<InviteCodeInfo[]> {
  try {
    const db = getDb();
    const rows = await db
      .select()
      .from(inviteCodes)
      .where(eq(inviteCodes.isPreset, true))
      .orderBy(asc(inviteCodes.createdAt), asc(inviteCodes.code));
    return rows.map(rowToInviteInfo);
  } catch (error) {
    throw sanitizeDbError('getPresetCodesSql', error);
  }
}

export async function getAllInviteCodesSql(): Promise<InviteCodeInfo[]> {
  try {
    const db = getDb();
    const rows = await db
      .select()
      .from(inviteCodes)
      .orderBy(asc(inviteCodes.isPreset), desc(inviteCodes.createdAt), asc(inviteCodes.code));
    return rows.map(rowToInviteInfo);
  } catch (error) {
    throw sanitizeDbError('getAllInviteCodesSql', error);
  }
}

export async function generateInviteCodeSql(): Promise<InviteCodeInfo> {
  try {
    const db = getDb();
    const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
    for (let attempt = 0; attempt < 20; attempt++) {
      let part = '';
      for (let i = 0; i < 6; i++) {
        part += alphabet[crypto.randomInt(0, alphabet.length)];
      }
      const code = `YL-${part}`;
      const inserted = await db
        .insert(inviteCodes)
        .values({ code, used: false, isPreset: false })
        .onConflictDoNothing()
        .returning();
      if (inserted[0]) {
        return rowToInviteInfo(inserted[0]);
      }
    }
    throw new Error('无法生成唯一注册码');
  } catch (error) {
    throw sanitizeDbError('generateInviteCodeSql', error);
  }
}

export async function registerUserSql(
  usernameRaw: string,
  password: string,
  inviteCodeRaw: string,
  catNameRaw?: string,
): Promise<{ user: UserProfile; token: string } | { error: string }> {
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

  try {
    const db = getDb();
    const usernameLower = username.toLowerCase();

    return await db.transaction(async (tx) => {
      const existingName = await tx
        .select({ id: users.id })
        .from(users)
        .where(eq(users.usernameLower, usernameLower))
        .limit(1);
      if (existingName.length > 0) {
        throw new BusinessError('该用户名已存在，请直接登录或更换用户名');
      }

      const nowDate = new Date();
      const claimed = await tx
        .update(inviteCodes)
        .set({ used: true, usedBy: username, usedAt: nowDate })
        .where(and(eq(inviteCodes.code, inviteCode), eq(inviteCodes.used, false)))
        .returning();

      if (claimed.length === 0) {
        const foundCode = await tx
          .select()
          .from(inviteCodes)
          .where(eq(inviteCodes.code, inviteCode))
          .limit(1);
        if (foundCode.length === 0) {
          throw new BusinessError('注册码无效，请使用下方测试注册码或向房主索取');
        }
        throw new BusinessError(`注册码「${foundCode[0].code}」已被使用，请更换其他注册码`);
      }

      const anyExistingUser = await tx
        .select({ id: users.id })
        .from(users)
        .where(eq(users.isGuest, false))
        .limit(1);

      const salt = crypto.randomBytes(16).toString('hex');
      const passwordHash = await hashPasswordAsync(password, salt);
      const userId = `u_${crypto.randomBytes(8).toString('hex')}`;
      const catName = (catNameRaw?.trim() || `${username}的猫`).slice(0, 14);
      const stats: UserStats = {
        gamesPlayed: 0,
        wins: 0,
        daHuWins: 0,
        totalScore: 0,
        fightsStarted: 0,
        parriesWon: 0,
      };

      const insertedUsers = await tx
        .insert(users)
        .values({
          id: userId,
          uid: null,
          username,
          usernameLower,
          passwordSalt: salt,
          passwordHash,
          catConfig: createDefaultCatConfig('orange', catName),
          stats,
          isAdmin: anyExistingUser.length === 0,
          isGuest: false,
          isFirebase: false,
          createdAt: nowDate,
        })
        .onConflictDoNothing()
        .returning();

      if (!insertedUsers[0]) {
        throw new BusinessError('该用户名已存在，请直接登录或更换用户名');
      }

      const token = crypto.randomBytes(32).toString('hex');
      const nowMs = Date.now();
      await tx.insert(sessions).values({
        token,
        userId,
        createdAt: nowMs,
        expiresAt: nowMs + SESSION_TTL_MS,
      });

      return { user: rowToPublicProfile(insertedUsers[0]), token };
    });
  } catch (error) {
    if (error instanceof BusinessError) {
      return { error: error.message };
    }
    throw sanitizeDbError('registerUserSql', error);
  }
}

export async function loginUserSql(
  usernameRaw: string,
  password: string,
): Promise<{ user: UserProfile; token: string } | { error: string }> {
  const username = usernameRaw.trim();
  if (!username || !password) {
    return { error: '请输入用户名和密码' };
  }

  try {
    const db = getDb();
    const found = await db
      .select()
      .from(users)
      .where(and(eq(users.usernameLower, username.toLowerCase()), eq(users.isFirebase, false), eq(users.isGuest, false)))
      .limit(1);

    const row = found[0];
    if (!row || !(await verifyPasswordAsync(password, row.passwordSalt, row.passwordHash))) {
      return { error: '用户名或密码错误' };
    }

    const token = crypto.randomBytes(32).toString('hex');
    const nowMs = Date.now();
    await db.insert(sessions).values({
      token,
      userId: row.id,
      createdAt: nowMs,
      expiresAt: nowMs + SESSION_TTL_MS,
    });

    return { user: rowToPublicProfile(row), token };
  } catch (error) {
    throw sanitizeDbError('loginUserSql', error);
  }
}

export async function createQuickDemoUserSql(
  existingToken?: string | null,
): Promise<{ user: UserProfile; token: string }> {
  if (existingToken) {
    const existing = await getUserByTokenSql(existingToken);
    if (existing) {
      return { user: existing, token: existingToken };
    }
  }

  try {
    const db = getDb();
    const suffix = crypto.randomBytes(2).toString('hex').toUpperCase();
    const userId = `u_guest_${crypto.randomBytes(6).toString('hex')}`;
    const nowMs = Date.now();
    const token = crypto.randomBytes(32).toString('hex');

    const inserted = await db
      .insert(users)
      .values({
        id: userId,
        uid: null,
        username: `岳麓茶客#${suffix}`,
        usernameLower: `guest:${userId}`,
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
        isAdmin: false,
        isGuest: true,
        isFirebase: false,
        createdAt: new Date(nowMs),
      })
      .returning();

    await db.insert(sessions).values({
      token,
      userId,
      createdAt: nowMs,
      expiresAt: nowMs + SESSION_TTL_MS,
    });

    // Best-effort cleanup of expired sessions & stale guests
    void pruneExpiredGuestsSql().catch((err) => {
      console.error('[CloudSQL] pruneExpiredGuestsSql failed:', err);
    });

    return { user: rowToPublicProfile(inserted[0]), token };
  } catch (error) {
    throw sanitizeDbError('createQuickDemoUserSql', error);
  }
}

export async function upsertFirebaseUserSql(payload: {
  uid: string;
  displayName: string;
  catConfig?: unknown;
  stats?: Partial<UserStats>;
  isAdmin?: boolean;
}): Promise<{ user: UserProfile; token: string } | { error: string }> {
  const uid = String(payload.uid ?? '').trim();
  if (!/^[a-zA-Z0-9_-]{1,128}$/.test(uid)) {
    return { error: '无效的云端账号标识' };
  }
  const displayName = String(payload.displayName ?? '').trim().slice(0, 40) || '岳麓茶客';
  const safeStats: UserStats = {
    gamesPlayed: Math.max(0, Math.trunc(Number(payload.stats?.gamesPlayed) || 0)),
    wins: Math.max(0, Math.trunc(Number(payload.stats?.wins) || 0)),
    daHuWins: Math.max(0, Math.trunc(Number(payload.stats?.daHuWins) || 0)),
    totalScore: Math.trunc(Number(payload.stats?.totalScore) || 0),
    fightsStarted: Math.max(0, Math.trunc(Number(payload.stats?.fightsStarted) || 0)),
    parriesWon: Math.max(0, Math.trunc(Number(payload.stats?.parriesWon) || 0)),
  };

  try {
    const db = getDb();
    const existing = await db.select().from(users).where(eq(users.id, uid)).limit(1);
    const prev = existing[0];
    const nextCat = payload.catConfig
      ? normalizeCatConfig(payload.catConfig, displayName.slice(0, 14))
      : prev
        ? normalizeCatConfig(prev.catConfig, displayName.slice(0, 14))
        : createDefaultCatConfig('orange', displayName.slice(0, 14));
    const nextStats = payload.stats ? safeStats : (prev?.stats ?? safeStats);
    const nextAdmin = Boolean(payload.isAdmin) || Boolean(prev?.isAdmin);

    const upserted = await db
      .insert(users)
      .values({
        id: uid,
        uid,
        username: displayName,
        usernameLower: `fb:${uid}`,
        passwordSalt: '!',
        passwordHash: '!',
        catConfig: nextCat,
        stats: nextStats,
        isAdmin: nextAdmin,
        isGuest: false,
        isFirebase: true,
        createdAt: new Date(),
      })
      .onConflictDoUpdate({
        target: users.id,
        set: {
          uid,
          username: displayName,
          catConfig: nextCat,
          stats: nextStats,
          isAdmin: nextAdmin,
          isFirebase: true,
        },
      })
      .returning();

    const token = crypto.randomBytes(32).toString('hex');
    const nowMs = Date.now();
    await db.insert(sessions).values({
      token,
      userId: uid,
      createdAt: nowMs,
      expiresAt: nowMs + SESSION_TTL_MS,
    });

    return { user: rowToPublicProfile(upserted[0]), token };
  } catch (error) {
    throw sanitizeDbError('upsertFirebaseUserSql', error);
  }
}

export async function getUserByTokenSql(token: string | null | undefined): Promise<UserProfile | null> {
  if (!token) return null;
  try {
    const db = getDb();
    const nowMs = Date.now();
    const rows = await db
      .select({ user: users })
      .from(sessions)
      .innerJoin(users, eq(sessions.userId, users.id))
      .where(and(eq(sessions.token, token), gt(sessions.expiresAt, nowMs)))
      .limit(1);
    return rows[0] ? rowToPublicProfile(rows[0].user) : null;
  } catch (error) {
    throw sanitizeDbError('getUserByTokenSql', error);
  }
}

export async function revokeSessionSql(token: string): Promise<void> {
  try {
    const db = getDb();
    await db.delete(sessions).where(eq(sessions.token, token));
  } catch (error) {
    throw sanitizeDbError('revokeSessionSql', error);
  }
}

export async function listManagedUsersSql(): Promise<AdminUserSummary[]> {
  try {
    const db = getDb();
    const rows = await db
      .select()
      .from(users)
      .where(eq(users.isGuest, false))
      .orderBy(asc(users.createdAt));
    return rows.map(rowToAdminSummary);
  } catch (error) {
    throw sanitizeDbError('listManagedUsersSql', error);
  }
}

export async function resetUserPasswordSql(
  userId: string,
  newPassword: string,
  preserveSessionToken?: string | null,
): Promise<{ user: AdminUserSummary; revokedSessions: number } | { error: string }> {
  if (typeof newPassword !== 'string' || newPassword.length < 4 || newPassword.length > 64) {
    return { error: '新密码长度需在 4 至 64 位之间' };
  }

  try {
    const db = getDb();
    return await db.transaction(async (tx) => {
      const found = await tx
        .select()
        .from(users)
        .where(and(eq(users.id, userId), eq(users.isGuest, false)))
        .limit(1);
      const target = found[0];
      if (!target) {
        throw new BusinessError('未找到该玩家账号');
      }
      if (target.isFirebase) {
        throw new BusinessError('该账号通过 Google 云端登录，无需本地密码');
      }

      const salt = crypto.randomBytes(16).toString('hex');
      const passwordHash = await hashPasswordAsync(newPassword, salt);

      const updated = await tx
        .update(users)
        .set({ passwordSalt: salt, passwordHash })
        .where(eq(users.id, userId))
        .returning();

      const userSessions = await tx
        .select({ token: sessions.token })
        .from(sessions)
        .where(eq(sessions.userId, userId));

      const tokensToDelete = userSessions
        .map((s) => s.token)
        .filter((t) => !preserveSessionToken || t !== preserveSessionToken);

      if (tokensToDelete.length > 0) {
        await tx.delete(sessions).where(inArray(sessions.token, tokensToDelete));
      }

      return {
        user: rowToAdminSummary(updated[0]),
        revokedSessions: tokensToDelete.length,
      };
    });
  } catch (error) {
    if (error instanceof BusinessError) {
      return { error: error.message };
    }
    throw sanitizeDbError('resetUserPasswordSql', error);
  }
}

export async function updateCatConfigSql(
  userId: string,
  configInput: unknown,
): Promise<UserProfile | null> {
  try {
    const db = getDb();
    const found = await db.select().from(users).where(eq(users.id, userId)).limit(1);
    if (!found[0]) return null;
    const nextCat = normalizeCatConfig(configInput, found[0].catConfig?.name || found[0].username);
    const updated = await db
      .update(users)
      .set({ catConfig: nextCat })
      .where(eq(users.id, userId))
      .returning();
    return updated[0] ? rowToPublicProfile(updated[0]) : null;
  } catch (error) {
    throw sanitizeDbError('updateCatConfigSql', error);
  }
}

export async function recordRoundStatsSql(
  userId: string,
  delta: { won: boolean; daHu: boolean; scoreDelta: number },
): Promise<UserStats | null> {
  try {
    const db = getDb();
    const wonInc = delta.won ? 1 : 0;
    const daHuInc = delta.daHu ? 1 : 0;
    const scoreInc = Math.trunc(delta.scoreDelta);
    const updated = await db
      .update(users)
      .set({
        stats: sql<UserStats>`COALESCE(${users.stats}, '{}'::jsonb) || jsonb_build_object(
          'gamesPlayed', COALESCE((${users.stats}->>'gamesPlayed')::int, 0) + 1,
          'wins', COALESCE((${users.stats}->>'wins')::int, 0) + ${wonInc},
          'daHuWins', COALESCE((${users.stats}->>'daHuWins')::int, 0) + ${daHuInc},
          'totalScore', COALESCE((${users.stats}->>'totalScore')::int, 0) + ${scoreInc}
        )`,
      })
      .where(eq(users.id, userId))
      .returning({ stats: users.stats });
    return updated[0]?.stats ?? null;
  } catch (error) {
    throw sanitizeDbError('recordRoundStatsSql', error);
  }
}

export async function recordFightStatSql(
  userId: string,
  type: 'started' | 'parried',
): Promise<UserStats | null> {
  try {
    const db = getDb();
    const startedInc = type === 'started' ? 1 : 0;
    const parriedInc = type === 'parried' ? 1 : 0;
    const updated = await db
      .update(users)
      .set({
        stats: sql<UserStats>`COALESCE(${users.stats}, '{}'::jsonb) || jsonb_build_object(
          'fightsStarted', COALESCE((${users.stats}->>'fightsStarted')::int, 0) + ${startedInc},
          'parriesWon', COALESCE((${users.stats}->>'parriesWon')::int, 0) + ${parriedInc}
        )`,
      })
      .where(eq(users.id, userId))
      .returning({ stats: users.stats });
    return updated[0]?.stats ?? null;
  } catch (error) {
    throw sanitizeDbError('recordFightStatSql', error);
  }
}

export async function savePaipuRecordSql(record: PaipuRecord): Promise<void> {
  try {
    const db = getDb();
    const parsedPlayedAt = Date.parse(record.playedAt);
    const createdAt = Number.isFinite(parsedPlayedAt) ? Math.trunc(parsedPlayedAt) : Date.now();
    try {
      await db
        .insert(paipuRecords)
        .values({
          id: record.id,
          userId: record.userId,
          createdAt,
          payload: record,
        })
        .onConflictDoUpdate({
          target: [paipuRecords.userId, paipuRecords.id],
          set: { createdAt, payload: record },
        });
    } catch (insertErr) {
      // 外键约束 23503 说明对应用户已不存在，静默跳过，省去每次写入前的 SELECT 往返
      const pgCode =
        (insertErr as { code?: string; cause?: { code?: string } })?.code ??
        (insertErr as { cause?: { code?: string } })?.cause?.code;
      if (pgCode === '23503') return;
      throw insertErr;
    }

    // 单语句裁剪超出 MAX_PAIPU_PER_USER 条的旧牌谱，加 id 次键确保同毫秒写入裁剪稳定
    await db.execute(sql`
      DELETE FROM paipu_records
      WHERE user_id = ${record.userId}
        AND id IN (
          SELECT id FROM paipu_records
          WHERE user_id = ${record.userId}
          ORDER BY created_at DESC, id DESC
          OFFSET ${MAX_PAIPU_PER_USER}
        )
    `);
  } catch (error) {
    throw sanitizeDbError('savePaipuRecordSql', error);
  }
}

export async function getUserPaipuListSql(
  userId: string,
  limit = MAX_PAIPU_PER_USER,
): Promise<PaipuRecord[]> {
  try {
    const db = getDb();
    const rows = await db
      .select({ payload: paipuRecords.payload })
      .from(paipuRecords)
      .where(eq(paipuRecords.userId, userId))
      .orderBy(desc(paipuRecords.createdAt))
      .limit(Math.max(1, limit));
    return rows.map((r) => r.payload);
  } catch (error) {
    throw sanitizeDbError('getUserPaipuListSql', error);
  }
}

export async function getUserPaipuByIdSql(
  userId: string,
  recordId: string,
): Promise<PaipuRecord | null> {
  try {
    const db = getDb();
    const rows = await db
      .select({ payload: paipuRecords.payload })
      .from(paipuRecords)
      .where(and(eq(paipuRecords.userId, userId), eq(paipuRecords.id, recordId)))
      .limit(1);
    return rows[0]?.payload ?? null;
  } catch (error) {
    throw sanitizeDbError('getUserPaipuByIdSql', error);
  }
}

export async function deleteUserPaipuSql(userId: string, recordId: string): Promise<boolean> {
  try {
    const db = getDb();
    const deleted = await db
      .delete(paipuRecords)
      .where(and(eq(paipuRecords.userId, userId), eq(paipuRecords.id, recordId)))
      .returning({ id: paipuRecords.id });
    return deleted.length > 0;
  } catch (error) {
    throw sanitizeDbError('deleteUserPaipuSql', error);
  }
}

export async function updatePaipuAIReviewSql(
  userId: string,
  recordId: string,
  review: PaipuRecord['aiReview'],
): Promise<boolean> {
  if (!review) return false;
  try {
    const db = getDb();
    const updated = await db
      .update(paipuRecords)
      .set({
        payload: sql<PaipuRecord>`jsonb_set(${paipuRecords.payload}, '{aiReview}', ${JSON.stringify(review)}::jsonb, true)`,
      })
      .where(and(eq(paipuRecords.userId, userId), eq(paipuRecords.id, recordId)))
      .returning({ id: paipuRecords.id });
    return updated.length > 0;
  } catch (error) {
    throw sanitizeDbError('updatePaipuAIReviewSql', error);
  }
}

async function pruneExpiredGuestsSql(): Promise<void> {
  const db = getDb();
  const nowMs = Date.now();
  await db.delete(sessions).where(lte(sessions.expiresAt, nowMs));
  await db.execute(sql`
    DELETE FROM users
    WHERE is_guest = true
      AND NOT EXISTS (
        SELECT 1 FROM sessions
        WHERE sessions.user_id = users.id
          AND sessions.expires_at > ${nowMs}
      )
  `);
}
