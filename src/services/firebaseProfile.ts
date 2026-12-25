import { signInWithPopup, signOut, type User } from '@firebase/auth';
import {
  collection,
  doc,
  getDoc,
  getDocs,
  limit,
  orderBy,
  query,
  runTransaction,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
} from '@firebase/firestore/lite';
import { auth, db, googleProvider, handleFirestoreError, OperationType } from '../firebase';
import { createDefaultCatConfig, normalizeCatConfig } from '../shared/catBreeds';
import type { CatConfig, UserStats } from '../shared/types';

export interface CloudPlayerProfile {
  uid: string;
  displayName: string;
  catConfig: CatConfig;
  stats: UserStats;
}

export interface CloudMatchHistoryEntry {
  matchId: string;
  roomCode: string;
  roundNumber: number;
  won: boolean;
  daHu: boolean;
  scoreDelta: number;
  fanSummary: string;
}

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

function clampInt(val: unknown, min: number, max: number, fallback = 0): number {
  const n = typeof val === 'number' && Number.isFinite(val) ? Math.trunc(val) : fallback;
  return Math.max(min, Math.min(max, n));
}

function sanitizeHex(val: unknown, fallback: string): string {
  return typeof val === 'string' && HEX_COLOR_RE.test(val) ? val : fallback;
}

export function sanitizeDisplayName(raw: string | null | undefined, fallback = '岳麓茶客'): string {
  const trimmed = (raw ?? '').trim().slice(0, 40);
  return trimmed.length >= 1 ? trimmed : fallback;
}

/**
 * Guarantees exact key, enum, hex-color, and bounded array compliance with firebase-blueprint.json & firestore.rules.
 */
export function sanitizeCatConfigForFirestore(input: unknown, fallbackName = '岳麓橘座'): CatConfig {
  const base = normalizeCatConfig(input, fallbackName);
  const safeName = (base.name || fallbackName).trim().slice(0, 20) || '岳麓橘座';
  const def = createDefaultCatConfig(base.breed, safeName).colors;

  const strokes = Array.isArray(base.paintStrokes)
    ? base.paintStrokes
        .slice(0, 40)
        .filter((s) => s && typeof s === 'object')
        .map((s) => ({
          x: Math.max(0, Math.min(1, Number(s.x) || 0)),
          y: Math.max(0, Math.min(1, Number(s.y) || 0)),
          color: sanitizeHex(s.color, '#222222'),
          radius: Math.max(0.01, Math.min(0.15, Number(s.radius) || 0.04)),
          part: (s.part === 'head' || s.part === 'body' || s.part === 'tail' ? s.part : 'body') as
            | 'head'
            | 'body'
            | 'tail',
        }))
    : [];

  return {
    ...(base.avatar ? { avatar: base.avatar } : {}),
    breed: base.breed,
    name: safeName,
    pattern: base.pattern,
    blush: Boolean(base.blush),
    isWhiteMold: Boolean(base.isWhiteMold),
    colors: {
      body: sanitizeHex(base.colors.body, def.body),
      belly: sanitizeHex(base.colors.belly, def.belly),
      ears: sanitizeHex(base.colors.ears, def.ears),
      innerEars: sanitizeHex(base.colors.innerEars, def.innerEars),
      limbs: sanitizeHex(base.colors.limbs, def.limbs),
      paws: sanitizeHex(base.colors.paws, def.paws),
      pads: sanitizeHex(base.colors.pads, def.pads),
      tail: sanitizeHex(base.colors.tail, def.tail),
      eyes: sanitizeHex(base.colors.eyes, def.eyes),
      outfitPrimary: sanitizeHex(base.colors.outfitPrimary, def.outfitPrimary),
      outfitTrim: sanitizeHex(base.colors.outfitTrim, def.outfitTrim),
    },
    paintStrokes: strokes,
  };
}

export function sanitizeStatsForFirestore(input: Partial<UserStats> | null | undefined): UserStats {
  return {
    gamesPlayed: clampInt(input?.gamesPlayed, 0, 1_000_000, 0),
    wins: clampInt(input?.wins, 0, 1_000_000, 0),
    daHuWins: clampInt(input?.daHuWins, 0, 1_000_000, 0),
    totalScore: clampInt(input?.totalScore, -9_999_999, 9_999_999, 0),
    fightsStarted: clampInt(input?.fightsStarted, 0, 1_000_000, 0),
    parriesWon: clampInt(input?.parriesWon, 0, 1_000_000, 0),
  };
}

export async function signInWithGooglePopup(): Promise<User> {
  const credential = await signInWithPopup(auth, googleProvider);
  return credential.user;
}

export async function signOutFirebase(): Promise<void> {
  await signOut(auth);
}

export async function loadOrCreateCloudProfile(firebaseUser: User): Promise<CloudPlayerProfile> {
  const uid = firebaseUser.uid;
  const docPath = `users/${uid}`;
  const ref = doc(db, 'users', uid);

  let snap;
  try {
    snap = await getDoc(ref);
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, docPath);
  }

  if (snap.exists()) {
    const raw = snap.data();
    const displayName = sanitizeDisplayName(
      typeof raw.displayName === 'string' ? raw.displayName : firebaseUser.displayName,
    );
    return {
      uid,
      displayName,
      catConfig: sanitizeCatConfigForFirestore(raw.catConfig, displayName),
      stats: sanitizeStatsForFirestore(raw.stats as Partial<UserStats>),
    };
  }

  const displayName = sanitizeDisplayName(firebaseUser.displayName, '岳麓茶客');
  const catConfig = sanitizeCatConfigForFirestore(
    createDefaultCatConfig('orange', displayName.slice(0, 14)),
    displayName.slice(0, 14),
  );
  const stats = sanitizeStatsForFirestore(null);

  try {
    await setDoc(ref, {
      uid,
      displayName,
      catConfig,
      stats,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, docPath);
  }

  return { uid, displayName, catConfig, stats };
}

export async function saveCloudCatConfig(uid: string, catConfig: CatConfig): Promise<CatConfig> {
  const docPath = `users/${uid}`;
  const cleanCat = sanitizeCatConfigForFirestore(catConfig, catConfig.name);
  try {
    await updateDoc(doc(db, 'users', uid), {
      catConfig: cleanCat,
      updatedAt: serverTimestamp(),
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.UPDATE, docPath);
  }
  return cleanCat;
}

const CLOUD_SETTLED_KEY = 'yuelu_cloud_settled_v1';

function hasLocalSettled(matchId: string): boolean {
  try {
    const raw = localStorage.getItem(CLOUD_SETTLED_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) && parsed.includes(matchId);
  } catch {
    return false;
  }
}

function markLocalSettled(matchId: string): void {
  try {
    const raw = localStorage.getItem(CLOUD_SETTLED_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    const list: string[] = Array.isArray(parsed) ? parsed.filter((x) => typeof x === 'string') : [];
    if (!list.includes(matchId)) {
      list.push(matchId);
      if (list.length > 120) list.splice(0, list.length - 120);
      localStorage.setItem(CLOUD_SETTLED_KEY, JSON.stringify(list));
    }
  } catch {
    // 忽略浏览器隐私模式或存储配额限制
  }
}

export async function recordCloudRoundResult(
  uid: string,
  nextStats: UserStats,
  record: {
    matchId: string;
    roomCode: string;
    roundNumber: number;
    won: boolean;
    daHu: boolean;
    scoreDelta: number;
    fanSummary: string;
  },
): Promise<boolean> {
  const safeMatchId = record.matchId.replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 64) || `m_${Date.now()}`;
  if (hasLocalSettled(safeMatchId)) {
    return false;
  }

  const safeRoomCode = (record.roomCode.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 16) || 'YL0000');
  const safeStats = sanitizeStatsForFirestore(nextStats);
  const safeSummary = (record.fanSummary || '').trim().slice(0, 120);

  const userPath = `users/${uid}`;
  const matchPath = `users/${uid}/matchHistory/${safeMatchId}`;

  try {
    const recorded = await runTransaction(db, async (tx) => {
      const userRef = doc(db, 'users', uid);
      const matchRef = doc(db, 'users', uid, 'matchHistory', safeMatchId);
      const existing = await tx.get(matchRef);
      if (existing.exists()) {
        return false;
      }
      tx.update(userRef, {
        stats: safeStats,
        updatedAt: serverTimestamp(),
      });
      tx.set(matchRef, {
        matchId: safeMatchId,
        ownerId: uid,
        roomCode: safeRoomCode,
        roundNumber: clampInt(record.roundNumber, 1, 100, 1),
        won: Boolean(record.won),
        daHu: Boolean(record.daHu),
        scoreDelta: clampInt(record.scoreDelta, -10_000, 10_000, 0),
        fanSummary: safeSummary,
        createdAt: serverTimestamp(),
      });
      return true;
    });
    markLocalSettled(safeMatchId);
    return recorded;
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, `${userPath} & ${matchPath}`);
  }
}

export async function fetchRecentMatchHistory(uid: string): Promise<CloudMatchHistoryEntry[]> {
  const path = `users/${uid}/matchHistory`;
  try {
    const q = query(
      collection(db, 'users', uid, 'matchHistory'),
      where('ownerId', '==', uid),
      orderBy('createdAt', 'desc'),
      limit(15),
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        matchId: String(data.matchId ?? d.id),
        roomCode: String(data.roomCode ?? ''),
        roundNumber: Number(data.roundNumber ?? 1),
        won: Boolean(data.won),
        daHu: Boolean(data.daHu),
        scoreDelta: Number(data.scoreDelta ?? 0),
        fanSummary: String(data.fanSummary ?? ''),
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}
