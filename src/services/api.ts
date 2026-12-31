import type {
  AdminUserSummary,
  AIAdviceResult,
  AIProfileOption,
  CatConfig,
  DeepRolloutResult,
  HeqieDailyBundle,
  HeqieQuestionItem,
  HeqieSandboxState,
  InviteCodeInfo,
  Meld,
  PaipuListSummary,
  PaipuRecord,
  RoomSettings,
  TileCode,
  TileReadingRadar,
  UserProfile,
} from '../shared/types';

let inMemoryToken: string | null = null;

export function setAuthToken(token: string | null): void {
  inMemoryToken = token;
}

export function getAuthToken(): string | null {
  return inMemoryToken;
}

async function apiFetch<T>(url: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    'X-Requested-With': 'YueLuTeahouse',
    ...(init.headers as Record<string, string> | undefined),
  };
  if (inMemoryToken) {
    headers.Authorization = `Bearer ${inMemoryToken}`;
  }
  const res = await fetch(url, {
    ...init,
    headers,
    credentials: 'include',
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error((data as { error?: string }).error || `请求失败 (${res.status})`);
  }
  return data as T;
}

export const api = {
  getPresetCodes: () => apiFetch<{ codes: InviteCodeInfo[] }>('/api/auth/preset-codes'),
  getMe: () => apiFetch<{ user: UserProfile | null; token: string | null }>('/api/auth/me'),
  register: (payload: { username: string; password: string; inviteCode: string; catName?: string }) =>
    apiFetch<{ user: UserProfile; token: string }>('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  login: (payload: { username: string; password: string }) =>
    apiFetch<{ user: UserProfile; token: string }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  quickDemo: () =>
    apiFetch<{ user: UserProfile; token: string }>('/api/auth/demo', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  syncFirebaseSession: (payload: {
    idToken: string;
    displayName: string;
    catConfig: CatConfig;
    stats: UserProfile['stats'];
    uid?: string;
  }) =>
    apiFetch<{ user: UserProfile; token: string }>('/api/auth/firebase-session', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  logout: () =>
    apiFetch<{ ok: boolean }>('/api/auth/logout', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  saveCatConfig: (catConfig: CatConfig) =>
    apiFetch<{ user: UserProfile }>('/api/auth/cat', {
      method: 'PUT',
      body: JSON.stringify({ catConfig }),
    }),
  getAllCodes: () => apiFetch<{ codes: InviteCodeInfo[] }>('/api/auth/codes'),
  generateCode: () =>
    apiFetch<{ code: InviteCodeInfo; codes: InviteCodeInfo[] }>('/api/auth/codes/generate', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  getAdminUsers: () => apiFetch<{ users: AdminUserSummary[] }>('/api/admin/users'),
  resetUserPassword: (userId: string, newPassword: string) =>
    apiFetch<{ ok: boolean; user: AdminUserSummary; revokedSessions: number }>(
      `/api/admin/users/${encodeURIComponent(userId)}/reset-password`,
      {
        method: 'POST',
        body: JSON.stringify({ newPassword }),
      },
    ),
  getPaipuList: () => apiFetch<{ records: PaipuRecord[] }>('/api/paipu'),
  getPaipuSummaries: () => apiFetch<{ summaries: PaipuListSummary[] }>('/api/paipu?summary=1'),
  getPaipuDetail: (id: string) =>
    apiFetch<{ record: PaipuRecord }>(`/api/paipu/${encodeURIComponent(id)}`),
  reanalyzePaipu: (id: string) =>
    apiFetch<{ record: PaipuRecord }>(`/api/paipu/${encodeURIComponent(id)}/reanalyze`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  runPaipuDeepRollout: (id: string, step: number, worlds = 32) =>
    apiFetch<{ rollout: DeepRolloutResult; record: PaipuRecord }>(
      `/api/paipu/${encodeURIComponent(id)}/deep-rollout`,
      {
        method: 'POST',
        body: JSON.stringify({ step, worlds }),
      },
    ),
  deletePaipu: (id: string) =>
    apiFetch<{ ok: boolean }>(`/api/paipu/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  getHeqieDaily: (date?: string) =>
    apiFetch<HeqieDailyBundle>(
      date ? `/api/heqie/daily?date=${encodeURIComponent(date)}` : '/api/heqie/daily',
    ),
  submitHeqieDaily: (questionId: string, actionId: number, dateKey?: string) =>
    apiFetch<{
      question: HeqieQuestionItem;
      communityStats: { totalSubmissions: number; byActionId: Record<string, number> };
    }>(`/api/heqie/daily/${encodeURIComponent(questionId)}/submit`, {
      method: 'POST',
      body: JSON.stringify({ actionId, dateKey }),
    }),
  getHeqieRandom: (payload: {
    topic?: 'all' | 'discard' | 'calls' | 'defense' | 'dahu' | 'kamo';
    kamoMode?: boolean;
  } = {}) =>
    apiFetch<{ question: HeqieQuestionItem }>('/api/heqie/random', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  analyzeCustomHeqie: (payload: {
    hand: TileCode[];
    drawnTile: TileCode | null;
    melds?: Meld[];
    visibleDiscards?: TileCode[];
    kamoMode: boolean;
    birdCount: 0 | 2 | 4 | 6;
    wallRemaining: number;
    oppMeldCounts?: [number, number, number];
    oppLocked?: [boolean, boolean, boolean];
  }) =>
    apiFetch<{ question: HeqieQuestionItem }>('/api/heqie/analyze-custom', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getHeqieMasteredMistakes: () => apiFetch<{ masteredKeys: string[] }>('/api/heqie/mistakes'),
  setHeqieMistakeMastered: (mistakeKey: string, mastered: boolean) =>
    apiFetch<{ masteredKeys: string[] }>('/api/heqie/mistakes/master', {
      method: 'POST',
      body: JSON.stringify({ mistakeKey, mastered }),
    }),
  startHeqieSandbox: (payload: {
    question: HeqieQuestionItem;
    initialActionId: number;
    mode: 'player' | 'ai';
  }) =>
    apiFetch<{ state: HeqieSandboxState }>('/api/heqie/sandbox/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  stepHeqieSandbox: (sessionId: string, actionId: number) =>
    apiFetch<{ state: HeqieSandboxState }>('/api/heqie/sandbox/step', {
      method: 'POST',
      body: JSON.stringify({ sessionId, actionId }),
    }),
  createRoom: (payload: {
    isSinglePlayer?: boolean;
    isWatchAIOnly?: boolean;
    settings?: Partial<RoomSettings>;
  }) =>
    apiFetch<{ roomCode: string }>('/api/rooms', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getRoomSummary: (code: string) =>
    apiFetch<{
      summary: {
        roomCode: string;
        phase: string;
        settings: RoomSettings;
        humanCount: number;
        spectatorCount: number;
        isFullSeats: boolean;
      };
    }>(`/api/rooms/${encodeURIComponent(code)}`),
  getAIProfiles: () => apiFetch<{ profiles: AIProfileOption[] }>('/api/ai/profiles'),
  getRoomAIAdvice: (code: string) =>
    apiFetch<{ advice: AIAdviceResult }>(
      `/api/rooms/${encodeURIComponent(code)}/ai-advice`,
    ),
  getRoomTileRadar: (code: string) =>
    apiFetch<{ radar: TileReadingRadar }>(`/api/rooms/${encodeURIComponent(code)}/tile-radar`),
};

export function createGameWebSocket(): WebSocket {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return new WebSocket(`${proto}//${window.location.host}/ws`);
}
