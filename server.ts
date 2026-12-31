import express from 'express';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { WebSocketServer, type WebSocket } from 'ws';
import { adminAuth } from './src/lib/firebase-admin.ts';
import { TeahouseStore, teahouseStore } from './server/store.ts';
import { RoomManager, roomManager as defaultRoomManager } from './server/roomManager.ts';
import { listAIProfileOptions, loadDefaultGamePolicy, type GameAIPolicy } from './server/aiPolicy.ts';
import type { SelfAction, ReactionAction, FightMoveId, RoomSettings, TauntId, TileCode, UserProfile } from './src/shared/types.ts';
import { FIGHT_MOVE_IDS } from './src/shared/types.ts';

const PORT = Number(process.env.PORT) || 3000;
const COOKIE_NAME = 'yuelu_session';
const ADMIN_EMAIL = (process.env.ADMIN_EMAIL || '1399772300@qq.com').trim().toLowerCase();

/** 服务端使用 Firebase Admin SDK 校验 Firebase ID Token（零 IAM 权限需求）。 */
export async function verifyFirebaseIdToken(
  idToken: string,
): Promise<{ uid: string; name?: string; email?: string; emailVerified?: boolean }> {
  const decoded = await adminAuth.verifyIdToken(idToken);
  if (!decoded.uid || !/^[a-zA-Z0-9_-]{1,128}$/.test(decoded.uid)) {
    throw new Error('云端身份令牌归属校验失败');
  }
  return {
    uid: decoded.uid,
    name: typeof decoded.name === 'string' ? decoded.name : undefined,
    email: typeof decoded.email === 'string' ? decoded.email : undefined,
    emailVerified: decoded.email_verified === true,
  };
}

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(';')) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    const k = part.slice(0, idx).trim();
    const v = part.slice(idx + 1).trim();
    if (k) out[k] = decodeURIComponent(v);
  }
  return out;
}

function extractToken(req: express.Request): string | null {
  const auth = req.headers.authorization;
  if (typeof auth === 'string' && auth.startsWith('Bearer ')) {
    return auth.slice(7).trim();
  }
  const cookies = parseCookies(req.headers.cookie);
  return cookies[COOKIE_NAME] ?? null;
}

function setSessionCookie(req: express.Request, res: express.Response, token: string): void {
  const isHttps = req.secure || req.headers['x-forwarded-proto'] === 'https';
  const attrs = [
    `${COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    `Max-Age=${60 * 60 * 24 * 14}`,
  ];
  if (isHttps) {
    attrs.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    attrs.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', attrs.join('; '));
}

function clearSessionCookie(req: express.Request, res: express.Response): void {
  const isHttps = req.secure || req.headers['x-forwarded-proto'] === 'https';
  const attrs = [`${COOKIE_NAME}=`, 'Path=/', 'HttpOnly', 'Max-Age=0'];
  if (isHttps) {
    attrs.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    attrs.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', attrs.join('; '));
}

function verifySameOriginOrHeader(req: express.Request): boolean {
  if (req.headers['x-requested-with'] === 'YueLuTeahouse') return true;
  const origin = req.headers.origin;
  const host = (req.headers['x-forwarded-host'] as string) || req.headers.host;
  if (!origin || !host) return true;
  try {
    const parsed = new URL(origin);
    return parsed.host === host;
  } catch {
    return false;
  }
}

export interface AppServerOptions {
  store?: TeahouseStore;
  roomManager?: RoomManager;
  aiPolicy?: GameAIPolicy | null;
  attachVite?: boolean;
  /** 启动时先监听端口，再异步后台加载 ONNX 模型，避免 Cloud Run 启动探针超时或冷启动峰值内存过高。 */
  deferPolicyLoad?: boolean;
  verifyIdToken?: (
    token: string,
  ) => Promise<{ uid: string; name?: string; email?: string; emailVerified?: boolean }>;
}

export async function createAppServer(options: AppServerOptions = {}) {
  const store = options.store ?? teahouseStore;
  const rm = options.roomManager ?? defaultRoomManager;
  const verifyTokenFn = options.verifyIdToken ?? verifyFirebaseIdToken;
  const attachVite = options.attachVite ?? true;

  let ownedPolicy: GameAIPolicy | null = null;
  let aiLoadError: string | null = null;
  let closing = false;
  let policyLoadPromise: Promise<void> | null = null;

  const loadPolicyOnce = async (): Promise<void> => {
    try {
      const loaded = await loadDefaultGamePolicy();
      if (closing) {
        if (loaded) await loaded.release().catch(() => {});
        return;
      }
      if (loaded) {
        ownedPolicy = loaded;
        rm.setAIPolicy(loaded);
        console.log(
          `[AI] 已接入 ONNX 实战策略 ${loaded.name} (${loaded.modelPath}, epoch=${loaded.info?.epoch ?? '?'})`,
        );
      } else {
        aiLoadError = '未检测到可用模型目录 (models/gen42)';
      }
    } catch (err) {
      aiLoadError = err instanceof Error ? err.message : String(err);
      console.error('[AI] ONNX 模型加载失败，回退内置规则策略:', err);
    }
  };

  if (options.aiPolicy !== undefined) {
    rm.setAIPolicy(options.aiPolicy);
  } else if (!rm.getAIPolicy()) {
    if (options.deferPolicyLoad) {
      // 延迟到 server.listen() 成功后由调用方触发，确保端口毫秒级就绪
    } else {
      await loadPolicyOnce();
    }
  }

  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '512kb' }));

  // CSRF check for mutating API routes
  app.use('/api', (req, res, next) => {
    if (['POST', 'PUT', 'PATCH', 'DELETE'].includes(req.method) && !verifySameOriginOrHeader(req)) {
      res.status(403).json({ error: '非法跨站请求' });
      return;
    }
    next();
  });

  // Auth helper middleware
  const requireAuth = async (
    req: express.Request & { user?: UserProfile; sessionToken?: string },
    res: express.Response,
    next: express.NextFunction,
  ) => {
    try {
      const token = extractToken(req);
      const user = await store.getUserByTokenAsync(token);
      if (!user || !token) {
        res.status(401).json({ error: '请先登录或注册账号' });
        return;
      }
      req.user = user;
      req.sessionToken = token;
      next();
    } catch (err) {
      console.error('[API] requireAuth failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '认证服务暂时不可用' });
    }
  };

  const requireAdmin = (
    req: express.Request & { user?: UserProfile; sessionToken?: string },
    res: express.Response,
    next: express.NextFunction,
  ) => {
    if (!req.user?.isAdmin) {
      res.status(403).json({ error: '需要管理员权限' });
      return;
    }
    next();
  };

  // ==================== REST API ROUTES ====================

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      service: 'yuelu-teahouse-mahjong',
      ai: rm.getAIStatus(),
      ...(aiLoadError ? { aiLoadError } : {}),
    });
  });

  app.get('/api/ai/profiles', (_req, res) => {
    res.json({ profiles: listAIProfileOptions() });
  });

  app.get('/api/auth/preset-codes', async (_req, res) => {
    try {
      const codes = await store.getPresetCodesAsync();
      res.json({ codes });
    } catch (err) {
      console.error('[API] preset-codes failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '读取注册码失败' });
    }
  });

  app.post('/api/auth/register', async (req, res) => {
    const { username, password, inviteCode, catName } = req.body ?? {};
    if (typeof username !== 'string' || typeof password !== 'string' || typeof inviteCode !== 'string') {
      res.status(400).json({ error: '请完整填写用户名、密码与注册码' });
      return;
    }
    try {
      const result = await store.registerAsync(
        username,
        password,
        inviteCode,
        typeof catName === 'string' ? catName : undefined,
      );
      if ('error' in result) {
        res.status(400).json({ error: result.error });
        return;
      }
      setSessionCookie(req, res, result.token);
      res.json({ user: result.user, token: result.token });
    } catch (err) {
      console.error('[API] register failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '注册失败，请稍后重试' });
    }
  });

  app.post('/api/auth/login', async (req, res) => {
    const { username, password } = req.body ?? {};
    if (typeof username !== 'string' || typeof password !== 'string') {
      res.status(400).json({ error: '请输入用户名与密码' });
      return;
    }
    try {
      const result = await store.loginAsync(username, password);
      if ('error' in result) {
        res.status(401).json({ error: result.error });
        return;
      }
      setSessionCookie(req, res, result.token);
      res.json({ user: result.user, token: result.token });
    } catch (err) {
      console.error('[API] login failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '登录失败，请稍后重试' });
    }
  });

  app.post('/api/auth/demo', async (req, res) => {
    try {
      const result = await store.createQuickDemoUserAsync(extractToken(req));
      setSessionCookie(req, res, result.token);
      res.json({ user: result.user, token: result.token });
    } catch (err) {
      console.error('[API] demo login failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '游客登录失败，请稍后重试' });
    }
  });

  app.post('/api/auth/firebase-session', async (req, res) => {
    const { idToken, displayName, catConfig, stats } = req.body ?? {};
    if (typeof idToken !== 'string' || !idToken.trim()) {
      res.status(401).json({ error: '缺少云端身份令牌，请重新登录' });
      return;
    }
    let verified: { uid: string; name?: string; email?: string; emailVerified?: boolean };
    try {
      verified = await verifyTokenFn(idToken.trim());
    } catch (err) {
      res.status(401).json({ error: err instanceof Error ? err.message : '云端身份校验失败' });
      return;
    }
    const safeDisplayName =
      typeof displayName === 'string' && displayName.trim()
        ? displayName
        : verified.name || '岳麓茶客';
    const isVerifiedAdminEmail =
      verified.emailVerified === true &&
      typeof verified.email === 'string' &&
      verified.email.trim().toLowerCase() === ADMIN_EMAIL;
    try {
      const result = await store.upsertFirebaseUserAsync({
        uid: verified.uid,
        displayName: safeDisplayName,
        catConfig,
        stats,
        isAdmin: isVerifiedAdminEmail,
      });
      if ('error' in result) {
        res.status(400).json({ error: result.error });
        return;
      }
      setSessionCookie(req, res, result.token);
      res.json({ user: result.user, token: result.token });
    } catch (err) {
      console.error('[API] firebase-session failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '云端会话同步失败' });
    }
  });

  app.post('/api/auth/logout', async (req, res) => {
    try {
      const token = extractToken(req);
      if (token) await store.revokeSessionAsync(token);
      clearSessionCookie(req, res);
      res.json({ ok: true });
    } catch (err) {
      console.error('[API] logout failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '退出登录失败' });
    }
  });

  app.get('/api/auth/me', async (req, res) => {
    try {
      const token = extractToken(req);
      const user = await store.getUserByTokenAsync(token);
      if (!user || !token) {
        res.json({ user: null, token: null });
        return;
      }
      res.json({ user, token });
    } catch (err) {
      console.error('[API] auth/me failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '读取当前账号失败' });
    }
  });

  app.put('/api/auth/cat', requireAuth, async (req: express.Request & { user?: UserProfile }, res) => {
    try {
      const updated = await store.updateCatConfigAsync(req.user!.id, req.body?.catConfig);
      if (!updated) {
        res.status(404).json({ error: '用户不存在' });
        return;
      }
      rm.refreshUserCat(updated);
      res.json({ user: updated });
    } catch (err) {
      console.error('[API] update cat failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '保存猫咪配置失败' });
    }
  });

  app.get('/api/auth/codes', requireAuth, async (_req, res) => {
    try {
      const codes = await store.getAllInviteCodesAsync();
      res.json({ codes });
    } catch (err) {
      console.error('[API] get codes failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '读取注册码列表失败' });
    }
  });

  app.post('/api/auth/codes/generate', requireAuth, async (_req, res) => {
    try {
      const created = await store.generateInviteCodeAsync();
      const codes = await store.getAllInviteCodesAsync();
      res.json({ code: created, codes });
    } catch (err) {
      console.error('[API] generate code failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '生成注册码失败' });
    }
  });

  app.get('/api/admin/users', requireAuth, requireAdmin, async (_req, res) => {
    try {
      const users = await store.listManagedUsersAsync();
      res.json({ users });
    } catch (err) {
      console.error('[API] admin users failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '读取玩家列表失败' });
    }
  });

  app.post(
    '/api/admin/users/:userId/reset-password',
    requireAuth,
    requireAdmin,
    async (req: express.Request & { user?: UserProfile; sessionToken?: string }, res) => {
      const userId = String(req.params.userId ?? '').trim();
      const { newPassword } = req.body ?? {};
      if (!userId || !/^[a-zA-Z0-9_-]{1,128}$/.test(userId)) {
        res.status(400).json({ error: '无效的玩家账号标识' });
        return;
      }
      if (typeof newPassword !== 'string') {
        res.status(400).json({ error: '请填写新密码' });
        return;
      }
      try {
        const result = await store.resetUserPasswordAsync(userId, newPassword, req.sessionToken);
        if ('error' in result) {
          const status = result.error.includes('未找到') ? 404 : 400;
          res.status(status).json({ error: result.error });
          return;
        }
        res.json({
          ok: true,
          user: result.user,
          revokedSessions: result.revokedSessions,
        });
      } catch (err) {
        console.error('[API] reset password failed:', err);
        res.status(500).json({ error: err instanceof Error ? err.message : '重置密码失败' });
      }
    },
  );

  app.get('/api/paipu', requireAuth, async (req: express.Request & { user?: UserProfile }, res) => {
    try {
      let timerId: ReturnType<typeof setTimeout> | null = null;
      await Promise.race([
        rm.flushPendingReviews(req.user!.id),
        new Promise<void>((resolve) => {
          timerId = setTimeout(resolve, 3000);
        }),
      ]).finally(() => {
        if (timerId) clearTimeout(timerId);
      });
      const records = await store.getUserPaipuListAsync(req.user!.id);
      res.json({ records });
    } catch (err) {
      console.error('[API] get paipu failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '读取牌谱失败' });
    }
  });

  app.delete('/api/paipu/:id', requireAuth, async (req: express.Request & { user?: UserProfile }, res) => {
    const id = String(req.params.id ?? '').trim();
    if (!id) {
      res.status(400).json({ error: '缺少牌谱编号' });
      return;
    }
    try {
      const deleted = await store.deleteUserPaipuAsync(req.user!.id, id);
      if (!deleted) {
        res.status(404).json({ error: '牌谱不存在或无权删除' });
        return;
      }
      res.json({ ok: true });
    } catch (err) {
      console.error('[API] delete paipu failed:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : '删除牌谱失败' });
    }
  });

  app.post('/api/rooms', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    const { isSinglePlayer, isWatchAIOnly, settings } = req.body ?? {};
    const rawSettings = (settings && typeof settings === 'object' ? settings : {}) as Partial<RoomSettings>;
    const room = rm.createRoom(req.user!, {
      isSinglePlayer: Boolean(isSinglePlayer),
      isWatchAIOnly: Boolean(isWatchAIOnly),
      settings: {
        ...rawSettings,
        birdCount: 2,
        aiThinkingMode: false,
      },
    });
    res.json({
      roomCode: room.roomCode,
      summary: rm.getRoomSummary(room.roomCode),
    });
  });

  app.get('/api/rooms/:code', (req, res) => {
    const summary = rm.getRoomSummary(String(req.params.code ?? ''));
    if (!summary) {
      res.status(404).json({ error: '房间不存在或已结束' });
      return;
    }
    res.json({ summary });
  });

  app.get('/api/rooms/:code/ai-advice', requireAuth, async (req: express.Request & { user?: UserProfile }, res) => {
    const code = String(req.params.code ?? '').trim();
    if (!code) {
      res.status(400).json({ error: '缺少房间号' });
      return;
    }
    const targetRoom = rm.getRoom(code);
    if (targetRoom && !targetRoom.isSinglePlayer) {
      res.status(403).json({ error: '好友开黑包厢禁止使用 AI 提示' });
      return;
    }
    try {
      const advice = await rm.getAIAdviceForUser(code, req.user!.id);
      if (!advice) {
        res.status(404).json({ error: '当前不可请求 AI 一选（非本人行动回合或未加载模型）' });
        return;
      }
      res.json({ advice });
    } catch (err) {
      console.error('[API] ai-advice failed:', err);
      res.status(500).json({ error: 'AI 一选推理失败' });
    }
  });

  app.get('/api/rooms/:code/tile-radar', requireAuth, async (req: express.Request & { user?: UserProfile }, res) => {
    const code = String(req.params.code ?? '').trim();
    if (!code) {
      res.status(400).json({ error: '缺少房间号' });
      return;
    }
    const targetRoom = rm.getRoom(code);
    if (targetRoom && !targetRoom.isSinglePlayer) {
      res.status(403).json({ error: '好友开黑包厢禁止使用读牌雷达' });
      return;
    }
    try {
      const radar = await rm.getTileRadarForUser(code, req.user!.id);
      if (!radar) {
        res.status(404).json({ error: '当前不可读取读牌雷达' });
        return;
      }
      res.json({ radar });
    } catch (err) {
      console.error('[API] tile-radar failed:', err);
      res.status(500).json({ error: '读牌雷达推理失败' });
    }
  });

  // ==================== HTTP + WEBSOCKET SERVER ====================

  const server = http.createServer(app);
  const wss = new WebSocketServer({ server, path: '/ws' });

  // Server-side WS heartbeat so reverse proxies never silently idle-close active game sockets
  const wsKeepAlive = setInterval(() => {
    for (const client of wss.clients) {
      if (client.readyState === 1) {
        client.ping();
      }
    }
  }, 20_000);
  if (typeof wsKeepAlive.unref === 'function') wsKeepAlive.unref();

  wss.on('connection', (ws: WebSocket, req) => {
    let authedUser: UserProfile | null = null;
    let activeRoomCode: string | null = null;

    // Try authenticating from HttpOnly cookie on upgrade (awaited before first WS message)
    const cookies = parseCookies(req.headers.cookie);
    let msgQueue: Promise<void> = cookies[COOKIE_NAME]
      ? store
          .getUserByTokenAsync(cookies[COOKIE_NAME])
          .then((u) => {
            if (u) authedUser = u;
          })
          .catch((err) => {
            console.error('[WS] Cookie auth failed:', err);
          })
      : Promise.resolve();

    const sendError = (message: string) => {
      if (ws.readyState === 1) {
        ws.send(JSON.stringify({ type: 'error', message }));
      }
    };

    const ensureActiveRoomClient = (): boolean => {
      if (!activeRoomCode || !authedUser) return false;
      const room = rm.getRoom(activeRoomCode);
      return Boolean(room && room.clients.get(authedUser.id)?.ws === ws);
    };

    const handleWsMessage = async (raw: unknown) => {
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(String(raw));
      } catch {
        return;
      }

      const type = String(msg.type ?? '');

      if (type === 'ping') {
        if (ws.readyState === 1) {
          ws.send(JSON.stringify({ type: 'pong', ts: Date.now() }));
        }
        return;
      }

      if (type === 'auth') {
        const token = typeof msg.token === 'string' ? msg.token : null;
        if (authedUser && token && token === cookies[COOKIE_NAME]) {
          if (ws.readyState === 1) {
            ws.send(JSON.stringify({ type: 'auth:ok', userId: authedUser.id }));
          }
          return;
        }
        try {
          const user = await store.getUserByTokenAsync(token);
          if (user) {
            authedUser = user;
            if (ws.readyState === 1) {
              ws.send(JSON.stringify({ type: 'auth:ok', userId: user.id }));
            }
          } else {
            sendError('登录会话已失效，请重新登录');
          }
        } catch (err) {
          console.error('[WS] auth failed:', err);
          sendError('认证服务暂时不可用，请稍后重试');
        }
        return;
      }

      if (!authedUser) {
        sendError('请先登录');
        return;
      }

      // 拒绝跨回合延迟到达的双击、旧标签页请求和离座连接；若回合已前进则主动静默校时。
      if (type.startsWith('game:')) {
        const room = activeRoomCode && rm.getRoom(activeRoomCode);
        if (!room || room.clients.get(authedUser.id)?.ws !== ws) return;
        if (room.turnId !== msg.turnId || Date.now() > room.turnDeadline) {
          rm.syncClient(activeRoomCode!, authedUser.id, ws);
          return;
        }
      }

      switch (type) {
        case 'room:create_and_join': {
          const latestUser = store.getUserById(authedUser.id);
          if (latestUser) authedUser = latestUser;
          if (activeRoomCode) {
            rm.handleDisconnect(ws, true);
            activeRoomCode = null;
          }
          const rawSettings = (
            msg.settings && typeof msg.settings === 'object' ? msg.settings : {}
          ) as Partial<RoomSettings>;
          const isSinglePlayer = Boolean(msg.isSinglePlayer);
          const isWatchAIOnly = Boolean(msg.isWatchAIOnly);
          const asSpectator = Boolean(msg.asSpectator) || isWatchAIOnly;
          const watchedSeat =
            typeof msg.watchedSeat === 'number' && Number.isFinite(msg.watchedSeat)
              ? Math.trunc(msg.watchedSeat)
              : 0;
          const room = rm.createRoom(authedUser, {
            isSinglePlayer,
            isWatchAIOnly,
            settings: {
              ...rawSettings,
              birdCount: 2,
              aiThinkingMode: false,
            },
          });
          const joined = rm.joinRoom(ws, authedUser, room.roomCode, asSpectator, watchedSeat);
          if ('error' in joined) {
            sendError(joined.error);
          } else {
            activeRoomCode = joined.roomCode;
          }
          break;
        }
        case 'room:join': {
          const latestUser = store.getUserById(authedUser.id);
          if (latestUser) authedUser = latestUser;
          const roomCode = String(msg.roomCode ?? '').trim().toUpperCase();
          if (activeRoomCode && activeRoomCode !== roomCode) {
            rm.handleDisconnect(ws, true);
            activeRoomCode = null;
          }
          const asSpectator = Boolean(msg.asSpectator);
          const watchedSeat =
            typeof msg.watchedSeat === 'number' && Number.isFinite(msg.watchedSeat)
              ? Math.trunc(msg.watchedSeat)
              : 0;
          const joined = rm.joinRoom(ws, authedUser, roomCode, asSpectator, watchedSeat);
          if ('error' in joined) {
            sendError(joined.error);
          } else {
            activeRoomCode = joined.roomCode;
          }
          break;
        }
        case 'room:sync': {
          if (!ensureActiveRoomClient()) return;
          rm.syncClient(activeRoomCode!, authedUser.id, ws);
          break;
        }
        case 'room:leave': {
          if (ensureActiveRoomClient()) {
            rm.handleDisconnect(ws, true);
          }
          activeRoomCode = null;
          break;
        }
        case 'room:seat': {
          if (!ensureActiveRoomClient()) return;
          if (!rm.consumeRequestId(activeRoomCode!, authedUser.id, msg.requestId)) return;
          const latestUser = store.getUserById(authedUser.id);
          if (latestUser) authedUser = latestUser;
          const target = msg.seat === 'spectator' ? 'spectator' : Number(msg.seat);
          rm.selectSeat(activeRoomCode!, authedUser, target);
          break;
        }
        case 'room:settings': {
          if (!ensureActiveRoomClient()) return;
          if (!rm.consumeRequestId(activeRoomCode!, authedUser.id, msg.requestId)) return;
          const rawPatch = (msg.settings && typeof msg.settings === 'object' ? msg.settings : {}) as Partial<RoomSettings>;
          rm.updateSettings(
            activeRoomCode!,
            authedUser.id,
            {
              ...rawPatch,
              birdCount: 2,
              aiThinkingMode: false,
            },
            typeof msg.requestId === 'string' ? msg.requestId : undefined,
          );
          break;
        }
        case 'room:start': {
          if (!ensureActiveRoomClient()) return;
          if (!rm.consumeRequestId(activeRoomCode!, authedUser.id, msg.requestId)) return;
          const reqTurnId = typeof msg.turnId === 'number' ? msg.turnId : undefined;
          rm.requestStartMatch(activeRoomCode!, authedUser.id, reqTurnId);
          break;
        }
        case 'game:discard': {
          if (!activeRoomCode) return;
          if (!rm.consumeRequestId(activeRoomCode, authedUser.id, msg.requestId)) return;
          rm.handlePlayerDiscard(activeRoomCode, authedUser.id, msg.tile as TileCode);
          break;
        }
        case 'game:self_action': {
          if (!activeRoomCode) return;
          if (!rm.consumeRequestId(activeRoomCode, authedUser.id, msg.requestId)) return;
          const action = msg.action as SelfAction;
          const tile = msg.tile as TileCode | undefined;
          rm.handlePlayerSelfAction(activeRoomCode, authedUser.id, action, tile);
          break;
        }
        case 'game:react': {
          if (!activeRoomCode) return;
          if (!rm.consumeRequestId(activeRoomCode, authedUser.id, msg.requestId)) return;
          const action = msg.action as ReactionAction;
          const chiPair = Array.isArray(msg.chiPair) && msg.chiPair.length === 2 && msg.chiPair.every(Number.isInteger)
            ? ([Number(msg.chiPair[0]), Number(msg.chiPair[1])] as [TileCode, TileCode])
            : undefined;
          rm.handlePlayerReaction(activeRoomCode, authedUser.id, action, chiPair);
          break;
        }
        case 'fight:trigger': {
          if (!ensureActiveRoomClient()) return;
          if (!rm.consumeRequestId(activeRoomCode!, authedUser.id, msg.requestId)) return;
          const move = String(msg.move ?? 'table_punch') as FightMoveId;
          if (!FIGHT_MOVE_IDS.includes(move)) return;
          const targetType = msg.targetType === 'spectator' ? 'spectator' : 'seat';
          const targetId = String(msg.targetId ?? '1');
          rm.triggerFight(activeRoomCode!, authedUser.id, move, targetType, targetId);
          break;
        }
        case 'fight:parry': {
          if (!ensureActiveRoomClient()) return;
          if (!rm.consumeRequestId(activeRoomCode!, authedUser.id, msg.requestId)) return;
          rm.parryFight(
            activeRoomCode!,
            authedUser.id,
            String(msg.fightId ?? ''),
            Boolean(msg.counterBrawl),
          );
          break;
        }
        case 'taunt:trigger': {
          if (!ensureActiveRoomClient()) return;
          const tauntId = String(msg.tauntId ?? 'tap_table') as TauntId;
          const bubbleText = typeof msg.bubbleText === 'string' ? msg.bubbleText : null;
          rm.triggerTaunt(activeRoomCode!, authedUser.id, tauntId, bubbleText);
          break;
        }
        case 'spectator:move': {
          if (!ensureActiveRoomClient()) return;
          rm.updateSpectatorMove(activeRoomCode!, authedUser.id, {
            x: Number(msg.x ?? 0),
            z: Number(msg.z ?? 0),
            rotY: Number(msg.rotY ?? 0),
            jumping: Boolean(msg.jumping),
          });
          break;
        }
        case 'spectator:seat': {
          if (!ensureActiveRoomClient()) return;
          rm.setSpectatorSeat(activeRoomCode!, authedUser.id, Number(msg.seat ?? 0));
          break;
        }
        case 'spectator:action': {
          if (!ensureActiveRoomClient()) return;
          const action = String(msg.action ?? 'punch') as
            | 'punch'
            | 'flurry'
            | 'cheer'
            | 'whistle'
            | 'tease'
            | 'brawl';
          const targetId = typeof msg.targetId === 'string' ? msg.targetId : undefined;
          rm.triggerSpectatorAction(activeRoomCode!, authedUser.id, action, targetId);
          break;
        }
        default:
          break;
      }
    };

    ws.on('message', (raw) => {
      msgQueue = msgQueue
        .then(() => handleWsMessage(raw))
        .catch((err) => {
          console.error('[WS] message handler error:', err);
        });
    });

    ws.on('close', () => {
      rm.handleDisconnect(ws);
    });
  });

  // ==================== VITE DEV / PROD STATIC ====================

  let vite: { middlewares: express.RequestHandler; close: () => Promise<void> } | null = null;
  const mountProdStatic = () => {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(
      '/assets',
      express.static(path.join(distDir, 'assets'), {
        maxAge: '1y',
        immutable: true,
      }),
    );
    app.use(
      express.static(distDir, {
        setHeaders: (res, filePath) => {
          if (filePath.endsWith('index.html') || filePath.endsWith('sw.js')) {
            res.setHeader('Cache-Control', 'no-cache');
          }
        },
      }),
    );
    app.use((req, res, next) => {
      if (
        req.method !== 'GET' ||
        req.path.startsWith('/api') ||
        req.path.startsWith('/ws') ||
        req.path.startsWith('/assets/')
      ) {
        next();
        return;
      }
      res.setHeader('Cache-Control', 'no-cache');
      res.sendFile(path.join(distDir, 'index.html'));
    });
  };

  if (attachVite) {
    if (process.env.NODE_ENV === 'production') {
      mountProdStatic();
    } else {
      try {
        const { createServer: createViteServer } = await import('vite');
        vite = await createViteServer({
          server: { middlewareMode: true },
          appType: 'spa',
        });
        app.use(vite.middlewares);
      } catch (err) {
        // 生产镜像裁剪了 devDependencies 且未显式设置 NODE_ENV=production 时，自动回退静态 dist/
        const distIndex = path.resolve(process.cwd(), 'dist', 'index.html');
        if (fs.existsSync(distIndex)) {
          console.warn('[Server] Vite 不可用，自动回退为静态 dist/ 托管模式');
          mountProdStatic();
        } else {
          throw err;
        }
      }
    }
  }

  const startBackgroundPolicyLoad = () => {
    if (options.aiPolicy !== undefined || rm.getAIPolicy() || policyLoadPromise || closing) return;
    policyLoadPromise = loadPolicyOnce().finally(() => {
      policyLoadPromise = null;
    });
  };

  return {
    app,
    server,
    wss,
    store,
    roomManager: rm,
    startBackgroundPolicyLoad,
    close: async () => {
      closing = true;
      clearInterval(wsKeepAlive);
      for (const client of wss.clients) {
        try {
          client.terminate();
        } catch {
          // 忽略关闭异常
        }
      }
      await new Promise<void>((resolve) => wss.close(() => resolve()));
      if (server.listening) {
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
      if (vite) {
        await vite.close();
      }
      rm.destroy();
      await store.flushSaveAsync();
      if (policyLoadPromise) {
        await policyLoadPromise.catch(() => {});
      }
      if (ownedPolicy) {
        if (rm.getAIPolicy() === ownedPolicy) rm.setAIPolicy(null);
        await ownedPolicy.release();
        ownedPolicy = null;
      }
    },
  };
}

const isEntrypoint =
  Boolean(process.argv[1]) &&
  path.resolve(process.argv[1]) === path.resolve(import.meta.filename);

if (isEntrypoint) {
  createAppServer({ deferPolicyLoad: true })
    .then(({ server, close, startBackgroundPolicyLoad }) => {
      let warmupTimer: ReturnType<typeof setTimeout> | null = null;
      server.listen(PORT, '0.0.0.0', () => {
        console.log(`岳麓茶馆 · 3D长沙麻将 server running on http://0.0.0.0:${PORT}`);
        // 先让云端启动探针毫秒级通过，再异步在独立 Worker 线程预热查表与 ONNX 策略，全程 0 阻塞主线程
        warmupTimer = setTimeout(() => {
          warmupTimer = null;
          startBackgroundPolicyLoad();
        }, 150);
        warmupTimer.unref();
      });
      let shuttingDown = false;
      const onSignal = (signal: string) => {
        if (shuttingDown) return;
        shuttingDown = true;
        if (warmupTimer) {
          clearTimeout(warmupTimer);
          warmupTimer = null;
        }
        console.log(`收到 ${signal}，正在优雅关闭并刷盘...`);
        void close().finally(() => process.exit(0));
      };
      process.once('SIGINT', () => onSignal('SIGINT'));
      process.once('SIGTERM', () => onSignal('SIGTERM'));
    })
    .catch((err) => {
      console.error('Failed to start server:', err);
      process.exit(1);
    });
}
