import crypto from 'node:crypto';
import fs from 'node:fs';
import express from 'express';
import http from 'node:http';
import path from 'node:path';
import { WebSocketServer, type WebSocket } from 'ws';
import { TeahouseStore, teahouseStore } from './server/store.ts';
import { RoomManager, roomManager as defaultRoomManager } from './server/roomManager.ts';
import { listAIProfileOptions, loadDefaultGamePolicy, type GameAIPolicy } from './server/aiPolicy.ts';
import type { SelfAction, ReactionAction, FightMoveId, RoomSettings, TauntId, TileCode, UserProfile } from './src/shared/types.ts';
import { FIGHT_MOVE_IDS } from './src/shared/types.ts';

const PORT = Number(process.env.PORT) || 3000;
const COOKIE_NAME = 'yuelu_session';
const FIREBASE_CERTS_URL =
  'https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com';

function loadFirebaseProjectId(): string {
  try {
    const cfgPath = path.resolve(import.meta.dirname, 'firebase-applet-config.json');
    if (fs.existsSync(cfgPath)) {
      const parsed = JSON.parse(fs.readFileSync(cfgPath, 'utf-8')) as { projectId?: string };
      if (parsed.projectId) return parsed.projectId;
    }
  } catch {
    // 使用内置默认 projectId
  }
  return 'affable-landing-1drm3';
}

const FIREBASE_PROJECT_ID = loadFirebaseProjectId();
let cachedCerts: Record<string, string> = {};
let certsExpiresAt = 0;
let certsInFlight: Promise<Record<string, string>> | null = null;

async function getFirebasePublicCerts(forceRefresh = false): Promise<Record<string, string>> {
  const now = Date.now();
  if (!forceRefresh && now < certsExpiresAt && Object.keys(cachedCerts).length > 0) {
    return cachedCerts;
  }
  if (certsInFlight) return certsInFlight;
  certsInFlight = (async () => {
    const res = await fetch(FIREBASE_CERTS_URL);
    if (!res.ok) {
      throw new Error(`获取 Firebase 公钥证书失败 (${res.status})`);
    }
    const cc = res.headers.get('cache-control') || '';
    const maxAgeMatch = cc.match(/max-age=(\d+)/i);
    const maxAgeSec = maxAgeMatch ? Math.max(60, Number(maxAgeMatch[1])) : 300;
    const json = (await res.json()) as Record<string, string>;
    cachedCerts = json;
    certsExpiresAt = Date.now() + maxAgeSec * 1000;
    return json;
  })();
  try {
    return await certsInFlight;
  } finally {
    certsInFlight = null;
  }
}

/** 服务端校验 Firebase ID Token（RS256 签名与签发者/受众/有效期声明）。 */
export async function verifyFirebaseIdToken(
  idToken: string,
): Promise<{ uid: string; name?: string }> {
  const parts = idToken.split('.');
  if (parts.length !== 3) {
    throw new Error('无效的云端身份令牌格式');
  }
  const [headerB64, payloadB64, sigB64] = parts;
  let header: { alg?: string; kid?: string };
  let payload: {
    aud?: string;
    iss?: string;
    sub?: string;
    exp?: number;
    iat?: number;
    auth_time?: number;
    name?: string;
  };
  try {
    header = JSON.parse(Buffer.from(headerB64, 'base64url').toString('utf-8'));
    payload = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf-8'));
  } catch {
    throw new Error('云端身份令牌解析失败');
  }

  if (header.alg !== 'RS256' || typeof header.kid !== 'string' || !header.kid) {
    throw new Error('云端身份令牌签名算法不支持');
  }
  if (
    payload.aud !== FIREBASE_PROJECT_ID ||
    payload.iss !== `https://securetoken.google.com/${FIREBASE_PROJECT_ID}` ||
    typeof payload.sub !== 'string' ||
    !/^[a-zA-Z0-9_-]{1,128}$/.test(payload.sub)
  ) {
    throw new Error('云端身份令牌归属校验失败');
  }

  const nowSec = Math.floor(Date.now() / 1000);
  if (
    typeof payload.exp !== 'number' ||
    payload.exp <= nowSec ||
    typeof payload.iat !== 'number' ||
    payload.iat > nowSec + 300 ||
    (payload.auth_time !== undefined &&
      (typeof payload.auth_time !== 'number' || payload.auth_time > nowSec + 300))
  ) {
    throw new Error('云端身份令牌已过期或尚未生效');
  }

  let certs = await getFirebasePublicCerts(false);
  if (!certs[header.kid]) {
    certs = await getFirebasePublicCerts(true);
  }
  const certPem = certs[header.kid];
  if (!certPem) {
    throw new Error('未找到匹配的云端公钥证书');
  }

  const verifier = crypto.createVerify('RSA-SHA256');
  verifier.update(`${headerB64}.${payloadB64}`);
  verifier.end();
  if (!verifier.verify(certPem, sigB64, 'base64url')) {
    throw new Error('云端身份令牌签名校验未通过');
  }

  return {
    uid: payload.sub,
    name: typeof payload.name === 'string' ? payload.name : undefined,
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
  verifyIdToken?: (token: string) => Promise<{ uid: string; name?: string }>;
}

export async function createAppServer(options: AppServerOptions = {}) {
  const store = options.store ?? teahouseStore;
  const rm = options.roomManager ?? defaultRoomManager;
  const verifyTokenFn = options.verifyIdToken ?? verifyFirebaseIdToken;
  const attachVite = options.attachVite ?? true;

  let ownedPolicy: GameAIPolicy | null = null;
  if (options.aiPolicy !== undefined) {
    rm.setAIPolicy(options.aiPolicy);
  } else if (!rm.getAIPolicy()) {
    try {
      ownedPolicy = await loadDefaultGamePolicy();
      if (ownedPolicy) {
        rm.setAIPolicy(ownedPolicy);
        console.log(
          `[AI] 已接入 ONNX 实战策略 ${ownedPolicy.name} (${ownedPolicy.modelPath}, epoch=${ownedPolicy.info?.epoch ?? '?'})`,
        );
      }
    } catch (err) {
      console.error('[AI] ONNX 模型加载失败，回退内置规则策略:', err);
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
  const requireAuth = (
    req: express.Request & { user?: UserProfile; sessionToken?: string },
    res: express.Response,
    next: express.NextFunction,
  ) => {
    const token = extractToken(req);
    const user = store.getUserByToken(token);
    if (!user || !token) {
      res.status(401).json({ error: '请先登录或注册账号' });
      return;
    }
    req.user = user;
    req.sessionToken = token;
    next();
  };

  // ==================== REST API ROUTES ====================

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'yuelu-teahouse-mahjong', ai: rm.getAIStatus() });
  });

  app.get('/api/ai/profiles', (_req, res) => {
    res.json({ profiles: listAIProfileOptions() });
  });

  app.get('/api/auth/preset-codes', (_req, res) => {
    res.json({ codes: store.getPresetCodes() });
  });

  app.post('/api/auth/register', (req, res) => {
    const { username, password, inviteCode, catName } = req.body ?? {};
    if (typeof username !== 'string' || typeof password !== 'string' || typeof inviteCode !== 'string') {
      res.status(400).json({ error: '请完整填写用户名、密码与注册码' });
      return;
    }
    const result = store.register(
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
  });

  app.post('/api/auth/login', (req, res) => {
    const { username, password } = req.body ?? {};
    if (typeof username !== 'string' || typeof password !== 'string') {
      res.status(400).json({ error: '请输入用户名与密码' });
      return;
    }
    const result = store.login(username, password);
    if ('error' in result) {
      res.status(401).json({ error: result.error });
      return;
    }
    setSessionCookie(req, res, result.token);
    res.json({ user: result.user, token: result.token });
  });

  app.post('/api/auth/demo', (req, res) => {
    const result = store.createQuickDemoUser(extractToken(req));
    setSessionCookie(req, res, result.token);
    res.json({ user: result.user, token: result.token });
  });

  app.post('/api/auth/firebase-session', async (req, res) => {
    const { idToken, displayName, catConfig, stats } = req.body ?? {};
    if (typeof idToken !== 'string' || !idToken.trim()) {
      res.status(401).json({ error: '缺少云端身份令牌，请重新登录' });
      return;
    }
    let verified: { uid: string; name?: string };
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
    const result = store.upsertFirebaseUser({
      uid: verified.uid,
      displayName: safeDisplayName,
      catConfig,
      stats,
    });
    if ('error' in result) {
      res.status(400).json({ error: result.error });
      return;
    }
    setSessionCookie(req, res, result.token);
    res.json({ user: result.user, token: result.token });
  });

  app.post('/api/auth/logout', (req, res) => {
    const token = extractToken(req);
    if (token) store.revokeSession(token);
    clearSessionCookie(req, res);
    res.json({ ok: true });
  });

  app.get('/api/auth/me', (req, res) => {
    const token = extractToken(req);
    const user = store.getUserByToken(token);
    if (!user || !token) {
      res.json({ user: null, token: null });
      return;
    }
    res.json({ user, token });
  });

  app.put('/api/auth/cat', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    const updated = store.updateCatConfig(req.user!.id, req.body?.catConfig);
    if (!updated) {
      res.status(404).json({ error: '用户不存在' });
      return;
    }
    rm.refreshUserCat(updated);
    res.json({ user: updated });
  });

  app.get('/api/auth/codes', requireAuth, (_req, res) => {
    res.json({ codes: store.getAllInviteCodes() });
  });

  app.post('/api/auth/codes/generate', requireAuth, (_req, res) => {
    const created = store.generateInviteCode();
    res.json({ code: created, codes: store.getAllInviteCodes() });
  });

  app.get('/api/paipu', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    res.json({ records: store.getUserPaipuList(req.user!.id) });
  });

  app.delete('/api/paipu/:id', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    const id = String(req.params.id ?? '').trim();
    if (!id) {
      res.status(400).json({ error: '缺少牌谱编号' });
      return;
    }
    const deleted = store.deleteUserPaipu(req.user!.id, id);
    if (!deleted) {
      res.status(404).json({ error: '牌谱不存在或无权删除' });
      return;
    }
    res.json({ ok: true });
  });

  app.post('/api/rooms', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    const { isSinglePlayer, isWatchAIOnly, settings } = req.body ?? {};
    const room = rm.createRoom(req.user!, {
      isSinglePlayer: Boolean(isSinglePlayer),
      isWatchAIOnly: Boolean(isWatchAIOnly),
      settings: settings as Partial<RoomSettings>,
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

    // Try authenticating from HttpOnly cookie on upgrade
    const cookies = parseCookies(req.headers.cookie);
    if (cookies[COOKIE_NAME]) {
      authedUser = store.getUserByToken(cookies[COOKIE_NAME]);
    }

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

    ws.on('message', (raw) => {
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
        const user = store.getUserByToken(token);
        if (user) {
          authedUser = user;
          ws.send(JSON.stringify({ type: 'auth:ok', userId: user.id }));
        } else {
          sendError('登录会话已失效，请重新登录');
        }
        return;
      }

      if (!authedUser) {
        sendError('请先登录');
        return;
      }

      // Refresh profile from store so latest catConfig is always used
      const latestUser = store.getUserById(authedUser.id);
      if (latestUser) authedUser = latestUser;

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
        case 'room:join': {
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
          const target = msg.seat === 'spectator' ? 'spectator' : Number(msg.seat);
          rm.selectSeat(activeRoomCode!, authedUser, target);
          break;
        }
        case 'room:settings': {
          if (!ensureActiveRoomClient()) return;
          if (!rm.consumeRequestId(activeRoomCode!, authedUser.id, msg.requestId)) return;
          rm.updateSettings(activeRoomCode!, authedUser.id, (msg.settings ?? {}) as Partial<RoomSettings>);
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
    });

    ws.on('close', () => {
      rm.handleDisconnect(ws);
    });
  });

  // ==================== VITE DEV / PROD STATIC ====================

  let vite: { middlewares: express.RequestHandler; close: () => Promise<void> } | null = null;
  if (attachVite) {
    if (process.env.NODE_ENV === 'production') {
      const distDir = path.resolve(process.cwd(), 'dist');
      app.use(express.static(distDir));
      app.use((req, res, next) => {
        if (req.method !== 'GET' || req.path.startsWith('/api') || req.path.startsWith('/ws')) {
          next();
          return;
        }
        res.sendFile(path.join(distDir, 'index.html'));
      });
    } else {
      const { createServer: createViteServer } = await import('vite');
      vite = await createViteServer({
        server: { middlewareMode: true },
        appType: 'spa',
      });
      app.use(vite.middlewares);
    }
  }

  return {
    app,
    server,
    wss,
    store,
    roomManager: rm,
    close: async () => {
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
  createAppServer()
    .then(({ server }) => {
      server.listen(PORT, '0.0.0.0', () => {
        console.log(`岳麓茶馆 · 3D长沙麻将 server running on http://0.0.0.0:${PORT}`);
      });
    })
    .catch((err) => {
      console.error('Failed to start server:', err);
      process.exit(1);
    });
}
