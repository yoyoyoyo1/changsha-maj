import express from 'express';
import http from 'node:http';
import path from 'node:path';
import { WebSocketServer, type WebSocket } from 'ws';
import { teahouseStore } from './server/store.ts';
import { roomManager } from './server/roomManager.ts';
import type { SelfAction, ReactionAction, FightMoveId, RoomSettings, TauntId, TileCode, UserProfile } from './src/shared/types.ts';

const PORT = Number(process.env.PORT) || 3000;
const COOKIE_NAME = 'yuelu_session';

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
  const isHttpsOrProxy =
    req.secure || req.headers['x-forwarded-proto'] === 'https' || req.hostname === 'localhost' || req.hostname === '127.0.0.1';
  const attrs = [
    `${COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    `Max-Age=${60 * 60 * 24 * 14}`,
  ];
  if (isHttpsOrProxy) {
    attrs.push('Secure', 'SameSite=None', 'Partitioned');
  } else {
    attrs.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', attrs.join('; '));
}

function clearSessionCookie(req: express.Request, res: express.Response): void {
  const isHttpsOrProxy =
    req.secure || req.headers['x-forwarded-proto'] === 'https' || req.hostname === 'localhost' || req.hostname === '127.0.0.1';
  const attrs = [`${COOKIE_NAME}=`, 'Path=/', 'HttpOnly', 'Max-Age=0'];
  if (isHttpsOrProxy) {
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

async function startServer() {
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
    const user = teahouseStore.getUserByToken(token);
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
    res.json({ ok: true, service: 'yuelu-teahouse-mahjong' });
  });

  app.get('/api/auth/preset-codes', (_req, res) => {
    res.json({ codes: teahouseStore.getPresetCodes() });
  });

  app.post('/api/auth/register', (req, res) => {
    const { username, password, inviteCode, catName } = req.body ?? {};
    if (typeof username !== 'string' || typeof password !== 'string' || typeof inviteCode !== 'string') {
      res.status(400).json({ error: '请完整填写用户名、密码与注册码' });
      return;
    }
    const result = teahouseStore.register(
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
    const result = teahouseStore.login(username, password);
    if ('error' in result) {
      res.status(401).json({ error: result.error });
      return;
    }
    setSessionCookie(req, res, result.token);
    res.json({ user: result.user, token: result.token });
  });

  app.post('/api/auth/demo', (req, res) => {
    const result = teahouseStore.createQuickDemoUser();
    setSessionCookie(req, res, result.token);
    res.json({ user: result.user, token: result.token });
  });

  app.post('/api/auth/firebase-session', (req, res) => {
    const { uid, displayName, catConfig, stats } = req.body ?? {};
    if (typeof uid !== 'string' || typeof displayName !== 'string') {
      res.status(400).json({ error: '缺少云端用户身份信息' });
      return;
    }
    const result = teahouseStore.upsertFirebaseUser({ uid, displayName, catConfig, stats });
    if ('error' in result) {
      res.status(400).json({ error: result.error });
      return;
    }
    setSessionCookie(req, res, result.token);
    res.json({ user: result.user, token: result.token });
  });

  app.post('/api/auth/logout', (req, res) => {
    const token = extractToken(req);
    if (token) teahouseStore.revokeSession(token);
    clearSessionCookie(req, res);
    res.json({ ok: true });
  });

  app.get('/api/auth/me', (req, res) => {
    const token = extractToken(req);
    const user = teahouseStore.getUserByToken(token);
    if (!user || !token) {
      res.json({ user: null, token: null });
      return;
    }
    res.json({ user, token });
  });

  app.put('/api/auth/cat', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    const updated = teahouseStore.updateCatConfig(req.user!.id, req.body?.catConfig);
    if (!updated) {
      res.status(404).json({ error: '用户不存在' });
      return;
    }
    roomManager.refreshUserCat(updated);
    res.json({ user: updated });
  });

  app.get('/api/auth/codes', requireAuth, (_req, res) => {
    res.json({ codes: teahouseStore.getAllInviteCodes() });
  });

  app.post('/api/auth/codes/generate', requireAuth, (_req, res) => {
    const created = teahouseStore.generateInviteCode();
    res.json({ code: created, codes: teahouseStore.getAllInviteCodes() });
  });

  app.post('/api/rooms', requireAuth, (req: express.Request & { user?: UserProfile }, res) => {
    const { isSinglePlayer, isWatchAIOnly, settings } = req.body ?? {};
    const room = roomManager.createRoom(req.user!, {
      isSinglePlayer: Boolean(isSinglePlayer),
      isWatchAIOnly: Boolean(isWatchAIOnly),
      settings: settings as Partial<RoomSettings>,
    });
    res.json({
      roomCode: room.roomCode,
      summary: roomManager.getRoomSummary(room.roomCode),
    });
  });

  app.get('/api/rooms/:code', (req, res) => {
    const summary = roomManager.getRoomSummary(String(req.params.code ?? ''));
    if (!summary) {
      res.status(404).json({ error: '房间不存在或已结束' });
      return;
    }
    res.json({ summary });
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
      authedUser = teahouseStore.getUserByToken(cookies[COOKIE_NAME]);
    }

    const sendError = (message: string) => {
      if (ws.readyState === 1) {
        ws.send(JSON.stringify({ type: 'error', message }));
      }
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
        const user = teahouseStore.getUserByToken(token);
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
      const latestUser = teahouseStore.getUserById(authedUser.id);
      if (latestUser) authedUser = latestUser;

      // 拒绝跨回合延迟到达的双击、旧标签页请求和离座连接。
      if (type.startsWith('game:')) {
        const room = activeRoomCode && roomManager.getRoom(activeRoomCode);
        if (!room || room.turnId !== msg.turnId || room.clients.get(authedUser.id)?.ws !== ws) return;
        if (Date.now() > room.turnDeadline) return;
      }

      switch (type) {
        case 'room:join': {
          const roomCode = String(msg.roomCode ?? '').trim().toUpperCase();
          const asSpectator = Boolean(msg.asSpectator);
          const joined = roomManager.joinRoom(ws, authedUser, roomCode, asSpectator);
          if ('error' in joined) {
            sendError(joined.error);
          } else {
            activeRoomCode = joined.roomCode;
          }
          break;
        }
        case 'room:seat': {
          if (!activeRoomCode) return;
          const target = msg.seat === 'spectator' ? 'spectator' : Number(msg.seat);
          roomManager.selectSeat(activeRoomCode, authedUser, target);
          break;
        }
        case 'room:settings': {
          if (!activeRoomCode) return;
          roomManager.updateSettings(activeRoomCode, authedUser.id, (msg.settings ?? {}) as Partial<RoomSettings>);
          break;
        }
        case 'room:start': {
          if (!activeRoomCode) return;
          roomManager.requestStartMatch(activeRoomCode, authedUser.id);
          break;
        }
        case 'game:discard': {
          if (!activeRoomCode) return;
          roomManager.handlePlayerDiscard(activeRoomCode, authedUser.id, msg.tile as TileCode);
          break;
        }
        case 'game:self_action': {
          if (!activeRoomCode) return;
          const action = msg.action as SelfAction;
          const tile = msg.tile as TileCode | undefined;
          roomManager.handlePlayerSelfAction(activeRoomCode, authedUser.id, action, tile);
          break;
        }
        case 'game:react': {
          if (!activeRoomCode) return;
          const action = msg.action as ReactionAction;
          const chiPair = Array.isArray(msg.chiPair) && msg.chiPair.length === 2 && msg.chiPair.every(Number.isInteger)
            ? ([Number(msg.chiPair[0]), Number(msg.chiPair[1])] as [TileCode, TileCode])
            : undefined;
          roomManager.handlePlayerReaction(activeRoomCode, authedUser.id, action, chiPair);
          break;
        }
        case 'fight:trigger': {
          if (!activeRoomCode) return;
          const move = String(msg.move ?? 'table_punch') as FightMoveId;
          const targetType = msg.targetType === 'spectator' ? 'spectator' : 'seat';
          const targetId = String(msg.targetId ?? '1');
          roomManager.triggerFight(activeRoomCode, authedUser.id, move, targetType, targetId);
          break;
        }
        case 'fight:parry': {
          if (!activeRoomCode) return;
          roomManager.parryFight(
            activeRoomCode,
            authedUser.id,
            String(msg.fightId ?? ''),
            Boolean(msg.counterBrawl),
          );
          break;
        }
        case 'taunt:trigger': {
          if (!activeRoomCode) return;
          const tauntId = String(msg.tauntId ?? 'tap_table') as TauntId;
          const bubbleText = typeof msg.bubbleText === 'string' ? msg.bubbleText : null;
          roomManager.triggerTaunt(activeRoomCode, authedUser.id, tauntId, bubbleText);
          break;
        }
        case 'spectator:move': {
          if (!activeRoomCode) return;
          roomManager.updateSpectatorMove(activeRoomCode, authedUser.id, {
            x: Number(msg.x ?? 0),
            z: Number(msg.z ?? 0),
            rotY: Number(msg.rotY ?? 0),
            jumping: Boolean(msg.jumping),
          });
          break;
        }
        case 'spectator:seat': {
          if (!activeRoomCode) return;
          roomManager.setSpectatorSeat(activeRoomCode, authedUser.id, Number(msg.seat ?? 0));
          break;
        }
        case 'spectator:action': {
          if (!activeRoomCode) return;
          const action = String(msg.action ?? 'punch') as
            | 'punch'
            | 'flurry'
            | 'cheer'
            | 'whistle'
            | 'tease'
            | 'brawl';
          const targetId = typeof msg.targetId === 'string' ? msg.targetId : undefined;
          roomManager.triggerSpectatorAction(activeRoomCode, authedUser.id, action, targetId);
          break;
        }
        default:
          break;
      }
    });

    ws.on('close', () => {
      roomManager.handleDisconnect(ws);
    });
  });

  // ==================== VITE DEV / PROD STATIC ====================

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
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log(`岳麓茶馆 · 3D长沙麻将 server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
