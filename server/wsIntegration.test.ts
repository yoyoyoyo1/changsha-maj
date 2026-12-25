import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { WebSocket } from 'ws';
import { createAppServer } from '../server.ts';
import { TeahouseStore } from './store.ts';
import { RoomManager } from './roomManager.ts';
import type { RoomStateSnapshot, UserProfile } from '../src/shared/types.ts';

interface WsEnvelope {
  type?: string;
  userId?: string;
  message?: string;
  silent?: boolean;
  serverTime?: number;
  state?: RoomStateSnapshot;
}

class WsClientHarness {
  readonly ws: WebSocket;
  readonly messages: WsEnvelope[] = [];
  closeCode: number | null = null;
  private waiters: Array<{
    pred: (msg: WsEnvelope) => boolean;
    resolve: (msg: WsEnvelope) => void;
    reject: (err: Error) => void;
    timer: ReturnType<typeof setTimeout>;
  }> = [];

  constructor(url: string) {
    this.ws = new WebSocket(url);
    this.ws.on('message', (raw) => {
      let msg: WsEnvelope;
      try {
        msg = JSON.parse(String(raw)) as WsEnvelope;
      } catch {
        return;
      }
      this.messages.push(msg);
      for (let i = this.waiters.length - 1; i >= 0; i--) {
        const w = this.waiters[i];
        if (w.pred(msg)) {
          clearTimeout(w.timer);
          this.waiters.splice(i, 1);
          w.resolve(msg);
        }
      }
    });
    this.ws.on('close', (code) => {
      this.closeCode = code;
    });
  }

  async open(): Promise<void> {
    if (this.ws.readyState === WebSocket.OPEN) return;
    await new Promise<void>((resolve, reject) => {
      this.ws.once('open', () => resolve());
      this.ws.once('error', reject);
    });
  }

  send(payload: Record<string, unknown>): void {
    this.ws.send(JSON.stringify(payload));
  }

  waitFor(pred: (msg: WsEnvelope) => boolean, fromIndex = 0, timeoutMs = 4000): Promise<WsEnvelope> {
    for (let i = fromIndex; i < this.messages.length; i++) {
      if (pred(this.messages[i])) return Promise.resolve(this.messages[i]);
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = this.waiters.findIndex((w) => w.timer === timer);
        if (idx !== -1) this.waiters.splice(idx, 1);
        reject(new Error('等待 WebSocket 消息超时'));
      }, timeoutMs);
      this.waiters.push({ pred, resolve, reject, timer });
    });
  }

  waitForClose(timeoutMs = 3000): Promise<number> {
    if (this.closeCode !== null) return Promise.resolve(this.closeCode);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('等待 WebSocket 关闭超时')), timeoutMs);
      this.ws.once('close', (code) => {
        clearTimeout(timer);
        resolve(code);
      });
    });
  }

  close(): void {
    try {
      this.ws.close();
    } catch {
      // 忽略关闭异常
    }
  }
}

async function apiJson<T>(
  baseUrl: string,
  pathname: string,
  options: { method?: string; token?: string; body?: unknown } = {},
): Promise<{ status: number; data: T }> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    'X-Requested-With': 'YueLuTeahouse',
  };
  if (options.token) headers.Authorization = `Bearer ${options.token}`;
  const res = await fetch(`${baseUrl}${pathname}`, {
    method: options.method ?? 'GET',
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
  });
  const data = (await res.json()) as T;
  return { status: res.status, data };
}

test('多客户端真实 WebSocket 联机、独立访客身份、令牌校验与异常恢复回归测试', async (t) => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'yuelu-ws-'));
  const store = new TeahouseStore(path.join(tmpDir, 'store.json'));
  const rm = new RoomManager(store);
  const srv = await createAppServer({
    store,
    roomManager: rm,
    attachVite: false,
    verifyIdToken: async (idToken: string) => {
      if (idToken === 'valid-firebase-jwt-alice') {
        return { uid: 'fb_alice_verified', name: '云端Alice' };
      }
      throw new Error('伪造或过期令牌');
    },
  });

  await new Promise<void>((resolve) => {
    srv.server.listen(0, '127.0.0.1', () => resolve());
  });
  const port = (srv.server.address() as AddressInfo).port;
  const baseUrl = `http://127.0.0.1:${port}`;
  const wsUrl = `ws://127.0.0.1:${port}/ws`;
  const clients: WsClientHarness[] = [];

  t.after(async () => {
    for (const c of clients) c.close();
    await srv.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  // 1. 两个无凭证访客请求应获得完全独立的访客身份；携带既有 Bearer 应复用会话
  const g1 = await apiJson<{ user: UserProfile; token: string }>(baseUrl, '/api/auth/demo', {
    method: 'POST',
    body: {},
  });
  const g2 = await apiJson<{ user: UserProfile; token: string }>(baseUrl, '/api/auth/demo', {
    method: 'POST',
    body: {},
  });
  const g3 = await apiJson<{ user: UserProfile; token: string }>(baseUrl, '/api/auth/demo', {
    method: 'POST',
    body: {},
  });
  const g1Reuse = await apiJson<{ user: UserProfile; token: string }>(baseUrl, '/api/auth/demo', {
    method: 'POST',
    token: g1.data.token,
    body: {},
  });

  assert.equal(g1.status, 200);
  assert.equal(g2.status, 200);
  assert.notEqual(g1.data.user.id, g2.data.user.id);
  assert.notEqual(g1.data.user.id, g3.data.user.id);
  assert.notEqual(g1.data.user.username, g2.data.user.username);
  assert.equal(g1.data.user.isAdmin, false);
  assert.equal(g1Reuse.data.user.id, g1.data.user.id);

  // 2. Firebase 登录接口必须由服务端验签 idToken，拒绝伪造 uid 或无令牌请求
  const forgedNoToken = await apiJson<{ error: string }>(baseUrl, '/api/auth/firebase-session', {
    method: 'POST',
    body: { uid: 'spoofed_admin', displayName: '恶意伪造' },
  });
  assert.equal(forgedNoToken.status, 401);

  const forgedBadToken = await apiJson<{ error: string }>(baseUrl, '/api/auth/firebase-session', {
    method: 'POST',
    body: { idToken: 'bad-jwt', uid: 'spoofed_admin', displayName: '恶意伪造' },
  });
  assert.equal(forgedBadToken.status, 401);

  const verifiedCloud = await apiJson<{ user: UserProfile; token: string }>(
    baseUrl,
    '/api/auth/firebase-session',
    {
      method: 'POST',
      body: {
        idToken: 'valid-firebase-jwt-alice',
        uid: 'attacker_tried_override_uid',
        displayName: '云端Alice',
      },
    },
  );
  assert.equal(verifiedCloud.status, 200);
  assert.equal(verifiedCloud.data.user.id, 'fb_alice_verified');

  // 3. 创建联机房间：房主 g1、玩家 g2、观战者 g3
  const created = await apiJson<{ roomCode: string }>(baseUrl, '/api/rooms', {
    method: 'POST',
    token: g1.data.token,
    body: {
      isSinglePlayer: false,
      settings: { birdCount: 4, kamoMode: true, spectatorCanPeek: false },
    },
  });
  const roomCode = created.data.roomCode;

  const connectAuthed = async (token: string) => {
    const h = new WsClientHarness(wsUrl);
    clients.push(h);
    await h.open();
    h.send({ type: 'auth', token });
    await h.waitFor((m) => m.type === 'auth:ok');
    return h;
  };

  const c1 = await connectAuthed(g1.data.token);
  const c2 = await connectAuthed(g2.data.token);
  const c3Spec = await connectAuthed(g3.data.token);

  c1.send({ type: 'room:join', roomCode, asSpectator: false });
  await c1.waitFor((m) => m.type === 'room:state' && m.state?.viewerSeat === 0);

  c2.send({ type: 'room:join', roomCode, asSpectator: false });
  const c2Join = await c2.waitFor((m) => m.type === 'room:state' && m.state?.viewerSeat === 1);
  assert.equal(c2Join.silent, true);

  c3Spec.send({ type: 'room:join', roomCode, asSpectator: true, watchedSeat: 0 });
  const specJoin = await c3Spec.waitFor((m) => m.type === 'room:state' && m.state?.viewerRole === 'spectator');
  assert.equal(specJoin.silent, true);

  // 4. 校验扎鸟固定为 2 且 Lobby 下同 requestId 幂等拦截：首次修改局数为 8 与混搭 AI 生效，同 requestId 改成 1 被拒
  assert.equal(rm.getRoom(roomCode)?.settings.birdCount, 2);
  const beforeSettingsIdx = c1.messages.length;
  c1.send({
    type: 'room:settings',
    requestId: 'dup-settings-1',
    settings: { totalRounds: 8, birdCount: 6, seatAIProfiles: ['chuxin', 'queshi', 'quejie', 'quehao'] },
  });
  const s1 = await c1.waitFor(
    (m) => m.type === 'room:state' && m.state?.settings.totalRounds === 8,
    beforeSettingsIdx,
  );
  assert.equal(s1.state?.settings.totalRounds, 8);
  assert.equal(s1.state?.settings.birdCount, 2);
  assert.deepEqual(s1.state?.settings.seatAIProfiles, ['chuxin', 'queshi', 'quejie', 'quehao']);

  c1.send({
    type: 'room:settings',
    requestId: 'dup-settings-1',
    settings: { totalRounds: 1 },
  });
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(rm.getRoom(roomCode)?.settings.totalRounds, 8);
  assert.equal(rm.getRoom(roomCode)?.settings.birdCount, 2);

  // 5. 开局并验证观战保密（禁止看手牌、隐藏对手暗杠牌码）
  const beforeStartIdx = c3Spec.messages.length;
  c1.send({ type: 'room:start', requestId: 'start-match-1' });
  const specPlay = await c3Spec.waitFor(
    (m) => m.type === 'room:state' && m.state?.phase === 'playing',
    beforeStartIdx,
  );
  assert.ok(specPlay.state?.players.every((p) => p.hand === null && p.drawnTile === null));

  // 给座位1放入一组暗杠并开放观战看单席（seat 0），校验 seat 0 可见但 seat 1 暗杠仍完全脱敏
  const internalRoom = rm.getRoom(roomCode)!;
  internalRoom.settings.spectatorCanPeek = true;
  internalRoom.seats[1].melds.push({ type: 'an_gang', tiles: [12, 12, 12, 12] });
  const beforeSpecSyncIdx = c3Spec.messages.length;
  c3Spec.send({ type: 'room:sync' });
  const peekMsg = await c3Spec.waitFor((m) => m.type === 'room:state', beforeSpecSyncIdx);
  assert.equal(peekMsg.silent, true);
  assert.ok(peekMsg.state!.players[0].hand !== null);
  assert.equal(peekMsg.state!.players[1].hand, null);
  assert.deepEqual(peekMsg.state!.players[1].melds[0].tiles, []);

  // 6. 校验过期 turnId 请求被拒绝，并触发服务端静默校时快照
  const curTurnId = internalRoom.turnId;
  const beforeStaleIdx = c1.messages.length;
  c1.send({
    type: 'game:discard',
    turnId: curTurnId - 1,
    requestId: 'stale-turn-req',
    tile: internalRoom.seats[0].drawnTile ?? internalRoom.seats[0].hand[0],
  });
  const resyncMsg = await c1.waitFor((m) => m.type === 'room:state', beforeStaleIdx);
  assert.equal(resyncMsg.silent, true);
  assert.equal(rm.getRoom(roomCode)?.turnId, curTurnId);

  // 7. 校验玩家2掉线后重连恢复原有座位、手牌、分数、期限且收到 silent: true 快照
  const expectedHand = [...internalRoom.seats[1].hand];
  const expectedScore = internalRoom.seats[1].score;
  const expectedDeadline = internalRoom.turnDeadline;
  c2.close();
  await new Promise((r) => setTimeout(r, 80));
  assert.equal(internalRoom.seats[1].isConnected, false);

  const c2Rejoin = await connectAuthed(g2.data.token);
  c2Rejoin.send({ type: 'room:join', roomCode, asSpectator: false });
  const rejoinSnap = await c2Rejoin.waitFor(
    (m) => m.type === 'room:state' && m.state?.viewerSeat === 1,
  );
  assert.equal(rejoinSnap.silent, true);
  assert.deepEqual(rejoinSnap.state?.players[1].hand, expectedHand);
  assert.equal(rejoinSnap.state?.players[1].score, expectedScore);
  assert.equal(rejoinSnap.state?.turnDeadline, expectedDeadline);
  assert.equal(internalRoom.seats[1].isConnected, true);

  // 8. 校验同一账号新 WS 接入接管时，旧 WS 收到 4001 退出码且不影响新 WS 在线状态
  const prevServerWs = internalRoom.clients.get(g1.data.user.id)?.ws;
  const c1New = await connectAuthed(g1.data.token);
  c1New.send({ type: 'room:join', roomCode, asSpectator: false });
  const oldCloseCode = await c1.waitForClose();
  assert.equal(oldCloseCode, 4001);
  const newTakeoverState = await c1New.waitFor(
    (m) => m.type === 'room:state' && m.state?.viewerSeat === 0,
  );
  assert.equal(newTakeoverState.silent, true);
  assert.equal(c1New.ws.readyState, WebSocket.OPEN);
  assert.ok(internalRoom.clients.get(g1.data.user.id)?.ws);
  assert.notEqual(internalRoom.clients.get(g1.data.user.id)?.ws, prevServerWs);

  // 9. 校验房主主动离开（room:leave）后自动继任给下一个在线真人（g2），局内转托管且保留归属
  const beforeLeaveIdx = c2Rejoin.messages.length;
  c1New.send({ type: 'room:leave' });
  const afterLeaveState = await c2Rejoin.waitFor(
    (m) => m.type === 'room:state' && m.state?.hostUserId === g2.data.user.id,
    beforeLeaveIdx,
  );
  assert.equal(afterLeaveState.state?.hostUserId, g2.data.user.id);
  assert.equal(internalRoom.seats[0].userId, g1.data.user.id);
  assert.equal(internalRoom.seats[0].isConnected, false);
  assert.equal(internalRoom.seats[0].isManaged, true);

  // 10. 校验大厅阶段房主主动离开会释放空座并立即转让房主
  const lobbyRes = await apiJson<{ roomCode: string }>(baseUrl, '/api/rooms', {
    method: 'POST',
    token: g1.data.token,
    body: { isSinglePlayer: false },
  });
  const lobbyCode = lobbyRes.data.roomCode;
  const lc1 = await connectAuthed(g1.data.token);
  const lc2 = await connectAuthed(g2.data.token);
  lc1.send({ type: 'room:join', roomCode: lobbyCode });
  await lc1.waitFor((m) => m.type === 'room:state' && m.state?.roomCode === lobbyCode);
  lc2.send({ type: 'room:join', roomCode: lobbyCode });
  await lc2.waitFor((m) => m.type === 'room:state' && m.state?.viewerSeat === 1);
  const beforeLobbyLeave = lc2.messages.length;
  lc1.send({ type: 'room:leave' });
  const lobbyLeft = await lc2.waitFor(
    (m) => m.type === 'room:state' && m.state?.hostUserId === g2.data.user.id,
    beforeLobbyLeave,
  );
  assert.equal(lobbyLeft.state?.hostUserId, g2.data.user.id);
  assert.equal(rm.getRoom(lobbyCode)?.seats[0].userId, null);
  assert.equal(rm.getRoom(lobbyCode)?.seats[0].isAI, true);
});
