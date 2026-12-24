import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { TeahouseStore } from './store.ts';
import { RoomManager } from './roomManager.ts';
import { createAppServer } from '../server.ts';

function makeTempStore(): { store: TeahouseStore; cleanup: () => void } {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'teahouse-admin-test-'));
  const storePath = path.join(dir, 'store.json');
  const store = new TeahouseStore(storePath);
  return {
    store,
    cleanup: () => fs.rmSync(dir, { recursive: true, force: true }),
  };
}

test('TeahouseStore.listManagedUsers excludes guests and omits password hashes', () => {
  const { store, cleanup } = makeTempStore();
  try {
    const adminReg = store.register('owner_cat', 'init1234', 'YUELU-2026');
    assert.ok('user' in adminReg);
    const playerReg = store.register('wzw', 'oldpass1', 'CHANGSHA-888');
    assert.ok('user' in playerReg);
    store.createQuickDemoUser();
    store.upsertFirebaseUser({
      uid: 'firebaseUid1234567890abcd',
      displayName: '云端猫',
      isAdmin: true,
    });

    const list = store.listManagedUsers();
    assert.equal(list.length, 3);
    assert.equal(list.some((u) => u.username.startsWith('岳麓茶客#')), false);

    const wzw = list.find((u) => u.username === 'wzw');
    assert.ok(wzw);
    assert.equal(wzw.authType, 'local');
    assert.equal(wzw.isAdmin, false);
    assert.equal('passwordHash' in (wzw as unknown as Record<string, unknown>), false);
    assert.equal('passwordSalt' in (wzw as unknown as Record<string, unknown>), false);

    const fb = list.find((u) => u.id === 'firebaseUid1234567890abcd');
    assert.ok(fb);
    assert.equal(fb.authType, 'firebase');
    assert.equal(fb.isAdmin, true);
  } finally {
    cleanup();
  }
});

test('TeahouseStore.resetUserPassword rehashes password, revokes target sessions, and validates inputs', () => {
  const { store, cleanup } = makeTempStore();
  try {
    const adminReg = store.register('owner_cat', 'init1234', 'YUELU-2026');
    assert.ok('user' in adminReg);
    const playerReg = store.register('wzw', 'oldpass1', 'CHANGSHA-888');
    assert.ok('user' in playerReg);
    const secondSession = store.login('wzw', 'oldpass1');
    assert.ok('token' in secondSession);

    const shortErr = store.resetUserPassword(playerReg.user.id, '123');
    assert.ok('error' in shortErr);

    const unknownErr = store.resetUserPassword('u_does_not_exist', 'NewPass99');
    assert.ok('error' in unknownErr);

    const fbRes = store.upsertFirebaseUser({
      uid: 'firebaseUid9999999999999',
      displayName: 'Google用户',
    });
    assert.ok('user' in fbRes);
    const fbErr = store.resetUserPassword(fbRes.user.id, 'NewPass99');
    assert.ok('error' in fbErr);

    const reset = store.resetUserPassword(playerReg.user.id, 'NewPass88');
    assert.ok('user' in reset);
    assert.equal(reset.user.username, 'wzw');
    assert.equal(reset.revokedSessions, 2);

    // Old sessions are revoked immediately
    assert.equal(store.getUserByToken(playerReg.token), null);
    assert.equal(store.getUserByToken(secondSession.token), null);
    // Admin session stays intact
    assert.ok(store.getUserByToken(adminReg.token));

    // Old password fails, new password succeeds
    const oldLogin = store.login('wzw', 'oldpass1');
    assert.ok('error' in oldLogin);
    const newLogin = store.login('wzw', 'NewPass88');
    assert.ok('user' in newLogin);
    assert.equal(newLogin.user.id, playerReg.user.id);
  } finally {
    cleanup();
  }
});

test('Admin HTTP endpoints enforce authentication, admin role, and Firebase owner admin promotion', async () => {
  const { store, cleanup } = makeTempStore();
  const rm = new RoomManager(store);
  const appServer = await createAppServer({
    store,
    roomManager: rm,
    aiPolicy: null,
    attachVite: false,
    verifyIdToken: async (token: string) => {
      if (token === 'owner-token') {
        return {
          uid: 'firebaseOwnerUid1234567890',
          name: '馆主',
          email: '1399772300@qq.com',
          emailVerified: true,
        };
      }
      return {
        uid: 'firebaseGuestUid1234567890',
        name: '普通云端用户',
        email: 'player@example.com',
        emailVerified: true,
      };
    },
  });

  await new Promise<void>((resolve) => appServer.server.listen(0, '127.0.0.1', resolve));
  const port = (appServer.server.address() as AddressInfo).port;
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    // Seed a local admin and a regular player "wzw"
    const adminReg = store.register('owner_cat', 'admin1234', 'YUELU-2026');
    assert.ok('user' in adminReg);
    const wzwReg = store.register('wzw', 'wzw_old1', 'CHANGSHA-888');
    assert.ok('user' in wzwReg);

    // 1. Unauthenticated -> 401
    const unauthList = await fetch(`${baseUrl}/api/admin/users`);
    assert.equal(unauthList.status, 401);

    // 2. Non-admin local user -> 403
    const nonAdminList = await fetch(`${baseUrl}/api/admin/users`, {
      headers: { Authorization: `Bearer ${wzwReg.token}` },
    });
    assert.equal(nonAdminList.status, 403);

    const nonAdminReset = await fetch(
      `${baseUrl}/api/admin/users/${encodeURIComponent(wzwReg.user.id)}/reset-password`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'YueLuTeahouse',
          Authorization: `Bearer ${wzwReg.token}`,
        },
        body: JSON.stringify({ newPassword: 'hacked123' }),
      },
    );
    assert.equal(nonAdminReset.status, 403);

    // 3. Firebase non-admin user -> 403
    const fbUserRes = await fetch(`${baseUrl}/api/auth/firebase-session`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Requested-With': 'YueLuTeahouse',
      },
      body: JSON.stringify({ idToken: 'regular-token', displayName: '普通云端用户' }),
    });
    assert.equal(fbUserRes.status, 200);
    const fbUserData = (await fbUserRes.json()) as { token: string; user: { isAdmin?: boolean } };
    assert.equal(Boolean(fbUserData.user.isAdmin), false);

    const fbNonAdminList = await fetch(`${baseUrl}/api/admin/users`, {
      headers: { Authorization: `Bearer ${fbUserData.token}` },
    });
    assert.equal(fbNonAdminList.status, 403);

    // 4. Verified Firebase owner email -> promoted to admin and can list + reset wzw's password
    const fbOwnerRes = await fetch(`${baseUrl}/api/auth/firebase-session`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Requested-With': 'YueLuTeahouse',
      },
      body: JSON.stringify({ idToken: 'owner-token', displayName: '馆主' }),
    });
    assert.equal(fbOwnerRes.status, 200);
    const fbOwnerData = (await fbOwnerRes.json()) as { token: string; user: { isAdmin?: boolean } };
    assert.equal(fbOwnerData.user.isAdmin, true);

    const listRes = await fetch(`${baseUrl}/api/admin/users`, {
      headers: { Authorization: `Bearer ${fbOwnerData.token}` },
    });
    assert.equal(listRes.status, 200);
    const listJson = (await listRes.json()) as { users: Array<{ id: string; username: string }> };
    assert.ok(listJson.users.some((u) => u.username === 'wzw'));

    const resetRes = await fetch(
      `${baseUrl}/api/admin/users/${encodeURIComponent(wzwReg.user.id)}/reset-password`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'YueLuTeahouse',
          Authorization: `Bearer ${fbOwnerData.token}`,
        },
        body: JSON.stringify({ newPassword: 'WzwReset99' }),
      },
    );
    assert.equal(resetRes.status, 200);
    const resetJson = (await resetRes.json()) as { ok: boolean; revokedSessions: number };
    assert.equal(resetJson.ok, true);
    assert.equal(resetJson.revokedSessions, 1);

    // 5. wzw logs in with the newly reset password
    const loginRes = await fetch(`${baseUrl}/api/auth/login`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Requested-With': 'YueLuTeahouse',
      },
      body: JSON.stringify({ username: 'wzw', password: 'WzwReset99' }),
    });
    assert.equal(loginRes.status, 200);
  } finally {
    await appServer.close();
    cleanup();
  }
});
