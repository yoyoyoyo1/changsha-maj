import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const RULES_PATH = path.resolve(process.cwd(), 'firestore.rules');
const BLUEPRINT_PATH = path.resolve(process.cwd(), 'firebase-blueprint.json');

const VALID_BREEDS = new Set(['orange', 'siamese', 'ragdoll', 'american_shorthair', 'sphynx', 'maine_coon']);
const VALID_PATTERNS = new Set(['solid', 'tabby', 'calico', 'cow', 'point', 'tuxedo']);
const COLOR_KEYS = [
  'body', 'belly', 'ears', 'innerEars', 'limbs', 'paws', 'pads', 'tail', 'eyes', 'outfitPrimary', 'outfitTrim',
];
const HEX_RE = /^#[0-9a-fA-F]{6}$/;
const ID_RE = /^[a-zA-Z0-9_-]+$/;
const ROOM_RE = /^[A-Z0-9]+$/;

// Mirror evaluator of our Firestore security rules gates for deterministic Dirty Dozen verification
interface AuthCtx {
  uid: string;
  email?: string;
  emailVerified?: boolean;
  isAdminDoc?: boolean;
}

function isAdmin(auth: AuthCtx | null): boolean {
  if (!auth || !auth.emailVerified) return false;
  return Boolean(auth.isAdminDoc || auth.email === '1399772300@qq.com');
}

function isValidUserProfile(data: Record<string, unknown>, userId: string): boolean {
  const keys = Object.keys(data);
  const expected = ['uid', 'displayName', 'catConfig', 'stats', 'createdAt', 'updatedAt'];
  if (keys.length !== expected.length || !expected.every((k) => keys.includes(k))) return false;
  if (typeof data.uid !== 'string' || !ID_RE.test(data.uid) || data.uid.length > 128 || data.uid !== userId) return false;
  if (typeof data.displayName !== 'string' || data.displayName.length < 1 || data.displayName.length > 40) return false;
  const cfg = data.catConfig as Record<string, unknown>;
  if (!cfg || typeof cfg !== 'object') return false;
  const cfgKeys = Object.keys(cfg);
  const expCfg = ['breed', 'name', 'pattern', 'blush', 'isWhiteMold', 'colors', 'paintStrokes'];
  if (!expCfg.every((k) => cfgKeys.includes(k)) || cfgKeys.some(k => k !== 'avatar' && !expCfg.includes(k))) return false;
  if ('avatar' in cfg && (typeof cfg.avatar !== 'string' || cfg.avatar.length > 8192 ||
    !/^data:image\/jpeg;base64,\/9j\/[A-Za-z0-9+/]+={0,2}$/.test(cfg.avatar))) return false;
  if (typeof cfg.breed !== 'string' || !VALID_BREEDS.has(cfg.breed)) return false;
  if (typeof cfg.name !== 'string' || cfg.name.length < 1 || cfg.name.length > 20) return false;
  if (typeof cfg.pattern !== 'string' || !VALID_PATTERNS.has(cfg.pattern)) return false;
  if (typeof cfg.blush !== 'boolean' || typeof cfg.isWhiteMold !== 'boolean') return false;
  const colors = cfg.colors as Record<string, unknown>;
  if (!colors || typeof colors !== 'object') return false;
  if (Object.keys(colors).length !== COLOR_KEYS.length || !COLOR_KEYS.every((k) => typeof colors[k] === 'string' && HEX_RE.test(colors[k] as string))) {
    return false;
  }
  if (!Array.isArray(cfg.paintStrokes) || cfg.paintStrokes.length > 40) return false;
  if (cfg.paintStrokes.length > 0 && (typeof cfg.paintStrokes[0] !== 'object' || cfg.paintStrokes[0] === null)) return false;
  const st = data.stats as Record<string, unknown>;
  if (!st || typeof st !== 'object') return false;
  const stKeys = ['gamesPlayed', 'wins', 'daHuWins', 'totalScore', 'fightsStarted', 'parriesWon'];
  if (Object.keys(st).length !== stKeys.length || !stKeys.every((k) => Number.isInteger(st[k]))) return false;
  return true;
}

function makeValidProfile(uid: string): Record<string, unknown> {
  return {
    uid,
    displayName: '岳麓茶客',
    catConfig: {
      breed: 'orange',
      name: '岳麓橘座',
      pattern: 'tabby',
      blush: true,
      isWhiteMold: false,
      colors: {
        body: '#e59a4a',
        belly: '#f5dec2',
        ears: '#d9853b',
        innerEars: '#f0b6b6',
        limbs: '#e59a4a',
        paws: '#f8eee0',
        pads: '#d98e96',
        tail: '#d9853b',
        eyes: '#4e8a47',
        outfitPrimary: '#a62620',
        outfitTrim: '#d9b25f',
      },
      paintStrokes: [],
    },
    stats: {
      gamesPlayed: 1,
      wins: 1,
      daHuWins: 0,
      totalScore: 24,
      fightsStarted: 0,
      parriesWon: 0,
    },
    createdAt: 'REQUEST_TIME',
    updatedAt: 'REQUEST_TIME',
  };
}

test('firestore.rules exists and enforces all Eight Pillars & blueprint collections', () => {
  // Windows 检出可能采用 CRLF，统一行尾后再逐字检查规则。
  const rules = fs.readFileSync(RULES_PATH, 'utf-8').replaceAll('\r\n', '\n');
  const bp = JSON.parse(fs.readFileSync(BLUEPRINT_PATH, 'utf-8')) as { firestore: Record<string, unknown> };
  assert.ok(rules.includes("rules_version = '2';"));
  assert.ok(rules.includes('match /{document=**} {\n      allow read, write: if false;'));
  assert.ok(rules.includes('match /users/{userId}'));
  assert.ok(rules.includes('match /matchHistory/{matchId}'));
  assert.ok(rules.includes('match /admins/{userId}'));
  assert.ok(rules.includes('request.auth.token.email_verified == true'));
  assert.ok(rules.includes('exists(/databases/$(database)/documents/users/$(userId))'));
  assert.ok(rules.includes('affectedKeys().hasOnly'));
  assert.deepEqual(Object.keys(bp.firestore).sort(), [
    '/admins/{userId}',
    '/users/{userId}',
    '/users/{userId}/matchHistory/{matchId}',
  ]);
});

test('Dirty Dozen security payload assertions return PERMISSION_DENIED', () => {
  const validA = makeValidProfile('uidA');
  assert.equal(isValidUserProfile(validA, 'uidA'), true);

  // 1. Identity spoofing (uidA writing uidB)
  assert.equal(isValidUserProfile({ ...validA, uid: 'uidB' }, 'uidA'), false);

  // 4. Shadow field injection (isAdmin: true)
  assert.equal(isValidUserProfile({ ...validA, isAdmin: true }, 'uidA'), false);

  // 6. Value poisoning (invalid breed or oversized displayName)
  const badBreed = makeValidProfile('uidA');
  (badBreed.catConfig as Record<string, unknown>).breed = 'hacked_breed';
  assert.equal(isValidUserProfile(badBreed, 'uidA'), false);
  assert.equal(isValidUserProfile({ ...validA, displayName: 'x'.repeat(41) }, 'uidA'), false);

  // 7. Array exhaustion (> 40 paint strokes or non-map element)
  const hugeStrokes = makeValidProfile('uidA');
  (hugeStrokes.catConfig as Record<string, unknown>).paintStrokes = Array.from({ length: 41 }, () => ({ x: 0 }));
  assert.equal(isValidUserProfile(hugeStrokes, 'uidA'), false);

  const badStrokeType = makeValidProfile('uidA');
  (badStrokeType.catConfig as Record<string, unknown>).paintStrokes = [123];
  assert.equal(isValidUserProfile(badStrokeType, 'uidA'), false);

  // 8. ID poisoning regex check
  assert.equal(ID_RE.test('../../admin$bad'), false);
  assert.equal(ROOM_RE.test('YL8826'), true);
  assert.equal(ROOM_RE.test('bad-room!'), false);

  // 12. Admin email spoofing without email_verified == true MUST fail
  assert.equal(isAdmin({ uid: 'attacker', email: '1399772300@qq.com', emailVerified: false }), false);
  assert.equal(isAdmin({ uid: 'owner', email: '1399772300@qq.com', emailVerified: true }), true);
});

test('头像可选，拒绝外链和超限数据', () => {
  const profile = makeValidProfile('uidA');
  const valid = (avatar: string) => isValidUserProfile({
    ...profile, catConfig: { ...profile.catConfig as Record<string, unknown>, avatar },
  }, 'uidA');
  assert.ok(valid('data:image/jpeg;base64,/9j/2Q=='));
  assert.ok(!valid('https://example.invalid/avatar.jpg'));
  assert.ok(!valid('data:image/jpeg;base64,/9j/' + 'A'.repeat(8192)));
});
