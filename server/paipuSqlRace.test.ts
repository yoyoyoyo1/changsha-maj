import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { eq } from 'drizzle-orm';
import { TeahouseStore } from './store.ts';
import { getDb, isSqlConfigured } from '../src/db/index.ts';
import { paipuRecords, sessions, users } from '../src/db/schema.ts';
import { createDefaultCatConfig } from '../src/shared/catBreeds.ts';
import type { PaipuAIReview, PaipuRecord } from '../src/shared/types.ts';

function buildSamplePaipu(userId: string, id: string): PaipuRecord {
  const cat = createDefaultCatConfig('orange', '复盘测试猫');
  return {
    id,
    userId,
    playedAt: new Date().toISOString(),
    roomCode: 'TEST',
    isSinglePlayer: true,
    roundNumber: 1,
    totalRounds: 4,
    mySeat: 0,
    dealerSeat: 0,
    settings: {
      birdCount: 2,
      kamoMode: true,
    },
    winSource: 'self',
    winnerSeats: [0],
    loserSeat: null,
    fanNames: ['平胡'],
    myScoreDelta: 8,
    myFinalScore: 108,
    myOutcome: 'win',
    scoreDeltas: [8, -2, -3, -3],
    openingHands: [[], [], [], []],
    playerSnapshots: [0, 1, 2, 3].map((seatIndex) => ({
      seatIndex,
      username: seatIndex === 0 ? '复盘测试猫' : `AI${seatIndex}`,
      catConfig: cat,
      isDealer: seatIndex === 0,
      finalScore: seatIndex === 0 ? 108 : 98,
      scoreDelta: seatIndex === 0 ? 8 : -2,
      concealedHand: [],
      melds: [],
      finalDrawnTile: seatIndex === 0 ? 11 : null,
      winningTile: seatIndex === 0 ? 11 : null,
      roleTag: seatIndex === 0 ? 'self_draw' : 'none',
      fanNames: seatIndex === 0 ? ['平胡'] : [],
      basePoints: seatIndex === 0 ? 2 : 0,
    })),
    birds: [],
    gangRevealSeat: null,
    qishouRecords: [],
    actions: [],
  };
}

function buildSampleReview(): PaipuAIReview {
  const top1 = {
    id: 1,
    actionType: 'discard' as const,
    label: '打 一条',
    tile: 21,
    prob: 0.68,
    logit: 2.1,
  };
  return {
    modelName: 'v3-gen3.5-ppo',
    totalDecisions: 12,
    top1Matches: 9,
    top3Matches: 11,
    agreementRate: 0.75,
    top3Rate: 11 / 12,
    blunderCount: 1,
    inaccuracyCount: 2,
    goodCount: 9,
    decisions: [
      {
        step: 3,
        turnPhase: 'discard',
        wallRemaining: 42,
        playerActionId: 9,
        playerActionLabel: '打 九万',
        playerTile: 9,
        playerProb: 0.14,
        top1,
        candidates: [
          top1,
          {
            id: 9,
            actionType: 'discard',
            label: '打 九万',
            tile: 9,
            prob: 0.14,
            logit: 0.5,
          },
        ],
        expectedValue: 0.15,
        valueDelta: -0.22,
        logitGap: 1.6,
        rating: 'blunder',
      },
    ],
  };
}

test('local store persists aiReview when updatePaipuAIReview follows savePaipuRecord immediately', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'paipu-race-local-'));
  try {
    const store = new TeahouseStore(path.join(tmpDir, 'store.json'));
    const demo = store.createQuickDemoUser();
    const recordId = `paipu_local_${crypto.randomBytes(4).toString('hex')}`;
    const record = buildSamplePaipu(demo.user.id, recordId);
    const review = buildSampleReview();

    store.savePaipuRecord(record);
    store.updatePaipuAIReview(demo.user.id, recordId, review);

    const list = await store.getUserPaipuListAsync(demo.user.id);
    assert.equal(list.length, 1);
    assert.equal(list[0].id, recordId);
    assert.equal(list[0].aiReview?.agreementRate, 0.75);
    assert.equal(list[0].aiReview?.modelName, 'v3-gen3.5-ppo');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test(
  'Cloud SQL store serializes savePaipuRecord and immediate updatePaipuAIReview without dropping aiReview',
  { skip: !isSqlConfigured() },
  async () => {
    const store = new TeahouseStore();
    const demo = await store.createQuickDemoUserAsync();
    const userId = demo.user.id;
    const recordId = `paipu_sql_${crypto.randomBytes(6).toString('hex')}`;
    const record = buildSamplePaipu(userId, recordId);
    const review = buildSampleReview();

    try {
      // Simulate the exact race: fire-and-forget savePaipuRecord immediately followed by updatePaipuAIReview on the same tick.
      store.savePaipuRecord(record);
      store.updatePaipuAIReview(userId, recordId, review);

      // Immediately read via getUserPaipuListAsync (which must drain the per-user write queue first).
      const list = await store.getUserPaipuListAsync(userId);
      const found = list.find((r) => r.id === recordId);
      assert.ok(found, 'saved paipu record should be returned by Cloud SQL');
      assert.ok(found.aiReview, 'aiReview must not be dropped by concurrent INSERT/UPDATE race');
      assert.equal(found.aiReview.agreementRate, 0.75);
      assert.equal(found.aiReview.modelName, 'v3-gen3.5-ppo');
      assert.equal(found.aiReview.decisions.length, 1);
    } finally {
      // Clean up temporary test rows so dev Cloud SQL stays clean.
      const db = getDb();
      await db.delete(paipuRecords).where(eq(paipuRecords.userId, userId));
      await db.delete(sessions).where(eq(sessions.userId, userId));
      await db.delete(users).where(eq(users.id, userId));
    }
  },
);
