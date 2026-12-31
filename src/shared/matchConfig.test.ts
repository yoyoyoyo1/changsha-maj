import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_TOTAL_ROUNDS,
  VALID_TOTAL_ROUNDS,
  getSpectatorSeatPose,
  normalizeTotalRounds,
  normalizeWatchedSeat,
  shouldRevealSeatHand,
} from './matchConfig';

test('normalizeTotalRounds accepts valid round limits and falls back safely', () => {
  for (const valid of VALID_TOTAL_ROUNDS) {
    assert.equal(normalizeTotalRounds(valid), valid);
  }
  assert.equal(normalizeTotalRounds(3), DEFAULT_TOTAL_ROUNDS);
  assert.equal(normalizeTotalRounds(99), DEFAULT_TOTAL_ROUNDS);
  assert.equal(normalizeTotalRounds(undefined), DEFAULT_TOTAL_ROUNDS);
  assert.equal(normalizeTotalRounds('bad'), DEFAULT_TOTAL_ROUNDS);
});

test('normalizeWatchedSeat sanitizes seat indices into 0..3 with safe fallback to 0', () => {
  assert.equal(normalizeWatchedSeat(0), 0);
  assert.equal(normalizeWatchedSeat(3), 3);
  assert.equal(normalizeWatchedSeat(4), 0);
  assert.equal(normalizeWatchedSeat(-1), 0);
  assert.equal(normalizeWatchedSeat(undefined), 0);
});

test('shouldRevealSeatHand strictly limits spectator peek to the watched seat only', () => {
  // Playing phase: spectator with peek enabled ONLY sees their watched seat (seat 2)
  assert.equal(
    shouldRevealSeatHand({
      phase: 'playing',
      viewerRole: 'spectator',
      viewerSeat: 2,
      targetSeat: 2,
      spectatorCanPeek: true,
      isWatchAIOnly: false,
    }),
    true,
  );
  for (const hiddenSeat of [0, 1, 3]) {
    assert.equal(
      shouldRevealSeatHand({
        phase: 'playing',
        viewerRole: 'spectator',
        viewerSeat: 2,
        targetSeat: hiddenSeat,
        spectatorCanPeek: true,
        isWatchAIOnly: true,
      }),
      false,
    );
  }

  // Playing phase: spectator with peek disabled (and not watch-AI) sees NO hands
  assert.equal(
    shouldRevealSeatHand({
      phase: 'playing',
      viewerRole: 'spectator',
      viewerSeat: 2,
      targetSeat: 2,
      spectatorCanPeek: false,
      isWatchAIOnly: false,
    }),
    false,
  );

  // Playing phase: player ONLY sees own seat
  assert.equal(
    shouldRevealSeatHand({
      phase: 'playing',
      viewerRole: 'player',
      viewerSeat: 1,
      targetSeat: 1,
      spectatorCanPeek: false,
      isWatchAIOnly: false,
    }),
    true,
  );
  assert.equal(
    shouldRevealSeatHand({
      phase: 'playing',
      viewerRole: 'player',
      viewerSeat: 1,
      targetSeat: 0,
      spectatorCanPeek: true,
      isWatchAIOnly: false,
    }),
    false,
  );

  // Round end reveals all 4 seats to everyone
  for (let s = 0; s < 4; s++) {
    assert.equal(
      shouldRevealSeatHand({
        phase: 'round_end',
        viewerRole: 'spectator',
        viewerSeat: 0,
        targetSeat: s,
        spectatorCanPeek: false,
        isWatchAIOnly: false,
      }),
      true,
    );
    assert.equal(
      shouldRevealSeatHand({
        phase: 'round_end',
        viewerRole: 'player',
        viewerSeat: 0,
        targetSeat: s,
        spectatorCanPeek: false,
        isWatchAIOnly: false,
      }),
      true,
    );
  }
});

test('getSpectatorSeatPose places spectators on side-rear viewing stools outside the table', () => {
  for (let s = 0; s < 4; s++) {
    const pose = getSpectatorSeatPose(s, 0);
    const radialDist = Math.hypot(pose.x, pose.z);
    assert.ok(radialDist > 2.4, `seat ${s} spectator should be behind table, got ${radialDist}`);
    assert.ok(pose.y > 0.5 && pose.y < 0.7, `seat ${s} spectator should sit at stool height`);
  }
  const slot0 = getSpectatorSeatPose(0, 0);
  const slot1 = getSpectatorSeatPose(0, 1);
  assert.notEqual(slot0.x, slot1.x, 'multiple spectators behind same seat should occupy distinct slots');
});

test('shouldRevealSeatHand reveals opponent hands ONLY in single-player practice when revealOpponentHands is enabled', () => {
  // Single-player + revealOpponentHands: player sees all 4 seats
  for (let s = 0; s < 4; s++) {
    assert.equal(
      shouldRevealSeatHand({
        phase: 'playing',
        viewerRole: 'player',
        viewerSeat: 0,
        targetSeat: s,
        spectatorCanPeek: false,
        isWatchAIOnly: false,
        isSinglePlayer: true,
        revealOpponentHands: true,
      }),
      true,
    );
  }
  // Single-player + revealOpponentHands=false: only own seat
  assert.equal(
    shouldRevealSeatHand({
      phase: 'playing',
      viewerRole: 'player',
      viewerSeat: 0,
      targetSeat: 2,
      spectatorCanPeek: false,
      isWatchAIOnly: false,
      isSinglePlayer: true,
      revealOpponentHands: false,
    }),
    false,
  );
  // Multiplayer: NEVER reveals opponent seats even if revealOpponentHands is true
  for (const oppSeat of [1, 2, 3]) {
    assert.equal(
      shouldRevealSeatHand({
        phase: 'playing',
        viewerRole: 'player',
        viewerSeat: 0,
        targetSeat: oppSeat,
        spectatorCanPeek: true,
        isWatchAIOnly: false,
        isSinglePlayer: false,
        revealOpponentHands: true,
      }),
      false,
    );
  }
});
