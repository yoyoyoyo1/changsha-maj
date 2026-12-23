import { createShuffledDeck } from '../shared/mahjongRules.ts';
import type { Rng, RogueTile, RunState } from './types.ts';

/** 为原版的 108 张牌分配稳定编号，同种牌也能单独选中。 */
export function makeDeck(rng: Rng): RogueTile[] {
  return createShuffledDeck(rng).map((code, id) => ({ id, code }));
}

/** 洗匀母牌库的副本，单人发牌不需要四家开门和庄家跳抓。 */
export function dealHand(run: RunState, rng: Rng): void {
  const deck = run.masterDeck.map(tile => ({ ...tile, isLocked: run.lockedIds.includes(tile.id) }));
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }

  run.hand = deck.splice(0, 13).sort((a, b) => a.code - b.code);
  run.pile = deck;
  run.discards = [];
  run.melds = [];
  run.phase = 'draw';
  run.bluffUsed = false;
}
