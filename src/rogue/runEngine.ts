import { evaluateQishouHu, tileLabel } from '../shared/mahjongRules.ts';
import { BOSSES, RULES, TARGETS } from './config.ts';
import { dealHand, makeDeck } from './deck.ts';
import { analyzeHand, gangOptions } from './huAdapter.ts';
import { useItem } from './consumables.ts';
import { previewChance, tryBluff } from './bluff.ts';
import { runHooks } from './relics.ts';
import { openShop, trade } from './shop.ts';
import { beginBird, hitBird } from './bird.ts';
import type { Action, Rng, RunState, Stage } from './types.ts';

/** 全新挑战，仅在新开一轮时生成母牌库。 */
export function newRun(rng: Rng = Math.random): RunState {
  const run: RunState = {
    stage: 1, currentScore: 0, targetScore: TARGETS[0], drawsLeft: RULES.draws,
    gold: RULES.initialGold, masterDeck: makeDeck(rng), relics: [], consumables: ['marker', 'wild', 'envelope'],
    bird: null, bluffUsed: false, lockedIds: [],
    offers: [], stock: [], freeDeletes: 0, giftPending: false, redeals: 0, protectedOnce: false,
    upcomingBoss: null, boss: null, phase: 'draw', hand: [], pile: [], discards: [],
    melds: [], message: '', reward: 0,
  };
  startStage(run, 1, rng);
  return run;
}

/** 换关保留金币、母牌库和物品。 */
function startStage(run: RunState, stage: Stage, rng: Rng) {
  run.stage = stage;
  run.currentScore = 0;
  run.reward = 0;
  run.lockedIds = [];
  run.redeals = 0;
  run.protectedOnce = false;
  run.freeDeletes = 0;
  run.giftPending = false;
  run.offers = [];
  run.stock = [];
  run.boss = BOSSES[stage] ?? null;
  run.targetScore = Math.round(TARGETS[stage - 1] * (run.boss?.targetRate ?? 1));
  run.drawsLeft = run.boss?.draws ?? RULES.draws;
  run.upcomingBoss = BOSSES[(stage + 1) as Stage] ?? null;
  openHand(run, rng, '');
}

/** 先核对达标，再判断摸牌耗尽，最后一摸仍可以通关。 */
function finishStage(run: RunState, rng: Rng): boolean {
  if (run.currentScore >= run.targetScore) {
    run.reward = run.drawsLeft * RULES.drawGold;
    run.gold += run.reward;
    run.phase = run.stage === 6 ? 'won' : 'shop';
    if (run.phase === 'shop') openShop(run, rng);
    return true;
  }
  if (!run.drawsLeft) {
    run.phase = 'lost';
    return true;
  }
  return false;
}

/** 首发和胡后重发走同一条路径，保留本关摸牌次数。 */
function openHand(run: RunState, rng: Rng, notice: string) {
  let totalBonus = 0;
  const initialRepeats = run.redeals;
  // 同一次发牌即使中多个起手胡也只触发一次洗牌，跨手共用本关额度。
  for (let i = 0; i <= RULES.maxRedeals; i++) {
    dealHand(run, rng);
    const names = evaluateQishouHu(run.hand.map(t => t.code));
    const bonus = names.length * RULES.opening;
    run.currentScore += bonus;
    totalBonus += bonus;
    const repeats = run.redeals - initialRepeats;
    const opening = repeats ? '洗牌机重发 ' + repeats + ' 次' : names.join('、');
    run.message = [notice, totalBonus ? opening + ' +' + totalBonus : ''].filter(Boolean).join(' · ');
    if (finishStage(run, rng)) return;
    const deal = runHooks('onDeal', { run, names, repeat: false });
    if (!deal.repeat) return;
  }
}

/** 从牌墙取一张，补张不占常规摸牌次数。 */
function drawTile(run: RunState, replacement: boolean) {
  if (run.hand.length + run.melds.length * 3 !== 13 || !run.pile.length) return;
  if (!replacement) run.drawsLeft--;
  // 马克笔可能使下一张成为第五张同牌，这时保留它并从墙尾找下一张可用牌。
  let index = run.pile.length - 1;
  for (; index >= 0; index--) {
    const code = run.pile[index].code;
    if (!run.melds.some(m => m.tiles[0] === code) && run.hand.filter(h => h.code === code).length < 4) break;
  }
  if (index < 0) {
    run.phase = 'lost';
    run.message = '牌墙已无可摸的牌';
    return;
  }
  const [tile] = run.pile.splice(index, 1);
  run.hand.push(tile);
  run.phase = 'play';
  run.bluffUsed = false;
  run.message = (replacement ? '暗杠补张 · ' : '摸到 ') + tileLabel(tile.code);
  runHooks('onDraw', { run, tile, replacement });
}

/** 单人动作统一校验，拒绝重复摸牌、重复结算和跨阶段操作。 */
export function act(state: RunState, action: Action, rng: Rng = Math.random): RunState {
  const run = structuredClone(state);
  if (run.phase === 'bird' && run.bird) {
    const bird = run.bird;
    if (action.type === 'hit' && !bird.end) {
      hitBird(run, rng);
      return run;
    }
    if (action.type !== 'stand') return state;

    const score = Math.round(bird.base * bird.multiplier);
    run.currentScore += score;
    run.message = (bird.end === 'mine' ? '踩雷' : bird.label) + ' · +' + score + ' 分';
    run.bird = null;
    if (!finishStage(run, rng)) openHand(run, rng, run.message);
    return run;
  }
  if (action.type === 'item') {
    return useItem(run, action.slot, action.id, action.change) ? run : state;
  }
  if (action.type === 'next' && run.phase === 'shop' && run.stage < 6) {
    startStage(run, (run.stage + 1) as Stage, rng);
    return run;
  }
  if (run.phase === 'shop') return trade(run, action) ? run : state;
  if (action.type === 'draw' && run.phase === 'draw' && run.drawsLeft > 0) {
    drawTile(run, false);
    return run;
  }
  if (run.phase !== 'play' || run.hand.length + run.melds.length * 3 !== 14) return state;

  if (action.type === 'hu' || action.type === 'bluff') {
    const { hu, shanten, wilds } = analyzeHand(run);
    if (action.type === 'hu') {
      if (!hu.canHu) return state;
      beginBird(run, hu.fanNames.join('、'), RULES.base * hu.multiplier, hu.isDaHu ? 'big' : 'small', rng);
    } else {
      if (run.bluffUsed) return state;
      if (tryBluff(run, previewChance(run, shanten, wilds), rng)) beginBird(run, run.message, RULES.big, 'bluff', rng);
      else if (!run.hand.some(t => !t.isLocked)) {
        run.phase = 'lost';
        run.message += ' · 已无可打手牌';
      }
    }
    return run;
  }

  if (action.type !== 'discard' && action.type !== 'gang') return state;
  const tile = run.hand.find(t => t.id === action.id);
  if (!tile || tile.isLocked) return state;
  if (action.type === 'gang') {
    if (!gangOptions(run).includes(tile.code)) return state;
    run.melds.push({ type: 'an_gang', tiles: Array(4).fill(tile.code) });
    run.hand = run.hand.filter(t => t.code !== tile.code);
    drawTile(run, true);
    return run;
  }

  run.discards.push(tile);
  run.hand = run.hand.filter(t => t.id !== tile.id).sort((a, b) => a.code - b.code);
  run.phase = 'draw';
  run.message = '打出 ' + tileLabel(tile.code);
  runHooks('onDiscard', { run, tile });
  finishStage(run, rng);
  return run;
}
