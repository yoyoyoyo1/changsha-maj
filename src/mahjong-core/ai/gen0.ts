import { countTiles, is258, sortTiles } from '../../shared/mahjongRules.ts';
import { evaluateTileDanger, getCatAIProfile, type AIObservation } from '../../shared/mahjongAI.ts';
import type { CatBreedId, Meld } from '../../shared/types.ts';
import { ACTION_ID, type RuleAdapter } from '../engine/RuleAdapter.ts';
import { countEffective, FastHand, type Efficiency } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

type View = ReturnType<RuleAdapter['getPublicState']>;
const breeds: CatBreedId[] = ['orange', 'ragdoll', 'siamese', 'american_shorthair', 'sphynx', 'maine_coon'];

/** 已知实体牌只计一次。本家手牌含新摸牌，副露和已被吃碰的牌不能再扣一遍。 */
export function knownTiles(view: View): number[] {
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  for (const p of view.players) {
    for (const tile of p.discards) counts[tile]++;
    for (const tile of p.gangRevealTiles) counts[tile]++;
    for (const meld of p.melds) for (const tile of meld.tiles) counts[tile]++;
  }
  return counts;
}

/** 一向听的二阶好形率。每个有效摸牌再试所有打张，按能否听到两种且至少六张加权。 */
function goodShapeRate(fast: FastHand, counts: number[], known: number[], mask: number): number {
  let total = 0, good = 0;
  while (mask) {
    const tile = 31 - Math.clz32(mask);
    mask ^= 1 << tile;
    const remaining = 4 - known[tile];
    if (!remaining) continue;
    total += remaining;
    counts[tile]++;
    known[tile]++;
    for (let t = 0; t < 27; t++) {
      if (!counts[t] || t === tile) continue;
      counts[t]--;
      const next = fast.evaluate(counts);
      counts[t]++;
      if (next.shanten !== 0) continue;
      const waits = countEffective(next.mask, known);
      if (waits.types >= 2 && waits.total >= 6) {
        good += remaining;
        break;
      }
    }
    known[tile]--;
    counts[tile]--;
  }
  return total ? good / total : 0;
}

/** 评估 3g+2 手牌在给定副露下打出最优一张后的向听、进张、大胡与放炮风险。 */
function bestPostMeldEval(
  fast: FastHand,
  counts: number[],
  known: number[],
  obs: AIObservation,
  profile: ReturnType<typeof getCatAIProfile>,
  isQuanQiuRen: boolean,
): { shanten: number; eff: number; big: number; isDaHuTing: boolean; danger: number } {
  let bestKey = -Infinity;
  let best = { shanten: 8, eff: 0, big: 8, isDaHuTing: false, danger: 0 };
  for (let t = 0; t < 27; t++) {
    if (!counts[t]) continue;
    counts[t]--;
    const ev = fast.evaluate(counts);
    counts[t]++;
    const eff = countEffective(ev.mask, known).total;
    const isDaHuTing = ev.shanten === 0 && (isQuanQiuRen || ev.big === 0);
    const danger = evaluateTileDanger(t, obs, known, EMPTY, ev.shanten, profile);
    const key =
      -ev.shanten * 1000 +
      eff * 24 +
      (isDaHuTing ? (obs.kamoMode ? 220 : 140) : Math.max(0, 4 - ev.big) * 24) -
      danger * 1.4 -
      (eff === 0 ? 500 : 0);
    if (key > bestKey) {
      bestKey = key;
      best = {
        shanten: ev.shanten,
        eff,
        big: isQuanQiuRen ? Math.min(ev.big, ev.shanten) : ev.big,
        isDaHuTing,
        danger,
      };
    }
  }
  return best;
}

/** 统计手牌中全部对子在未知牌中剩余的可碰/可杠张数，并换算破七对去碰的动态概率（剩得越多越敢碰，平衡牌效与开骰收益）。 */
function qiDuiDynamicDecision(
  counts: number[],
  known: number[],
  style: number,
  wallRemaining: number,
  seatIndex: number,
  tile: number,
): { remPengTiles: number; keepQiDui: boolean } {
  let remPengTiles = 0;
  for (let t = 0; t < 27; t++) {
    if (counts[t] >= 2) remPengTiles += Math.max(0, 4 - known[t]);
  }
  // 剩余可碰牌 0..10+ 张 -> 放开碰/杠概率从 10% 线性升至 75%（对应保七对概率 90% -> 25%）
  const breakPct = Math.max(10, Math.min(75, Math.round(5 + remPengTiles * 7.5)));
  const roll100 = (style * 19 + wallRemaining * 17 + seatIndex * 11 + tile * 7) % 100;
  return { remPengTiles, keepQiDui: roll100 >= breakPct };
}

/** 判断开骰锁听是否划算：将将胡听牌时杠 258 开骰给予最高激励（搏杠开+将将胡双大胡），普通牌型按听口与风格择优。 */
function shouldOpenKaiShai(
  table: SuitTable,
  afterCounts: number[],
  nextMelds: Meld[],
  known: number[],
  kamoMode: boolean,
  opponents: View['players'],
  gangEagerness: number,
  gangTile: number,
): { open: boolean; isJiangJiangKaiShai: boolean } {
  const ev = new FastHand(table, nextMelds).evaluate(afterCounts);
  if (ev.shanten !== 0) return { open: false, isJiangJiangKaiShai: false };
  const waits = countEffective(ev.mask, known).total;
  const isJiangJiangKaiShai = is258(gangTile) && ev.jiangJiang === 0;
  if (isJiangJiangKaiShai && waits >= 1) {
    // 将将胡全 258 听牌时杠 258 开骰：翻任意 2/5/8 即杠上开花+将将胡双大胡，果断开骰
    return { open: true, isJiangJiangKaiShai: true };
  }
  const isDaHu = ev.big === 0 || nextMelds.length === 4;
  if (isDaHu && waits >= 2) return { open: true, isJiangJiangKaiShai: false };
  const hasLockedOpp = opponents.some(p => p.isKaiShaiLocked || p.melds.length >= 3);
  const baseMin = kamoMode ? 4 : 3;
  const styleOffset = gangEagerness >= 1.06 ? -1 : gangEagerness <= 0.94 ? 1 : 0;
  const threshold = Math.max(2, baseMin + styleOffset + (hasLockedOpp ? 1 : 0));
  return { open: waits >= threshold, isJiangJiangKaiShai: false };
}

/** 规则专家使用公开视角与固定编号。覆盖全求人、听牌吃碰升级、海底防守、开骰择优与残局弃和。 */
export function chooseGen0(view: View, table: SuitTable, style = 0): number {
  const { legalActions: actions, legalActionIds: ids, legal_action_mask: legal } = view;
  if (!actions.length) throw new Error('当前座位没有行动权');
  if (actions.length === 1) return ids[0];
  const me = view.players[view.seatIndex];
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const fast = new FastHand(table, me.melds);
  const profile = getCatAIProfile(breeds[style % breeds.length]);
  const known = knownTiles(view);
  const opponents = view.players.filter(p => p.seatIndex !== view.seatIndex);

  if (legal[ACTION_ID.hu]) {
    // 将将胡高阶搏双大胡：全牌皆 258 且余墙/258听口充裕时，允许杠 258 开骰搏「杠上开花+将将胡」
    const allHand258 = me.melds.every(m => m.tiles.every(is258)) && counts.every((n, t) => n === 0 || is258(t));
    if (allHand258 && view.wallRemaining >= 10) {
      let rem258 = 0;
      for (let t = 1; t < 27; t += 3) rem258 += Math.max(0, 4 - known[t]);
      if (rem258 >= 10) {
        // 1) 响应阶段：全 258 听牌遇他家打 258 且可明杠开骰，直接明杠 258 开骰搏双大胡
        if (view.myReaction?.canKaiShai && is258(view.myReaction.discardedTile)) {
          return ACTION_ID.kai_shai + view.myReaction.discardedTile;
        }
        // 2) 自摸阶段：先选 pass 解锁暗杠/加杠 258 开骰（暗杠无抢杠风险；加杠避开锁听对手）
        if (view.turnPhase === 'discard' && legal[ACTION_ID.pass] && !me.isKaiShaiLocked && view.wallRemaining > 1) {
          const hasAnGang258 = counts.some((n, t) => n === 4 && is258(t));
          const hasSafeBuGang258 =
            !opponents.some(p => p.isKaiShaiLocked) &&
            me.melds.some(m => m.type === 'peng' && is258(m.tiles[0]) && counts[m.tiles[0]] >= 1);
          if (hasAnGang258 || hasSafeBuGang258) {
            return ACTION_ID.pass;
          }
        }
      }
    }
    return ACTION_ID.hu;
  }
  if (legal[ACTION_ID.qishou_hu]) return ACTION_ID.qishou_hu;
  for (let i = 0; i < actions.length; i++) if (actions[i].type === 'midway_sixi') return ids[i];

  // 海底：绝张监听直接过（绝无自摸可能）；仅剩 1 张小胡遇高危对手按防守风格弹性决策，保留探索空间
  if (legal[ACTION_ID.haidi]) {
    if (!legal[ACTION_ID.pass]) return ACTION_ID.haidi;
    const ev = fast.evaluate(counts);
    const waits = countEffective(ev.mask, known).total;
    const isDaHu = ev.big === 0 || me.melds.length === 4;
    const highDangerOpp = opponents.some(p => p.isKaiShaiLocked || p.melds.length >= 3);
    if (waits === 0) return ACTION_ID.pass;
    if (waits === 1 && !isDaHu && highDangerOpp && profile.defenseWeight >= 1.05) return ACTION_ID.pass;
    return ACTION_ID.haidi;
  }

  const obs: AIObservation = {
    seatIndex: view.seatIndex, hand: view.hand, drawnTile: view.drawnTile, discards: me.discards, melds: me.melds,
    opponents, wallRemaining: view.wallRemaining, kamoMode: view.settings.kamoMode,
  };

  if (view.myReaction) {
    const before = fast.evaluate(counts);
    const beforeEff = countEffective(before.mask, known).total;
    const beforeIsDaHu = before.shanten === 0 && (before.big === 0 || me.melds.length === 4);
    const tile = view.myReaction.discardedTile;
    const nearQiDui = !me.melds.length && before.qiDui <= 1;
    // 动态保七对：按手牌各对子在未知牌中的剩余可碰张数决定概率（剩得越多越敢碰，兼顾碰碰胡牌效与开骰收益）
    const qdDyn = qiDuiDynamicDecision(counts, known, style, view.wallRemaining, view.seatIndex, tile);
    const keepQiDuiRoll = qdDyn.keepQiDui;
    const nearJiangJiang = before.jiangJiang <= 2 && me.melds.every(m => m.tiles.every(is258));

    if (view.myReaction.canKaiShai) {
      const nextMelds: Meld[] = [...me.melds, { type: 'ming_gang', tiles: [tile, tile, tile, tile] }];
      counts[tile] -= 3;
      const ks = shouldOpenKaiShai(
        table, counts, nextMelds, known, view.settings.kamoMode, opponents, profile.gangEagerness, tile,
      );
      counts[tile] += 3;
      if (ks.open) return ACTION_ID.kai_shai + tile;
    }

    let best = 0, pick: number = ACTION_ID.pass;
    for (let i = 0; i < actions.length; i++) {
      const action = actions[i];
      if (action.type !== 'peng' && action.type !== 'chi' && action.type !== 'gang') continue;
      const gang = action.type === 'gang';
      const used = action.type === 'chi' ? action.chiPair : gang ? [tile, tile, tile] : [tile, tile];
      const meldTiles = sortTiles([...used, tile]);
      const meld: Meld = {
        type: action.type === 'gang' ? 'ming_gang' : action.type,
        tiles: meldTiles,
      };
      const nextMelds = [...me.melds, meld];
      const isQuanQiuRen = nextMelds.length === 4;
      const keepsAll258 = meldTiles.every(is258);
      for (const t of used) counts[t]--;
      let gain: number;
      if (gang) {
        const next = new FastHand(table, nextMelds).evaluate(counts);
        const qiDuiSoftPenalty = nearQiDui ? (keepQiDuiRoll ? 220 : 25) * profile.bigHuWeight : 0;
        const allMelds258 = me.melds.every(m => m.tiles.every(is258));
        const jjBonus = allMelds258 && keepsAll258 && before.jiangJiang <= 5
          ? (before.jiangJiang <= 3 ? 95 : 65) * profile.bigHuWeight
          : 0;
        const jjBreakPenalty = nearJiangJiang && !keepsAll258 ? 60 * profile.bigHuWeight : 0;
        gain = 100 * (before.shanten - next.shanten) +
          14 * (Math.min(4, before.big) - Math.min(4, next.big)) * profile.bigHuWeight +
          (isQuanQiuRen && next.shanten === 0 ? 90 : 12) +
          jjBonus - qiDuiSoftPenalty - jjBreakPenalty;
      } else {
        const nextObs: AIObservation = { ...obs, melds: nextMelds };
        const post = bestPostMeldEval(new FastHand(table, nextMelds), counts, known, nextObs, profile, isQuanQiuRen);
        const shantenGain = 100 * (before.shanten - post.shanten);
        const effDelta = Math.max(-24, Math.min(36, (post.eff - beforeEff) * 1.8));
        const bigAdvance = 12 * (Math.min(4, before.big) - Math.min(4, post.big)) * profile.bigHuWeight;
        // 按剩余可碰牌数动态保七对：放开且可碰余张充裕时抵消七对单向听差，真正转为碰碰胡/开骰路线
        const qiDuiSoftPenalty = nearQiDui ? (keepQiDuiRoll ? 240 : 0) * profile.bigHuWeight : 0;
        const qiDuiPengSynergy =
          nearQiDui && !keepQiDuiRoll && action.type === 'peng' && post.shanten <= 2
            ? 125 + Math.max(0, qdDyn.remPengTiles - 3) * 14
            : 0;
        const allMelds258 = me.melds.every(m => m.tiles.every(is258));
        const jjBonus =
          action.type === 'peng' && keepsAll258 && allMelds258 && before.jiangJiang <= 5
            ? (before.jiangJiang <= 2 ? 135 : before.jiangJiang <= 3 ? 105 : before.jiangJiang <= 4 ? 80 : 58) *
              profile.bigHuWeight
            : 0;
        const jjBreakPenalty = nearJiangJiang && !keepsAll258 ? 65 * profile.bigHuWeight : 0;

        // 允许 3 副露听牌吃/碰转全求人（大胡 + 免 258 + 可抓三家炮），以及听烂口时吃/碰改善听口或升大胡
        let upgradeBonus = 0;
        if (isQuanQiuRen && post.shanten === 0 && post.eff >= 1) {
          upgradeBonus = (view.settings.kamoMode && !beforeIsDaHu ? 155 : 105) + post.eff * 16;
        } else if (before.shanten === 0 && post.shanten === 0) {
          if (post.isDaHuTing && !beforeIsDaHu) {
            upgradeBonus = view.settings.kamoMode ? 125 : 85;
          } else if (beforeEff <= 2 && post.eff >= beforeEff + 3) {
            upgradeBonus = 28 + (post.eff - beforeEff) * 6;
          }
        }
        // 避免降向听却把好型吃成极窄残废牌
        const shapePenalty = post.shanten > 0 && beforeEff >= 14 && post.eff <= 5 ? 32 : 0;
        const dangerPenalty = Math.min(120, post.danger * (view.wallRemaining <= 14 ? 1.5 : 0.7));
        gain =
          shantenGain +
          effDelta +
          bigAdvance +
          upgradeBonus +
          jjBonus +
          qiDuiPengSynergy -
          qiDuiSoftPenalty -
          jjBreakPenalty -
          shapePenalty -
          dangerPenalty -
          12 +
          6 * profile.meldEagerness;
      }
      for (const t of used) counts[t]++;
      if (gain > best) {
        best = gain;
        pick = ids[i];
      }
    }
    return pick;
  }

  // 杠后仍听可按听口质量择优开骰，普通暗杠防拆七对与顺子，加杠忌锁听对手抢杠。
  let bestScore = -Infinity, secondScore = -Infinity;
  let best = -1, second = -1;
  const options: Efficiency[] = [];
  let minShanten = 99;
  for (let i = 0; i < actions.length; i++) {
    const action = actions[i];
    if (action.type !== 'discard') continue;
    counts[action.tile]--;
    const ev = fast.evaluate(counts);
    counts[action.tile]++;
    options[i] = ev;
    if (ev.shanten < minShanten) minShanten = ev.shanten;
  }

  // 优先检查所有合法开骰动作，且最高优先级选「将将胡杠 258 开骰」
  let fallbackKaiShaiId = -1;
  for (let i = 0; i < actions.length; i++) {
    const action = actions[i];
    if (action.type !== 'kai_shai') continue;
    const tile = action.tile;
    const isAn = counts[tile] >= 4;
    const nextMelds: Meld[] = isAn
      ? [...me.melds, { type: 'an_gang', tiles: [tile, tile, tile, tile] }]
      : me.melds.map((m) => (m.type === 'peng' && m.tiles[0] === tile ? { ...m, type: 'bu_gang' as const, tiles: [tile, tile, tile, tile] } : m));
    const rem = isAn ? 4 : 1;
    counts[tile] -= rem;
    const ks = shouldOpenKaiShai(
      table, counts, nextMelds, known, view.settings.kamoMode, opponents, profile.gangEagerness, tile,
    );
    counts[tile] += rem;
    if (ks.open) {
      if (ks.isJiangJiangKaiShai) return ids[i];
      if (fallbackKaiShaiId < 0) fallbackKaiShaiId = ids[i];
    }
  }
  if (fallbackKaiShaiId >= 0) return fallbackKaiShaiId;

  for (let i = 0; i < actions.length; i++) {
    const action = actions[i];
    if (action.type === 'kai_shai') continue;
    if (action.type === 'an_gang' || action.type === 'bu_gang') {
      if (action.type === 'bu_gang') {
        const lockedCount = opponents.filter(p => p.isKaiShaiLocked).length;
        if (lockedCount === 0 && (profile.gangEagerness >= 1.0 || view.wallRemaining > 10)) return ids[i];
      } else {
        const tile = action.tile;
        const before = fast.evaluate(counts);
        counts[tile] -= 4;
        const after = new FastHand(table, [...me.melds, { type: 'an_gang', tiles: Array(4).fill(tile) }]).evaluate(counts);
        counts[tile] += 4;
        // 按剩余可碰/杠张数动态保七对：余张少时高概率保豪华七对，余张多时更愿暗杠搏开骰收益
        const qdAnDyn = qiDuiDynamicDecision(counts, known, style, view.wallRemaining, view.seatIndex, tile);
        const breaksReadyQiDui = !me.melds.length && before.qiDui <= 1 && after.big > before.qiDui && qdAnDyn.keepQiDui;
        if (!breaksReadyQiDui && after.shanten <= before.shanten) return ids[i];
      }
      continue;
    }
    if (action.type !== 'discard') continue;
    const tile = action.tile;
    const next = options[i];
    const useful = countEffective(next.mask, known);
    const isQuanQiuRen = me.melds.length === 4 && next.shanten === 0;
    const big = isQuanQiuRen ? useful.total : (next.big === next.shanten ? countEffective(next.bigMask, known).total : 0);
    const danger = evaluateTileDanger(tile, obs, known, EMPTY, next.shanten, profile);

    // 残局遇到高危对手（锁听 / 3副露全求人 / 后期2副露）且自身未听牌时，真正允许弃和打安全现物
    const highDangerOpp = opponents.some(
      p => p.isKaiShaiLocked || p.melds.length >= 3 || (view.wallRemaining <= 16 && p.melds.length >= 2),
    );
    const fullBailout = highDangerOpp && view.wallRemaining <= 16 && minShanten >= 2;
    const softBailout = !fullBailout && highDangerOpp && view.wallRemaining <= 9 && minShanten >= 1;
    const shantenPenalty = fullBailout ? 240 : softBailout ? 540 : 1200;
    const dangerWeight = fullBailout ? 7.5 : softBailout ? 4.2 : 1.0;

    // 鼓励多做将将胡：当副露全 258 且手牌已近将将胡（<= 5 向听，即已有 8+ 张 258）时主动甩杂牌留 258
    const allMelds258 = me.melds.every(m => m.tiles.every(is258));
    const jjProgressBonus = allMelds258 && next.jiangJiang <= 5 ? (6 - next.jiangJiang) * 38 : 0;
    const value =
      (Math.max(0, 4 - (isQuanQiuRen ? 0 : next.big)) * 32 +
        big * (view.settings.kamoMode ? 24 : 14) +
        jjProgressBonus +
        (isQuanQiuRen && useful.total > 0 ? (view.settings.kamoMode ? 180 : 110) : 0)) *
      profile.bigHuWeight;
    const speed = (useful.total * 20 + useful.types * 6) * profile.speedWeight;
    const deadPenalty = fullBailout || softBailout ? 0 : (!useful.total ? 1300 : 0);
    const score =
      -next.shanten * shantenPenalty +
      speed +
      value -
      danger * dangerWeight -
      (is258(tile) ? 1 : 0) +
      (tile % 9 === 0 || tile % 9 === 8 ? 2 : 0) -
      deadPenalty;
    if (score > bestScore) {
      second = best;
      secondScore = bestScore;
      best = i;
      bestScore = score;
    } else if (score > secondScore) {
      second = i;
      secondScore = score;
    }
  }
  if (best < 0) throw new Error('未找到可用打张');

  // 二阶奖励最多 80 分，仅在能改变前两名顺序且非弃和模式时展开。
  if (second >= 0 && bestScore - secondScore < 80 && options[best].shanten === 1 && options[second].shanten === 1) {
    const scores = [bestScore, secondScore];
    for (const [index, choice] of [best, second].entries()) {
      const tile = ids[choice] % 27;
      counts[tile]--;
      scores[index] += 80 * goodShapeRate(fast, counts, known, options[choice].mask);
      counts[tile]++;
    }
    if (scores[1] > scores[0]) best = second;
  }
  return ids[best];
}

// 风险函数接收两份互斥计数。known 已汇总所有已知牌，第二份保持为空。
const EMPTY = Array<number>(27).fill(0);
