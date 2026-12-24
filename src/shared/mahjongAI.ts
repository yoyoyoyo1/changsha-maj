import { HandDistance, type HandDistanceDetail } from './handDistance.ts';
import {
  TOTAL_TILE_TYPES,
  calculateTingInfo,
  canKaiShai,
  countTiles,
  is258,
  sortTiles,
  tileRank,
  tileSuit,
} from './mahjongRules.ts';
import type {
  CatBreedId,
  Meld,
  PendingReaction,
  ReactionAction,
  SelfActionOptions,
  TileCode,
} from './types.ts';

export interface AIOpponentPublicInfo {
  seatIndex: number;
  discards: TileCode[];
  /** 仅包含公开副露；对手暗杠 tiles 必须脱敏为 [] */
  melds: Meld[];
  isKaiShaiLocked: boolean;
  gangRevealTiles: TileCode[];
  qishouRevealTiles?: TileCode[];
}

export interface AIObservation {
  seatIndex: number;
  hand: TileCode[];
  drawnTile: TileCode | null;
  melds: Meld[];
  discards: TileCode[];
  opponents: AIOpponentPublicInfo[];
  wallRemaining: number;
  kamoMode: boolean;
  breed?: CatBreedId;
  /** 仅用于兼容无对手明细时的公开牌统计，不视为任何单个对手弃牌现物 */
  extraVisibleTiles?: TileCode[];
}

export interface CatAIProfile {
  /** 进张速度偏好 */
  speedWeight: number;
  /** 大胡路线偏好（清一色/将将胡/七小对/碰碰胡） */
  bigHuWeight: number;
  /** 吃碰积极度微调 */
  meldEagerness: number;
  /** 残局防守敏感度 */
  defenseWeight: number;
  /** 补张/开骰偏好 */
  gangEagerness: number;
}

export const CAT_AI_PROFILES: Record<CatBreedId, CatAIProfile> = {
  // 橘猫：均衡务实，兼顾听牌速度与大胡机会
  orange: { speedWeight: 1.0, bigHuWeight: 1.0, meldEagerness: 1.0, defenseWeight: 1.0, gangEagerness: 1.0 },
  // 三花：稳健茶客，稍注重现物安全与防炮
  ragdoll: { speedWeight: 0.96, bigHuWeight: 0.95, meldEagerness: -1.5, defenseWeight: 1.22, gangEagerness: 0.92 },
  // 暹罗：冷静精算，偏好高效两面与清一色/七小对大胡路线
  siamese: { speedWeight: 1.06, bigHuWeight: 1.18, meldEagerness: 0.0, defenseWeight: 1.08, gangEagerness: 1.05 },
  // 黑礼服：反应果断，副露偏主动、警觉锁听对手
  american_shorthair: { speedWeight: 1.08, bigHuWeight: 0.94, meldEagerness: 2.5, defenseWeight: 1.14, gangEagerness: 1.08 },
  // 无毛猫：略倾向高番牌型
  sphynx: { speedWeight: 0.95, bigHuWeight: 1.22, meldEagerness: -0.5, defenseWeight: 0.92, gangEagerness: 1.12 },
  // 缅因：大块头稳坐，偏防守、爱杠
  maine_coon: { speedWeight: 0.94, bigHuWeight: 1.08, meldEagerness: -1.0, defenseWeight: 1.16, gangEagerness: 1.15 },
};

export interface AIDiscardDecision {
  tile: TileCode;
  shanten: number;
  ukeireTypes: number;
  ukeireCount: number;
  score: number;
  /** 决策复杂度 1..10，用于控制思考耗时 */
  complexity: number;
}

export interface RankedDiscardCandidate {
  tile: TileCode;
  shanten: number;
  ukeireTypes: number;
  ukeireCount: number;
  daHuUkeireCount: number;
  catchableCount: number;
  danger: number;
  score: number;
}

export interface AIReactionDecision {
  action: ReactionAction;
  chiPair?: [TileCode, TileCode];
  complexity: number;
}

export interface AISelfGangDecision {
  tile: TileCode;
  type: 'an_gang' | 'bu_gang';
  kaiShai: boolean;
  complexity: number;
}

const DEFAULT_PROFILE: CatAIProfile = CAT_AI_PROFILES.orange;

export function getCatAIProfile(breed?: CatBreedId): CatAIProfile {
  return (breed && CAT_AI_PROFILES[breed]) || DEFAULT_PROFILE;
}

/** 汇总所有公开可见牌（严禁读取他人暗手、他人暗杠牌码与未来牌墙）。 */
export function buildPublicVisibleCounts(obs: AIObservation): {
  publicOnly: TileCode[];
  publicCounts: number[];
  ownTotalCounts: number[];
} {
  const publicOnly: TileCode[] = [];
  const publicCounts = new Array<number>(TOTAL_TILE_TYPES).fill(0);
  const addPublic = (t: TileCode) => {
    if (Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES) {
      publicOnly.push(t);
      publicCounts[t]++;
    }
  };

  for (const t of obs.discards) addPublic(t);
  if (obs.extraVisibleTiles) {
    for (const t of obs.extraVisibleTiles) addPublic(t);
  }
  for (const m of obs.melds) {
    // 自己暗杠在算自身剩余牌数时需计入已占用，但传入 calculateTingInfo 的可见牌仍剔除自己暗杠（其自行计入 ownCounts）
    if (m.type !== 'an_gang') {
      for (const t of m.tiles) addPublic(t);
    }
  }
  for (const opp of obs.opponents) {
    for (const t of opp.discards) addPublic(t);
    for (const t of opp.gangRevealTiles) addPublic(t);
    if (opp.qishouRevealTiles) {
      for (const t of opp.qishouRevealTiles) addPublic(t);
    }
    for (const m of opp.melds) {
      if (m.type !== 'an_gang') {
        for (const t of m.tiles) addPublic(t);
      }
    }
  }

  const ownTotalCounts = new Array<number>(TOTAL_TILE_TYPES).fill(0);
  for (const t of obs.hand) {
    if (Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES) ownTotalCounts[t]++;
  }
  if (obs.drawnTile !== null && obs.drawnTile >= 0 && obs.drawnTile < TOTAL_TILE_TYPES) {
    ownTotalCounts[obs.drawnTile]++;
  }
  for (const m of obs.melds) {
    for (const t of m.tiles) {
      if (Number.isInteger(t) && t >= 0 && t < TOTAL_TILE_TYPES) ownTotalCounts[t]++;
    }
  }

  return { publicOnly, publicCounts, ownTotalCounts };
}

/** 精确计算 3g+1 手牌的有效进张种类、总剩余张数与大胡进张。 */
function computeUkeire(
  hand: TileCode[],
  counts: number[],
  melds: Meld[],
  detail: HandDistanceDetail,
  dist: HandDistance,
  publicOnly: TileCode[],
  publicCounts: number[],
  ownAllCounts: number[],
  kamoMode: boolean,
): {
  shanten: number;
  ukeireTypes: number;
  ukeireCount: number;
  daHuUkeireCount: number;
  catchableCount: number;
} {
  if (detail.shanten === 0) {
    const ting = calculateTingInfo(hand, melds, publicOnly, kamoMode);
    if (ting.length > 0) {
      let ukeireCount = 0;
      let daHuUkeireCount = 0;
      let catchableCount = 0;
      for (const item of ting) {
        ukeireCount += item.remaining;
        if (item.isDaHu) daHuUkeireCount += item.remaining;
        if (!kamoMode || item.modeTag === 'dahu_can_catch') catchableCount += item.remaining;
      }
      return {
        shanten: 0,
        ukeireTypes: ting.length,
        ukeireCount,
        daHuUkeireCount,
        catchableCount,
      };
    }
    // 结构上已 0 向听但缺乏 258 将对，或所需牌已被自己四张占满 -> 实际无法立即听胡，视作 1 向听兜底
  }

  let ukeireTypes = 0;
  let ukeireCount = 0;
  let daHuUkeireCount = 0;

  for (let t = 0; t < TOTAL_TILE_TYPES; t++) {
    const rem = Math.max(0, 4 - publicCounts[t] - ownAllCounts[t]);
    if (rem <= 0 || counts[t] >= 4) continue;
    counts[t]++;
    const next = dist.evaluateDetailed(counts);
    counts[t]--;
    if (next.shanten < detail.shanten) {
      ukeireTypes++;
      ukeireCount += rem;
      if (next.big < detail.shanten) daHuUkeireCount += rem;
    }
  }

  return {
    shanten: detail.shanten === 0 ? 1 : detail.shanten,
    ukeireTypes,
    ukeireCount,
    daHuUkeireCount,
    catchableCount: daHuUkeireCount,
  };
}

/** 评估顺子、刻子、两面/嵌张/边张搭子、258将与大胡路线潜力。 */
function evaluateHandShape(
  counts: number[],
  melds: Meld[],
  detail: HandDistanceDetail,
  profile: CatAIProfile,
): number {
  let score = 0;

  // 1. 基础面子、将对与搭子结构评估（同一花色内分析）
  let has258Pair = false;
  for (let suit = 0; suit < 3; suit++) {
    const base = suit * 9;
    // 复制本门 9 维计数以便统计完整顺/刻与剩余搭子
    const c = [
      counts[base], counts[base + 1], counts[base + 2],
      counts[base + 3], counts[base + 4], counts[base + 5],
      counts[base + 6], counts[base + 7], counts[base + 8],
    ];

    for (let r = 0; r < 9; r++) {
      if (c[r] >= 3) {
        score += 24;
        c[r] -= 3;
      }
      if (c[r] >= 2) {
        if (r === 1 || r === 4 || r === 7) {
          score += has258Pair ? 8 : 15;
          has258Pair = true;
        } else {
          score += 6;
        }
      }
    }

    for (let r = 0; r < 7; r++) {
      while (c[r] > 0 && c[r + 1] > 0 && c[r + 2] > 0) {
        score += 22;
        c[r]--;
        c[r + 1]--;
        c[r + 2]--;
      }
    }

    for (let r = 0; r < 8; r++) {
      if (c[r] > 0 && c[r + 1] > 0) {
        // 两面搭 (23,34,45,56,67,78) 远优于边张搭 (12,89)
        score += r >= 1 && r <= 6 ? 11 : 4.2;
      }
    }
    for (let r = 0; r < 7; r++) {
      if (c[r] > 0 && c[r + 2] > 0) {
        score += 5.2; // 嵌张搭
      }
    }
    for (let r = 0; r < 9; r++) {
      if (c[r] > 0) {
        // 中张孤张 > 258 候选 > 一九孤张
        if (r >= 2 && r <= 6) score += 3.2 * c[r];
        else if (r === 1 || r === 7) score += 2.2 * c[r];
        else score += 0.6 * c[r];
      }
    }
  }

  // 2. 大胡路线加权（清一色、将将胡、七小对、碰碰胡）
  const bigW = profile.bigHuWeight;
  if (detail.qingYiSe <= 3) {
    score += (4 - detail.qingYiSe) * 26 * bigW;
    if (detail.qingYiSe <= 1) score += 40 * bigW;
  }
  if (detail.jiangJiang <= 3) {
    score += (4 - detail.jiangJiang) * 34 * bigW;
    if (detail.jiangJiang <= 1) score += 55 * bigW;
  }
  if (detail.qiDui <= 2 && melds.length === 0) {
    score += (3 - detail.qiDui) * 28 * bigW;
  }
  if (detail.pengPeng <= 2 && melds.every((m) => m.type !== 'chi')) {
    score += (3 - detail.pengPeng) * 22 * bigW;
  }

  return score;
}

/** 根据各家公开弃牌、副露特征与残局余张评估打出该牌的危险度（严禁窥探暗手）。 */
export function evaluateTileDanger(
  tile: TileCode,
  obs: AIObservation,
  publicCounts: number[],
  ownTotalCounts: number[],
  selfShanten: number,
  profile: CatAIProfile,
): number {
  const rank = tileRank(tile);
  const suit = tileSuit(tile);
  const seenCount = Math.min(4, (publicCounts[tile] ?? 0) + (ownTotalCounts[tile] ?? 0));

  let sumOppRisk = 0;
  let highThreatPresent = false;

  for (const opp of obs.opponents) {
    // 现物：该对手自己打出过此牌（除极少见过胡或杠牌外安全度极高）
    if (opp.discards.includes(tile)) {
      sumOppRisk += 0.04;
      continue;
    }

    let oppThreat = 0.14 + opp.melds.length * 0.24;
    if (opp.melds.length >= 3) {
      // 3 副露以上高度警戒全求人/大胡听牌
      oppThreat += 0.55;
      highThreatPresent = true;
    }
    if (opp.isKaiShaiLocked) {
      oppThreat = Math.max(oppThreat * 1.5, 1.45);
      highThreatPresent = true;
    }

    let tileRisk = rank >= 3 && rank <= 7 ? 1.15 : is258(tile) ? 1.05 : 0.78;
    if (opp.melds.length >= 2) {
      highThreatPresent = true;
      const publicMeldTiles = opp.melds.filter((m) => m.type !== 'an_gang').flatMap((m) => m.tiles);
      if (publicMeldTiles.length >= 6) {
        const meldSuits = new Set(publicMeldTiles.map(tileSuit));
        if (meldSuits.size === 1 && meldSuits.has(suit)) {
          tileRisk *= 1.95; // 警戒对手清一色
        }
        if (publicMeldTiles.every(is258) && is258(tile)) {
          tileRisk *= 1.85; // 警戒对手将将胡
        }
        if (opp.melds.every((m) => m.type !== 'chi') && seenCount <= 2) {
          tileRisk *= 1.28; // 碰碰胡潜在对倒
        }
      }
    }

    // 生张风险高于已露两三张的熟张
    const seenScale = seenCount >= 3 ? 0.55 : seenCount === 2 ? 0.75 : seenCount === 1 ? 0.92 : 1.15;
    sumOppRisk += oppThreat * tileRisk * seenScale;
  }

  const wallScale =
    obs.wallRemaining <= 10
      ? 1.05
      : obs.wallRemaining <= 20
        ? 0.58
        : obs.wallRemaining <= 32
          ? 0.22
          : 0.06;

  // 自己已听牌时优先进攻；远向听且遇后期高危对手则强化弃和防守
  const handFactor =
    selfShanten <= 0
      ? 0.22
      : selfShanten === 1
        ? 0.65
        : highThreatPresent && obs.wallRemaining <= 16
          ? 1.95
          : 1.3;

  return sumOppRisk * wallScale * handFactor * 28 * profile.defenseWeight;
}

/** 评估 3g+1 持牌（即弃牌后状态）的综合得分。 */
function evaluatePostDiscardState(
  hand: TileCode[],
  melds: Meld[],
  obs: AIObservation,
  publicOnly: TileCode[],
  publicCounts: number[],
  ownTotalCounts: number[],
  profile: CatAIProfile,
): {
  shanten: number;
  ukeireTypes: number;
  ukeireCount: number;
  daHuUkeireCount: number;
  catchableCount: number;
  detail: HandDistanceDetail;
  totalScore: number;
} {
  const counts = countTiles(hand);
  const dist = new HandDistance(melds);
  const detail = dist.evaluateDetailed(counts);
  const uk = computeUkeire(
    hand,
    counts,
    melds,
    detail,
    dist,
    publicOnly,
    publicCounts,
    ownTotalCounts,
    obs.kamoMode,
  );
  const shape = evaluateHandShape(counts, melds, detail, profile);

  // 向听数主导速度；卡摸模式下大胡可抓炮额外加权
  const daHuBonus = obs.kamoMode
    ? uk.catchableCount * 16 + uk.daHuUkeireCount * 10
    : uk.daHuUkeireCount * 8;
  const speedScore =
    (6 - uk.shanten) * 1250 +
    (uk.ukeireCount * 24 + uk.ukeireTypes * 9) * profile.speedWeight +
    daHuBonus * profile.bigHuWeight;

  return {
    shanten: uk.shanten,
    ukeireTypes: uk.ukeireTypes,
    ukeireCount: uk.ukeireCount,
    daHuUkeireCount: uk.daHuUkeireCount,
    catchableCount: uk.catchableCount,
    detail,
    totalScore: speedScore + shape,
  };
}

/** 枚举当前手牌全部唯一候选打张并按 AI 综合分降序排列（用于训练模式对比任意手牌）。 */
export function rankAIDiscards(obs: AIObservation): RankedDiscardCandidate[] {
  const full = obs.drawnTile !== null ? [...obs.hand, obs.drawnTile] : [...obs.hand];
  if (full.length === 0) return [];
  if (full.length === 1) {
    return [
      {
        tile: full[0],
        shanten: 0,
        ukeireTypes: 0,
        ukeireCount: 0,
        daHuUkeireCount: 0,
        catchableCount: 0,
        danger: 0,
        score: 0,
      },
    ];
  }

  const profile = getCatAIProfile(obs.breed);
  const { publicOnly, publicCounts, ownTotalCounts } = buildPublicVisibleCounts(obs);
  const uniqueTiles = Array.from(new Set(full));
  const ranked: RankedDiscardCandidate[] = [];

  for (const tile of uniqueTiles) {
    const idx = full.indexOf(tile);
    const remaining = full.slice(0, idx).concat(full.slice(idx + 1));
    const post = evaluatePostDiscardState(
      remaining,
      obs.melds,
      obs,
      publicOnly,
      publicCounts,
      ownTotalCounts,
      profile,
    );
    const danger = evaluateTileDanger(
      tile,
      obs,
      publicCounts,
      ownTotalCounts,
      post.shanten,
      profile,
    );
    const r = tileRank(tile);
    const tieBreak = r === 1 || r === 9 ? 1.2 : 0;
    const netScore = post.totalScore - danger + tieBreak;

    ranked.push({
      tile,
      shanten: post.shanten,
      ukeireTypes: post.ukeireTypes,
      ukeireCount: post.ukeireCount,
      daHuUkeireCount: post.daHuUkeireCount,
      catchableCount: post.catchableCount,
      danger,
      score: netScore,
    });
  }

  ranked.sort((a, b) => b.score - a.score || a.tile - b.tile);
  return ranked;
}

/** 从手牌枚举最佳弃牌，输出向听数、进张信息与复杂度。 */
export function chooseAIDiscardEx(obs: AIObservation): AIDiscardDecision {
  const full = obs.drawnTile !== null ? [...obs.hand, obs.drawnTile] : [...obs.hand];
  if (full.length === 0) {
    return { tile: 0, shanten: 6, ukeireTypes: 0, ukeireCount: 0, score: 0, complexity: 1 };
  }
  if (full.length === 1) {
    return { tile: full[0], shanten: 0, ukeireTypes: 1, ukeireCount: 1, score: 0, complexity: 1 };
  }

  const profile = getCatAIProfile(obs.breed);
  const { publicOnly, publicCounts, ownTotalCounts } = buildPublicVisibleCounts(obs);
  const dist = new HandDistance(obs.melds);

  // 先做一轮轻量向听预筛，寻找最小可达向听数
  const uniqueTiles = Array.from(new Set(full));
  const fullCounts = countTiles(full);
  const preCandidates: { tile: TileCode; detail: HandDistanceDetail }[] = [];
  let minShanten = 99;

  for (const tile of uniqueTiles) {
    fullCounts[tile]--;
    const detail = dist.evaluateDetailed(fullCounts);
    fullCounts[tile]++;
    if (detail.shanten < minShanten) minShanten = detail.shanten;
    preCandidates.push({ tile, detail });
  }

  let best: AIDiscardDecision | null = null;
  let closeContenders = 0;

  for (const cand of preCandidates) {
    // 非残局大幅放宽弃和剪枝：只跳过明显退步 >= 2 向听的拆牌，除非残局 2+ 向听需防守
    const allowFoldCheck = minShanten >= 2 && obs.wallRemaining <= 16;
    if (!allowFoldCheck && cand.detail.shanten > minShanten + 1) continue;

    const idx = full.indexOf(cand.tile);
    const remaining = full.slice(0, idx).concat(full.slice(idx + 1));
    const post = evaluatePostDiscardState(
      remaining,
      obs.melds,
      obs,
      publicOnly,
      publicCounts,
      ownTotalCounts,
      profile,
    );
    const danger = evaluateTileDanger(
      cand.tile,
      obs,
      publicCounts,
      ownTotalCounts,
      post.shanten,
      profile,
    );

    // 细微兜底：同等条件更愿先舍边张，避免手牌中过早拆对或丢孤 258
    const r = tileRank(cand.tile);
    const tieBreak = r === 1 || r === 9 ? 1.2 : 0;
    const netScore = post.totalScore - danger + tieBreak;

    if (!best) {
      best = {
        tile: cand.tile,
        shanten: post.shanten,
        ukeireTypes: post.ukeireTypes,
        ukeireCount: post.ukeireCount,
        score: netScore,
        complexity: 3,
      };
    } else {
      if (Math.abs(netScore - best.score) < 35) closeContenders++;
      if (netScore > best.score) {
        best = {
          tile: cand.tile,
          shanten: post.shanten,
          ukeireTypes: post.ukeireTypes,
          ukeireCount: post.ukeireCount,
          score: netScore,
          complexity: 3,
        };
      }
    }
  }

  const chosen = best!;
  // 复杂度随候选牌种数、势均力敌竞争者、残局防守压力变化（1..10）
  let complexity = 2 + Math.min(4, Math.floor(uniqueTiles.length / 3)) + Math.min(3, closeContenders);
  if (obs.wallRemaining <= 18 && chosen.shanten >= 1) complexity += 1;
  chosen.complexity = Math.max(1, Math.min(10, complexity));
  return chosen;
}

/** 评估吃、碰、明杠或开骰，严禁随机概率盲动。 */
export function chooseAIReaction(obs: AIObservation, react: PendingReaction): AIReactionDecision {
  // 1. 有胡必胡
  if (react.canHu) {
    return { action: 'hu', complexity: 2 };
  }

  const profile = getCatAIProfile(obs.breed);
  const { publicOnly, publicCounts, ownTotalCounts } = buildPublicVisibleCounts(obs);
  const before = evaluatePostDiscardState(
    obs.hand,
    obs.melds,
    obs,
    publicOnly,
    publicCounts,
    ownTotalCounts,
    profile,
  );
  const tile = react.discardedTile;
  let complexity = 3 + react.chiOptions.length;

  // 2. 评估明杠 / 开骰
  if (react.canGang) {
    const afterHand = obs.hand.filter((t) => t !== tile);
    // 需要保持相同 3n+1 结构近似检查：移除三张并加一组明杠后相当于拿补张进入 3n+1
    const nextMelds: Meld[] = [
      ...obs.melds,
      { type: 'ming_gang', tiles: [tile, tile, tile, tile], fromSeat: react.fromSeat },
    ];
    const countsAfter = countTiles(afterHand);
    const detailAfter = new HandDistance(nextMelds).evaluateDetailed(countsAfter);
    const nearQiDui = before.detail.qiDui <= 1 && obs.melds.length === 0;
    const keepsSpeed = detailAfter.shanten <= before.shanten;

    if (!nearQiDui && keepsSpeed) {
      if (
        react.canKaiShai &&
        canKaiShai(obs.hand, null, obs.melds, tile, 'ming_gang') &&
        (detailAfter.shanten === 0 || before.shanten === 0)
      ) {
        const ting = calculateTingInfo(afterHand, nextMelds, publicOnly, obs.kamoMode);
        const rem = ting.reduce((s, x) => s + x.remaining, 0);
        const hasDaHu = ting.some((x) => x.isDaHu);
        if (hasDaHu || rem >= (obs.kamoMode ? 4 : 3)) {
          return { action: 'kai_shai', complexity: complexity + 2 };
        }
      }
      // 补张：后期若对方正在锁听需略慎重，其余可推进杠牌收益
      if (profile.gangEagerness >= 0.85 || detailAfter.shanten < before.shanten) {
        return { action: 'gang', complexity: complexity + 1 };
      }
    }
  }

  let bestScore = before.totalScore;
  let bestAction: AIReactionDecision = { action: 'pass', complexity };

  // 3. 评估碰牌（模拟碰后最优弃牌）
  if (react.canPeng) {
    const handAfterPeng = [...obs.hand];
    for (let k = 0; k < 2; k++) {
      const idx = handAfterPeng.indexOf(tile);
      if (idx !== -1) handAfterPeng.splice(idx, 1);
    }
    const meldsAfterPeng: Meld[] = [
      ...obs.melds,
      { type: 'peng', tiles: [tile, tile, tile], fromSeat: react.fromSeat },
    ];
    const discardChoice = chooseAIDiscardEx({
      ...obs,
      hand: handAfterPeng,
      drawnTile: null,
      melds: meldsAfterPeng,
    });

    const nearQiDui = before.detail.qiDui <= 1 && obs.melds.length === 0;
    const enteringTing = before.shanten > 0 && discardChoice.shanten === 0;
    const reducingShanten = discardChoice.shanten < before.shanten;
    const chasingJiangJiangPeng258 =
      is258(tile) &&
      obs.melds.every((m) => m.tiles.every(is258)) &&
      before.detail.jiangJiang <= 5;
    const bigHuAdvance =
      (discardChoice.score > before.totalScore + 85 && discardChoice.shanten <= before.shanten) ||
      chasingJiangJiangPeng258;
    // 已经听牌且非大胡提升，避免碰牌破坏好听口
    const breakGoodTing =
      before.shanten === 0 &&
      before.ukeireCount >= 3 &&
      !chasingJiangJiangPeng258 &&
      discardChoice.score <= before.totalScore + 60;

    // 防止门清七小对或平庸牌毫无意义降速度碰牌；追将将胡时积极碰 258 提速
    const jjPengBonus = chasingJiangJiangPeng258
      ? (before.detail.jiangJiang <= 2 ? 150 : before.detail.jiangJiang <= 3 ? 115 : 80) * profile.bigHuWeight
      : 0;
    const pengBonus = profile.meldEagerness * 18 + jjPengBonus;
    const pengNet = discardChoice.score + pengBonus;

    if (
      !nearQiDui &&
      !breakGoodTing &&
      (reducingShanten || enteringTing || bigHuAdvance) &&
      pengNet > bestScore + 12
    ) {
      bestScore = pengNet;
      bestAction = { action: 'peng', complexity: complexity + 2 };
    }
  }

  // 4. 枚举全部吃牌组合并择优（彻底淘汰固定的 chiOptions[0] 与 42% 随机概率！）
  if (react.chiOptions.length > 0) {
    const chasingNoChi =
      (before.detail.qiDui <= 1 && obs.melds.length === 0) ||
      (before.detail.jiangJiang <= 2 && obs.melds.every((m) => m.tiles.every(is258))) ||
      (before.detail.pengPeng <= 1 && obs.melds.every((m) => m.type !== 'chi'));

    // 已经处于优秀听牌状态时不拆牌吃牌（除非做大胡如清一色）
    const alreadyGoodTing = before.shanten === 0 && before.ukeireCount >= 3;

    if (!chasingNoChi) {
      for (const pair of react.chiOptions) {
        const nextHand = [...obs.hand];
        const i0 = nextHand.indexOf(pair[0]);
        if (i0 === -1) continue;
        nextHand.splice(i0, 1);
        const i1 = nextHand.indexOf(pair[1]);
        if (i1 === -1) continue;
        nextHand.splice(i1, 1);

        const meldTiles = sortTiles([pair[0], pair[1], tile]);
        const nextMelds: Meld[] = [
          ...obs.melds,
          { type: 'chi', tiles: meldTiles, fromSeat: react.fromSeat },
        ];
        const postChi = chooseAIDiscardEx({
          ...obs,
          hand: nextHand,
          drawnTile: null,
          melds: nextMelds,
        });

        const improvesShanten = postChi.shanten < before.shanten;
        const isQuanQiuRen = nextMelds.length === 4 && postChi.shanten === 0;
        const upgradesTing =
          before.shanten === 0 &&
          postChi.shanten === 0 &&
          (isQuanQiuRen ||
            postChi.score > before.totalScore + 110 ||
            (before.ukeireCount <= 2 && postChi.ukeireCount >= before.ukeireCount + 3));
        const quanQiuBonus = isQuanQiuRen ? (obs.kamoMode ? 220 : 140) : 0;
        const chiNet = postChi.score + profile.meldEagerness * 12 + quanQiuBonus;
        if (
          (improvesShanten || upgradesTing) &&
          (!alreadyGoodTing || isQuanQiuRen || chiNet > before.totalScore + 140) &&
          chiNet > bestScore + 24
        ) {
          bestScore = chiNet;
          bestAction = { action: 'chi', chiPair: pair, complexity: complexity + 2 };
        }
      }
    }
  }

  return bestAction;
}

/** 评估暗杠、加杠、补张与开骰，不再使用固定 75% 概率。 */
export function chooseAISelfGang(
  obs: AIObservation,
  selfOpts: SelfActionOptions,
): AISelfGangDecision | null {
  if (selfOpts.canHu) return null;
  if (selfOpts.anGangTiles.length === 0 && selfOpts.buGangTiles.length === 0) return null;

  const profile = getCatAIProfile(obs.breed);
  const full = obs.drawnTile !== null ? [...obs.hand, obs.drawnTile] : [...obs.hand];
  const { publicOnly, publicCounts, ownTotalCounts } = buildPublicVisibleCounts(obs);
  const before = evaluatePostDiscardState(
    full.slice(0, full.length - 1),
    obs.melds,
    obs,
    publicOnly,
    publicCounts,
    ownTotalCounts,
    profile,
  );
  const beforeFullCounts = countTiles(full);
  const beforeFullDetail = new HandDistance(obs.melds).evaluateDetailed(beforeFullCounts);
  const nearQiDui = beforeFullDetail.qiDui <= 0 && obs.melds.length === 0;

  // 对手处于高危（锁听或两副露以上），加杠存在被抢杠风险
  const lockedOpponentCount = obs.opponents.filter((o) => o.isKaiShaiLocked).length;

  let bestChoice: AISelfGangDecision | null = null;
  let bestUtility = 0;

  const evaluateCandidate = (tile: TileCode, type: 'an_gang' | 'bu_gang') => {
    const nextHand = [...full];
    const removeCount = type === 'an_gang' ? 4 : 1;
    for (let k = 0; k < removeCount; k++) {
      const idx = nextHand.indexOf(tile);
      if (idx === -1) return;
      nextHand.splice(idx, 1);
    }

    const nextMelds: Meld[] =
      type === 'an_gang'
        ? [...obs.melds, { type: 'an_gang', tiles: [tile, tile, tile, tile] }]
        : obs.melds.map((m) =>
            m.type === 'peng' && m.tiles[0] === tile
              ? { ...m, type: 'bu_gang' as const, tiles: [tile, tile, tile, tile] }
              : m,
          );

    const post = evaluatePostDiscardState(
      nextHand,
      nextMelds,
      obs,
      publicOnly,
      publicCounts,
      ownTotalCounts,
      profile,
    );

    // 暗杠拆掉顺子/豪华七小对且导致向听退步时，谨慎放弃
    if (nearQiDui && type === 'an_gang') return;
    if (post.shanten > before.shanten + 1) return;

    // 优先考虑合法开骰
    if (selfOpts.kaiShaiTiles.includes(tile)) {
      const ting = calculateTingInfo(nextHand, nextMelds, publicOnly, obs.kamoMode);
      const totalRem = ting.reduce((s, t) => s + t.remaining, 0);
      const hasDaHu = ting.some((t) => t.isDaHu);
      // 听口余张 >= 3 或大胡听牌且墙牌充裕时开骰锁听收益极高（开出2张以上或杠上开花大胡）
      if ((hasDaHu && totalRem >= 2) || totalRem >= (obs.kamoMode ? 5 : 4)) {
        const utility = 80 + totalRem * 10 + (hasDaHu ? 45 : 0);
        if (utility > bestUtility) {
          bestUtility = utility;
          bestChoice = { tile, type, kaiShai: true, complexity: 7 };
          return;
        }
      }
    }

    // 补张：评估向听是否稳定及被抢杠风险
    let utility = 45 * profile.gangEagerness;
    if (post.shanten <= before.shanten) utility += 35;
    else utility -= 55; // 拆顺子导致向听退步

    if (type === 'bu_gang') {
      // 加杠可能被抢杠胡（大胡）；后期有锁听对手时加杠须谨慎
      utility -= lockedOpponentCount * 42;
      if (obs.wallRemaining <= 12 && obs.opponents.some((o) => o.melds.length >= 2)) {
        utility -= 24;
      }
    }

    if (utility > 15 && utility > bestUtility) {
      bestUtility = utility;
      bestChoice = { tile, type, kaiShai: false, complexity: 5 };
    }
  };

  for (const t of selfOpts.anGangTiles) evaluateCandidate(t, 'an_gang');
  for (const t of selfOpts.buGangTiles) evaluateCandidate(t, 'bu_gang');

  return bestChoice;
}

/** 听牌阶段决定是否摸海底：仅在存在有效进张（或能吃炮大胡）时主动摸海底。 */
export function shouldAIDrawSea(obs: AIObservation): boolean {
  const { publicOnly, publicCounts } = buildPublicVisibleCounts(obs);
  const ting = calculateTingInfo(obs.hand, obs.melds, publicOnly, obs.kamoMode);
  if (ting.length === 0) return false;
  const totalRem = ting.reduce((s, t) => s + t.remaining, 0);
  if (totalRem > 0) return true;
  // 即便表面无余张（或可能误算未见过暗杠），听牌张在未知 1 张中仍概率较小；若对面无高危也可一搏
  const hasLockedOpp = obs.opponents.some((o) => o.isKaiShaiLocked);
  void publicCounts;
  return !hasLockedOpp && obs.kamoMode;
}

/** 按决策复杂度与残局阶段动态估算思考时间（毫秒），匹配语音播报与出牌动画节奏，避免抢跑积压。 */
export function computeAIThinkDelayMs(
  complexity: number,
  wallRemaining: number,
  isWatchAIOnly = false,
  isReact = false,
): number {
  const base = isReact ? 820 : 1080;
  const step = isReact ? 50 : 62;
  const latest = wallRemaining <= 16 ? 110 : 0;
  const watchBonus = isWatchAIOnly ? 140 : 0;
  return Math.min(isReact ? 1280 : 1680, base + Math.max(1, complexity) * step + latest + watchBonus);
}

/** 兼容旧签名的 AI 弃牌入口：委托给精确向听 + 进张 + 牌型决策器。 */
export function chooseAIDiscard(
  hand14: TileCode[],
  melds: Meld[],
  visible: TileCode[],
  kamoMode: boolean,
): TileCode {
  return chooseAIDiscardEx({
    seatIndex: 0,
    hand: hand14,
    drawnTile: null,
    melds,
    discards: [],
    opponents: [],
    wallRemaining: 30,
    kamoMode,
    extraVisibleTiles: visible,
  }).tile;
}
