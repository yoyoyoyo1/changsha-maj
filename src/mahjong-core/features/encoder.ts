import { countTiles, is258, sortTiles } from '../../shared/mahjongRules.ts';
import { evaluateTileDanger, getCatAIProfile, type AIObservation } from '../../shared/mahjongAI.ts';
import type { Meld } from '../../shared/types.ts';
import { knownTiles } from '../ai/gen0.ts';
import { FastHand, countEffective } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, type RuleAdapter } from '../engine/RuleAdapter.ts';

export type PlayerView = ReturnType<RuleAdapter['getPublicState']>;
export const FEATURE_VERSION = 1;
export const FEATURE_VERSION_V2 = 2;
export const FEATURE_VERSION_V3 = 3;
export const FEATURE_VERSION_V4 = 4;
export const FEATURE_VERSION_V5 = 5;
export const FEATURE_VERSION_V6 = 6;
export const FEATURE_VERSION_V7 = 7;
export const CHANNELS = 64;
export const CHANNELS_V2 = 80;
export const CHANNELS_V3 = 92;
export const CHANNELS_V4 = 108;
export const CHANNELS_V5 = 136;
export const CHANNELS_V6 = 164;
export const CHANNELS_V7 = 176;
export const SEQ_LEN_V5 = 32;
export const SEQ_DIM_V5 = 35;
export const PUBLIC_BYTES = 384;
export const PUBLIC_BYTES_V2 = 672;
export const PUBLIC_BYTES_V3 = 996;
export const PUBLIC_BYTES_V4 = 1428;
export const PUBLIC_BYTES_V5 = 2184;
export const PUBLIC_BYTES_V6 = 2940;
export const PUBLIC_BYTES_V7 = 3264;
export const ORACLE_BYTES = 116;
export const ORACLE_BYTES_V4 = 128;
export const MASK_BYTES = Math.ceil(ACTION_COUNT / 8);
export const PHASES = ['qishou', 'discard', 'react', 'haidi'];
const EMPTY = new Array<number>(27).fill(0);
const V3_SCALES = [255, 255, 14, 108, 255, 255, 255, 255, 255, 255, 255, 255] as const;
const V4_SCALES = [4, 4, 4, 4, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255] as const;
const V5_SCALES = [
  255, 255, 255, 255, 255, 255, 255, 255,
  255, 255, 255, 255,
  255, 255, 255, 255, 255, 255,
  255, 255, 255,
  255, 255, 255,
  255, 255, 255, 255,
] as const;

export function channelsForVersion(version: number): number {
  if (version === FEATURE_VERSION_V7) return CHANNELS_V7;
  if (version === FEATURE_VERSION_V6) return CHANNELS_V6;
  if (version === FEATURE_VERSION_V5) return CHANNELS_V5;
  if (version === FEATURE_VERSION_V4) return CHANNELS_V4;
  if (version === FEATURE_VERSION_V3) return CHANNELS_V3;
  if (version === FEATURE_VERSION_V2) return CHANNELS_V2;
  if (version === FEATURE_VERSION) return CHANNELS;
  throw new Error(`不支持的特征版本: ${version}`);
}

export function rowBytesForVersion(version: number): number {
  if (version === FEATURE_VERSION_V7) return PUBLIC_BYTES_V7;
  if (version === FEATURE_VERSION_V6) return PUBLIC_BYTES_V6;
  if (version === FEATURE_VERSION_V5) return PUBLIC_BYTES_V5;
  if (version === FEATURE_VERSION_V4) return PUBLIC_BYTES_V4;
  if (version === FEATURE_VERSION_V3) return PUBLIC_BYTES_V3;
  if (version === FEATURE_VERSION_V2) return PUBLIC_BYTES_V2;
  if (version === FEATURE_VERSION) return PUBLIC_BYTES;
  throw new Error(`不支持的特征版本: ${version}`);
}

/** 将本家公开观测编码为一行。头部前 12 字节留给导出器写元数据和标签，策略不得使用。 */
export function packPublic(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES || view.action_space_version !== ACTION_SPACE_VERSION ||
      !view.legalActions.length) throw new Error('无决策或特征格式不匹配');
  row.fill(0);
  for (const id of view.legalActionIds) row[12 + (id >> 3)] |= 1 << (id & 7);
  const seat = view.seatIndex;
  const me = view.players[seat];
  row[34] = PHASES.indexOf(view.turnPhase);
  row[35] = Number(view.settings.kamoMode);
  row[36] = view.settings.birdCount;
  row[37] = view.wallRemaining;
  row[38] = (view.dealerSeat - seat + 4) % 4;
  row[39] = (view.currentTurnSeat - seat + 4) % 4;
  const header = new DataView(row.buffer, row.byteOffset, row.length);
  const planes = row.subarray(60);

  // 相对座次按本人、下家、对家、上家排列。暗杠在对手视角只有副露组数可见。
  for (let k = 0; k < 4; k++) {
    const p = view.players[(seat + k) % 4];
    row[40 + k] = p.handCount;
    row[44 + k] = Number(p.isKaiShaiLocked);
    row[48 + k] = p.melds.length;
    header.setInt16(52 + k * 2, Math.max(-32768, Math.min(32767, p.score - me.score)), true);
    const river = (1 + k) * 27;
    for (let j = 0; j < p.discards.length; j++) {
      const at = river + p.discards[j];
      const recent = Math.max(1, 32 - (p.discards.length - j));
      planes[at] = ((planes[at] & 7) + 1) | (recent << 3);
    }
    const group = (5 + k) * 27;
    for (const meld of p.melds) {
      if (!meld.tiles.length) continue;
      if (meld.type === 'chi') {
        for (const t of meld.tiles) planes[group + t]++;
      } else planes[group + meld.tiles[0]] |= meld.type === 'peng' ? 8 : 16;
    }
  }

  const known = knownTiles(view);
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const offered = view.myReaction?.discardedTile ?? view.lastDiscard?.tile;
  for (let t = 0; t < 27; t++) {
    planes[t] = counts[t] | (known[t] << 3) | (view.drawnTile === t ? 64 : 0) | (offered === t ? 128 : 0);
  }

  // 对每个合法打张计算先验。风险固定用橘猫权重，避免以专家风格或答案作为输入。
  if (view.turnPhase !== 'discard') return;
  const fast = new FastHand(table, me.melds);
  const obs: AIObservation = {
    seatIndex: seat, hand: view.hand, drawnTile: view.drawnTile, discards: me.discards, melds: me.melds,
    opponents: view.players.filter(p => p.seatIndex !== seat),
    wallRemaining: view.wallRemaining, kamoMode: view.settings.kamoMode,
  };
  for (const action of view.legalActions) {
    if (action.type !== 'discard') continue;
    const t = action.tile;
    counts[t]--;
    const next = fast.evaluate(counts);
    counts[t]++;
    planes[9 * 27 + t] = next.shanten + 1;
    planes[10 * 27 + t] = countEffective(next.mask, known).total;
    const danger = evaluateTileDanger(t, obs, known, EMPTY, next.shanten, getCatAIProfile());
    planes[11 * 27 + t] = Math.min(255, Math.round(danger));
  }
}

/** 解包为 ONNX 输入。与 Colab 加载器共用通道顺序，标签、种子、局号和步数不进入张量。 */
export function unpackPublic(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES) throw new Error('公开样本长度不符');
  const features = new Float32Array(CHANNELS * 27);
  const legal_action_mask = new Float32Array(ACTION_COUNT);
  const header = new DataView(row.buffer, row.byteOffset, row.length);
  const planes = row.subarray(60);
  for (let id = 0; id < ACTION_COUNT; id++) {
    legal_action_mask[id] = (row[12 + (id >> 3)] >> (id & 7)) & 1;
  }
  const globals = [
    ...PHASES.map((_, i) => Number(row[34] === i)), row[35], row[36] / 6, row[37] / 55, row[38] / 3, row[39] / 3,
  ];
  for (let k = 0; k < 4; k++) {
    globals.push(row[40+k] / 14, row[44+k], row[48+k] / 4, Math.tanh(header.getInt16(52 + 2*k, true) / 64));
  }
  globals.push(legal_action_mask[ACTION_ID.hu], legal_action_mask[ACTION_ID.pass],
    Number(legal_action_mask.subarray(ACTION_ID.kai_shai, ACTION_ID.midway_sixi).includes(1)));
  for (let j = 0; j < globals.length; j++) features.fill(globals[j], (36+j)*27, (37+j)*27);

  for (let t = 0; t < 27; t++) {
    const card = planes[t];
    for (let n = 0; n < 4; n++) features[n*27+t] = Number((card & 7) > n);
    features[4*27+t] = (4 - ((card >> 3) & 7)) / 4;
    features[5*27+t] = (card >> 6) & 1;
    features[6*27+t] = card >> 7;
    features[7*27+t] = Number(is258(t));
    features[8*27+t] = (t % 9) / 8;
    features[(9 + Math.floor(t / 9))*27+t] = 1;
    for (let k = 0; k < 4; k++) {
      const river = planes[(1+k)*27+t], group = planes[(5+k)*27+t];
      const offset = (12+k*5)*27+t;
      features[offset] = (river & 7) / 4;
      features[offset+27] = (river >> 3) / 31;
      features[offset+54] = (group & 7) / 4;
      features[offset+81] = (group >> 3) & 1;
      features[offset+108] = (group >> 4) & 1;
    }
    features[32*27+t] = planes[9*27+t] / 14;
    features[33*27+t] = planes[10*27+t] / 108;
    features[34*27+t] = planes[11*27+t] / 255;
    features[35*27+t] = legal_action_mask[t] + legal_action_mask[ACTION_ID.ting+t];
  }
  return { features, legal_action_mask };
}

/**
 * V2 公开编码（672 字节）：前 384 字节与 V1 完全一致，后 288 字节追加：
 * - [384..491] 四家手切计数与最近手切时序（4 × 27 字节，低 3 位计数，高 5 位时序）
 * - [492..653] 本家候选打张的 6 组大胡先验（大胡向听+1、大胡进张、清一色/将将胡/七对/碰碰胡向听+1）
 */
export function packPublicV2(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES_V2) throw new Error('V2 公开样本长度不符');
  row.fill(0);
  packPublic(view, table, row.subarray(0, PUBLIC_BYTES));
  const seat = view.seatIndex;
  const me = view.players[seat];
  const v2 = row.subarray(PUBLIC_BYTES);

  // 4 家手切统计：相对座次按本人、下家、对家、上家排列
  for (let k = 0; k < 4; k++) {
    const p = view.players[(seat + k) % 4];
    const base = k * 27;
    const ted = p.discardTedashi;
    for (let j = 0; j < p.discards.length; j++) {
      if (ted && !ted[j]) continue;
      const at = base + p.discards[j];
      const recent = Math.max(1, 32 - (p.discards.length - j));
      v2[at] = ((v2[at] & 7) + 1) | (recent << 3);
    }
  }

  if (view.turnPhase !== 'discard') return;
  const known = knownTiles(view);
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const fast = new FastHand(table, me.melds);
  for (const action of view.legalActions) {
    if (action.type !== 'discard') continue;
    const t = action.tile;
    counts[t]--;
    const next = fast.evaluate(counts);
    counts[t]++;
    const bigEff = next.big < 98 ? countEffective(next.bigMask, known).total : 0;
    v2[4 * 27 + t] = Math.min(14, Math.max(1, next.big + 1));
    v2[5 * 27 + t] = Math.min(108, bigEff);
    v2[6 * 27 + t] = Math.min(14, Math.max(1, next.qingYiSe + 1));
    v2[7 * 27 + t] = Math.min(14, Math.max(1, next.jiangJiang + 1));
    v2[8 * 27 + t] = Math.min(14, Math.max(1, next.qiDui + 1));
    v2[9 * 27 + t] = Math.min(14, Math.max(1, next.pengPeng + 1));
  }
}

/** 解包 V2 80 通道特征（64 通道 V1 + 8 通道摸切/手切 + 6 通道大胡先验 + 2 通道现物安全图）。 */
export function unpackPublicV2(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES_V2) throw new Error('V2 公开样本长度不符');
  const base = unpackPublic(row.subarray(0, PUBLIC_BYTES));
  const features = new Float32Array(CHANNELS_V2 * 27);
  features.set(base.features, 0);

  const planes = row.subarray(60, PUBLIC_BYTES);
  const v2 = row.subarray(PUBLIC_BYTES);
  const locked = [row[45] > 0, row[46] > 0, row[47] > 0];
  const anyLocked = locked[0] || locked[1] || locked[2];

  for (let t = 0; t < 27; t++) {
    for (let k = 0; k < 4; k++) {
      const td = v2[k * 27 + t];
      features[(64 + k) * 27 + t] = (td & 7) / 4;
      features[(68 + k) * 27 + t] = (td >> 3) / 31;
    }
    features[72 * 27 + t] = v2[4 * 27 + t] / 14;
    features[73 * 27 + t] = v2[5 * 27 + t] / 108;
    features[74 * 27 + t] = v2[6 * 27 + t] / 14;
    features[75 * 27 + t] = v2[7 * 27 + t] / 14;
    features[76 * 27 + t] = v2[8 * 27 + t] / 14;
    features[77 * 27 + t] = v2[9 * 27 + t] / 14;

    // 通道 78: 对手现物覆盖比例；通道 79: 是否对所有锁听对手均为现物安全牌
    let oppSafeCount = 0;
    let lockedAllSafe = anyLocked;
    for (let k = 1; k < 4; k++) {
      const hasDiscarded = (planes[(1 + k) * 27 + t] & 7) > 0;
      if (hasDiscarded) oppSafeCount++;
      else if (locked[k - 1]) lockedAllSafe = false;
    }
    features[78 * 27 + t] = oppSafeCount / 3;
    features[79 * 27 + t] = lockedAllSafe ? 1 : 0;
  }
  return { features, legal_action_mask: base.legal_action_mask };
}

/** 评估吃/碰后打出最优一张的向听、有效进张与大胡听牌（供 V3 响应阶段先验通道使用）。 */
function bestPostReactionPrior(
  table: SuitTable,
  counts: number[],
  nextMelds: Meld[],
  known: number[],
): { shanten: number; eff: number; isDaHuTing: boolean } {
  const fast = new FastHand(table, nextMelds);
  const isQuanQiuRen = nextMelds.length === 4;
  let bestKey = -Infinity;
  let best = { shanten: 8, eff: 0, isDaHuTing: false };
  for (let t = 0; t < 27; t++) {
    if (!counts[t]) continue;
    counts[t]--;
    const ev = fast.evaluate(counts);
    counts[t]++;
    const eff = countEffective(ev.mask, known).total;
    const isDaHuTing = ev.shanten === 0 && (isQuanQiuRen || ev.big === 0);
    const key = -ev.shanten * 1000 + eff * 20 + (isDaHuTing ? 160 : 0);
    if (key > bestKey) {
      bestKey = key;
      best = { shanten: ev.shanten, eff, isDaHuTing };
    }
  }
  return best;
}

/**
 * V3 公开编码（888 字节 / 88 通道）：前 672 字节与 V2 完全一致，后 216 字节（8 × 27）追加：
 * - v3[0] (ch 80): 对手大胡/3副露全求人/锁听高危牌图
 * - v3[1] (ch 81): 全求人进度与单吊余张图（含 react 阶段吃碰直达全求人信号）
 * - v3[2] (ch 82): 全阶段本家当前向听数（覆盖 react / haidi / discard / qishou）
 * - v3[3] (ch 83): 全阶段本家当前有效进张/听口总余张
 * - v3[4] (ch 84): react 阶段吃/碰/杠后的向听与进张净收益图
 * - v3[5] (ch 85): 大胡跃迁图（react 升全求人/大胡；discard 直达大胡听牌）
 * - v3[6] (ch 86): 海底安全性与开骰听口质量先验
 * - v3[7] (ch 87): 残局高危防守紧急度 & 全高危对手绝对现物安全图
 */
export function packPublicV3(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES_V3) throw new Error('V3 公开样本长度不符');
  row.fill(0);
  packPublicV2(view, table, row.subarray(0, PUBLIC_BYTES_V2));

  const v3 = row.subarray(PUBLIC_BYTES_V2);
  const seat = view.seatIndex;
  const me = view.players[seat];
  const opponents = view.players.filter((p) => p.seatIndex !== seat);
  const known = knownTiles(view);
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const fast = new FastHand(table, me.melds);

  // 全阶段本家当前向听与有效张（手牌为 3g+2 时取最优舍牌后状态）
  let curShanten = 8;
  let curEff = 0;
  let curIsDaHu = false;
  const fullLen = view.hand.length + (view.drawnTile !== null ? 1 : 0);
  if (fullLen % 3 === 2) {
    const bestCur = bestPostReactionPrior(table, counts, me.melds, known);
    curShanten = bestCur.shanten;
    curEff = bestCur.eff;
    curIsDaHu = bestCur.isDaHuTing;
  } else {
    const ev = fast.evaluate(counts);
    curShanten = ev.shanten;
    curEff = countEffective(ev.mask, known).total;
    curIsDaHu = ev.shanten === 0 && (ev.big === 0 || me.melds.length === 4);
  }
  const curShantenByte = Math.min(14, Math.max(1, curShanten + 1));
  const curEffByte = Math.min(108, Math.max(0, curEff));
  for (let t = 0; t < 27; t++) {
    v3[2 * 27 + t] = curShantenByte;
    v3[3 * 27 + t] = curEffByte;
  }

  // ch 80: 对手大胡/3副露/锁听高危牌图；ch 87: 残局防守紧急度 & 绝对现物安全图
  const dangerousOpps = opponents.filter(
    (p) => p.isKaiShaiLocked || p.melds.length >= 3 || (view.wallRemaining <= 16 && p.melds.length >= 2),
  );
  const urgency =
    dangerousOpps.length > 0
      ? Math.min(1, (view.wallRemaining <= 16 ? (17 - view.wallRemaining) / 16 : 0.25) * (0.65 + 0.35 * dangerousOpps.length))
      : 0;
  for (let t = 0; t < 27; t++) {
    let threat = 0;
    const suit = Math.floor(t / 9);
    for (const opp of opponents) {
      if (opp.discards.includes(t)) continue;
      let w = 0;
      if (opp.isKaiShaiLocked) w += 90;
      if (opp.melds.length >= 3) w += 85;
      if (opp.melds.length >= 2) {
        const pub = opp.melds.filter((m) => m.type !== 'an_gang').flatMap((m) => m.tiles);
        if (pub.length >= 6) {
          const suits = new Set(pub.map((x) => Math.floor(x / 9)));
          if (suits.size === 1 && suits.has(suit)) w += 80;
          if (pub.every(is258) && is258(t)) w += 75;
        }
      }
      threat += w;
    }
    v3[0 * 27 + t] = Math.min(255, threat);

    if (dangerousOpps.length > 0) {
      const safeAll = dangerousOpps.every((opp) => opp.discards.includes(t));
      v3[7 * 27 + t] = safeAll
        ? Math.min(255, Math.round(128 + urgency * 127))
        : Math.max(0, Math.round(128 - urgency * 120));
    }

    // ch 88: 筋牌安全图（Suji）：对手打过同花色 r-3 或 r+3 时，r 边张/中张的两面放炮风险显著降低
    const rank = t % 9;
    let sujiScore = 0;
    for (const opp of opponents) {
      const hasLow = rank >= 3 && opp.discards.includes(t - 3);
      const hasHigh = rank <= 5 && opp.discards.includes(t + 3);
      if (rank <= 2) {
        if (hasHigh) sujiScore += 85;
      } else if (rank >= 6) {
        if (hasLow) sujiScore += 85;
      } else {
        if (hasLow && hasHigh) sujiScore += 85;
        else if (hasLow || hasHigh) sujiScore += 35;
      }
    }
    v3[8 * 27 + t] = Math.min(255, sujiScore);

    // ch 89: 壁牌断张安全图（No-Chance / One-Chance）：相邻中张已见 3~4 张时，外侧顺子被截断
    let wallSafe = 0;
    const baseSuit = suit * 9;
    if (rank === 0 && known[baseSuit + 1] >= 3) wallSafe = known[baseSuit + 1] >= 4 ? 240 : 140;
    else if (rank === 1 && known[baseSuit + 2] >= 3) wallSafe = known[baseSuit + 2] >= 4 ? 220 : 120;
    else if (rank === 8 && known[baseSuit + 7] >= 3) wallSafe = known[baseSuit + 7] >= 4 ? 240 : 140;
    else if (rank === 7 && known[baseSuit + 6] >= 3) wallSafe = known[baseSuit + 6] >= 4 ? 220 : 120;
    else if (rank === 2 && known[baseSuit + 3] >= 4) wallSafe = 170;
    else if (rank === 6 && known[baseSuit + 5] >= 4) wallSafe = 170;
    v3[9 * 27 + t] = wallSafe;

    // ch 90: 对手染手（清一色）& 258（将将胡）方向集中度（结合河牌稀缺度与副露）
    let focusRisk = 0;
    for (const opp of opponents) {
      if (opp.discards.length >= 4) {
        const suitDisc = opp.discards.filter((d) => Math.floor(d / 9) === suit).length;
        if (suitDisc === 0) focusRisk += 55;
        const non258Disc = opp.discards.filter((d) => !is258(d)).length;
        if (is258(t) && non258Disc >= Math.max(4, opp.discards.length - 1)) focusRisk += 65;
      }
      if (opp.melds.length >= 1) {
        const pub = opp.melds.filter((m) => m.type !== 'an_gang').flatMap((m) => m.tiles);
        if (pub.length > 0 && pub.every((x) => Math.floor(x / 9) === suit)) focusRisk += 35 * opp.melds.length;
        if (is258(t) && pub.length > 0 && pub.every(is258)) focusRisk += 40 * opp.melds.length;
      }
    }
    v3[10 * 27 + t] = Math.min(255, focusRisk);

    // ch 91: 余墙紧迫度 × 自身向听交互图（显式告知 Transformer 当前巡目攻守阶段）
    const wallProg = Math.max(0, Math.min(1, (55 - view.wallRemaining) / 55));
    const shantenFactor = curShanten === 0 ? (curIsDaHu ? 1.0 : 0.78) : Math.max(0.15, 0.65 - curShanten * 0.14);
    v3[11 * 27 + t] = Math.min(255, Math.round(wallProg * shantenFactor * 255));
  }

  // haidi 阶段：ch 86 广播海底安全性与收益先验
  if (view.turnPhase === 'haidi') {
    const hasLocked = opponents.some((p) => p.isKaiShaiLocked || p.melds.length >= 3);
    const score =
      curEff === 0
        ? 12
        : Math.max(16, Math.min(255, 120 + curEff * 20 - (hasLocked && !curIsDaHu ? 52 : 0)));
    for (let t = 0; t < 27; t++) v3[6 * 27 + t] = score;
    return;
  }

  // react 阶段：编码吃/碰/杠向听进张净收益 (ch 84)、全求人直达 (ch 81)、大胡跃迁 (ch 85) 与明杠开骰质量 (ch 86)
  if (view.turnPhase === 'react' && view.myReaction) {
    const tile = view.myReaction.discardedTile;
    for (const action of view.legalActions) {
      if (action.type === 'kai_shai') {
        const nextMelds: Meld[] = [...me.melds, { type: 'ming_gang', tiles: [tile, tile, tile, tile] }];
        counts[tile] -= 3;
        const ev = new FastHand(table, nextMelds).evaluate(counts);
        counts[tile] += 3;
        const waits = ev.shanten === 0 ? countEffective(ev.mask, known).total : 0;
        const isDaHu = ev.shanten === 0 && (ev.big === 0 || nextMelds.length === 4);
        const isJiangJiangKS = is258(tile) && ev.shanten === 0 && ev.jiangJiang === 0;
        v3[6 * 27 + tile] = Math.min(255, waits * 22 + (isDaHu ? 80 : 0) + (isJiangJiangKS ? 45 : 0));
        continue;
      }
      if (action.type !== 'chi' && action.type !== 'peng' && action.type !== 'gang') continue;
      const gang = action.type === 'gang';
      const used = action.type === 'chi' ? action.chiPair : gang ? [tile, tile, tile] : [tile, tile];
      const nextMelds: Meld[] = [
        ...me.melds,
        { type: action.type === 'gang' ? 'ming_gang' : action.type, tiles: sortTiles([...used, tile]) },
      ];
      const isQuanQiuRen = nextMelds.length === 4;
      for (const u of used) counts[u]--;
      let postShanten = 8;
      let postEff = 0;
      let postIsDaHu = false;
      if (gang) {
        const ev = new FastHand(table, nextMelds).evaluate(counts);
        postShanten = ev.shanten;
        postEff = countEffective(ev.mask, known).total;
        postIsDaHu = ev.shanten === 0 && (isQuanQiuRen || ev.big === 0);
      } else {
        const post = bestPostReactionPrior(table, counts, nextMelds, known);
        postShanten = post.shanten;
        postEff = post.eff;
        postIsDaHu = post.isDaHuTing;
      }
      for (const u of used) counts[u]++;

      const involved = new Set<number>([tile, ...used]);
      const gainByte = Math.max(1, Math.min(255, Math.round(128 + (curShanten - postShanten) * 42 + (postEff - curEff) * 2)));
      const qqrByte = isQuanQiuRen && postShanten === 0 && postEff >= 1 ? Math.min(255, 128 + postEff * 24) : 0;
      const dahuJump =
        (isQuanQiuRen && postShanten === 0 && postEff >= 1) || (postIsDaHu && !curIsDaHu)
          ? Math.min(255, (isQuanQiuRen ? 175 : 135) + postEff * 12)
          : 0;

      for (const k of involved) {
        if (gainByte > v3[4 * 27 + k]) v3[4 * 27 + k] = gainByte;
        if (qqrByte > v3[1 * 27 + k]) v3[1 * 27 + k] = qqrByte;
        if (dahuJump > v3[5 * 27 + k]) v3[5 * 27 + k] = dahuJump;
      }
    }
    return;
  }

  // discard 阶段：编码全求人单吊 (ch 81)、大胡听牌打张 (ch 85) 与暗/加杠开骰质量 (ch 86)
  if (view.turnPhase === 'discard') {
    for (const action of view.legalActions) {
      if (action.type === 'kai_shai') {
        const t = action.tile;
        const isAn = counts[t] >= 4;
        const rem = isAn ? 4 : 1;
        const nextMelds: Meld[] = isAn
          ? [...me.melds, { type: 'an_gang', tiles: [t, t, t, t] }]
          : me.melds.map((m) => (m.type === 'peng' && m.tiles[0] === t ? { ...m, type: 'bu_gang' as const, tiles: [t, t, t, t] } : m));
        counts[t] -= rem;
        const ev = new FastHand(table, nextMelds).evaluate(counts);
        counts[t] += rem;
        const waits = ev.shanten === 0 ? countEffective(ev.mask, known).total : 0;
        const isDaHu = ev.shanten === 0 && (ev.big === 0 || nextMelds.length === 4);
        const isJiangJiangKS = is258(t) && ev.shanten === 0 && ev.jiangJiang === 0;
        v3[6 * 27 + t] = Math.min(255, waits * 22 + (isDaHu ? 80 : 0) + (isJiangJiangKS ? 45 : 0));
        continue;
      }
      if (action.type !== 'discard') continue;
      const t = action.tile;
      counts[t]--;
      const next = fast.evaluate(counts);
      counts[t]++;
      const eff = countEffective(next.mask, known).total;
      if (me.melds.length === 4 && next.shanten === 0) {
        v3[1 * 27 + t] = Math.min(255, 128 + eff * 24);
      } else if (me.melds.length === 3 && next.shanten <= 1) {
        v3[1 * 27 + t] = 64;
      }
      if (next.shanten === 0 && (me.melds.length === 4 || next.big === 0)) {
        const daHuEff = me.melds.length === 4 ? eff : countEffective(next.bigMask, known).total;
        v3[5 * 27 + t] = Math.min(255, 120 + daHuEff * 14);
      }
    }
  }
}

/** 解包 V3 92 通道特征（V2 80 通道 + 12 通道全求人/响应先验/海底开骰/筋壁与残局防守图）。 */
export function unpackPublicV3(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES_V3) throw new Error('V3 公开样本长度不符');
  const base = unpackPublicV2(row.subarray(0, PUBLIC_BYTES_V2));
  const features = new Float32Array(CHANNELS_V3 * 27);
  features.set(base.features, 0);
  const v3 = row.subarray(PUBLIC_BYTES_V2);
  for (let c = 0; c < V3_SCALES.length; c++) {
    const scale = V3_SCALES[c];
    for (let t = 0; t < 27; t++) {
      features[(80 + c) * 27 + t] = v3[c * 27 + t] / scale;
    }
  }
  return { features, legal_action_mask: base.legal_action_mask };
}

/**
 * V4 公开编码（1428 字节 / 108 通道）：前 996 字节与 V3 逐位一致，后 432 字节（16 × 27）追加：
 * - v4[0..3]   (ch 92..95):   四家起手胡/中途四喜仍未手切/碰杠消耗的公开亮牌张数（本人、下家、对家、上家，/4）
 * - v4[4..7]   (ch 96..99):   全局跨家近 24 步出牌统一时钟时序（本人、下家、对家、上家，/255）
 * - v4[8..11]  (ch 100..103): 全局跨家近 24 步手切（tedashi）统一时钟时序（/255）
 * - v4[12..15] (ch 104..107): 全局跨家近 24 步「吃/碰鸣牌后当巡舍牌」时序（/255）
 */
export function packPublicV4(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES_V4) throw new Error('V4 公开样本长度不符');
  row.fill(0);
  packPublicV3(view, table, row.subarray(0, PUBLIC_BYTES_V3));

  const v4 = row.subarray(PUBLIC_BYTES_V3);
  const seat = view.seatIndex;
  const hist = view.discardHistory;

  // ch 92..95: 各座位通过起手胡/四喜公开亮出且尚未手切或碰杠消费的牌张数
  for (let k = 0; k < 4; k++) {
    const p = view.players[(seat + k) % 4];
    const rev = p.revealedTiles;
    if (!rev || rev.length === 0) continue;
    const rem = new Int8Array(27);
    for (const t of rev) {
      if (t >= 0 && t < 27 && rem[t] < 4) rem[t]++;
    }
    if (hist && hist.length > 0) {
      for (const e of hist) {
        if (e.seat === p.seatIndex && e.tedashi && rem[e.tile] > 0) rem[e.tile]--;
      }
    } else {
      const ted = p.discardTedashi;
      for (let j = 0; j < p.discards.length; j++) {
        if (ted && !ted[j]) continue;
        const d = p.discards[j];
        if (rem[d] > 0) rem[d]--;
      }
    }
    for (const m of p.melds) {
      if (!m.tiles.length) continue;
      if (m.type === 'peng') rem[m.tiles[0]] -= 2;
      else if (m.type === 'ming_gang' || m.type === 'bu_gang') rem[m.tiles[0]] -= 3;
      else if (m.type === 'an_gang') rem[m.tiles[0]] -= 4;
    }
    const base = k * 27;
    for (let t = 0; t < 27; t++) {
      if (rem[t] > 0) v4[base + t] = Math.min(4, rem[t]);
    }
  }

  // ch 96..107: 跨家统一时钟全局弃牌、手切与吃碰鸣牌直后舍牌顺序（近 24 步）
  if (hist && hist.length > 0) {
    const windowSize = 24;
    const start = Math.max(0, hist.length - windowSize);
    for (let idx = start; idx < hist.length; idx++) {
      const e = hist[idx];
      const age = hist.length - 1 - idx;
      const recency = Math.max(1, Math.round(((windowSize - age) * 255) / windowSize));
      const rel = (e.seat - seat + 4) % 4;
      const allPos = (4 + rel) * 27 + e.tile;
      if (recency > v4[allPos]) v4[allPos] = recency;
      if (e.tedashi) {
        const tedPos = (8 + rel) * 27 + e.tile;
        if (recency > v4[tedPos]) v4[tedPos] = recency;
      }
      if (e.afterMeld) {
        const meldPos = (12 + rel) * 27 + e.tile;
        if (recency > v4[meldPos]) v4[meldPos] = recency;
      }
    }
  }
}

/** 解包 V4 108 通道特征（V3 92 通道 + 4 通道亮牌 + 8 通道跨家弃牌/手切时序 + 4 通道鸣牌直后舍牌时序）。 */
export function unpackPublicV4(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES_V4) throw new Error('V4 公开样本长度不符');
  const base = unpackPublicV3(row.subarray(0, PUBLIC_BYTES_V3));
  const features = new Float32Array(CHANNELS_V4 * 27);
  features.set(base.features, 0);
  const v4 = row.subarray(PUBLIC_BYTES_V3);
  for (let c = 0; c < V4_SCALES.length; c++) {
    const scale = V4_SCALES[c];
    for (let t = 0; t < 27; t++) {
      features[(92 + c) * 27 + t] = v4[c * 27 + t] / scale;
    }
  }
  return { features, legal_action_mask: base.legal_action_mask };
}

/** O(1) 估算 FastHand 听牌/一向听下的最高可达番型倍数（平胡=1，单大胡=6，双大胡复合=12）。 */
function estimateMaxMultiplier(
  ev: ReturnType<FastHand['evaluate']>,
  meldCount: number,
  counts: number[],
): number {
  if (ev.shanten > 1) return 1;
  let bigCount = 0;
  if (meldCount === 4 && ev.shanten === 0) bigCount++;
  if (ev.qingYiSe <= ev.shanten) bigCount++;
  if (ev.jiangJiang <= ev.shanten) bigCount++;
  if (ev.qiDui <= ev.shanten) {
    bigCount++;
    // 豪华七小对额外加一大胡倍数
    let hasFour = false;
    for (let t = 0; t < 27; t++) if (counts[t] === 4) { hasFour = true; break; }
    if (hasFour) bigCount++;
  }
  if (ev.pengPeng <= ev.shanten) bigCount++;
  if (bigCount === 0) return 1;
  return Math.min(12, bigCount * 6);
}

/** 评估吃/碰后打出最优一张的向听、有效张、大胡倍数及对应最优舍牌牌码（纯 FastHand O(1) 位运算）。 */
function bestPostCallDetail(
  table: SuitTable,
  counts: number[],
  nextMelds: Meld[],
  known: number[],
): { shanten: number; eff: number; maxMult: number; bestTile: number } {
  const fast = new FastHand(table, nextMelds);
  const isQQR = nextMelds.length === 4;
  let bestKey = -Infinity;
  let best = { shanten: 8, eff: 0, maxMult: 1, bestTile: -1 };
  for (let t = 0; t < 27; t++) {
    if (!counts[t]) continue;
    counts[t]--;
    const ev = fast.evaluate(counts);
    const maxMult = estimateMaxMultiplier(ev, nextMelds.length, counts);
    counts[t]++;
    const eff = countEffective(ev.mask, known).total;
    const isDaHuTing = ev.shanten === 0 && (isQQR || ev.big === 0);
    const key = -ev.shanten * 1000 + eff * 20 + (isDaHuTing ? 160 + maxMult * 8 : 0);
    if (key > bestKey) {
      bestKey = key;
      best = { shanten: ev.shanten, eff, maxMult, bestTile: t };
    }
  }
  return best;
}

/**
 * V5 旗舰公开编码（2184 字节 / 136 通道）：前 1428 字节与 V4 逐位一致，后 756 字节（28 × 27）追加：
 * - v5[0..3]   (ch 108..111): react 阶段低吃/中吃/高吃/碰四条独立路线的向听进张综合收益（广播，解开 V3 max 合并）
 * - v5[4..7]   (ch 112..115): react 阶段四条吃碰路线对应的「副露后最优舍牌位图 × 路线大胡质量」（标在具体待打牌位）
 * - v5[8..11]  (ch 116..119): 未现牌中抓鸟位 159 / 26 / 37 / 48 密度占比（全局广播，严格花色对称）
 * - v5[12..14] (ch 120..122): 下/对/上家连续摸切手数 min(1, streak/8)（全局广播）
 * - v5[15..17] (ch 123..125): 下/对/上家末次副露后经过的弃牌巡数 min(1, cnt/8)（全局广播）
 * - v5[18..20] (ch 126..128): 下/对/上家副露被鸣入目标牌位图 calledTile（按副露序 recency 编码）
 * - v5[21]     (ch 129):      本家各合法打张的精确最大可达番型倍数 maxMult/12（纯 FastHand O(1)）
 * - v5[22]     (ch 130):      本家听牌打张的「可点炮听口余张」min(1, eff/16)（区分卡摸/258/大胡）
 * - v5[23]     (ch 131):      本家听牌打张的「对手河牌现物易捉炮余张」min(1, eff/12)
 * - v5[24..26] (ch 132..134): 下/对/上家暗杠组数 min(1, anGang/3)（全局广播）
 * - v5[27]     (ch 135):      全局牌局弃牌总巡目进度 min(1, totalDiscards/60)（全局广播）
 */
export function packPublicV5(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES_V5) throw new Error('V5 公开样本长度不符');
  row.fill(0);
  packPublicV4(view, table, row.subarray(0, PUBLIC_BYTES_V4));

  const v5 = row.subarray(PUBLIC_BYTES_V4);
  const seat = view.seatIndex;
  const me = view.players[seat];
  const known = knownTiles(view);
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const hist = view.discardHistory ?? [];

  // ch 116..119: 未现牌中抓鸟位 159 / 26 / 37 / 48 密度占比
  const birdBins = [0, 0, 0, 0];
  let totalUnseen = 0;
  for (let t = 0; t < 27; t++) {
    const rem = Math.max(0, 4 - known[t]);
    if (!rem) continue;
    totalUnseen += rem;
    // rank 1..9 -> (rank - 1) % 4: 0 => 1/5/9(赢家自中), 1 => 2/6(下), 2 => 3/7(对), 3 => 4/8(上)
    birdBins[(t % 9) & 3] += rem;
  }
  const unseenDenom = Math.max(1, totalUnseen);
  for (let b = 0; b < 4; b++) {
    const byteVal = Math.min(255, Math.round((birdBins[b] / unseenDenom) * 255));
    v5.fill(byteVal, (8 + b) * 27, (9 + b) * 27);
  }

  // ch 120..128 & ch 132..135: 三家对手连摸切、副露后弃牌、副露被鸣目标牌、暗杠数与总巡目
  let totalDiscards = 0;
  for (let k = 0; k < 4; k++) totalDiscards += view.players[k].discards.length;
  v5.fill(Math.min(255, Math.round((totalDiscards / 60) * 255)), 27 * 27, 28 * 27);

  let oppDiscardMask = 0;
  for (let rel = 1; rel <= 3; rel++) {
    const oppSeat = (seat + rel) % 4;
    const p = view.players[oppSeat];
    for (const d of p.discards) oppDiscardMask |= 1 << d;

    // 连续摸切手数（从末张弃牌向前数 tedashi === false）
    let streak = 0;
    const ted = p.discardTedashi;
    for (let j = p.discards.length - 1; j >= 0; j--) {
      if (ted && ted[j] === false) streak++;
      else break;
    }
    const streakByte = Math.min(255, Math.round((Math.min(8, streak) / 8) * 255));
    v5.fill(streakByte, (11 + rel) * 27, (12 + rel) * 27);

    // 末次副露后经过的弃牌巡数
    let postMeldDiscards = 0;
    if (p.melds.length > 0 && hist.length > 0) {
      let found = false;
      for (let idx = hist.length - 1; idx >= 0; idx--) {
        if (hist[idx].seat !== oppSeat) continue;
        postMeldDiscards++;
        if (hist[idx].afterMeld) { found = true; break; }
      }
      if (!found) postMeldDiscards = Math.min(8, p.discards.length);
    }
    const postByte = Math.min(255, Math.round((Math.min(8, postMeldDiscards) / 8) * 255));
    v5.fill(postByte, (14 + rel) * 27, (15 + rel) * 27);

    // 副露被鸣入目标牌 calledTile 与暗杠数
    let anGang = 0;
    const mLen = p.melds.length;
    for (let mi = 0; mi < mLen; mi++) {
      const m = p.melds[mi];
      if (m.type === 'an_gang') {
        anGang++;
        continue;
      }
      const target = m.calledTile ?? (m.type === 'peng' || m.type === 'ming_gang' || m.type === 'bu_gang' ? m.tiles[0] : -1);
      if (target >= 0 && target < 27) {
        const recByte = Math.min(255, Math.round(((mi + 1) / Math.max(1, mLen)) * 255));
        const pos = (17 + rel) * 27 + target;
        if (recByte > v5[pos]) v5[pos] = recByte;
      }
    }
    const agByte = Math.min(255, Math.round((Math.min(3, anGang) / 3) * 255));
    v5.fill(agByte, (23 + rel) * 27, (24 + rel) * 27);
  }

  // ch 108..115: react 阶段低吃/中吃/高吃/碰独立路线前瞻先验与最优待切牌位
  if (view.turnPhase === 'react' && view.myReaction) {
    const offered = view.myReaction.discardedTile;
    const curFast = new FastHand(table, me.melds);
    const curEv = curFast.evaluate(counts);
    const curEff = countEffective(curEv.mask, known).total;
    for (const action of view.legalActions) {
      if (action.type !== 'chi' && action.type !== 'peng') continue;
      let routeIdx = 3; // peng
      let used: number[];
      if (action.type === 'chi') {
        const [a, b] = action.chiPair;
        routeIdx = offered < a && offered < b ? 0 : offered > a && offered > b ? 2 : 1;
        used = [a, b];
      } else {
        used = [offered, offered];
      }
      const nextMelds: Meld[] = [
        ...me.melds,
        { type: action.type, tiles: sortTiles([...used, offered]), calledTile: offered },
      ];
      for (const u of used) counts[u]--;
      const detail = bestPostCallDetail(table, counts, nextMelds, known);
      for (const u of used) counts[u]++;

      const gainByte = Math.max(
        1,
        Math.min(
          255,
          Math.round(
            128 +
              (curEv.shanten - detail.shanten) * 42 +
              Math.max(-40, Math.min(40, (detail.eff - curEff) * 2)) +
              (detail.shanten === 0 && detail.maxMult >= 6 ? 24 : 0),
          ),
        ),
      );
      v5.fill(gainByte, routeIdx * 27, (routeIdx + 1) * 27);
      if (detail.bestTile >= 0) {
        const qualByte = Math.max(
          1,
          Math.min(
            255,
            Math.round((detail.shanten === 0 ? 150 : 60) + (detail.maxMult / 12) * 80 + Math.min(25, detail.eff * 2)),
          ),
        );
        v5[(4 + routeIdx) * 27 + detail.bestTile] = qualByte;
      }
    }
    return;
  }

  // ch 129..131: discard 阶段每张合法打牌的最大番型倍数、可点炮听口余张、对手现物易捉炮余张
  if (view.turnPhase === 'discard') {
    const fast = new FastHand(table, me.melds);
    const kamo = view.settings.kamoMode;
    for (const action of view.legalActions) {
      if (action.type !== 'discard') continue;
      const t = action.tile;
      counts[t]--;
      const ev = fast.evaluate(counts);
      const maxMult = estimateMaxMultiplier(ev, me.melds.length, counts);
      counts[t]++;

      v5[21 * 27 + t] = Math.min(255, Math.round((maxMult / 12) * 255));
      if (ev.shanten === 0) {
        // 卡摸模式下纯平胡禁抓炮（仅大胡或全求人可捉炮）；非卡摸模式平胡与大胡均可捉炮。
        const ronMask = !kamo
          ? ev.mask
          : (me.melds.length === 4 ? ev.mask : (ev.big === 0 ? ev.bigMask : 0));
        const ronEff = countEffective(ronMask, known).total;
        const catchableEff = countEffective(ronMask & oppDiscardMask, known).total;
        v5[22 * 27 + t] = Math.min(255, Math.round((Math.min(16, ronEff) / 16) * 255));
        v5[23 * 27 + t] = Math.min(255, Math.round((Math.min(12, catchableEff) / 12) * 255));
      }
    }
  }
}

/** 解包 V5 136 通道特征（V4 108 通道 + 28 通道 V5 旗舰硬核因子）。 */
export function unpackPublicV5(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES_V5) throw new Error('V5 公开样本长度不符');
  const base = unpackPublicV4(row.subarray(0, PUBLIC_BYTES_V4));
  const features = new Float32Array(CHANNELS_V5 * 27);
  features.set(base.features, 0);
  const v5 = row.subarray(PUBLIC_BYTES_V4);
  for (let c = 0; c < V5_SCALES.length; c++) {
    const scale = V5_SCALES[c];
    for (let t = 0; t < 27; t++) {
      features[(108 + c) * 27 + t] = v5[c * 27 + t] / scale;
    }
  }
  return { features, legal_action_mask: base.legal_action_mask };
}

/**
 * V6 (Gen 4.2 Hakugin 纯空间平面版, 2940 字节 / 164 通道)：
 * 前 2184 字节与 V5 (136ch) 逐位一致，追加 28 × 27 牌河时序与手切/摸切空间平面，彻底替代 32 步事件序列：
 * - v6[0..17]  (ch 136..153): 三家对手（下/对/上家）各自最近 6 巡精确舍牌槽位 one-hot（slot 0=最新 .. slot 5=第 6 近）
 * - v6[18..20] (ch 154..156): 三家对手手切（tedashi）时间指数衰减图（0.85^age，近期手切高亮捕捉听牌转折）
 * - v6[21..23] (ch 157..159): 三家对手摸切（tsumogiri）时间指数衰减图（0.85^age，连续摸切识别听牌定型）
 * - v6[24..26] (ch 160..162): 三家对手副露直后舍牌（afterMeld）时序近度图
 * - v6[27]     (ch 163):      全局跨家最近 4 手弃牌近度图（255 / 191 / 128 / 64）
 */
export function packPublicV6(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES_V6) throw new Error('V6 公开样本长度不符');
  row.fill(0);
  packPublicV5(view, table, row.subarray(0, PUBLIC_BYTES_V5));

  const v6 = row.subarray(PUBLIC_BYTES_V5);
  const seat = view.seatIndex;
  for (let rel = 1; rel <= 3; rel++) {
    const oppIdx = rel - 1;
    const opp = view.players[(seat + rel) % 4];
    const disc = opp.discards;
    const ted = opp.discardTedashi ?? [];
    const n = disc.length;
    const slots = Math.min(6, n);
    for (let s = 0; s < slots; s++) {
      const tile = disc[n - 1 - s];
      if (tile >= 0 && tile < 27) {
        v6[(oppIdx * 6 + s) * 27 + tile] = 255;
      }
    }
    const tedPlane = (18 + oppIdx) * 27;
    const tsuPlane = (21 + oppIdx) * 27;
    for (let j = 0; j < n; j++) {
      const tile = disc[j];
      if (tile < 0 || tile >= 27) continue;
      const age = n - 1 - j;
      const val = Math.max(1, Math.min(255, Math.round(255 * Math.pow(0.85, age))));
      const isTed = ted[j] !== false;
      const idx = (isTed ? tedPlane : tsuPlane) + tile;
      if (val > v6[idx]) v6[idx] = val;
    }
  }

  const hist = view.discardHistory;
  if (hist && hist.length > 0) {
    const total = hist.length;
    for (let i = 0; i < total; i++) {
      const e = hist[i];
      if (e.tile < 0 || e.tile >= 27) continue;
      if (e.afterMeld) {
        const rel = (e.seat - seat + 4) % 4;
        if (rel >= 1 && rel <= 3) {
          const val = Math.max(1, Math.min(255, Math.round(((i + 1) / total) * 255)));
          const idx = (24 + (rel - 1)) * 27 + e.tile;
          if (val > v6[idx]) v6[idx] = val;
        }
      }
    }
    const recentSteps = Math.min(4, total);
    const weights = [255, 191, 128, 64];
    for (let s = 0; s < recentSteps; s++) {
      const e = hist[total - 1 - s];
      if (e.tile >= 0 && e.tile < 27) {
        const idx = 27 * 27 + e.tile;
        if (weights[s] > v6[idx]) v6[idx] = weights[s];
      }
    }
  }
}

/** 解包 V6 164 通道纯空间平面特征（V5 136ch + 28ch 牌河时序与手切/摸切空间图）。 */
export function unpackPublicV6(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES_V6) throw new Error('V6 公开样本长度不符');
  const base = unpackPublicV5(row.subarray(0, PUBLIC_BYTES_V5));
  const features = new Float32Array(CHANNELS_V6 * 27);
  features.set(base.features, 0);
  const v6 = row.subarray(PUBLIC_BYTES_V5);
  for (let i = 0; i < 28 * 27; i++) {
    features[CHANNELS_V5 * 27 + i] = v6[i] / 255;
  }
  return { features, legal_action_mask: base.legal_action_mask };
}

/**
 * V7 (Gen 6 ExIt 长沙麻将硬核空间版, 3264 字节 / 176 通道)：
 * 前 2940 字节与 V6 (164ch) 逐位一致（可直接切片喂给 Gen 4.2 基准），追加 12 × 27 严格 6× 花色等变通道：
 * - v7[0]     (ch 164): 一向听精确二阶进张 / 听牌多面好形质量图（discard 阶段）
 * - v7[1]     (ch 165): 258 将牌保障与大胡双轨兼容图（discard 阶段）
 * - v7[2]     (ch 166): 卡摸专属「大胡可点炮」精准危险图（全阶段，区分卡摸小胡不可点炮）
 * - v7[3]     (ch 167): 开骰双张杠开超几何概率收益 & 暗/加杠收益图（discard / react）
 * - v7[4..7]  (ch 168..171): react 阶段 4 条吃碰路线精确目标牌掩码（chi_low/mid/high/peng，和为 1.0，直供 Target-Aware Call Head MatMul）
 * - v7[8..10] (ch 172..174): 三家对手起手胡结构性硬约束公开图（缺一色/板板胡/大四喜/六六顺）
 * - v7[11]    (ch 175): 本家手牌连接度与绝张单吊留牌图（外现 3 张手留 1 张绝张 + 对子/相邻搭子）
 */
export function packPublicV7(view: PlayerView, table: SuitTable, row: Uint8Array): void {
  if (row.length !== PUBLIC_BYTES_V7) throw new Error('V7 公开样本长度不符');
  row.fill(0);
  packPublicV6(view, table, row.subarray(0, PUBLIC_BYTES_V6));

  const v7 = row.subarray(PUBLIC_BYTES_V6);
  const seat = view.seatIndex;
  const me = view.players[seat];
  const opponents = view.players.filter((p) => p.seatIndex !== seat);
  const known = knownTiles(view);
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  let unseenTotal = 0;
  for (let t = 0; t < 27; t++) unseenTotal += Math.max(0, 4 - known[t]);

  // ch 166: 卡摸专属大胡可点炮危险图（非卡摸时叠加快攻平胡威胁）
  const kamo = view.settings.kamoMode;
  for (let t = 0; t < 27; t++) {
    const suit = Math.floor(t / 9);
    const tile258 = is258(t);
    let totalThreat = 0;
    for (const opp of opponents) {
      if (opp.discards.includes(t)) continue;
      let w = 0;
      if (opp.isKaiShaiLocked) w += 110;
      if (opp.melds.length >= 3) w += 105;
      const pub = opp.melds.filter((m) => m.type !== 'an_gang').flatMap((m) => m.tiles);
      if (pub.length >= 3 && pub.every((x) => Math.floor(x / 9) === suit)) {
        w += 45 * opp.melds.length;
      }
      if (opp.discards.length >= 5 && opp.discards.every((d) => Math.floor(d / 9) !== suit)) {
        w += 45;
      }
      if (tile258) {
        if (pub.length >= 3 && pub.every(is258)) w += 50 * opp.melds.length;
        if (opp.discards.length >= 5) {
          let non258 = 0;
          for (const d of opp.discards) if (!is258(d)) non258++;
          if (non258 >= opp.discards.length - 1) w += 45;
        }
      }
      if (opp.melds.length >= 2 && opp.melds.every((m) => m.type !== 'chi') && known[t] <= 2) {
        w += 35 * opp.melds.length;
      }
      if (opp.melds.length === 0 && opp.discards.length >= 6 && known[t] <= 1) {
        w += 30;
      }
      if (!kamo) {
        if (opp.melds.length >= 2) w += 30;
        else if (opp.discards.length >= 8) w += 20;
      }
      totalThreat += w;
    }
    v7[2 * 27 + t] = Math.min(255, Math.round(totalThreat));
  }

  // ch 172..174: 三家对手起手胡结构性硬约束（缺一色 / 板板胡 / 大四喜 / 六六顺）
  for (let rel = 1; rel <= 3; rel++) {
    const opp = view.players[(seat + rel) % 4];
    const decl = opp.qishouDeclared;
    if (!decl || decl.length === 0) continue;
    const plane = (8 + rel - 1) * 27;
    const rev = opp.revealedTiles ?? [];
    if (decl.includes('缺一色') && rev.length > 0) {
      const hasSuit = [false, false, false];
      for (const rt of rev) if (rt >= 0 && rt < 27) hasSuit[Math.floor(rt / 9)] = true;
      for (let t = 0; t < 27; t++) {
        const val = hasSuit[Math.floor(t / 9)] ? 180 : 60;
        if (val > v7[plane + t]) v7[plane + t] = val;
      }
    }
    if (decl.includes('板板胡')) {
      for (let t = 0; t < 27; t++) {
        const val = is258(t) ? 45 : 150;
        if (val > v7[plane + t]) v7[plane + t] = val;
      }
    }
    if (decl.includes('大四喜') || decl.includes('六六顺')) {
      for (const rt of rev) {
        if (rt >= 0 && rt < 27) v7[plane + rt] = 255;
      }
    }
  }

  // ch 175: 本家手牌连接度与绝张单吊留牌图
  for (let t = 0; t < 27; t++) {
    const c = counts[t];
    if (c === 0) continue;
    const pubVis = known[t] - c;
    const isDead = pubVis >= 3 && c === 1;
    const isNearDead = !isDead && pubVis >= 2 && c === 1;
    const r = t % 9;
    const hasAdj = (r > 0 && counts[t - 1] > 0) || (r < 8 && counts[t + 1] > 0);
    const hasGap = (r > 1 && counts[t - 2] > 0) || (r < 7 && counts[t + 2] > 0);
    v7[11 * 27 + t] = Math.min(
      255,
      (isDead ? 125 : isNearDead ? 55 : 0) + (c >= 2 ? 45 : 0) + (hasAdj ? 40 : 0) + (hasGap ? 20 : 0),
    );
  }

  // react 阶段：ch 168..171 精确路线目标牌掩码 + ch 167 明杠开骰期望
  if (view.turnPhase === 'react' && view.myReaction) {
    const offered = view.myReaction.discardedTile;
    for (const action of view.legalActions) {
      if (action.type === 'chi') {
        const [a, b] = action.chiPair;
        const routeIdx = offered < a && offered < b ? 0 : offered > a && offered > b ? 2 : 1;
        const plane = (4 + routeIdx) * 27;
        v7[plane + offered] = 127;
        v7[plane + a] = 64;
        v7[plane + b] = 64;
      } else if (action.type === 'peng' || action.type === 'gang') {
        v7[7 * 27 + offered] = 255;
      } else if (action.type === 'kai_shai') {
        const nextMelds: Meld[] = [...me.melds, { type: 'ming_gang', tiles: [offered, offered, offered, offered] }];
        counts[offered] -= 3;
        const ev = new FastHand(table, nextMelds).evaluate(counts);
        counts[offered] += 3;
        if (ev.shanten === 0) {
          const waits = countEffective(ev.mask, known).total;
          const pMiss =
            unseenTotal >= 2
              ? ((unseenTotal - waits) / unseenTotal) * ((unseenTotal - 1 - waits) / (unseenTotal - 1))
              : unseenTotal === 1
                ? (unseenTotal - waits) / unseenTotal
                : 1;
          const pHit = Math.max(0, Math.min(1, 1 - pMiss));
          const isDaHu = ev.big === 0 || nextMelds.length === 4;
          const isJJ258 = is258(offered) && ev.jiangJiang === 0;
          v7[3 * 27 + offered] = Math.min(255, Math.round(pHit * (isDaHu ? 225 : 145) + (isJJ258 ? 55 : 0)));
        }
      }
    }
    return;
  }

  // discard 阶段：ch 164 二阶好形/听口质量、ch 165 258将牌保障、ch 167 暗/加杠与开骰收益
  if (view.turnPhase === 'discard') {
    const fast = new FastHand(table, me.melds);
    const discardEvals: Array<{ tile: number; ev: ReturnType<FastHand['evaluate']> }> = [];
    let minShanten = 99;
    const anyHighOpp = opponents.some((p) => p.isKaiShaiLocked || p.melds.length >= 3);

    for (const action of view.legalActions) {
      if (action.type === 'kai_shai') {
        const t = action.tile;
        const isAn = counts[t] >= 4;
        const rem = isAn ? 4 : 1;
        const nextMelds: Meld[] = isAn
          ? [...me.melds, { type: 'an_gang', tiles: [t, t, t, t] }]
          : me.melds.map((m) =>
              m.type === 'peng' && m.tiles[0] === t ? { ...m, type: 'bu_gang' as const, tiles: [t, t, t, t] } : m,
            );
        counts[t] -= rem;
        const ev = new FastHand(table, nextMelds).evaluate(counts);
        counts[t] += rem;
        if (ev.shanten === 0) {
          const waits = countEffective(ev.mask, known).total;
          const pMiss =
            unseenTotal >= 2
              ? ((unseenTotal - waits) / unseenTotal) * ((unseenTotal - 1 - waits) / (unseenTotal - 1))
              : unseenTotal === 1
                ? (unseenTotal - waits) / unseenTotal
                : 1;
          const pHit = Math.max(0, Math.min(1, 1 - pMiss));
          const isDaHu = ev.big === 0 || nextMelds.length === 4;
          const isJJ258 = is258(t) && ev.jiangJiang === 0;
          const val = Math.min(255, Math.round(pHit * (isDaHu ? 225 : 145) + (isJJ258 ? 55 : 0)));
          if (val > v7[3 * 27 + t]) v7[3 * 27 + t] = val;
        }
        continue;
      }
      if (action.type === 'an_gang' || action.type === 'bu_gang') {
        const t = action.tile;
        const val = action.type === 'an_gang' ? 140 : anyHighOpp ? 45 : 105;
        if (val > v7[3 * 27 + t]) v7[3 * 27 + t] = val;
        continue;
      }
      if (action.type !== 'discard') continue;
      const t = action.tile;
      counts[t]--;
      const ev = fast.evaluate(counts);
      // ch 165: 258 将牌保障 + 大胡兼顾
      let pairs258 = 0;
      let singles258 = 0;
      for (let x = 1; x < 27; x += 3) {
        if (counts[x] >= 2) pairs258++;
        else if (counts[x] === 1) singles258++;
      }
      counts[t]++;
      const hasBig = ev.big <= ev.shanten || me.melds.length === 4;
      const nearBig = ev.big <= ev.shanten + 1;
      const jiangScore =
        (pairs258 > 0 ? 150 + Math.min(45, (pairs258 - 1) * 25) : Math.min(90, singles258 * 35)) +
        (hasBig ? 60 : nearBig ? 25 : 0);
      v7[1 * 27 + t] = Math.min(255, jiangScore);
      if (ev.shanten < minShanten) minShanten = ev.shanten;
      discardEvals.push({ tile: t, ev });
    }

    for (const { tile: t, ev } of discardEvals) {
      if (ev.shanten === 0) {
        const waits = countEffective(ev.mask, known);
        v7[0 * 27 + t] = Math.min(255, Math.round(waits.total * 16 + (waits.types >= 2 ? 48 : 0)));
      } else if (ev.shanten === 1 && minShanten === 1) {
        counts[t]--;
        let weightedWaits = 0;
        let mask = ev.mask;
        while (mask) {
          const u = 31 - Math.clz32(mask);
          mask ^= 1 << u;
          const rem = 4 - known[u];
          if (rem <= 0) continue;
          counts[u]++;
          known[u]++;
          let bestW2 = 0;
          for (let d = 0; d < 27; d++) {
            if (!counts[d] || d === u) continue;
            counts[d]--;
            const ev2 = fast.evaluate(counts);
            counts[d]++;
            if (ev2.shanten === 0) {
              const w2 = countEffective(ev2.mask, known).total;
              if (w2 > bestW2) bestW2 = w2;
            }
          }
          known[u]--;
          counts[u]--;
          weightedWaits += rem * bestW2;
        }
        counts[t]++;
        v7[0 * 27 + t] = Math.min(255, Math.round((weightedWaits / 160) * 255));
      }
    }
  }
}

/** 解包 V7 176 通道纯空间平面特征（V6 164ch + 12ch 长沙二阶好形/258/卡摸大胡危/开骰/路线掩码/起手约束/绝张图）。 */
export function unpackPublicV7(row: Uint8Array) {
  if (row.length !== PUBLIC_BYTES_V7) throw new Error('V7 公开样本长度不符');
  const base = unpackPublicV6(row.subarray(0, PUBLIC_BYTES_V6));
  const features = new Float32Array(CHANNELS_V7 * 27);
  features.set(base.features, 0);
  const v7 = row.subarray(PUBLIC_BYTES_V6);
  for (let i = 0; i < 12 * 27; i++) {
    features[CHANNELS_V6 * 27 + i] = v7[i] / 255;
  }
  return { features, legal_action_mask: base.legal_action_mask };
}

/**
 * 编码 V5 32 步公开弃牌事件序列 [SEQ_LEN_V5, SEQ_DIM_V5] (32 × 35 float32)：
 * - [0..26]:  牌码 one-hot（空位全 0，可直接 MatMul 采集卷积特征，100% 严格花色等变且零 GatherElements）
 * - [27..30]: 相对座位 one-hot（0=本人, 1=下家, 2=对家, 3=上家）
 * - [31]:     是否手切 tedashi (0/1)
 * - [32]:     是否副露直后舍牌 afterMeld (0/1)
 * - [33]:     有效位 valid (0/1)
 * - [34]:     时间近度 age_norm（最旧=1/32，最新=1.0）
 */
export function encodeEventSequenceV5(
  view: PlayerView,
  out: Float32Array,
  rowOffset = 0,
): void {
  const stride = SEQ_LEN_V5 * SEQ_DIM_V5;
  const base = rowOffset * stride;
  out.fill(0, base, base + stride);
  const hist = view.discardHistory;
  if (!hist || hist.length === 0) return;

  const seat = view.seatIndex;
  const count = Math.min(SEQ_LEN_V5, hist.length);
  const start = hist.length - count;
  const pad = SEQ_LEN_V5 - count;
  for (let i = 0; i < count; i++) {
    const e = hist[start + i];
    if (e.tile < 0 || e.tile >= 27) continue;
    const p = base + (pad + i) * SEQ_DIM_V5;
    out[p + e.tile] = 1;
    out[p + 27 + ((e.seat - seat + 4) % 4)] = 1;
    out[p + 31] = e.tedashi ? 1 : 0;
    out[p + 32] = e.afterMeld ? 1 : 0;
    out[p + 33] = 1;
    out[p + 34] = (i + 1) / count;
  }
}

/** 打包训练期离线 Oracle 字节行（116B=16ch；V4/V5 128B=19ch 追加三家精确听口 uint32 位图）。 */
export function packOracleRow(
  oracle: ReturnType<RuleAdapter['peekOracleState']>,
  seat: number,
  row: Uint8Array,
  table: SuitTable,
  includeWaits: boolean,
): void {
  const expectedLen = includeWaits ? ORACLE_BYTES_V4 : ORACLE_BYTES;
  if (row.length !== expectedLen) throw new Error('Oracle 样本长度不符');
  row.fill(0, 6);
  const oppCounts = includeWaits ? new Array<number>(27) : null;
  const view = includeWaits ? new DataView(row.buffer, row.byteOffset, row.length) : null;
  for (let k = 1; k < 4; k++) {
    const p = oracle.seats[(seat + k) % 4];
    const start = 8 + (k - 1) * 27;
    if (oppCounts) oppCounts.fill(0);
    for (const t of p.hand) {
      row[start + t]++;
      if (oppCounts) oppCounts[t]++;
    }
    if (p.drawnTile !== null) {
      row[start + p.drawnTile]++;
      if (oppCounts) oppCounts[p.drawnTile]++;
    }
    for (const meld of p.melds) if (meld.type === 'an_gang') row[start + meld.tiles[0]] |= 8;
    if (oppCounts && view) {
      const handLen = p.hand.length + (p.drawnTile !== null ? 1 : 0);
      if (handLen % 3 === 1) {
        const ev = new FastHand(table, p.melds).evaluate(oppCounts);
        const waitMask = ev.shanten === 0 ? ((ev.mask & 0x7ffffff) >>> 0) : 0;
        view.setUint32(116 + (k - 1) * 4, waitMask, true);
      }
    }
  }
  for (const t of oracle.wall) row[89 + t]++;
}

/** 从玩家视角构建一个批次，按特征版本自动编码 64/80/92/108/136 通道（V5 额外返回 32×35 事件序列张量）。 */
export function encodeBatch(views: PlayerView[], table: SuitTable, featureVersion = FEATURE_VERSION) {
  if (views.length === 0) throw new Error('空批次');
  const ch = channelsForVersion(featureVersion);
  const bytes = rowBytesForVersion(featureVersion);
  const features = new Float32Array(views.length * ch * 27);
  const legal_action_mask = new Float32Array(views.length * ACTION_COUNT);
  const events = featureVersion === FEATURE_VERSION_V5
    ? new Float32Array(views.length * SEQ_LEN_V5 * SEQ_DIM_V5)
    : undefined;
  const row = new Uint8Array(bytes);
  for (let i = 0; i < views.length; i++) {
    if (featureVersion === FEATURE_VERSION_V7) {
      packPublicV7(views[i], table, row);
      const tensor = unpackPublicV7(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
    } else if (featureVersion === FEATURE_VERSION_V6) {
      packPublicV6(views[i], table, row);
      const tensor = unpackPublicV6(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
    } else if (featureVersion === FEATURE_VERSION_V5) {
      packPublicV5(views[i], table, row);
      const tensor = unpackPublicV5(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
      encodeEventSequenceV5(views[i], events!, i);
    } else if (featureVersion === FEATURE_VERSION_V4) {
      packPublicV4(views[i], table, row);
      const tensor = unpackPublicV4(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
    } else if (featureVersion === FEATURE_VERSION_V3) {
      packPublicV3(views[i], table, row);
      const tensor = unpackPublicV3(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
    } else if (featureVersion === FEATURE_VERSION_V2) {
      packPublicV2(views[i], table, row);
      const tensor = unpackPublicV2(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
    } else {
      packPublic(views[i], table, row);
      const tensor = unpackPublic(row);
      features.set(tensor.features, i * ch * 27);
      legal_action_mask.set(tensor.legal_action_mask, i * ACTION_COUNT);
    }
  }
  return { features, legal_action_mask, events, batch: views.length, channels: ch };
}
