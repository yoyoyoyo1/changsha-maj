import { countTiles, is258 } from '../../shared/mahjongRules.ts';
import { evaluateTileDanger, getCatAIProfile, type AIObservation } from '../../shared/mahjongAI.ts';
import { knownTiles } from '../ai/gen0.ts';
import { FastHand, countEffective } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, type RuleAdapter } from '../engine/RuleAdapter.ts';

export type PlayerView = ReturnType<RuleAdapter['getPublicState']>;
export const FEATURE_VERSION = 1;
export const FEATURE_VERSION_V2 = 2;
export const CHANNELS = 64;
export const CHANNELS_V2 = 80;
export const PUBLIC_BYTES = 384;
export const PUBLIC_BYTES_V2 = 672;
export const MASK_BYTES = Math.ceil(ACTION_COUNT / 8);
export const PHASES = ['qishou', 'discard', 'react', 'haidi'];
const EMPTY = new Array<number>(27).fill(0);

export function channelsForVersion(version: number): number {
  if (version === FEATURE_VERSION) return CHANNELS;
  if (version === FEATURE_VERSION_V2) return CHANNELS_V2;
  throw new Error(`不支持的特征版本: ${version}`);
}

export function rowBytesForVersion(version: number): number {
  if (version === FEATURE_VERSION) return PUBLIC_BYTES;
  if (version === FEATURE_VERSION_V2) return PUBLIC_BYTES_V2;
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

/** 从玩家视角构建一个批次，按特征版本自动编码 64 通道 (V1) 或 80 通道 (V2)。 */
export function encodeBatch(views: PlayerView[], table: SuitTable, featureVersion = FEATURE_VERSION) {
  if (views.length === 0) throw new Error('空批次');
  const ch = channelsForVersion(featureVersion);
  const bytes = rowBytesForVersion(featureVersion);
  const features = new Float32Array(views.length * ch * 27);
  const legal_action_mask = new Float32Array(views.length * ACTION_COUNT);
  const row = new Uint8Array(bytes);
  for (let i = 0; i < views.length; i++) {
    if (featureVersion === FEATURE_VERSION_V2) {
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
  return { features, legal_action_mask, batch: views.length, channels: ch };
}
