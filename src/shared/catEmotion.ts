import { ACTION_ID } from '../mahjong-core/engine/actionSpace.ts';

/**
 * 猫的三种情绪（0–100）：由 AI 模型对该座位局面的判断换算而来，所有人都看得到。
 * - fear 恐惧：手里/要打的牌的放炮危险度
 * - hesitation 犹豫：最好的两个选择收益有多接近
 * - mood 心情：牌势（预期净分）+ 本巡摸牌带来的变化，50 为平静
 */
export interface SeatEmotion {
  fear: number;
  hesitation: number;
  mood: number;
}

/** 只用到座位视角里的这几项 */
export interface EmotionView {
  seatIndex: number;
  currentTurnSeat: number;
  turnPhase: string;
  hand: readonly number[];
  drawnTile: number | null;
  legal_action_mask: ArrayLike<number>;
}

/** 只用到模型输出里的这几项 */
export interface EmotionPrediction {
  id: number;
  value: number;
  logits?: ArrayLike<number>;
  actionQ?: ArrayLike<number>;
  danger?: ArrayLike<number>;
}

/** danger 是 sigmoid 放炮概率，0.30 以上就算极度紧张 */
const FEAR_FULL_DANGER = 0.3;
/** 前两名收益差每 0.6 分，犹豫衰减到 1/e */
const HESITATION_Q_SCALE = 0.6;
/** 心情 tanh 的尺度：raw = ±2.5 约对应 88 / 12 */
const MOOD_SCALE = 2.5;

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const round = (x: number) => Math.round(Math.min(100, Math.max(0, x)));

/** 打牌类动作（打牌 0–26、听牌打牌 27–53）对应的那张牌，其他动作返回 null */
function chosenDiscardTile(id: number): number | null {
  return id >= ACTION_ID.discard && id < ACTION_ID.an_gang ? id % 27 : null;
}

export function computeFear(view: EmotionView, pred: EmotionPrediction): number {
  const danger = pred.danger;
  if (!danger) return 0;
  const tiles = view.drawnTile === null ? view.hand : [...view.hand, view.drawnTile];
  let maxInHand = 0;
  for (const t of tiles) maxInHand = Math.max(maxInHand, danger[t] ?? 0);
  const discarding = view.turnPhase === 'discard' && view.currentTurnSeat === view.seatIndex;
  const chosen = discarding ? chosenDiscardTile(pred.id) : null;
  const raw = chosen === null ? maxInHand : 0.7 * (danger[chosen] ?? 0) + 0.3 * maxInHand;
  return round(clamp01(raw / FEAR_FULL_DANGER) * 100);
}

export function computeHesitation(view: EmotionView, pred: EmotionPrediction): number {
  const mask = view.legal_action_mask;
  const legal: number[] = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) legal.push(i);
  // 没得选或者能胡，都不用犹豫
  if (legal.length <= 1 || mask[ACTION_ID.hu]) return 0;

  const top2 = (score: (id: number) => number): [number, number] => {
    let a = -Infinity, b = -Infinity;
    for (const id of legal) {
      const s = score(id);
      if (s > a) { b = a; a = s; } else if (s > b) b = s;
    }
    return [a, b];
  };

  if (pred.actionQ) {
    const q = pred.actionQ;
    const [q1, q2] = top2((id) => q[id]);
    return round(Math.exp(-(q1 - q2) / HESITATION_Q_SCALE) * 100);
  }
  if (pred.logits) {
    // 兜底：合法动作上做温度 1.0 的 softmax，看前两名概率差
    const l = pred.logits;
    let max = -Infinity;
    for (const id of legal) max = Math.max(max, l[id]);
    let sum = 0;
    for (const id of legal) sum += Math.exp(l[id] - max);
    const [l1, l2] = top2((id) => l[id]);
    const p1 = Math.exp(l1 - max) / sum;
    const p2 = Math.exp(l2 - max) / sum;
    return round((1 - (p1 - p2)) * 100);
  }
  return 0;
}

/** deltaValue：本座位这次摸牌前后的 value 差，每局第一次为 0 */
export function computeMood(value: number, deltaValue: number): number {
  const raw = 0.6 * value + 0.4 * (deltaValue * 2.0);
  return round(50 + 50 * Math.tanh(raw / MOOD_SCALE));
}

export function computeSeatEmotion(view: EmotionView, pred: EmotionPrediction, deltaValue: number): SeatEmotion {
  return {
    fear: computeFear(view, pred),
    hesitation: computeHesitation(view, pred),
    mood: computeMood(pred.value, deltaValue),
  };
}
