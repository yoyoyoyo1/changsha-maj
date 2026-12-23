import {
  rankAIDiscards,
  type AIObservation,
  type AIOpponentPublicInfo,
  type RankedDiscardCandidate,
} from './mahjongAI.ts';
import type { RoomStateSnapshot, TileCode } from './types.ts';

export interface TrainingDiscardEval extends RankedDiscardCandidate {
  /** 本局综合和牌概率估算（0..1，严格仅基于桌面公开信息与剩余牌墙推导） */
  winProb: number;
  /** 与 AI 一选的胜率差值（候选胜率 - AI 一选胜率） */
  winProbDiff: number;
  /** 1-based 排名（1 为 AI 一选） */
  rank: number;
  /** 简短对比诊断标签 */
  verdict: string;
}

export interface TrainingTurnAdvice {
  best: TrainingDiscardEval;
  candidates: TrainingDiscardEval[];
  byTile: Map<TileCode, TrainingDiscardEval>;
}

export function formatShantenLabel(shanten: number): string {
  if (shanten <= 0) return '听牌';
  return `${shanten}向听`;
}

/** 精确无放回抽样：在 pool 张未知牌里含 targets 张目标牌，连续摸 draws 张至少摸到 1 张的概率。 */
function hypergeomHitProb(targets: number, draws: number, pool: number): number {
  if (targets <= 0 || draws <= 0 || pool <= 0) return 0;
  if (targets >= pool) return 1;
  const steps = Math.min(draws, pool);
  let miss = 1;
  for (let i = 0; i < steps; i++) {
    const remPool = pool - i;
    if (targets >= remPool) return 1;
    miss *= (remPool - targets) / remPool;
  }
  return Math.max(0, Math.min(1, 1 - miss));
}

/** 听牌状态下在剩余 myDraws 轮自摸 + oppDraws 次对手摸打中完成和牌的原始概率。 */
function tenpaiCompletionProb(
  waits: number,
  catchableWaits: number,
  myDraws: number,
  oppDraws: number,
  unseenPool: number,
): number {
  if (waits <= 0 || unseenPool <= 0) return 0;
  const pSelf = hypergeomHitProb(waits, myDraws, unseenPool);
  // 对手摸到并打出目标牌的平均释放率（考虑对手拆搭/安全牌偏好）
  const catchRatePerOppDraw = Math.min(0.85, (Math.max(0, catchableWaits) / unseenPool) * 0.42);
  const pCatch = catchableWaits > 0 && oppDraws > 0 ? 1 - Math.pow(1 - catchRatePerOppDraw, oppDraws) : 0;
  return 1 - (1 - pSelf) * (1 - pCatch);
}

/**
 * 估算打出某张牌后的单局和牌概率（0..0.94）。
 * 完全基于公开信息：当前向听数、剩余有效进张、大胡可抓炮数、剩余牌墙与对手副露/锁听竞争压力。
 */
export function estimateDiscardWinProbability(params: {
  shanten: number;
  ukeireCount: number;
  catchableCount: number;
  daHuUkeireCount: number;
  danger: number;
  wallRemaining: number;
  kamoMode: boolean;
  opponents: readonly Pick<AIOpponentPublicInfo, 'melds' | 'isKaiShaiLocked'>[];
}): number {
  const {
    shanten,
    ukeireCount,
    catchableCount,
    daHuUkeireCount,
    danger,
    wallRemaining,
    kamoMode,
    opponents,
  } = params;

  const wall = Math.max(0, wallRemaining);
  // 未知牌池 = 剩余牌墙 + 三家暗手约 39 张
  const unseenPool = Math.max(1, wall + 39);
  const myDraws = Math.max(1, Math.ceil(wall / 4));
  const oppDraws = Math.max(0, wall - myDraws);

  let pFinish = 0;

  if (shanten <= 0) {
    if (ukeireCount <= 0) {
      return 0;
    }
    const effectiveCatch = kamoMode ? catchableCount : ukeireCount;
    pFinish = tenpaiCompletionProb(ukeireCount, effectiveCatch, myDraws, oppDraws, unseenPool);
  } else if (shanten === 1) {
    if (ukeireCount <= 0) {
      pFinish = 0.008;
    } else {
      // 离散卷积：第 k 巡进张听牌后，在余下 (myDraws - k) 巡内和牌
      let pStillOneShanten = 1;
      let acc = 0;
      const estWaits = Math.max(3.0, Math.min(8.5, 2.8 + ukeireCount * 0.22));
      const catchRatio = kamoMode ? (daHuUkeireCount > 0 ? 0.45 : 0.12) : 0.88;
      const estCatch = estWaits * catchRatio;

      for (let k = 1; k <= myDraws; k++) {
        const poolAtK = Math.max(1, unseenPool - (k - 1) * 4);
        const stepHit = Math.min(0.92, ukeireCount / poolAtK);
        const pEnterTenpaiAtK = pStillOneShanten * stepHit;
        pStillOneShanten *= 1 - stepHit;

        const remMy = Math.max(0, myDraws - k);
        const remOpp = Math.max(0, oppDraws - k * 3);
        const remPool = Math.max(1, poolAtK - 4);
        // 哪怕最后一巡听牌，仍有机会在对手最后几打抓炮
        const pWinGivenTenpai = tenpaiCompletionProb(estWaits, estCatch, remMy, remOpp, remPool);
        acc += pEnterTenpaiAtK * pWinGivenTenpai;
      }
      pFinish = acc;
    }
  } else {
    // 2 向听及以上：每推进一步有效进张自然收窄（如 3向听→2向听→1向听→听牌和出），用调和平均速率估算多步到达概率
    const stageTargets: number[] = [Math.max(1, ukeireCount)];
    for (let step = 1; step < shanten; step++) {
      const frac = step / shanten;
      stageTargets.push(Math.max(4, ukeireCount * (1 - 0.58 * frac)));
    }
    const finalStageWaits = kamoMode ? (daHuUkeireCount > 0 ? 7.2 : 5.4) : 7.8;
    stageTargets.push(finalStageWaits);

    let invSum = 0;
    for (const t of stageTargets) invSum += 1 / Math.max(1, t);
    const harmonicTargets = stageTargets.length / invSum;
    const baseRate = Math.max(0.012, Math.min(0.55, harmonicTargets / unseenPool));
    const meldBoost = kamoMode && daHuUkeireCount === 0 ? 1.12 : 1.24;
    const mu = myDraws * baseRate * meldBoost;

    // P(Poisson(mu) >= shanten + 1) = 1 - e^-mu * sum_{j=0}^{shanten} mu^j / j!
    let cdf = 0;
    let term = Math.exp(-mu);
    for (let j = 0; j <= shanten; j++) {
      cdf += term;
      term *= mu / (j + 1);
    }
    pFinish = Math.max(0, Math.min(1, 1 - cdf));
  }

  // 对手推进竞争折扣（对手副露越多 / 已锁听，抢先和牌概率越高）
  let oppPressure = 0;
  for (const opp of opponents) {
    oppPressure += 0.08 + opp.melds.length * 0.07 + (opp.isKaiShaiLocked ? 0.34 : 0);
  }
  const raceWeight = shanten <= 0 ? 0.42 : shanten === 1 ? 0.72 : 1.05;
  const raceSurvival = 1 / (1 + oppPressure * raceWeight);

  // 当前打张的放炮生存率（危险度越高，本张直接点炮或送副露风险越大）
  const discardSurvival = Math.exp(-Math.max(0, danger) * 0.0085);

  const finalProb = pFinish * raceSurvival * discardSurvival;
  return Math.max(0, Math.min(0.94, Number.isFinite(finalProb) ? finalProb : 0));
}

function buildVerdict(cand: TrainingDiscardEval, best: TrainingDiscardEval): string {
  if (cand.tile === best.tile) return 'AI 一选';
  if (cand.shanten > best.shanten) return `退 ${cand.shanten - best.shanten} 向听`;
  if (cand.shanten < best.shanten) return '更快但风险偏高';
  if (cand.danger - best.danger >= 18) return '放炮风险偏高';
  if (best.ukeireCount - cand.ukeireCount >= 3) {
    return `少 ${best.ukeireCount - cand.ukeireCount} 张进张`;
  }
  if (Math.abs(cand.winProbDiff) <= 0.015) return '接近一选';
  return cand.winProbDiff < 0 ? '牌效略逊' : '可备选';
}

/**
 * 为当前出牌玩家生成训练模式分析：
 * - 返回 AI 一选（排名第 1 的打张）以及手牌每一张候选牌的和牌概率估算与对比结论。
 */
export function analyzeTrainingTurn(
  room: RoomStateSnapshot,
  seatIndex: number,
): TrainingTurnAdvice | null {
  if (room.phase !== 'playing' || room.turnPhase !== 'discard') return null;
  const me = room.players[seatIndex];
  if (!me || !me.hand) return null;
  if (me.mustDiscardDrawnTile || me.isKaiShaiLocked || (me.gangRevealTiles?.length ?? 0) > 0) {
    return null;
  }

  const fullLen = me.hand.length + (me.drawnTile !== null ? 1 : 0);
  if (fullLen % 3 !== 2) return null;

  const opponents: AIOpponentPublicInfo[] = room.players
    .filter((p) => p.seatIndex !== seatIndex)
    .map((p) => ({
      seatIndex: p.seatIndex,
      discards: p.discards,
      melds: p.melds.map((m) => (m.type === 'an_gang' ? { ...m, tiles: [] } : m)),
      isKaiShaiLocked: p.isKaiShaiLocked,
      gangRevealTiles: p.gangRevealTiles ?? [],
      qishouRevealTiles: p.qishouRevealTiles ?? [],
    }));

  const obs: AIObservation = {
    seatIndex,
    hand: me.hand,
    drawnTile: me.drawnTile,
    melds: me.melds,
    discards: me.discards,
    opponents,
    wallRemaining: room.wallRemaining,
    kamoMode: room.settings.kamoMode,
    breed: 'orange',
  };

  const ranked = rankAIDiscards(obs);
  if (ranked.length === 0) return null;

  const withProb: TrainingDiscardEval[] = ranked.map((c, idx) => ({
    ...c,
    winProb: estimateDiscardWinProbability({
      shanten: c.shanten,
      ukeireCount: c.ukeireCount,
      catchableCount: c.catchableCount,
      daHuUkeireCount: c.daHuUkeireCount,
      danger: c.danger,
      wallRemaining: room.wallRemaining,
      kamoMode: room.settings.kamoMode,
      opponents,
    }),
    winProbDiff: 0,
    rank: idx + 1,
    verdict: '',
  }));

  const best = withProb[0];
  const byTile = new Map<TileCode, TrainingDiscardEval>();
  for (const item of withProb) {
    item.winProbDiff = item.winProb - best.winProb;
    item.verdict = buildVerdict(item, best);
    byTile.set(item.tile, item);
  }

  return { best, candidates: withProb, byTile };
}
