import { ACTION_COUNT, ACTION_ID } from '../engine/RuleAdapter.ts';
import type { PlayerView } from '../features/encoder.ts';
import { countTiles, is258, tileLabel } from '../../shared/mahjongRules.ts';
import {
  computeGradeFromMetrics,
  computePhaseStatsFromDecisions,
  describePromisingRoutes,
} from '../../shared/reviewHandAnalysis.ts';
import type {
  AIActionCandidate,
  AIDecisionRating,
  AIReviewGrade,
  AIReviewPhaseStat,
  PaipuAIDecisionReview,
  ReviewUkeireSummary,
} from '../../shared/types.ts';

export interface ReviewCoachPrediction {
  value: number;
  actionQ?: Float32Array;
  danger?: Float32Array;
  meldPlan?: Float32Array;
  oppTenpai?: Float32Array;
  oppThreat?: Float32Array;
  worldWeights?: Float32Array;
  worldQ?: Float32Array;
  searchGain?: number;
  searchFlipProb?: number;
  thinkBudget?: number;
}

export interface DecisionCoachResult {
  qLoss?: number;
  playerDanger?: number;
  top1Danger?: number;
  coachTags: string[];
  coachComment: string;
}

export interface RoundCoachSummaryResult {
  coachSummary: string;
  keyTurningStep?: number;
  totalQLoss: number;
  avgQLoss: number;
  grade: AIReviewGrade;
  phaseStats: AIReviewPhaseStat[];
}

const REL_NAMES = ['下家', '对家', '上家'] as const;

function isDiscardId(id: number): boolean {
  return id >= 0 && id < 54;
}

function isTingDiscardId(id: number): boolean {
  return id >= ACTION_ID.ting && id < ACTION_ID.an_gang;
}

function isCallId(id: number): boolean {
  return id >= ACTION_ID.chi_low && id <= ACTION_ID.peng;
}

function isKaiShaiId(id: number): boolean {
  return id >= ACTION_ID.kai_shai && id < ACTION_ID.midway_sixi;
}

function isAnGangId(id: number): boolean {
  return id >= ACTION_ID.an_gang && id < ACTION_ID.bu_gang;
}

function isBuGangId(id: number): boolean {
  return id >= ACTION_ID.bu_gang && id < ACTION_ID.kai_shai;
}

function isGangBuZhangId(id: number): boolean {
  return isAnGangId(id) || isBuGangId(id) || id === ACTION_ID.gang;
}

function isSixiId(id: number): boolean {
  return id >= ACTION_ID.midway_sixi && id < ACTION_ID.chi_low;
}

/** 已有 3 组副露时再吃/碰即可成型长沙「全求人」大胡（免 258 将且支持点炮胡）。 */
function isQuanqiurenCallOpportunity(view: PlayerView, actionId: number): boolean {
  const me = view.players[view.seatIndex];
  return Boolean(me && me.melds.length === 3 && view.turnPhase === 'react' && isCallId(actionId));
}

/** 判断玩家切牌是否拆掉了手里唯一的 2/5/8 将对，而 AI 首选保留了该将牌（排除将将胡/七对等特殊大胡结构）。 */
function detectBrokenOnly258Pair(
  view: PlayerView,
  playerActionId: number,
  top1Id: number,
): boolean {
  if (!isDiscardId(playerActionId) || !isDiscardId(top1Id)) return false;
  const me = view.players[view.seatIndex];
  if (!me || me.melds.length >= 4) return false;
  const counts = countTiles(view.hand);
  if (view.drawnTile !== null) counts[view.drawnTile]++;
  const pTile = playerActionId % 27;
  const tTile = top1Id % 27;
  if (!is258(pTile) || counts[pTile] !== 2) return false;
  if (is258(tTile) && counts[tTile] === 2) return false;

  let pairs258 = 0;
  let totalPairs = 0;
  let count258Tiles = 0;
  let totalTiles = 0;
  for (let t = 0; t < 27; t++) {
    const c = counts[t];
    if (!c) continue;
    totalTiles += c;
    if (c >= 2) totalPairs++;
    if (is258(t)) {
      count258Tiles += c;
      if (c >= 2) pairs258++;
    }
  }
  // 将将胡雏形或七小对多对子牌型不套用平胡 258 将限制
  if (pairs258 !== 1 || totalPairs >= 5 || (totalTiles >= 8 && count258Tiles >= totalTiles - 2)) {
    return false;
  }
  return true;
}

function pct(prob: number): string {
  return `${Math.round(Math.max(0, Math.min(1, prob)) * 100)}%`;
}

/** 找出最有威胁的一家对手（优先用 Gen 5.0 听牌/大胡威胁头，缺省回退公开副露/锁听启发）。 */
function detectTopThreatOpponent(
  view: PlayerView,
  pred: ReviewCoachPrediction,
): { name: string; tenpaiProb: number; isDahu: boolean } | null {
  let best: { name: string; score: number; tenpaiProb: number; isDahu: boolean } | null = null;
  for (let rel = 0; rel < 3; rel++) {
    const opp = view.players[(view.seatIndex + rel + 1) % 4];
    if (!opp) continue;
    const tp = pred.oppTenpai?.[rel] ?? (opp.isKaiShaiLocked ? 0.98 : opp.melds.length >= 3 ? 0.65 : opp.melds.length === 2 ? 0.35 : 0);
    const th = pred.oppThreat?.[rel] ?? 0;
    const singleSuitMelds =
      opp.melds.length >= 2 &&
      new Set(opp.melds.flatMap((m) => m.tiles).map((t) => Math.floor(t / 9))).size === 1;
    const isDahu = th >= 0.42 || singleSuitMelds;
    const score = tp + (isDahu ? 0.25 : 0) + (opp.isKaiShaiLocked ? 0.3 : 0);
    if (score >= 0.45 && (!best || score > best.score)) {
      best = { name: REL_NAMES[rel], score, tenpaiProb: tp, isDahu };
    }
  }
  return best ? { name: best.name, tenpaiProb: best.tenpaiProb, isDahu: best.isDahu } : null;
}

/** 读取 2-ply 副露计划头：预判执行某吃碰动作后下一步最可能切出的牌及其点炮风险。 */
function inspectCallFollowup(
  callActionId: number,
  pred: ReviewCoachPrediction,
): { tileName: string; danger: number } | null {
  if (!isCallId(callActionId) || !pred.meldPlan || pred.meldPlan.length < 108) return null;
  const slot = callActionId - ACTION_ID.chi_low;
  const base = slot * 27;
  let bestTile = -1;
  let bestP = 0;
  for (let t = 0; t < 27; t++) {
    const p = pred.meldPlan[base + t];
    if (p > bestP) {
      bestP = p;
      bestTile = t;
    }
  }
  if (bestTile < 0 || bestP < 0.12) return null;
  const danger = pred.danger && pred.danger.length >= 27 ? pred.danger[bestTile] : 0;
  return { tileName: tileLabel(bestTile), danger };
}

/** 判断本手是否为「关键胜负手」：优先兼容现有 Gen 4.1/4.2 的 actionQ 跨度与对手高压信号，同时保留 searchGain 兼容。 */
function detectCriticalSplit(
  view: PlayerView,
  pred: ReviewCoachPrediction,
  top1Id: number,
  threatOpp: { name: string; tenpaiProb: number; isDahu: boolean } | null,
): boolean {
  if (
    (pred.searchGain !== undefined && pred.searchGain >= 0.18) ||
    (pred.thinkBudget !== undefined && pred.thinkBudget >= 0.45)
  ) {
    return true;
  }
  const q = pred.actionQ && pred.actionQ.length >= ACTION_COUNT ? pred.actionQ : undefined;
  if (!q || view.legalActionIds.length < 2) return false;
  const topQ = q[top1Id];
  let secondQ = -Infinity;
  let worstQ = Infinity;
  for (const id of view.legalActionIds) {
    const v = q[id];
    if (!Number.isFinite(v)) continue;
    if (v < worstQ) worstQ = v;
    if (id !== top1Id && v > secondQ) secondQ = v;
  }
  if (!Number.isFinite(topQ)) return false;
  const topGap = Number.isFinite(secondQ) ? topQ - secondQ : 0;
  const fullSpread = Number.isFinite(worstQ) ? topQ - worstQ : 0;
  if (topGap >= 1.45) return true;
  if (fullSpread >= 4.2 && (threatOpp !== null || view.wallRemaining <= 24)) return true;
  return false;
}

/** 生成单手决策的「人话复盘教练」标签与点评，全面兼容 Gen 4.1 / Gen 4.2 / Gen 6 输出头与长沙特色规则。 */
export function buildDecisionCoach(input: {
  view: PlayerView;
  pred: ReviewCoachPrediction;
  playerActionId: number;
  playerActionLabel: string;
  top1: AIActionCandidate;
  rating: AIDecisionRating;
  logitGap: number;
  playerUkeire?: ReviewUkeireSummary;
  top1Ukeire?: ReviewUkeireSummary;
}): DecisionCoachResult {
  const {
    view,
    pred,
    playerActionId,
    playerActionLabel,
    top1,
    rating,
    logitGap,
    playerUkeire,
    top1Ukeire,
  } = input;
  const tags: string[] = [];
  const reasons: string[] = [];

  const q = pred.actionQ && pred.actionQ.length >= ACTION_COUNT ? pred.actionQ : undefined;
  const rawQLoss = q ? q[top1.id] - q[playerActionId] : undefined;
  const qLoss =
    rawQLoss !== undefined && Number.isFinite(rawQLoss)
      ? Number(Math.max(0, rawQLoss).toFixed(2))
      : undefined;

  const danger = pred.danger && pred.danger.length >= 27 ? pred.danger : undefined;
  const playerDanger =
    danger && isDiscardId(playerActionId) ? Number(danger[playerActionId % 27].toFixed(4)) : undefined;
  const top1Danger =
    danger && isDiscardId(top1.id) ? Number(danger[top1.id % 27].toFixed(4)) : undefined;

  const threatOpp = detectTopThreatOpponent(view, pred);
  const cvarOffset = 3 * ACTION_COUNT;
  const hasWorldCvar = Boolean(pred.worldQ && pred.worldQ.length >= 4 * ACTION_COUNT);
  const cvarGap = hasWorldCvar
    ? pred.worldQ![cvarOffset + top1.id] - pred.worldQ![cvarOffset + playerActionId]
    : 0;
  const highRiskWorld = Boolean(
    (pred.worldWeights && pred.worldWeights.length >= 4 && pred.worldWeights[2] >= 0.32) ||
      (threatOpp?.isDahu && threatOpp.tenpaiProb >= 0.5),
  );
  const isCriticalSplit = detectCriticalSplit(view, pred, top1.id, threatOpp);

  // 1) 硬失误：漏胡
  if (view.legal_action_mask[ACTION_ID.hu] > 0.5 && playerActionId !== ACTION_ID.hu) {
    tags.push('漏胡失误');
    return {
      qLoss,
      playerDanger,
      top1Danger,
      coachTags: tags,
      coachComment: '本手已经可以直接胡牌，放弃胡牌白白损失确定收益，建议有胡必胡。',
    };
  }

  // 2) 与 AI 一选完全一致：给出简短正向肯定（点出精彩防守 / 听牌 / 开骰 / 海底 / 起手胡 / 果断副露）
  if (rating === 'match') {
    if (isCriticalSplit) tags.push('关键胜负手');
    if (isKaiShaiId(playerActionId)) {
      tags.push('果断开骰');
      return {
        qLoss: 0,
        playerDanger,
        top1Danger,
        coachTags: tags.slice(0, 2),
        coachComment: `「${playerActionLabel}」果断锁听搏双张杠上开花，听口与收益平衡极佳。`,
      };
    }
    if (playerActionId === ACTION_ID.haidi) {
      tags.push('海底博弈');
      return {
        qLoss: 0,
        playerDanger,
        top1Danger,
        coachTags: tags.slice(0, 2),
        coachComment: '果断「摸海底」搏海底捞月双鸟大胡，与 AI 判断完全一致。',
      };
    }
    if (playerActionId === ACTION_ID.qishou_hu || isSixiId(playerActionId)) {
      tags.push('即时奖收割');
      return {
        qLoss: 0,
        playerDanger,
        top1Danger,
        coachTags: tags.slice(0, 2),
        coachComment: `「${playerActionLabel}」稳稳收下长沙即时奖分，思路清晰。`,
      };
    }
    if (isDiscardId(playerActionId) && danger) {
      let maxOtherDanger = 0;
      for (const id of view.legalActionIds) {
        if (isDiscardId(id) && id !== playerActionId) {
          const d = danger[id % 27];
          if (d > maxOtherDanger) maxOtherDanger = d;
        }
      }
      if (maxOtherDanger >= 0.22 && (playerDanger ?? 0) <= maxOtherDanger - 0.12) {
        tags.push('精准防守');
        const oppHint = threatOpp ? `面对${threatOpp.name}${threatOpp.isDahu ? '大胡' : ''}听牌压力，` : '';
        return {
          qLoss: 0,
          playerDanger,
          top1Danger,
          coachTags: tags.slice(0, 2),
          coachComment: `${oppHint}果断切出更安全的「${playerActionLabel}」，成功避开高危炮牌（危险牌放铳率高达 ${pct(maxOtherDanger)}）。`,
        };
      }
    }
    if (isTingDiscardId(playerActionId)) {
      tags.push('果断听牌');
      return {
        qLoss: 0,
        playerDanger,
        top1Danger,
        coachTags: tags.slice(0, 2),
        coachComment: `「${playerActionLabel}」与 AI 思路一致，先手听牌节奏漂亮。`,
      };
    }
    if (isCallId(playerActionId)) {
      if (isQuanqiurenCallOpportunity(view, playerActionId)) {
        tags.push('全求人成型');
        return {
          qLoss: 0,
          playerDanger,
          top1Danger,
          coachTags: tags.slice(0, 2),
          coachComment: `「${playerActionLabel}」果断落地第 4 组副露成型「全求人」大胡，可点炮胡且免 258 将限制，节奏极佳。`,
        };
      }
      const follow = inspectCallFollowup(playerActionId, pred);
      tags.push('副露精准');
      const followHint = follow ? `副露后顺手切 ${follow.tileName} 衔接顺畅。` : '提速与收益平衡得很好。';
      return {
        qLoss: 0,
        playerDanger,
        top1Danger,
        coachTags: tags.slice(0, 2),
        coachComment: `「${playerActionLabel}」抓机会很准，${followHint}`,
      };
    }
    return {
      qLoss: 0,
      playerDanger,
      top1Danger,
      coachTags: tags.slice(0, 2),
      coachComment: isCriticalSplit
        ? `高难度关键分歧局，你的「${playerActionLabel}」与 AI 深度评估完全一致。`
        : `思路与 AI 一致，稳步推进。`,
    };
  }

  // 3) 分歧局面：按「长沙特殊动作 -> 放铳风险 -> 吃碰 2-ply -> 258将/大胡路线/好形 -> 听牌 -> 下尾风险 -> 期望分差」组织点评
  if (isCriticalSplit) tags.push('关键胜负手');

  // 3-0) 长沙特色动作：起手胡 / 四喜 / 开骰锁听 / 杠补张 / 摸海底
  if (top1.id === ACTION_ID.qishou_hu && playerActionId === ACTION_ID.pass) {
    tags.push('错失起手胡');
    reasons.push('起手胡摇骰即得确定奖分，AI 建议直接「起手胡」拿稳收益');
  } else if (isSixiId(top1.id) && !isSixiId(playerActionId)) {
    tags.push('错失四喜');
    reasons.push(`当前可报「${top1.label}」直接摇骰拿即时奖，放弃白白少赚一笔`);
  } else if (isKaiShaiId(playerActionId) && !isKaiShaiId(top1.id)) {
    tags.push('开骰过激');
    const oppHint = threatOpp ? `此时${threatOpp.name}已有听牌压力，` : '';
    reasons.push(
      `${oppHint}盲目「${playerActionLabel}」锁听后失去防守换张弹性且面临杠上炮风险，AI 更推荐「${top1.label}」`,
    );
  } else if (isKaiShaiId(top1.id) && !isKaiShaiId(playerActionId)) {
    tags.push('错失开骰');
    reasons.push(
      `本手听口质量足够，AI 推荐果断「${top1.label}」亮双张搏杠上开花大胡，收益远高于「${playerActionLabel}」`,
    );
  } else if (isBuGangId(playerActionId) && !isBuGangId(top1.id)) {
    tags.push('加杠风险');
    reasons.push(
      `此时「${playerActionLabel}」存在被抢杠胡大胡的风险${threatOpp ? `（${threatOpp.name}已具听牌迹象）` : ''}，AI 建议稳一手改选「${top1.label}」`,
    );
  } else if (isGangBuZhangId(playerActionId) && !isGangBuZhangId(top1.id)) {
    tags.push('杠牌欠佳');
    reasons.push(`此时「${playerActionLabel}」会拆掉好形结构或暴露信息，AI 更偏向「${top1.label}」`);
  } else if (isGangBuZhangId(top1.id) && !isGangBuZhangId(playerActionId)) {
    tags.push('错失杠补');
    reasons.push(`AI 更推荐「${top1.label}」多摸一张尾墩牌加速成型并争取大胡机会`);
  } else if (view.turnPhase === 'haidi') {
    if (playerActionId === ACTION_ID.haidi && top1.id === ACTION_ID.pass) {
      tags.push('海底放炮险');
      reasons.push(
        `海底牌落河若被他家胡出将触发海底炮双鸟重罚，本手听口不够宽，AI 建议稳妥「过」保分`,
      );
    } else if (playerActionId === ACTION_ID.pass && top1.id === ACTION_ID.haidi) {
      tags.push('错失海底');
      reasons.push('当前听口较好且海底捞月带双鸟高额收益，AI 推荐果断「摸海底」一搏');
    }
  }

  // 3a) 出牌点炮风险对比
  if (
    playerDanger !== undefined &&
    top1Danger !== undefined &&
    playerDanger >= 0.16 &&
    playerDanger - top1Danger >= 0.08
  ) {
    tags.push('防炮提醒');
    const oppPrefix = threatOpp
      ? `${threatOpp.name}${threatOpp.isDahu ? '有大胡听牌威胁' : '大概率已听牌'}，`
      : highRiskWorld
        ? '场上已进入大胡高危局，'
        : '';
    const kamoNote = view.settings.kamoMode ? '（卡摸局点炮必是大胡，失分极重）' : '';
    reasons.push(
      `${oppPrefix}你切「${playerActionLabel}」点炮风险偏高（约 ${pct(playerDanger)}）${kamoNote}，AI 更推荐切更安全的「${top1.label}」（约 ${pct(top1Danger)}）`,
    );
  } else if (
    playerDanger !== undefined &&
    top1Danger !== undefined &&
    top1Danger - playerDanger >= 0.08 &&
    rating !== 'good'
  ) {
    tags.push('偏于保守');
    reasons.push(
      `这手不必过度避险，AI 认为「${top1.label}」虽略带风险（约 ${pct(top1Danger)}）但牌效与和牌收益明显更高`,
    );
  }

  // 3b) 吃碰 vs 过（带 2-ply 下一打风险透视）
  if (isCallId(playerActionId) && top1.id === ACTION_ID.pass) {
    tags.push('吃碰后患');
    const follow = inspectCallFollowup(playerActionId, pred);
    if (follow && follow.danger >= 0.15) {
      reasons.push(
        `强行「${playerActionLabel}」后下一步大概率被迫切 ${follow.tileName}（点炮率约 ${pct(follow.danger)}），容易进退两难，AI 建议先「过」`,
      );
    } else {
      reasons.push(
        `此时「${playerActionLabel}」会破坏手牌弹性或门清大胡潜力，AI 倾向先「过」保留更好路线`,
      );
    }
  } else if (playerActionId === ACTION_ID.pass && isCallId(top1.id)) {
    const follow = inspectCallFollowup(top1.id, pred);
    const followTip =
      follow && follow.danger < 0.12 ? `，副露后顺手切 ${follow.tileName} 也较安全` : '';
    if (isQuanqiurenCallOpportunity(view, top1.id)) {
      tags.push('全求人机会');
      reasons.push(
        `已副露 3 组，AI 更推荐果断「${top1.label}」成型「全求人」大胡（可点炮胡且免 258 将限制）${followTip}`,
      );
    } else {
      tags.push('错失副露');
      reasons.push(`AI 更推荐果断「${top1.label}」抢听提速${followTip}`);
    }
  }

  // 3b-2) 拆掉手里唯一 2/5/8 将对提醒（长沙平胡硬约束）
  if (rating !== 'good' && detectBrokenOnly258Pair(view, playerActionId, top1.id)) {
    tags.push('保258将');
    reasons.push(
      `你拆掉了手里唯一的 2/5/8 将对，长沙麻将平胡必须 2/5/8 作将，AI 更推荐保留将牌改选「${top1.label}」`,
    );
  }

  // 3b-3) 五路线大胡差距 & 1向听二阶好形率对比
  if (playerUkeire && top1Ukeire && rating !== 'good') {
    const aiBig = describePromisingRoutes(top1Ukeire.routes)[0];
    const myBig = describePromisingRoutes(playerUkeire.routes)[0];
    if (
      aiBig &&
      aiBig.shanten <= 1 &&
      (!myBig || aiBig.shanten < myBig.shanten) &&
      !tags.includes('防炮提醒')
    ) {
      tags.push('大胡路线');
      reasons.push(
        `改选「${top1.label}」可保留「${aiBig.label}」${aiBig.shanten === 0 ? '听牌' : `${aiBig.shanten}向听`}大胡机会${view.settings.kamoMode ? '（卡摸局大胡可抓炮价值极高）' : ''}`,
      );
    } else if (
      playerUkeire.shanten === 1 &&
      top1Ukeire.shanten === 1 &&
      playerUkeire.goodShapeRate !== undefined &&
      top1Ukeire.goodShapeRate !== undefined &&
      top1Ukeire.goodShapeRate - playerUkeire.goodShapeRate >= 0.16 &&
      !tags.includes('防炮提醒')
    ) {
      tags.push('好形取舍');
      reasons.push(
        `虽同为 1 向听，但「${top1.label}」听牌后两面好形率约 ${pct(top1Ukeire.goodShapeRate)}，明显高于你选的 ${pct(playerUkeire.goodShapeRate)}`,
      );
    }
  }

  // 3c) 错失先手听牌
  if (isTingDiscardId(top1.id) && !isTingDiscardId(playerActionId)) {
    tags.push('错失听牌');
    reasons.push(`「${top1.label}」可直接先手听牌，拖慢节奏会丧失先机`);
  }

  // 3d) 极端下尾风控（兼容旧 worldQ CVaR 与现有 Gen 4.1/4.2 大胡高压防炮）
  if (
    (cvarGap >= 1.2 || (highRiskWorld && (playerDanger ?? 0) >= 0.2 && (qLoss ?? 0) >= 1.4)) &&
    !tags.includes('防炮提醒')
  ) {
    tags.push('下尾风险');
    reasons.push('在最坏防守情景（防大胡点炮）下，你的走法抗风险能力明显弱于 AI 推荐');
  }

  // 3e) 量化收益差兜底说明
  if (qLoss !== undefined && qLoss >= 0.35) {
    reasons.push(`综合预期净分少赚约 ${qLoss.toFixed(1)} 分`);
  } else if (reasons.length === 0) {
    if (rating === 'good') {
      reasons.push(
        `「${playerActionLabel}」也是合理路线，与 AI 首选「${top1.label}」差距很小，属于风格取舍`,
      );
    } else if (logitGap >= 2.5) {
      reasons.push(
        `相比「${playerActionLabel}」，AI 强烈偏向「${top1.label}」，牌效与进张衔接明显更优`,
      );
    } else {
      reasons.push(`AI 更看好「${top1.label}」的后续牌效与听牌质量`);
    }
  }

  return {
    qLoss,
    playerDanger,
    top1Danger,
    coachTags: tags.slice(0, 3),
    coachComment: `${reasons.join('；')}。`,
  };
}

/** 汇总整局复盘教练总评，直接点出综合评级、最大转折手与最该优先改进的习惯。 */
export function buildRoundCoachSummary(decisions: readonly PaipuAIDecisionReview[]): RoundCoachSummaryResult {
  if (decisions.length === 0) {
    return {
      coachSummary: '本局无自由决策可复盘。',
      totalQLoss: 0,
      avgQLoss: 0,
      grade: 'S',
      phaseStats: [],
    };
  }

  const total = decisions.length;
  const matches = decisions.filter((d) => d.rating === 'match').length;
  const blunders = decisions.filter((d) => d.rating === 'blunder');
  const inaccuracies = decisions.filter((d) => d.rating === 'inaccuracy');
  const agreeRate = matches / total;
  const agreePct = Math.round(agreeRate * 100);
  const totalQLoss = Number(
    decisions
      .reduce((acc, d) => acc + (d.rating === 'match' ? 0 : (d.qLoss ?? 0)), 0)
      .toFixed(2),
  );
  const avgQLoss = Number((totalQLoss / total).toFixed(3));
  const grade = computeGradeFromMetrics(avgQLoss, agreeRate, blunders.length, total);
  const phaseStats = computePhaseStatsFromDecisions(decisions);

  // 找最值得复盘的最大转折手（优先看恶手/疑问手里 qLoss 或 logitGap 最大的那手）
  const mistakePool = [...blunders, ...inaccuracies];
  let worst: PaipuAIDecisionReview | undefined;
  let worstScore = -1;
  for (const d of mistakePool) {
    const sc = (d.qLoss ?? 0) * 1.4 + d.logitGap + (d.rating === 'blunder' ? 3.0 : 0);
    if (sc > worstScore) {
      worstScore = sc;
      worst = d;
    }
  }

  const parts: string[] = [];
  if (blunders.length === 0 && inaccuracies.length === 0) {
    parts.push(`综合评级 ${grade}！本局发挥堪称教科书，${total} 手自由决策零恶手、零疑问手（AI 一选一致率 ${agreePct}%）。`);
  } else if (blunders.length === 0) {
    parts.push(
      `综合评级 ${grade}，本局整体稳健（一致率 ${agreePct}%），零恶手，仅 ${inaccuracies.length} 处细节疑问手可进一步打磨。`,
    );
  } else {
    parts.push(
      `综合评级 ${grade}，本局一致率 ${agreePct}%，出现 ${blunders.length} 手明显恶手与 ${inaccuracies.length} 手疑问手。`,
    );
  }

  if (worst) {
    const lossText =
      worst.qLoss !== undefined && worst.qLoss >= 0.4
        ? `（预期少赚约 ${worst.qLoss.toFixed(1)} 分）`
        : '';
    parts.push(
      `最大转折在第 ${worst.step} 手：你选「${worst.playerActionLabel}」，AI 更推荐「${worst.top1.label}」${lossText}。`,
    );
  }

  // 统计最常出现的失误主题给出一条聚焦建议
  const tagCounts = new Map<string, number>();
  for (const d of mistakePool) {
    for (const tag of d.coachTags ?? []) {
      if (tag === '关键胜负手') continue;
      tagCounts.set(tag, (tagCounts.get(tag) ?? 0) + 1);
    }
  }
  let topTag = '';
  let topCnt = 0;
  for (const [t, c] of tagCounts.entries()) {
    if (c > topCnt) {
      topTag = t;
      topCnt = c;
    }
  }
  if (topTag === '防炮提醒' || topTag === '下尾风险') {
    parts.push('复盘重点：中后盘对手显露听牌/大胡迹象时，多留意生张点炮率，果断切安全张兜底。');
  } else if (topTag === '吃碰后患') {
    parts.push('复盘重点：吃碰前先想好下一手切哪张，避免副露后被迫拆安全牌送炮。');
  } else if (topTag === '保258将') {
    parts.push('复盘重点：平胡路线注意保留 2/5/8 将对，无大胡把握时尽量不要轻易拆掉唯一将牌。');
  } else if (topTag === '全求人机会') {
    parts.push('复盘重点：已有 3 组副露时留意吃碰成型「全求人」大胡的机会，抢下点炮胡与高番收益。');
  } else if (topTag === '大胡路线' || topTag === '好形取舍') {
    parts.push('复盘重点：同向听优先兼顾大胡路线（清一色/将将胡/七对/碰碰胡）与两面好形听口。');
  } else if (topTag === '开骰过激' || topTag === '错失开骰' || topTag === '加杠风险') {
    parts.push('复盘重点：开骰锁听与加杠前评估听口宽窄与对手威胁，进退有度。');
  } else if (topTag === '错失副露' || topTag === '错失听牌') {
    parts.push('复盘重点：好型机会该吃碰/听牌时可以更果断，抢占先手速度。');
  }

  return {
    coachSummary: parts.join(' '),
    keyTurningStep: worst?.step,
    totalQLoss,
    avgQLoss,
    grade,
    phaseStats,
  };
}
