import { ACTION_ID } from '../mahjong-core/engine/actionSpace.ts';
import { sortTiles, tileLabel } from '../shared/mahjongRules.ts';
import {
  collectKnownCounts,
  evaluateActionUkeire,
  formatShantenText,
} from '../shared/reviewHandAnalysis.ts';
import type {
  AIDecisionRating,
  HeqieActionOption,
  HeqieCategory,
  HeqieDifficulty,
  HeqieQuestionItem,
  Meld,
  ReviewOpponentContext,
  TileCode,
} from '../shared/types.ts';

// 牌码速查：0-8 一万~九万；9-17 一条~九条；18-26 一筒~九筒
// 258 将牌码：1(二万), 4(五万), 7(八万), 10(二条), 13(五条), 16(八条), 19(二筒), 22(五筒), 25(八筒)

export const HEQIE_CATEGORY_LABELS: Record<HeqieCategory, string> = {
  efficiency: '基础牌效',
  jiang258: '258将取舍',
  dahu: '大胡路线',
  kamo_compare: '卡摸对照',
  defense: '攻守防炮',
  calls: '副露与开骰',
  mistake: '牌谱错题本',
  daily: '每日一题',
  custom: '自由摆牌',
};

interface CuratedDiscardBlueprint {
  id: string;
  category: HeqieCategory;
  difficulty: HeqieDifficulty;
  title: string;
  prompt: string;
  kamoMode: boolean;
  birdCount: 0 | 2 | 4 | 6;
  wallRemaining: number;
  hand: TileCode[];
  drawnTile: TileCode;
  melds?: Meld[];
  opponents?: ReviewOpponentContext[];
  bestTile: TileCode;
  goodTiles?: TileCode[];
  dangerByTile?: Record<number, number>;
  trapByTile?: Record<number, string>;
  qLossOverride?: Record<number, number>;
  coachSummary: string;
  pairedQuestionId?: string;
  pairedHint?: string;
  sandboxSeed: number;
}

interface CuratedActionBlueprint {
  id: string;
  category: HeqieCategory;
  difficulty: HeqieDifficulty;
  title: string;
  prompt: string;
  turnPhase: 'discard' | 'react';
  kamoMode: boolean;
  birdCount: 0 | 2 | 4 | 6;
  wallRemaining: number;
  hand: TileCode[];
  drawnTile: TileCode | null;
  offeredTile?: TileCode;
  melds?: Meld[];
  opponents?: ReviewOpponentContext[];
  actions: {
    id: number;
    actionType: HeqieActionOption['actionType'];
    label: string;
    tile?: TileCode;
    chiPair?: [TileCode, TileCode];
    isTing?: boolean;
    prob: number;
    qLoss: number;
    danger?: number;
    rating: AIDecisionRating;
    trapTag?: string;
  }[];
  coachSummary: string;
  sandboxSeed: number;
}

function makeOpp(
  relSeat: 1 | 2 | 3,
  discards: TileCode[],
  melds: Meld[] = [],
  opts: { isKaiShaiLocked?: boolean; tenpaiProb?: number; threatLevel?: 'high' | 'medium' | 'low' } = {},
): ReviewOpponentContext {
  const relLabels: Record<1 | 2 | 3, '下家' | '对家' | '上家'> = { 1: '下家', 2: '对家', 3: '上家' };
  return {
    seatIndex: relSeat,
    relSeat,
    relLabel: relLabels[relSeat],
    score: 100,
    handCount: Math.max(1, 13 - melds.length * 3),
    discards,
    melds,
    isKaiShaiLocked: Boolean(opts.isKaiShaiLocked),
    ...(opts.tenpaiProb !== undefined ? { tenpaiProb: opts.tenpaiProb } : {}),
    threatLevel: opts.threatLevel ?? 'low',
  };
}

function buildDiscardQuestion(bp: CuratedDiscardBlueprint): HeqieQuestionItem {
  const hand = sortTiles(bp.hand);
  const melds = bp.melds ?? [];
  const opponents = bp.opponents ?? [makeOpp(1, []), makeOpp(2, []), makeOpp(3, [])];
  const known = collectKnownCounts(hand, bp.drawnTile, [
    { discards: [], melds },
    ...opponents.map((o) => ({ discards: o.discards, melds: o.melds })),
  ]);

  const full = [...hand, bp.drawnTile];
  const uniqueTiles = Array.from(new Set(full)).sort((a, b) => a - b);
  const goodSet = new Set(bp.goodTiles ?? []);

  const rawOptions: HeqieActionOption[] = uniqueTiles.map((tile) => {
    const ukeire = evaluateActionUkeire({
      hand,
      drawnTile: bp.drawnTile,
      melds,
      knownCounts: known,
      kamoMode: bp.kamoMode,
      actionType: 'discard',
      tile,
    });
    const isTing = ukeire?.shanten === 0;
    const id = isTing ? ACTION_ID.ting + tile : tile;
    const danger = bp.dangerByTile?.[tile];
    const isBest = tile === bp.bestTile;
    const isGood = goodSet.has(tile);

    let qLoss = bp.qLossOverride?.[tile];
    if (qLoss === undefined) {
      if (isBest) {
        qLoss = 0;
      } else if (isGood) {
        qLoss = 0.25;
      } else {
        const bestUk = evaluateActionUkeire({
          hand,
          drawnTile: bp.drawnTile,
          melds,
          knownCounts: known,
          kamoMode: bp.kamoMode,
          actionType: 'discard',
          tile: bp.bestTile,
        });
        const shantenDiff = (ukeire?.shanten ?? 4) - (bestUk?.shanten ?? 0);
        const countDiff = Math.max(0, (bestUk?.totalCount ?? 0) - (ukeire?.totalCount ?? 0));
        const dangerPenalty = danger && danger >= 0.16 ? danger * 7.5 : 0;
        qLoss = Number(
          Math.max(0.55, Math.min(6.5, shantenDiff * 2.1 + countDiff * 0.16 + dangerPenalty)).toFixed(2),
        );
      }
    }

    const rating: AIDecisionRating = isBest
      ? 'match'
      : isGood || qLoss <= 0.45
        ? 'good'
        : qLoss >= 1.65
          ? 'blunder'
          : 'inaccuracy';

    return {
      id,
      actionType: 'discard',
      label: `打 ${tileLabel(tile)}${isTing ? '(听)' : ''}`,
      tile,
      isTing,
      prob: 0,
      qLoss,
      ...(danger !== undefined ? { danger } : {}),
      ...(ukeire ? { ukeire } : {}),
      rating,
      ...(bp.trapByTile?.[tile] ? { trapTag: bp.trapByTile[tile] } : {}),
    };
  });

  // 按 qLoss 升序排序并计算平滑 softmax 偏好百分比
  rawOptions.sort((a, b) => (a.qLoss ?? 0) - (b.qLoss ?? 0) || (b.ukeire?.totalCount ?? 0) - (a.ukeire?.totalCount ?? 0));
  const weights = rawOptions.map((o) => Math.exp(-(o.qLoss ?? 0) * 1.35));
  const sumW = weights.reduce((acc, w) => acc + w, 0) || 1;
  for (let i = 0; i < rawOptions.length; i++) {
    rawOptions[i].prob = Number((weights[i] / sumW).toFixed(4));
  }

  const bestOpt = rawOptions.find((o) => o.tile === bp.bestTile) ?? rawOptions[0];

  return {
    id: bp.id,
    source: 'curated',
    category: bp.category,
    categoryLabel: HEQIE_CATEGORY_LABELS[bp.category],
    difficulty: bp.difficulty,
    title: bp.title,
    prompt: bp.prompt,
    turnPhase: 'discard',
    settings: { kamoMode: bp.kamoMode, birdCount: bp.birdCount },
    wallRemaining: bp.wallRemaining,
    mySeat: 0,
    dealerSeat: 0,
    hand,
    drawnTile: bp.drawnTile,
    melds,
    tableContext: {
      myScore: 100,
      isDealer: true,
      dealerSeat: 0,
      opponents,
    },
    options: rawOptions,
    bestActionId: bestOpt.id,
    coachSummary: bp.coachSummary,
    ...(bp.pairedQuestionId ? { pairedQuestionId: bp.pairedQuestionId } : {}),
    ...(bp.pairedHint ? { pairedHint: bp.pairedHint } : {}),
    sandboxSeed: bp.sandboxSeed,
  };
}

function buildActionQuestion(bp: CuratedActionBlueprint): HeqieQuestionItem {
  const hand = sortTiles(bp.hand);
  const melds = bp.melds ?? [];
  const opponents = bp.opponents ?? [makeOpp(1, []), makeOpp(2, []), makeOpp(3, [])];
  const known = collectKnownCounts(hand, bp.drawnTile, [
    { discards: [], melds },
    ...opponents.map((o) => ({ discards: o.discards, melds: o.melds })),
  ]);

  const options: HeqieActionOption[] = bp.actions.map((a) => {
    const ukeire = evaluateActionUkeire({
      hand,
      drawnTile: bp.drawnTile,
      offeredTile: bp.offeredTile,
      melds,
      knownCounts: known,
      kamoMode: bp.kamoMode,
      actionType: a.actionType,
      tile: a.tile,
      chiPair: a.chiPair,
    });
    return {
      ...a,
      ...(ukeire ? { ukeire } : {}),
    };
  });

  options.sort((a, b) => b.prob - a.prob || (a.qLoss ?? 0) - (b.qLoss ?? 0));
  const best = options.find((o) => o.rating === 'match') ?? options[0];

  return {
    id: bp.id,
    source: 'curated',
    category: bp.category,
    categoryLabel: HEQIE_CATEGORY_LABELS[bp.category],
    difficulty: bp.difficulty,
    title: bp.title,
    prompt: bp.prompt,
    turnPhase: bp.turnPhase,
    settings: { kamoMode: bp.kamoMode, birdCount: bp.birdCount },
    wallRemaining: bp.wallRemaining,
    mySeat: 0,
    dealerSeat: 0,
    hand,
    drawnTile: bp.drawnTile,
    ...(bp.offeredTile !== undefined ? { offeredTile: bp.offeredTile } : {}),
    melds,
    tableContext: {
      myScore: 100,
      isDealer: true,
      dealerSeat: 0,
      opponents,
    },
    options,
    bestActionId: best.id,
    coachSummary: bp.coachSummary,
    sandboxSeed: bp.sandboxSeed,
  };
}

const CURATED_DISCARD_BLUEPRINTS: CuratedDiscardBlueprint[] = [
  // 1) 入门牌效：三面/两面听口取舍
  {
    id: 'cur_eff_01',
    category: 'efficiency',
    difficulty: '入门',
    title: '听口宽窄：多面听 vs 边张愚形',
    prompt: '常规局前中盘，摸进六筒后已经可以听牌，切哪张能最大化听口张数？',
    kamoMode: false,
    birdCount: 4,
    wallRemaining: 42,
    // 234万 + 55万(258将) + 789条 + 345筒 + 5筒 + 摸6筒 -> 打3筒听4/7筒(两面)，打5筒听3/6筒(两面，注意手牌已有5筒)
    // 设计更清晰的三面 vs 边张：123万 + 55万(将) + 678条 + 23456筒(连形) -> 摸8筒(25)：
    // 3456筒+2筒 = 234 + 56 (听4/7筒) 或 456 + 23 (听1/4筒)
    // 精确手牌：0,1,2(123万), 4,4(55万将), 14,15,16(678条), 20,21,22,23,24(34567筒) + 摸18(1筒)
    // 打 1筒(18) -> 34567筒听 2/5/8筒三面(全都是258，共12张!)；打 3筒/7筒只听两面或少张！
    hand: [0, 1, 2, 4, 4, 14, 15, 16, 20, 21, 22, 23, 24],
    drawnTile: 18,
    bestTile: 18,
    trapByTile: {
      20: '砍掉三面听',
      24: '砍掉三面听',
      4: '拆唯一258将',
    },
    coachSummary: '保留 34567 筒五连形，直接切孤张一筒即可听二/五/八筒三面好形（12 张活听口）；若误切三筒或七筒，会凭空丢掉一面听口。',
    sandboxSeed: 20260101,
  },

  // 2) 入门牌效：1向听二阶好形率取舍
  {
    id: 'cur_eff_02',
    category: 'efficiency',
    difficulty: '入门',
    title: '1向听取舍：留两面好形 vs 留坎张愚形',
    prompt: '常规局早期 1 向听，有两张牌切完向听相同，但后续听牌质量差距很大，选哪张？',
    kamoMode: false,
    birdCount: 4,
    wallRemaining: 48,
    // 234万 + 55万(将) + 34条(两面) + 79条(坎张) + 56筒(两面) + 8筒(与56形成568) -> 换更经典完全无歧义牌型：
    // 123万 + 55万(将) + 23条(两面) + 68条(坎张) + 45筒(两面) + 9筒 -> 手牌 0,1,2, 4,4, 10,11, 14,16, 21,22, 26 + 摸20(3筒) -> 13+1=14!
    // 摸3筒后，345筒已成面子！剩下 123万 + 55万(将) + 23条 + 68条 + 9筒 -> 切 9筒(26) 为 1向听，进1/4条或7条听牌；若切6条或8条会变2向听？不对，3面子+1将+2搭子是多余1搭！
    // 要让切两张都是 1向听（拆搭子）：2面子(123万, 456筒) + 55万(将) + 3组搭子(23条、68条、56筒) = 6+2+6 = 14张！
    // 手牌：0,1,2(123万), 4,4(55万将), 10,11(23条), 14,16(68条坎张), 21,22(45筒), 24,25(78筒) + 摸19(2筒)? 不，恰好14张：
    // 0,1,2(123万), 4,4(55万), 10,11(23条), 14,16(68条), 21,22(45筒), 18,19,20(123筒) = 14张!
    // 此时已有 2面子(123万, 123筒) + 55万(将) + 3个搭子(23条两面、68条坎张、45筒两面) -> 必须拆1搭！
    // 拆 68条(打6条14或8条16)留 23条+45筒双两面 -> 1向听 16张进张且好形率 100%！
    // 拆 23条或45筒留 68条坎张 -> 1向听仅 12张进张且 67% 听坎张愚形！
    hand: [0, 1, 2, 4, 4, 10, 11, 14, 18, 19, 20, 21, 22],
    drawnTile: 16,
    bestTile: 16,
    goodTiles: [14],
    trapByTile: {
      10: '拆两面留坎张',
      11: '拆两面留坎张',
      21: '拆两面留坎张',
      22: '拆两面留坎张',
      4: '拆唯一258将',
    },
    coachSummary: '手里已有 123 万、123 筒两组完整面子 + 五万 258 将，以及三组搭子（23 条两面、45 筒两面、68 条坎张）共超出一搭。果断拆掉最弱的 68 条坎张（切八条或六条），保留双两面 16 张有效进张且听牌 100% 是两面好形！',
    sandboxSeed: 20260102,
  },

  // 3) 牌河绝张取舍
  {
    id: 'cur_eff_03',
    category: 'efficiency',
    difficulty: '进阶',
    title: '牌河读余张：别被「纸面好形」骗了',
    prompt: '中盘观察三家牌河！两张切牌纸面上都是两面听，但牌河里已经见光大量关键张，该听哪一边？',
    kamoMode: false,
    birdCount: 4,
    wallRemaining: 24,
    // 123万 + 88万(258将) + 45条 + 56筒 + 789筒 -> 13张缺1：改为 2面子+1将+2两面+1对？
    // 听牌2选1：123万(3) + 88万(2) + 789筒(3) + 345条(3) + 5条(1) + 45筒? 3+2+3+3=11，不对。
    // 简单经典：123万 + 88万(将) + 456万 + 34条(听2/5条) + 56筒? 超张了。
    // 精确听牌二选一（14张含双两面转一两面）：
    // 123万 + 88万(将) + 678筒 + 34条 + 456条 -> 3+2+3+6=14张！
    // 手牌 0,1,2(123万), 7,7(88万将), 11,12,12,13,14(34456条), 23,24,25(678筒) + 摸15(7条) ->
    // 344567条(6张)：
    // - 打 3条(11) -> 留 44 + 567？不对，需要拆34或67：
    // 更直白：123万 + 88万(将) + 456筒 + 23456条? 不，要让切 A 听 X/Y，切 B 听 P/Q：
    // 手牌：0,1,2(123万) + 7,7(88万将) + 11,12,13(345条) + 14,15(67条) + 20,21,22(345筒) + 摸23(6筒) -> 14张:
    // 不行，67条+3456筒多1张。用两张听牌切换：
    // 0,1,2(123万) + 7,7(88万将) + 10,11,12(234条) + 13(5条) + 20,21,22(345筒) + 23(6筒) -> 13张，再加一张变14张：
    // 用 567条 + 58条？最经典「诺贝尔双听」：123万 + 88万(将) + 34条(两面) + 789条 + 234筒 + 摸5条 -> 摸5条胡了。
    // 用「4456条 + 789筒 + 22万 + 56筒」? 只需 1向听/听牌切换：
    // 手牌：0,1,2(123万), 7,7(88万将), 10,11,12(234条), 13,14(56条), 20,21,22(345筒) + 摸16(8条) -> 不听。
    // 用 234567条? 6张：123万(3) + 88万(2) + 789筒(3) + 23条(2) + 56筒(2) + 摸2筒? 不，那是1向听。
    // 用 3456筒(4张) + 234条(3张) + 789条(3张) + 88万(2) + 55万(2)?
    // 来了！精确 14 张「两条听口二选一」：
    // 123万(3) + 88万(2,将) + 234筒(3) + 45567条? 3+2+3+5=13，加 6条(1) -> 455667条(6张)：
    // - 切 4条 -> 55667条(缺面子不听)。
    // 改用对倒 vs 两面，或者「一门听25条 vs 一门听36条」：
    // 3+2+3=8张固定(123万 + 88万 + 789筒)，剩 6 张做听牌二选一：
    // 6张 = 2345条(4张) + 56筒(2张)：
    // - 切 2条(10) -> 345条 + 56筒 -> 听 4筒(21)、7筒(24)（两面）
    // - 切 5条(13) -> 234条 + 56筒 -> 同样听 4/7筒
    // 要切不同牌听不同门：6张 = 34条(2) + 55筒(2) + 67筒(2) -> 567筒+5筒+34条(不听)
    // 6张 = 345条(3) + 6条(1) + 45筒(2)：还是多1张。
    // 啊！固定 2面子(6) + 1将(2) = 8张，剩 6张要想「切A听门1、切B听门2」：需要 6张里有 2种组成「1面子+1搭子」的拆法！
    // 经典牌型：234456条（不对，6张=3+3已胡！） -> 想要 14张尚未胡牌，但切 A 听 M1，切 B 听 M2：
    // 就是 4连形 + 1将 + 1对！比如：123万(3) + 789筒(3) + 88万(2,将) + 2345条(4) + 55筒(2) -> 14张未胡！
    // - 切 5筒(22) -> 剩 2345条+5筒 -> 不听。
    // 想要 6张切A剩(1面子+1搭子1)、切B剩(1面子+1搭子2)：
    // 6张 = 222345? (222+345胡了)
    // 6张 = 223456? (22将+345+6，单吊！) -> 切 2条(10)剩 234+56(听4/7条)；切 6条(14)剩 22+345(听2条单吊或88万双碰)！
    // 再看 7张(含将)：123万(3) + 789筒(3) + 2255万 + 345?
    // 最神仙的是 **123万(3) + 789万(3) + 22条(2,258将) + 456筒(3) + 55筒? ->
    // 直接 345678筒里去掉1张 -> 44567筒?
    // 哈哈简单算一下：8张(123万 + 789万 + 55万将) + 6张 = 223344? (胡了)
    // 8张(123万 + 789万 + 55万将) + 6张 = 23445条(5) + 8筒(1) -> 切8筒听1/4/7条(不，234+45听3/6条)。
    // 用「88万将 + 123万 + 45条 + 56筒 + 789筒 + 摸牌」那是 1向听，但我们只需要**听牌选听口**：
    // 222条(3) + 34条(2) + 8筒(1) -> 切8筒听2/5条；切2条听1/4/5条...
    // 有了！！**6张 = 22234条(5) + 8筒(1)** 不如 **8张(123万+789万+55万) + 22条 + 34条 + 67筒** ->
    // 记住经典 6 张双听切法：**223345条** (14张：123万 + 789筒 + 55万将 + 223345条)：
    // - 切 2条(10) -> 234条 + 35条 -> 听 4条坎张（1门）
    // - 切 3条(11) -> 22条 + 345条 -> 听 2条/5万对倒（2门4张）
    // 更好的是 **233456条**：切 3条(11) -> 234+56 听 4/7条；切 6条(14) -> 33+234? (345+23听1/4条)！！
    // 验证 233456条(6张 = [10,11,11,12,13,14])：
    // - 切 2条(10) -> 33456条 -> 345+36(不听)
    // - 切 3条(11) -> 23456条 -> 234+56(听4/7条) & 456+23(听1/4条) -> 听 1/4/7条三面！
    // - 切 6条(14) -> 23345条 -> 345+23 -> 听 1/4条！
    // 换「445567筒」或「2255万 + 34万 + 67筒」：
    // 真正完美的「牌河绝张听口二选一」：
    // 123万(3) + 789万(3) + 55万(2,将) + 23445条(5) + 6条(1) -> 就是 234456条！
    // - 切 2条(10) -> 34456条 -> 456+34(听2/5条) & 345+46(听5条) -> 听 2/5条！
    // - 切 6条(14) -> 23445条 -> 234+45 -> 听 3/6条！
    // YES!! 234456条 (切2条听2/5条 vs 切6条听3/6条) 完美对称的两面听口二选一！！
    // 让牌河里已经打光 3张二条 + 3张五条（2/5条只剩 1 张！），而 3/6条 一张未见（剩 7 张！）：
    // 必须切 6条(14) 听 3/6条？Wait：如果切 6条，手牌有 23445条，听 3条(11,剩3张) 和 6条(14,刚打1张剩3张) = 共 6 张！
    // 而如果切 2条(10)，听 2条(已见4张绝!) 和 5条(河里已见3张+手里1张=绝!) = 0张！！
    // Let's double check exact counts:
    // Hand+drawn: 0,1,2(123万), 4,4(55万将), 6,7,8(789万), 10,11,12,12,13(23445条) + 摸14(6条)
    // Opponents discards: 下家 [10, 10, 13], 对家 [10, 13], 上家 [13] -> 河里共 3张二条(10) + 3张五条(13)，加上手里1张二条1张五条 = 4张二条4张五条全绝！
    // 切 6条(14)：听 3条(剩3张) + 6条(剩3张) = 6张活听口！
    // 切 2条(10)：听 2条(绝) + 5条(绝) = 0张死听！
    hand: [0, 1, 2, 4, 4, 6, 7, 8, 10, 11, 12, 12, 13],
    drawnTile: 14,
    opponents: [
      makeOpp(1, [10, 10, 13, 18, 26]),
      makeOpp(2, [10, 13, 19, 25]),
      makeOpp(3, [13, 20, 24]),
    ],
    bestTile: 14,
    trapByTile: {
      10: '绝张死听陷阱（2/5条全绝）',
      12: '拆两面退向听',
      4: '拆唯一258将',
    },
    coachSummary: '234456 条切二条听二/五条、切六条听三/六条，纸面上看似对称。但牌河里已出现三张二条、三张五条，加上自己手里各一张，二/五条已经全部绝张！果断切六条改听三/六条，瞬间多出 6 张活听口。',
    sandboxSeed: 20260103,
  },

  // 4) 258将取舍：保唯一258将对
  {
    id: 'cur_258_01',
    category: 'jiang258',
    difficulty: '入门',
    title: '长沙铁律：平胡切莫轻拆唯一 258 将',
    prompt: '常规局前盘，手里只有五万一对 2/5/8 将，切哪张既能听牌又保住平胡资格？',
    kamoMode: false,
    birdCount: 4,
    wallRemaining: 46,
    // 123万 + 4556万(456+5 或 55将+46坎张) + 789条 + 123筒 + 55筒? 换更直白的：
    // 123万 + 55万(唯一258将) + 678条 + 34筒 + 44筒 + 7筒 -> 不对，要让拆5万听牌失败，切14张：
    // 0,1,2(123万), 4,4(55万唯一258将), 14,15,16(678条), 18,19,20(123筒), 22,23(56筒) + 摸21(4筒) ->
    // 123456筒(6张) + 123万 + 678条 + 55万 = 已经胡了！
    // 改为缺1张成面子（14张听牌）：
    // 0,1,2(123万), 4,4(55万唯一258将), 11,11(33条非258对!), 14,15,16(678条), 21,22,23(456筒) + 摸12(4条) ->
    // 14张: 123万 + 678条 + 456筒 + 55万(258将) + 334条！
    // - 切 3条(11)：剩 55万(258将) + 34条 -> 直接听 2/5条 两面平胡（8张）！
    // - 切 4条(12)：剩 55万 + 33条 -> 对倒听 5万/3条（4张，摸5万无258将不能平胡，只能胡3条2张！太经典了！！）
    // - 切 5万(4)：剩 33条(非258将!) + 5万 + 4条 -> 退向听且丢掉唯一258将！
    hand: [0, 1, 2, 4, 4, 11, 11, 14, 15, 16, 21, 22, 23],
    drawnTile: 12,
    bestTile: 11,
    trapByTile: {
      12: '对倒陷阱（摸5万无258将不能胡！）',
      4: '拆唯一258将',
    },
    coachSummary: '长沙平胡硬性要求 2/5/8 作将！若打四条看似「五万/三条对倒」，实则摸进五万后只剩三条作将无法平胡，实际只剩三条 2 张听口；果断打三条保五万 258 将，直接听二/五条两面 8 张！',
    sandboxSeed: 20260104,
  },

  // 5) 258将取舍：双258复合形留哪边
  {
    id: 'cur_258_02',
    category: 'jiang258',
    difficulty: '进阶',
    title: '复合形选将：留二五八将听多面',
    prompt: '常规局中盘，筒子连形带将，哪一打能把 258 将锁稳并听出最宽听口？',
    kamoMode: false,
    birdCount: 4,
    wallRemaining: 36,
    // 123万 + 789万 + 456条 + 2234筒(4张) + 摸5筒(22) -> 22345筒(5张)：
    // - 切 2筒(19) -> 2345筒 无将，只能单吊2/5筒（2/5筒都是258将！听 2/5筒 共6张）
    // - 切 5筒(22) -> 2234筒 -> 22将+34听2/5筒(2筒剩2张+5筒剩3张=5张)
    // 换 34556筒 (5张 = [20,21,22,22,23])：
    // - 切 3筒(20) -> 4556筒 -> 55(258将)+46听5筒(2张)
    // - 切 6筒(23) -> 3455筒 -> 345+5单吊5筒(2张) 或 55将+34听2/5筒(6张)！
    // - 切 5筒(22) -> 3456筒 -> 单吊3/6筒 -> 3/6筒都不是258将，**完全不听牌**！！
    // 太绝了！！34556筒 切5筒看似两面单吊3/6筒，但在长沙麻将里3/6都不是258将，直接变不听牌！
    hand: [0, 1, 2, 6, 7, 8, 12, 13, 14, 20, 21, 22, 22],
    drawnTile: 23,
    bestTile: 23,
    trapByTile: {
      22: '假听陷阱（3/6筒非258不能作将！）',
      20: '砍掉2筒听口',
    },
    coachSummary: '极易踩坑的长沙规则题！34556 筒若打五筒，看似单吊三/六筒，但三筒、六筒都不是 2/5/8，无法满足平胡作将条件，直接退成 1 向听！正确打法是切六筒留五筒 258 将，直接听二/五筒（6 张）。',
    sandboxSeed: 20260105,
  },

  // 6) 大胡路线：清一色转折（免258将）
  {
    id: 'cur_dahu_01',
    category: 'dahu',
    difficulty: '进阶',
    title: '清一色抉择：果断弃异色，免 258 将搏大胡',
    prompt: '卡摸局前中盘，手牌已有 12 张万子，只剩 2 张异色牌，摸入九万后如何抉择？',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 40,
    // 11张万子 + 2张筒子 + 摸1张万子 -> 12张万子 + 2张杂牌(22筒)：
    // 0,1,2(123万), 3,4,5(456万), 6,7(78万), 2,3,4(345万), 19,19(22筒) + 摸8(9万) ->
    // 12张万子：123万 + 345万 + 456万 + 789万 = 4组万子面子！+ 22筒(将) = 已经胡平胡了！
    // 稍微降1张让它成听牌/1向听抉择：
    // 0,1,2(123万), 2,3,4(345万), 5,6(67万), 7,7(88万), 19,20(23筒), 26(9筒) + 摸5(6万)
    // 万子 11张：123万 + 345万 + 667万 + 88万；异色 3张：23筒 + 9筒 -> 切 9筒(26) 听 1/4筒平胡(卡摸平胡只能自摸，且基础1分)？
    // 更好：12张万子 + 2张异色(14筒? 不, 22筒对子)：
    // 0,1,2(123万), 3,4,5(456万), 6,7(78万), 1,2,3(234万) = 11张万子 -> 加 0(1万) = 12张万子 + 19,19(22筒)!
    // 校验 12张万子：[0,0,1,1,2,2,3,3,4,5,6,7] + [19,19] (14张)：
    // 123万 + 123万 + 456万 + 78万 + 4万(孤) -> 摸 8万(7) -> [0,0,1,1,2,2,3,4,5,6,7] (11张) + 摸7(8万) = 12张万子 + 19,19(22筒)：
    // 123万 + 123万 + 456万 + 788万 + 22筒(将)：
    // - 切 8万(7)：平胡听 6/9万（但卡摸局平胡仅1分且只能自摸！）
    // - 切 2筒(19)：仍需再切1张2筒才清一色，是 1向听万子清一色（摸万子即听大胡，基础4分可抓炮）！
    // 若异色只有 1 张 9筒(26) 就更爽：
    // 13张万子：[0,1,2, 2,3,4, 5,6,7, 6,7,8, 8] + 摸 26(9筒) -> 切9筒直接听清一色（太送分了）。
    // 要有真实纠结：11张万子 + 2张异色(56筒) + 摸1张万子 ->
    // 手牌：[0,1,2, 3,4,5, 6,7,8, 1,2, 22,23] (13张) + 摸 4(5万)：
    // 12张万子：123万 + 456万 + 789万 + 235万(差1张成面子+将) + 56筒(两面)！
    // - 切 5万(4)：留 56筒 + 23万（1向听平胡，且没258将！其实 2向听平胡）
    // - 切 5筒(22) 或 6筒(23)：1向听万子清一色（免258将！进1/2/3/4/5/6万全听清一色大胡！）
    hand: [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 22, 23],
    drawnTile: 4,
    bestTile: 22,
    goodTiles: [23],
    qLossOverride: { 22: 0, 23: 0.15, 4: 2.6, 1: 2.9, 2: 2.9 },
    trapByTile: {
      4: '放弃清一色大胡且缺258将',
    },
    coachSummary: '卡摸局中大胡基础 4 分且可接炮，且清一色免 258 将！手握 12 张万子，果断切五筒（或六筒）坚决染万子清一色，摸入一至六万任意一张即听大胡；若贪恋 56 筒而切五万，不仅失去清一色，平胡还缺 258 将！',
    sandboxSeed: 20260106,
  },

  // 7) 大胡路线：将将胡成型抉择
  {
    id: 'cur_dahu_02',
    category: 'dahu',
    difficulty: '进阶',
    title: '将将胡特训：全 258 无需成顺刻',
    prompt: '长沙麻将独有大胡「将将胡」（14 张全由 2/5/8 组成即可胡牌，无需顺刻）！当前摸进八筒，怎么打？',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 38,
    // 12张258 + 2张杂牌 -> 摸八筒变成 13张258 + 1张杂牌(三万)！
    // [1,1,4,7,7, 10,13,13,16, 19,22,22, 2(三万)] + 摸25(八筒) -> 切三万(2) 直接听全部9种 2/5/8 牌（将将胡大胡，听牌张数爆炸！）
    hand: [1, 1, 2, 4, 7, 7, 10, 13, 13, 16, 19, 22, 22],
    drawnTile: 25,
    bestTile: 2,
    trapByTile: {
      4: '错失将将胡全258听牌！',
      10: '错失将将胡全258听牌！',
      16: '错失将将胡全258听牌！',
      19: '错失将将胡全258听牌！',
      25: '错失将将胡全258听牌！',
    },
    coachSummary: '长沙「将将胡」只要 14 张全是 2/5/8 就直接大胡，根本不需要凑顺子或刻子！切掉唯一的杂牌三万，瞬间听遍万条筒全部 9 种 2/5/8 牌（超过 20 张活听口），卡摸局还能点炮直接胡大胡！',
    sandboxSeed: 20260107,
  },

  // 8) 大胡路线：七小对 vs 拆对做平胡
  {
    id: 'cur_dahu_03',
    category: 'dahu',
    difficulty: '挑战',
    title: '七小对听牌：单吊熟张 vs 强拆做平胡',
    prompt: '已有 6 对成型，摸入九条后可直接听七小对大胡！手牌里哪张单张更适合切出，留哪张做单吊听口？',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 28,
    // 6对：11万, 33万, 66万, 22条, 77条, 44筒 + 2单张：5筒(22, 中张生张) + 9条(17, 边张且河里已出1张易抓炮！)
    // 切 5筒(22) 留 9条(17) 单吊七小对（边张九条在卡摸局极易被对手打出抓大胡炮，且河里仅见1张还剩2张；5筒是中张难抓炮且河里已见2张）
    hand: [0, 0, 2, 2, 5, 5, 10, 10, 15, 15, 21, 21, 22],
    drawnTile: 17,
    opponents: [
      makeOpp(1, [22, 21, 9, 18]),
      makeOpp(2, [22, 8, 17, 26]),
      makeOpp(3, [1, 14, 24]),
    ],
    bestTile: 22,
    goodTiles: [17],
    qLossOverride: { 22: 0, 17: 0.45 },
    trapByTile: {
      17: '五筒河里已见2张只剩1张，单吊极难和出',
      21: '拆七小对听牌倒退！',
    },
    coachSummary: '七小对听牌选单吊，优先留剩余张数更多、且对手更愿意打出的幺九边张！五筒牌河已见两张只剩 1 张绝口；切五筒改单吊九条（剩 2 张且幺九极易抓炮），卡摸局七小对点炮即大胡。',
    sandboxSeed: 20260108,
  },

  // 9A & 9B) 卡摸 vs 常规 同一手牌对照双问！
  {
    id: 'cur_kamo_a',
    category: 'kamo_compare',
    difficulty: '挑战',
    title: '卡摸对照（上）：常规模式怎么打？',
    prompt: '【同一手牌对比 1/2 · 常规模式】常规局平胡可点炮胡。手里可以立即听平胡，也能拆掉去追万子清一色 1 向听，常规局怎么选？',
    kamoMode: false,
    birdCount: 4,
    wallRemaining: 32,
    // 10张万子 + 234条(3) + 摸6条(14) -> 换：
    // 123万 + 456万 + 55万(258将) + 78万(听6/9万) + 234条 + 摸9万? 不,摸9万胡了
    // 0,1,2(123万), 3,4,5(456万), 4,4(55万将), 6,7(78万), 10,11,12(234条) + 摸 1(2万) -> 14张!
    // - 切 2万(1)：立即听 6/9万 两面平胡（7张活听口，常规局可吃三家炮，速度绝对占优！）
    // - 切 2条(10) / 3条(11) / 4条(12)：退成 2向听万子清一色（要甩掉3张条子，常规局太慢！）
    // 再调近一点让清一色只需 1向听（甩2张条子即可）：
    // [0,1,2(123万), 3,4,5(456万), 6,7(78万), 1,1(22万将), 10,11(23条), 12(4条)] -> 还是3张条子。
    // 只需「异色对子 2张（22条）」作为唯一258将，同时万子有 11+1=12张！
    // 验证：[0,1,2(123万), 3,4,5(456万), 6,7(78万), 1,2,3(234万), 10,10(22条将)] + 摸 1(2万) -> 14张！
    // - 切 2万(1)：立即听 6/9万 两面平胡（8张活听，常规局 3 家皆可点炮，先手即正义！）
    // - 切 2条(10)：退 1 向听，留 12 张万子 + 1 张二条，下巡摸进万子即可切二条转万子清一色大胡！
    hand: [0, 1, 2, 1, 2, 3, 3, 4, 5, 6, 7, 10, 10],
    drawnTile: 1,
    bestTile: 1,
    goodTiles: [10],
    qLossOverride: { 1: 0, 10: 0.75, 6: 2.2, 7: 2.2 },
    trapByTile: {
      10: '常规局平胡可点炮，弃8张好听去退向听偏慢',
    },
    coachSummary: '常规模式下，平胡可以捉三家点炮！切二万立刻听六/九万两面（8 张活口），抢下先手和牌率极高；不必在 32 张中盘强拆二条将去退向听追清一色。点下方「对比卡摸模式」看看换规则后答案如何反转！',
    pairedQuestionId: 'cur_kamo_b',
    pairedHint: '切换到「卡摸模式」再做同一手牌！',
    sandboxSeed: 20260109,
  },
  {
    id: 'cur_kamo_b',
    category: 'kamo_compare',
    difficulty: '挑战',
    title: '卡摸对照（下）：换成卡摸模式怎么打？',
    prompt: '【同一手牌对比 2/2 · 卡摸模式】完全相同的 14 张牌，但规则改为「卡摸」（平胡仅自摸 1 分，大胡 4 分可捉炮）！现在选哪张？',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 32,
    hand: [0, 1, 2, 1, 2, 3, 3, 4, 5, 6, 7, 10, 10],
    drawnTile: 1,
    bestTile: 10,
    goodTiles: [1],
    qLossOverride: { 10: 0, 1: 0.85, 6: 2.4, 7: 2.4 },
    trapByTile: {
      1: '卡摸平胡不能抓炮且仅1分，浪费12张万子清一色胚子',
    },
    coachSummary: '卡摸规则彻底改写打法！平胡只能靠自己摸且基础仅 1 分，而万子已凑齐 12 张（含二万对子可直接转将），切二条仅退一步即可全速冲击「万子清一色」大胡（基础 4 分且可点炮胡，还能叠加扎鸟翻倍），期望收益反超平胡！',
    pairedQuestionId: 'cur_kamo_a',
    pairedHint: '回看「常规模式」的同一手牌对比',
    sandboxSeed: 20260110,
  },

  // 10) 攻守防炮：下家清一色两副露生张避险
  {
    id: 'cur_def_01',
    category: 'defense',
    difficulty: '进阶',
    title: '防炮铁则：面对下家两副露万子清一色',
    prompt: '卡摸局后盘余 14 张，下家已经碰七万、吃一二三万，牌河全是条筒几乎没打万子！自己还是 2 向听，摸到五万该如何处理？',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 14,
    // 手牌 2向听：25万(1,4) + 135条(9,11,13) + 789条(15,16,17) + 2468筒(19,21,23,25) + 摸4(五万)
    // 下家副露：碰7万(6,6,6) + 吃123万(0,1,2)，牌河打过 9筒(26)、1条(9)、8筒(25)、6筒(23)
    // 绝不可切生张五万(4, 炮率 32%)，应果断切下家现物熟张八筒(25, 炮率 1%) 或一条(9) 兜牌保命！
    hand: [1, 4, 9, 11, 13, 15, 16, 17, 19, 21, 23, 25, 25],
    drawnTile: 4,
    opponents: [
      makeOpp(
        1,
        [26, 9, 25, 23, 18, 12],
        [
          { type: 'peng', tiles: [6, 6, 6] },
          { type: 'chi', tiles: [0, 1, 2] },
        ],
        { tenpaiProb: 0.78, threatLevel: 'high' },
      ),
      makeOpp(2, [8, 10, 20, 22, 14]),
      makeOpp(3, [17, 24, 16, 19, 11]),
    ],
    bestTile: 25,
    goodTiles: [9, 23],
    dangerByTile: {
      4: 0.32,
      1: 0.24,
      11: 0.03,
      13: 0.05,
      19: 0.04,
      21: 0.06,
      23: 0.02,
      25: 0.01,
      9: 0.01,
    },
    qLossOverride: { 25: 0, 9: 0.12, 23: 0.18, 1: 3.1, 4: 4.5 },
    trapByTile: {
      4: '放铳高危（下家万子清一色中张生张，炮率32%！）',
      1: '放铳高危（下家万子染手生张，炮率24%！）',
    },
    coachSummary: '卡摸局后盘面对下家两副露万子清一色（且已听牌概率近 80%），自己尚在 2 向听绝无对攻资本。生张五万放铳率高达 32%，一旦点中清一色大胡叠加扎鸟将惨痛失分；果断切下家现物熟张八筒（或一条）兜底才是高手防守。',
    sandboxSeed: 20260111,
  },

  // 11) 攻守防炮：对家开骰锁听下的兜牌听牌
  {
    id: 'cur_def_02',
    category: 'defense',
    difficulty: '挑战',
    title: '锁听高压：全攻冲生张 vs 切现物保听',
    prompt: '对家刚刚开骰锁听！你摸进九筒后切四条可听两面，切九筒（对家刚打过的现物）可保住单张听口且 0 放铳风险，怎么选？',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 12,
    // 123万 + 55万(258将) + 678条 + 789筒 + 34条? -> 123万(3)+55万(2)+678条(3)+789筒(3)+56筒(2)+摸9筒(26)?
    // 想要：切 4条(12,高危生张) 听 2门，切 9筒(26,现物安全) 听 1门（或退1向听但完全安全）：
    // 手牌：[0,1,2(123万), 4,4(55万), 11,12(34条), 15,16,17(789条), 21,22,23(456筒)] + 摸26(9筒)
    // - 切 9筒(26, 对家现物炮率 1%)：直接听 2/5条 两面平胡！Wait：切9筒还听2/5条就太无脑了！
    // 要让切安全牌「少进张/退向听」，切生张才「更宽/先听」才有抉择！
    // 调整：手牌 [0,1,2(123万), 4,4(55万), 11,12(34条), 15,16,17(789条), 23,24(67筒), 26(9筒)] + 摸 13(5条) ->
    // 123万 + 55万(将) + 345条 + 789条 + 67筒 + 9筒 -> 切 9筒(26)听5/8筒，依然送分。
    // 反转！让 9筒 是安全牌，而 4条 是手里多余牌：
    // 手牌：[0,1,2(123万), 4,4(55万), 12(4条高危生张), 15,16,17(789条), 21,22,23(456筒), 25,26(89筒)] + 摸26(9筒) ->
    // 14张：123万 + 55万(将) + 789条 + 456筒 + 899筒 + 4条(生张)!
    // - 切 4条(12, 炮率 29%): 留 899筒 -> 听 7筒边张（卡摸平胡只能自摸，为了1门边张去冲29%大胡炮极其亏！）
    // - 切 9筒(26, 对家现物 1%): 退回 1 向听但绝对安全避开开骰大胡炮！
    hand: [0, 1, 2, 4, 4, 12, 15, 16, 17, 21, 22, 23, 25],
    drawnTile: 26,
    opponents: [
      makeOpp(1, [0, 9, 18, 20, 22]),
      makeOpp(
        2,
        [26, 25, 18, 19, 8, 7],
        [{ type: 'ming_gang', tiles: [10, 10, 10, 10], actionTag: 'kai_shai' }],
        { isKaiShaiLocked: true, tenpaiProb: 0.99, threatLevel: 'high' },
      ),
      makeOpp(3, [1, 2, 17, 24, 21]),
    ],
    bestTile: 26,
    goodTiles: [25],
    dangerByTile: {
      12: 0.29,
      4: 0.14,
      15: 0.12,
      21: 0.08,
      25: 0.02,
      26: 0.01,
    },
    qLossOverride: { 26: 0, 25: 0.15, 12: 3.4 },
    trapByTile: {
      12: '牌效陷阱！为边张7筒平胡冲29%高危炮',
    },
    coachSummary: '典型的「回报与风险极度不对称」！切四条虽能听七筒，但卡摸局边张平胡不仅只能自摸、基础才 1 分，还要冒着 29% 的高危炮率去冲对家开骰锁听；果断切对家现物九筒弃胡兜底，少亏就是大赚！',
    sandboxSeed: 20260112,
  },
];

const CURATED_ACTION_BLUEPRINTS: CuratedActionBlueprint[] = [
  // 12) 副露与开骰：已有3副露成型「全求人」大胡
  {
    id: 'cur_call_01',
    category: 'calls',
    difficulty: '入门',
    title: '全求人良机：第 4 组副露免 258 将大胡',
    prompt: '你已经落地 3 组副露，手里剩四张「三条、三条、六万、九筒」。对家打出三条，碰还是过？',
    turnPhase: 'react',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 26,
    hand: [5, 11, 11, 26],
    drawnTile: null,
    offeredTile: 11,
    melds: [
      { type: 'peng', tiles: [0, 0, 0] },
      { type: 'chi', tiles: [19, 20, 21] },
      { type: 'peng', tiles: [15, 15, 15] },
    ],
    opponents: [
      makeOpp(1, [2, 14, 24, 8]),
      makeOpp(2, [1, 18, 25, 11]),
      makeOpp(3, [7, 16, 22, 9]),
    ],
    actions: [
      {
        id: ACTION_ID.peng,
        actionType: 'peng',
        label: '碰 三条',
        tile: 11,
        prob: 0.91,
        qLoss: 0,
        rating: 'match',
      },
      {
        id: ACTION_ID.pass,
        actionType: 'pass',
        label: '过',
        prob: 0.09,
        qLoss: 3.1,
        rating: 'blunder',
        trapTag: '错失全求人成型',
      },
    ],
    coachSummary: '已有 3 组副露时，果断碰三条落地第 4 组副露，打六万单吊九筒（熟/边张）即可直接成型长沙「全求人」大胡！全求人免 258 将且支持点炮胡，在卡摸局里价值翻倍。',
    sandboxSeed: 20260113,
  },

  // 13) 副露后患：强吃破门清大胡且下一步被迫送炮
  {
    id: 'cur_call_02',
    category: 'calls',
    difficulty: '进阶',
    title: '忍住别乱吃：副露破七对/清一色还送炮',
    prompt: '卡摸局中盘，上家打出四条可以吃五六条，但你手里已有 5 对暗牌且牌河危险渐起，吃还是过？',
    turnPhase: 'react',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 22,
    // 5对 + 56条 + 1孤张：11万, 44万, 88万, 22筒, 77筒 + 5条(13), 6条(14), 9条(17) -> 13张！
    hand: [0, 0, 3, 3, 7, 7, 13, 14, 17, 19, 19, 24, 24],
    drawnTile: null,
    offeredTile: 12, // 四条
    opponents: [
      makeOpp(1, [26, 25, 18, 9, 8], [{ type: 'peng', tiles: [21, 21, 21] }], {
        tenpaiProb: 0.55,
        threatLevel: 'medium',
      }),
      makeOpp(2, [2, 10, 20, 23, 6]),
      makeOpp(3, [1, 15, 22, 16, 12]),
    ],
    actions: [
      {
        id: ACTION_ID.pass,
        actionType: 'pass',
        label: '过',
        prob: 0.87,
        qLoss: 0,
        rating: 'match',
      },
      {
        id: ACTION_ID.chi_low,
        actionType: 'chi',
        label: '吃 四条五条六条',
        tile: 12,
        chiPair: [13, 14],
        prob: 0.13,
        qLoss: 2.35,
        rating: 'blunder',
        trapTag: '副露后患（彻底断掉七小对大胡）',
      },
    ],
    coachSummary: '手里已握 5 对半暗牌，离门清「七小对」大胡仅 1 向听！一旦吃掉上家四条，七小对彻底破产，在卡摸局里只能变成难和又低分的 2 向听小平胡，还少掉 3 张防守安全牌。果断选「过」保门清七对！',
    sandboxSeed: 20260114,
  },

  // 14) 开骰锁听抉择：听口宽阔搏杠上开花大胡
  {
    id: 'cur_call_03',
    category: 'calls',
    difficulty: '挑战',
    title: '开骰博弈：锁听搏两张杠上开花大胡',
    prompt: '卡摸局中盘，你手握四张一万且杠后直接听三/六筒两面好形！此时该「开骰一万」搏双张杠上开花，还是「暗杠补张」或「普通切牌」？',
    turnPhase: 'discard',
    kamoMode: true,
    birdCount: 4,
    wallRemaining: 30,
    // 1111万(4) + 55万(2,258将) + 789条(3) + 45筒(2) + 123筒(3) = 14张!
    // 开骰一万 -> 暗杠一万(开骰)后直接听 3/6筒两面（8张活口），立刻摇骰翻两张牌搏杠上开花大胡（基础4分+扎鸟）！
    // 暗杠补张一万 -> 补1张后失去直接杠开两张的爆发机会；
    // 普通切一万 -> 退成普通平胡（卡摸平胡仅自摸1分！）
    hand: [0, 0, 0, 4, 4, 15, 16, 17, 18, 19, 20, 21, 22],
    drawnTile: 0,
    opponents: [
      makeOpp(1, [8, 9, 26, 10]),
      makeOpp(2, [7, 14, 25, 11]),
      makeOpp(3, [6, 13, 24, 12]),
    ],
    actions: [
      {
        id: ACTION_ID.kai_shai + 0,
        actionType: 'kai_shai',
        label: '开骰 一万',
        tile: 0,
        prob: 0.72,
        qLoss: 0,
        rating: 'match',
      },
      {
        id: ACTION_ID.an_gang + 0,
        actionType: 'an_gang',
        label: '暗杠补张 一万',
        tile: 0,
        prob: 0.2,
        qLoss: 0.65,
        rating: 'good',
      },
      {
        id: ACTION_ID.ting + 0,
        actionType: 'discard',
        label: '打 一万(听)',
        tile: 0,
        isTing: true,
        prob: 0.08,
        qLoss: 1.95,
        rating: 'blunder',
        trapTag: '错失开骰双张杠开大胡',
      },
    ],
    coachSummary: '卡摸局中普通平胡仅 1 分且不可抓炮，而三家牌河平缓、防守压力小，你杠后听三/六筒足足 7 张活听口！果断「开骰一万」立刻摇骰翻开 2 张牌搏「杠上开花」4 分大胡，期望收益大幅领先直接切一万听平胡。',
    sandboxSeed: 20260115,
  },
];

let cachedCuratedQuestions: HeqieQuestionItem[] | null = null;

/** 返回全部校验过的精选长沙麻将专题何切题（包含基础牌效、258将、大胡路线、卡摸对照、攻守防炮、副露与开骰）。 */
export function getCuratedHeqieQuestions(): HeqieQuestionItem[] {
  if (cachedCuratedQuestions) return cachedCuratedQuestions;
  const list: HeqieQuestionItem[] = [
    ...CURATED_DISCARD_BLUEPRINTS.map(buildDiscardQuestion),
    ...CURATED_ACTION_BLUEPRINTS.map(buildActionQuestion),
  ];
  cachedCuratedQuestions = list;
  return list;
}

export function getCuratedHeqieById(id: string): HeqieQuestionItem | undefined {
  return getCuratedHeqieQuestions().find((q) => q.id === id);
}

/** 格式化单道何切题的简短核心提示（用于错题本与题单副标题）。 */
export function formatHeqieOptionDigest(opt: HeqieActionOption): string {
  const parts: string[] = [];
  if (opt.ukeire) {
    parts.push(`${formatShantenText(opt.ukeire.shanten)} ${opt.ukeire.totalCount}张`);
  }
  if (opt.danger !== undefined && opt.danger >= 0.08) {
    parts.push(`炮率${Math.round(opt.danger * 100)}%`);
  }
  if (opt.qLoss !== undefined && opt.qLoss > 0) {
    parts.push(`-${opt.qLoss.toFixed(1)}分`);
  }
  return parts.join(' · ');
}
