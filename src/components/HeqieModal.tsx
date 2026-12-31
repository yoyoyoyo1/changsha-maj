import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  getCuratedHeqieById,
  getCuratedHeqieQuestions,
  HEQIE_CATEGORY_LABELS,
} from '../heqie/curatedBank';
import {
  buildMistakeKey,
  extractMistakeQuestionsFromPaipu,
} from '../heqie/mistakeExtractor';
import { api } from '../services/api';
import { formatPolicyPreference } from '../shared/aiPreference';
import { sortTiles, tileLabel, TOTAL_TILE_TYPES } from '../shared/mahjongRules';
import { formatShantenText } from '../shared/reviewHandAnalysis';
import type {
  AIDecisionRating,
  HeqieActionOption,
  HeqieCategory,
  HeqieDailyBundle,
  HeqieQuestionItem,
  HeqieSandboxState,
  Meld,
  PaipuRecord,
  TileBackStyle,
  TileCode,
} from '../shared/types';
import { UkeireRow } from './AIReviewDecisionSnapshot';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Flame,
  Lightbulb,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Swords,
  Trash2,
  Trophy,
  X,
  Zap,
} from './icons';
import { MahjongMeld, MahjongTile } from './MahjongTile';

export type HeqieTabId = 'daily' | 'mistakes' | 'curated' | 'random' | 'custom';

interface HeqieModalProps {
  backStyle?: TileBackStyle;
  initialTab?: HeqieTabId;
  initialQuestion?: HeqieQuestionItem | null;
  onClose: () => void;
}

const RATING_BANNER: Record<
  AIDecisionRating,
  { title: string; sub: string; cls: string; badgeCls: string }
> = {
  match: {
    title: '完美！命中 AI 一选',
    sub: '思路与顶级神经网络判断完全同步',
    cls: 'border-[#48a87e]/85 bg-[#123626] text-[#9df8ce]',
    badgeCls: 'bg-[#174b34] text-[#8ef5c6]',
  },
  good: {
    title: '合理次选 · 不错的思路',
    sub: '与 AI 一选期望差距很小，属于合理风格取舍',
    cls: 'border-[#38bdf8]/80 bg-[#102d3a] text-[#aeeafd]',
    badgeCls: 'bg-[#144052] text-[#a7e9fa]',
  },
  inaccuracy: {
    title: '疑问手 · 还有更优路线',
    sub: '可以对比下方 AI 首选的进张、大胡路线与防守风险',
    cls: 'border-[#d6a244]/85 bg-[#3a270d] text-[#ffe19c]',
    badgeCls: 'bg-[#4f3411] text-[#fde08d]',
  },
  blunder: {
    title: '恶手预警 · 踩进关键陷阱',
    sub: '本手期望收益落差较大，记住教练的复盘要点！',
    cls: 'border-[#e06459]/90 bg-[#481612] text-[#ffb8b0]',
    badgeCls: 'bg-[#5c1b16] text-[#ffb5ad]',
  },
};

const CURATED_FILTERS: { id: 'all' | HeqieCategory; label: string }[] = [
  { id: 'all', label: '全部精选' },
  { id: 'efficiency', label: '基础牌效' },
  { id: 'jiang258', label: '258将' },
  { id: 'dahu', label: '大胡路线' },
  { id: 'kamo_compare', label: '卡摸对照' },
  { id: 'defense', label: '攻守防炮' },
  { id: 'calls', label: '副露与开骰' },
];

const RANDOM_TOPICS: {
  id: 'all' | 'discard' | 'calls' | 'defense' | 'dahu' | 'kamo';
  label: string;
}[] = [
  { id: 'all', label: '综合实战' },
  { id: 'discard', label: '纯切牌' },
  { id: 'calls', label: '副露·开骰·海底' },
  { id: 'defense', label: '中后盘防炮' },
  { id: 'dahu', label: '大胡路线' },
  { id: 'kamo', label: '卡摸专练' },
];

export const HeqieModal: React.FC<HeqieModalProps> = ({
  backStyle = 'jade',
  initialTab = 'daily',
  initialQuestion = null,
  onClose,
}) => {
  const [tab, setTab] = useState<HeqieTabId>(initialQuestion ? 'mistakes' : initialTab);

  // 1) 每日一题状态
  const [dailyBundle, setDailyBundle] = useState<HeqieDailyBundle | null>(null);
  const [dailyIdx, setDailyIdx] = useState(0);
  const [dailyLoading, setDailyLoading] = useState(false);

  // 2) 我的错题本状态
  const [paipuRecords, setPaipuRecords] = useState<PaipuRecord[]>([]);
  const [masteredKeys, setMasteredKeys] = useState<string[]>([]);
  const [showMastered, setShowMastered] = useState(false);
  const [mistakesLoading, setMistakesLoading] = useState(false);
  const [mistakeIdx, setMistakeIdx] = useState(0);
  const [pinnedQuestion, setPinnedQuestion] = useState<HeqieQuestionItem | null>(initialQuestion);

  // 3) 专题闯关状态
  const curatedAll = useMemo(() => getCuratedHeqieQuestions(), []);
  const [curatedFilter, setCuratedFilter] = useState<'all' | HeqieCategory>('all');
  const [curatedId, setCuratedId] = useState<string>(curatedAll[0]?.id ?? '');

  // 4) 无尽实时抽题状态
  const [randomTopic, setRandomTopic] = useState<'all' | 'discard' | 'calls' | 'defense' | 'dahu' | 'kamo'>('all');
  const [randomQuestion, setRandomQuestion] = useState<HeqieQuestionItem | null>(null);
  const [randomLoading, setRandomLoading] = useState(false);
  const [streak, setStreak] = useState(0);
  const [answeredTotal, setAnsweredTotal] = useState(0);
  const [goodTotal, setGoodTotal] = useState(0);

  // 5) 自由摆牌问 AI 状态
  const [customHand, setCustomHand] = useState<TileCode[]>([
    0, 1, 2, 4, 4, 10, 11, 14, 16, 18, 19, 20, 21, 22,
  ]);
  const [customMelds, setCustomMelds] = useState<Meld[]>([]);
  const [customDiscards, setCustomDiscards] = useState<TileCode[]>([]);
  const [customAddTarget, setCustomAddTarget] = useState<'hand' | 'discard' | 'peng' | 'chi'>('hand');
  const [customKamo, setCustomKamo] = useState(true);
  const [customBird, setCustomBird] = useState<0 | 2 | 4 | 6>(4);
  const [customWall, setCustomWall] = useState(32);
  const [customOppMelds, setCustomOppMelds] = useState<[number, number, number]>([0, 0, 0]);
  const [customOppLocked, setCustomOppLocked] = useState<[boolean, boolean, boolean]>([false, false, false]);
  const [customResult, setCustomResult] = useState<HeqieQuestionItem | null>(null);
  const [customLoading, setCustomLoading] = useState(false);

  // 公共答题交互状态（按 question.id 记忆已作答选择）
  const [selectedActionByQ, setSelectedActionByQ] = useState<Record<string, number>>({});
  const [pendingPickActionId, setPendingPickActionId] = useState<number | null>(null);
  const [inspectOptionId, setInspectOptionId] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // 残局接管沙盘状态
  const [sandbox, setSandbox] = useState<HeqieSandboxState | null>(null);
  const [sandboxSourceQ, setSandboxSourceQ] = useState<HeqieQuestionItem | null>(null);
  const [sandboxLoading, setSandboxLoading] = useState(false);

  // 加载每日一题
  const loadDaily = useCallback(async () => {
    setDailyLoading(true);
    setErrorMsg(null);
    try {
      const bundle = await api.getHeqieDaily();
      setDailyBundle(bundle);
      setSelectedActionByQ((prev) => {
        const next = { ...prev };
        for (const q of bundle.questions) {
          if (q.userPreviousActionId !== undefined) next[q.id] = q.userPreviousActionId;
        }
        return next;
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '加载每日一题失败');
    } finally {
      setDailyLoading(false);
    }
  }, []);

  // 加载牌谱错题本
  const loadMistakes = useCallback(async () => {
    setMistakesLoading(true);
    setErrorMsg(null);
    try {
      const [paipuRes, mRes] = await Promise.all([
        api.getPaipuList(),
        api.getHeqieMasteredMistakes(),
      ]);
      setPaipuRecords(paipuRes.records);
      setMasteredKeys(mRes.masteredKeys);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '加载牌谱错题本失败');
    } finally {
      setMistakesLoading(false);
    }
  }, []);

  // 加载一道无尽实时题
  const fetchNextRandom = useCallback(
    async (topicOverride?: typeof randomTopic) => {
      const t = topicOverride ?? randomTopic;
      setRandomLoading(true);
      setErrorMsg(null);
      setPendingPickActionId(null);
      setInspectOptionId(null);
      try {
        const { question } = await api.getHeqieRandom({ topic: t });
        setRandomQuestion(question);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : '实时抽题失败');
      } finally {
        setRandomLoading(false);
      }
    },
    [randomTopic],
  );

  useEffect(() => {
    if (tab === 'daily' && !dailyBundle && !dailyLoading) {
      void loadDaily();
    } else if (tab === 'mistakes' && paipuRecords.length === 0 && !mistakesLoading) {
      void loadMistakes();
    } else if (tab === 'random' && !randomQuestion && !randomLoading) {
      void fetchNextRandom();
    }
  }, [
    tab,
    dailyBundle,
    dailyLoading,
    loadDaily,
    paipuRecords.length,
    mistakesLoading,
    loadMistakes,
    randomQuestion,
    randomLoading,
    fetchNextRandom,
  ]);

  const masteredSet = useMemo(() => new Set(masteredKeys), [masteredKeys]);
  const mistakeList = useMemo(
    () => extractMistakeQuestionsFromPaipu(paipuRecords, masteredSet, showMastered),
    [paipuRecords, masteredSet, showMastered],
  );

  const curatedFiltered = useMemo(
    () =>
      curatedFilter === 'all'
        ? curatedAll
        : curatedAll.filter((q) => q.category === curatedFilter),
    [curatedAll, curatedFilter],
  );

  const activeQuestion: HeqieQuestionItem | null = useMemo(() => {
    if (tab === 'daily') {
      return dailyBundle?.questions[dailyIdx] ?? null;
    }
    if (tab === 'mistakes') {
      if (pinnedQuestion) return pinnedQuestion;
      return mistakeList[Math.min(mistakeIdx, Math.max(0, mistakeList.length - 1))] ?? null;
    }
    if (tab === 'curated') {
      return (
        curatedFiltered.find((q) => q.id === curatedId) ??
        getCuratedHeqieById(curatedId) ??
        curatedFiltered[0] ??
        null
      );
    }
    if (tab === 'random') {
      return randomQuestion;
    }
    return customResult;
  }, [
    tab,
    dailyBundle,
    dailyIdx,
    pinnedQuestion,
    mistakeList,
    mistakeIdx,
    curatedFiltered,
    curatedId,
    randomQuestion,
    customResult,
  ]);

  // 切题时重置暂选状态
  useEffect(() => {
    setPendingPickActionId(null);
    setInspectOptionId(null);
  }, [activeQuestion?.id]);

  const submittedActionId = activeQuestion ? selectedActionByQ[activeQuestion.id] : undefined;
  const isAnswered =
    activeQuestion !== null &&
    (submittedActionId !== undefined || activeQuestion.source === 'custom');

  const handleSubmitChoice = async (question: HeqieQuestionItem, actionId: number) => {
    setSelectedActionByQ((prev) => ({ ...prev, [question.id]: actionId }));
    setPendingPickActionId(null);
    setInspectOptionId(actionId);

    const opt = question.options.find((o) => o.id === actionId);
    setAnsweredTotal((c) => c + 1);
    if (opt && (opt.rating === 'match' || opt.rating === 'good')) {
      setGoodTotal((c) => c + 1);
      setStreak((s) => s + 1);
    } else {
      setStreak(0);
    }

    if (question.source === 'daily' && dailyBundle) {
      try {
        const res = await api.submitHeqieDaily(question.id, actionId, dailyBundle.dateKey);
        setDailyBundle((prev) => {
          if (!prev) return prev;
          const nextQs = prev.questions.map((q) => (q.id === question.id ? res.question : q));
          return {
            ...prev,
            questions: nextQs,
            completedCount: nextQs.filter((q) => q.userPreviousActionId !== undefined).length,
          };
        });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : '提交每日一题统计失败');
      }
    }
  };

  const handleToggleMastered = async (question: HeqieQuestionItem) => {
    if (!question.mistakeMeta) return;
    const key = buildMistakeKey(question.mistakeMeta.paipuId, question.mistakeMeta.step);
    const nextVal = !masteredSet.has(key);
    try {
      const res = await api.setHeqieMistakeMastered(key, nextVal);
      setMasteredKeys(res.masteredKeys);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '更新错题进度失败');
    }
  };

  const handleStartSandbox = async (
    question: HeqieQuestionItem,
    initialActionId: number,
    mode: 'player' | 'ai',
  ) => {
    setSandboxLoading(true);
    setErrorMsg(null);
    try {
      const { state } = await api.startHeqieSandbox({ question, initialActionId, mode });
      setSandbox(state);
      setSandboxSourceQ(question);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '启动残局接管失败');
    } finally {
      setSandboxLoading(false);
    }
  };

  const handleStepSandbox = async (actionId: number) => {
    if (!sandbox) return;
    setSandboxLoading(true);
    setErrorMsg(null);
    try {
      const { state } = await api.stepHeqieSandbox(sandbox.sessionId, actionId);
      setSandbox(state);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '沙盘步进失败');
    } finally {
      setSandboxLoading(false);
    }
  };

  // ==================== 自由摆牌器辅助逻辑 ====================
  const customExpectedHandCount = 14 - customMelds.length * 3;
  const customTileCounts = useMemo(() => {
    const c = new Array<number>(TOTAL_TILE_TYPES).fill(0);
    for (const t of customHand) c[t]++;
    for (const m of customMelds) for (const t of m.tiles) c[t]++;
    for (const t of customDiscards) c[t]++;
    return c;
  }, [customHand, customMelds, customDiscards]);

  const handleCustomPickPaletteTile = (tile: TileCode) => {
    setErrorMsg(null);
    if (customAddTarget === 'hand') {
      if (customHand.length >= customExpectedHandCount) {
        setErrorMsg(`当前暗手已满 ${customExpectedHandCount} 张，点击下方手牌可移除`);
        return;
      }
      if (customTileCounts[tile] >= 4) {
        setErrorMsg(`${tileLabel(tile)} 已达 4 张上限`);
        return;
      }
      setCustomHand((prev) => [...prev, tile]);
    } else if (customAddTarget === 'discard') {
      if (customTileCounts[tile] >= 4) {
        setErrorMsg(`${tileLabel(tile)} 已达 4 张上限`);
        return;
      }
      setCustomDiscards((prev) => [...prev, tile]);
    } else if (customAddTarget === 'peng') {
      if (customMelds.length >= 4) {
        setErrorMsg('最多添加 4 组副露');
        return;
      }
      if (customTileCounts[tile] + 3 > 4) {
        setErrorMsg(`${tileLabel(tile)} 剩余不足 3 张，无法添碰`);
        return;
      }
      setCustomMelds((prev) => [...prev, { type: 'peng', tiles: [tile, tile, tile] }]);
      setCustomHand((prev) => prev.slice(0, Math.max(0, 14 - (customMelds.length + 1) * 3)));
    } else if (customAddTarget === 'chi') {
      if (customMelds.length >= 4) {
        setErrorMsg('最多添加 4 组副露');
        return;
      }
      const rank = tile % 9;
      const base = rank > 6 ? tile - (rank - 6) : tile;
      const seq: TileCode[] = [base, base + 1, base + 2];
      if (seq.some((t) => customTileCounts[t] >= 4)) {
        setErrorMsg('顺子中有牌已达 4 张上限');
        return;
      }
      setCustomMelds((prev) => [...prev, { type: 'chi', tiles: seq }]);
      setCustomHand((prev) => prev.slice(0, Math.max(0, 14 - (customMelds.length + 1) * 3)));
    }
  };

  const handleAnalyzeCustom = async () => {
    if (customHand.length !== customExpectedHandCount) {
      setErrorMsg(`请摆满 ${customExpectedHandCount} 张暗手（含摸牌），当前 ${customHand.length} 张`);
      return;
    }
    setCustomLoading(true);
    setErrorMsg(null);
    try {
      const drawn = customHand[customHand.length - 1];
      const baseHand = sortTiles(customHand.slice(0, customHand.length - 1));
      const { question } = await api.analyzeCustomHeqie({
        hand: baseHand,
        drawnTile: drawn,
        melds: customMelds,
        visibleDiscards: customDiscards,
        kamoMode: customKamo,
        birdCount: customBird,
        wallRemaining: customWall,
        oppMeldCounts: customOppMelds,
        oppLocked: customOppLocked,
      });
      setCustomResult(question);
      setInspectOptionId(question.bestActionId);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '摆牌诊断失败');
    } finally {
      setCustomLoading(false);
    }
  };

  // ==================== 统一 2D 牌桌题目渲染器 ====================
  const renderQuestionBoard = (q: HeqieQuestionItem) => {
    const chosenId = submittedActionId;
    const chosenOpt =
      chosenId !== undefined ? q.options.find((o) => o.id === chosenId) : undefined;
    const bestOpt = q.options.find((o) => o.id === q.bestActionId) ?? q.options[0];
    const inspectedOpt =
      q.options.find((o) => o.id === inspectOptionId) ?? bestOpt;

    const discardOptByTile = new Map<TileCode, HeqieActionOption>();
    const nonDiscardOptions: HeqieActionOption[] = [];
    for (const opt of q.options) {
      if (opt.actionType === 'discard' && opt.tile !== undefined) {
        const prev = discardOptByTile.get(opt.tile);
        if (!prev || opt.prob > prev.prob) discardOptByTile.set(opt.tile, opt);
      } else {
        nonDiscardOptions.push(opt);
      }
    }

    const hasOppInfo = Boolean(
      q.tableContext?.opponents.some(
        (o) =>
          o.discards.length > 0 ||
          o.melds.length > 0 ||
          o.isKaiShaiLocked ||
          (o.tenpaiProb ?? 0) >= 0.25,
      ),
    );

    const handleTileClick = (tile: TileCode) => {
      const opt = discardOptByTile.get(tile);
      if (!opt) return;
      if (isAnswered) {
        setInspectOptionId(opt.id);
        return;
      }
      if (pendingPickActionId === opt.id) {
        void handleSubmitChoice(q, opt.id);
      } else {
        setPendingPickActionId(opt.id);
      }
    };

    const pendingOpt =
      pendingPickActionId !== null
        ? q.options.find((o) => o.id === pendingPickActionId)
        : undefined;

    return (
      <div className="space-y-3">
        {/* 题目头部状态栏 */}
        <div className="rounded-xl border border-[#4f3622] bg-[#1a110b] px-3.5 py-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="rounded border border-[#cfa044]/80 bg-[#3a2610] px-1.5 py-0.5 text-[10px] font-bold text-[#ffe59e]">
                {q.categoryLabel}
              </span>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                  q.difficulty === '挑战'
                    ? 'bg-[#4d1713] text-[#ffb5ad]'
                    : q.difficulty === '进阶'
                      ? 'bg-[#3f2b10] text-[#ffe19c]'
                      : 'bg-[#133b2a] text-[#8ef5c6]'
                }`}
              >
                {q.difficulty}
              </span>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                  q.settings.kamoMode
                    ? 'bg-[#4c1c3e] text-[#ffd4f2]'
                    : 'bg-[#1b2e3d] text-[#bae6fd]'
                }`}
              >
                {q.settings.kamoMode ? '卡摸模式（平胡仅自摸）' : '常规模式（平胡可点炮）'}
              </span>
              <span className="font-num rounded bg-[#271910] px-1.5 py-0.5 text-[10px] text-[#cbb390]">
                扎{q.settings.birdCount}鸟 · 余{q.wallRemaining}张
              </span>
            </div>

            {q.pairedQuestionId && (
              <button
                type="button"
                onClick={() => {
                  setTab('curated');
                  setCuratedFilter('all');
                  setCuratedId(q.pairedQuestionId!);
                }}
                className="inline-flex items-center gap-1 rounded-md border border-[#d6a244] bg-[#3a2610] px-2.5 py-1 text-[11px] font-bold text-[#ffe49e] hover:bg-[#4d3214]"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {q.pairedHint ?? '切换规则对照同一手牌'}
              </button>
            )}
          </div>

          <h3 className="mt-1.5 font-display text-sm font-black text-[#fff3dd]">{q.title}</h3>
          <p className="mt-0.5 text-xs leading-relaxed text-[#d4be9e]">{q.prompt}</p>
        </div>

        {/* 四家迷你河牌与对手威胁区（有信息时自动展示） */}
        {hasOppInfo && q.tableContext && (
          <div className="rounded-xl border border-[#3d291b] bg-[#140c07] p-2.5">
            <div className="mb-1.5 text-[10px] font-bold text-[#e2c074]">
              桌面三家河牌、副露与威胁信号
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              {q.tableContext.opponents.map((opp) => (
                <div
                  key={opp.seatIndex}
                  className={`rounded-lg border p-2 text-[10px] ${
                    opp.threatLevel === 'high'
                      ? 'border-[#8e362e]/85 bg-[#26110e]'
                      : opp.threatLevel === 'medium'
                        ? 'border-[#8a6529]/75 bg-[#22170c]'
                        : 'border-[#3a271a] bg-[#18100a]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <div className="flex items-center gap-1">
                      <span className="font-bold text-[#f3dfb8]">{opp.relLabel}</span>
                      {opp.isKaiShaiLocked && (
                        <span className="rounded bg-[#682157] px-1 text-[9px] font-bold text-[#ffd5f5]">
                          开骰锁听
                        </span>
                      )}
                    </div>
                    <span className="font-num text-[#9e876a]">手{opp.handCount}张</span>
                  </div>
                  {opp.melds.length > 0 && (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {opp.melds.map((m, mi) => (
                        <MahjongMeld
                          key={mi}
                          meld={m}
                          ownerSeat={opp.seatIndex}
                          size="xxs"
                          backStyle={backStyle}
                          revealAnGang={false}
                        />
                      ))}
                    </div>
                  )}
                  <div className="mt-1 flex flex-wrap gap-[2px]">
                    {opp.discards.length > 0 ? (
                      opp.discards.slice(-14).map((dt, di) => (
                        <MahjongTile key={`${dt}_${di}`} code={dt} size="xxs" backStyle={backStyle} />
                      ))
                    ) : (
                      <span className="text-[9px] text-[#7c6650]">暂无弃牌</span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* 牌桌主操作区：自己手牌 + 摸牌/来牌 + 副露 + 动作按钮 */}
        <div className="rounded-xl border border-[#563b25] bg-gradient-to-b from-[#172820] to-[#111e18] p-3.5 shadow-inner">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-bold text-[#d9f3e5]">
              {isAnswered
                ? '答后解析中：点击任意手牌可切换查看该切牌的详细牌理'
                : q.turnPhase === 'discard'
                  ? '点击一张手牌选中，再次点击（或点确认切出）提交答案'
                  : '请从下方选择你的实战操作'}
            </span>
            {q.melds.length > 0 && (
              <span className="text-[10px] text-[#9ed6ba]">已有 {q.melds.length} 组副露</span>
            )}
          </div>

          <div className="flex flex-wrap items-end justify-center gap-x-4 gap-y-3 py-2">
            {/* 手牌 + 摸牌 */}
            <div className="flex flex-wrap items-end justify-center gap-1">
              {q.hand.map((code, idx) => {
                const opt = discardOptByTile.get(code);
                const isSelected = Boolean(opt && pendingPickActionId === opt.id);
                const isBest = Boolean(isAnswered && opt && opt.id === q.bestActionId);
                const isChosen = Boolean(isAnswered && opt && opt.id === chosenId);
                const isInspect = Boolean(isAnswered && opt && opt.id === inspectOptionId);
                const badge = isAnswered
                  ? isBest && isChosen
                    ? '同选'
                    : isBest
                      ? 'AI'
                      : isChosen
                        ? '你选'
                        : undefined
                  : undefined;
                const badgeTone = isBest ? 'jade' : isChosen ? 'red' : 'gold';
                return (
                  <button
                    key={`${code}_${idx}`}
                    type="button"
                    disabled={!opt}
                    onClick={() => handleTileClick(code)}
                    className={`group inline-flex flex-col items-center gap-1 transition-transform ${
                      opt ? 'cursor-pointer hover:-translate-y-1.5' : 'cursor-default'
                    }`}
                  >
                    {isAnswered && opt && (
                      <div className="h-[4px] w-[32px] overflow-hidden rounded-full bg-black/40">
                        <div
                          className={`h-full ${
                            opt.rating === 'match'
                              ? 'bg-[#4ade80]'
                              : opt.rating === 'good'
                                ? 'bg-[#38bdf8]'
                                : opt.rating === 'inaccuracy'
                                  ? 'bg-[#f59e0b]'
                                  : 'bg-[#f87171]'
                          }`}
                          style={{ width: `${Math.max(8, Math.round(opt.prob * 100))}%` }}
                        />
                      </div>
                    )}
                    <MahjongTile
                      code={code}
                      size="sm"
                      backStyle={backStyle}
                      selected={isSelected}
                      highlighted={isSelected || isBest || isInspect}
                      badge={badge}
                      badgeTone={badgeTone}
                    />
                  </button>
                );
              })}

              {q.drawnTile !== null && (() => {
                const code = q.drawnTile;
                const opt = discardOptByTile.get(code);
                const isSelected = Boolean(opt && pendingPickActionId === opt.id);
                const isBest = Boolean(isAnswered && opt && opt.id === q.bestActionId);
                const isChosen = Boolean(isAnswered && opt && opt.id === chosenId);
                const isInspect = Boolean(isAnswered && opt && opt.id === inspectOptionId);
                return (
                  <button
                    type="button"
                    disabled={!opt}
                    onClick={() => handleTileClick(code)}
                    className={`ml-2.5 inline-flex flex-col items-center gap-1 transition-transform ${
                      opt ? 'cursor-pointer hover:-translate-y-1.5' : 'cursor-default'
                    }`}
                  >
                    {isAnswered && opt && (
                      <div className="h-[4px] w-[32px] overflow-hidden rounded-full bg-black/40">
                        <div
                          className={`h-full ${
                            opt.rating === 'match'
                              ? 'bg-[#4ade80]'
                              : opt.rating === 'good'
                                ? 'bg-[#38bdf8]'
                                : opt.rating === 'inaccuracy'
                                  ? 'bg-[#f59e0b]'
                                  : 'bg-[#f87171]'
                          }`}
                          style={{ width: `${Math.max(8, Math.round(opt.prob * 100))}%` }}
                        />
                      </div>
                    )}
                    <MahjongTile
                      code={code}
                      size="sm"
                      backStyle={backStyle}
                      selected={isSelected}
                      highlighted={isSelected || isBest || isInspect}
                      badge={
                        isAnswered
                          ? isBest && isChosen
                            ? '同选'
                            : isBest
                              ? 'AI'
                              : isChosen
                                ? '你选'
                                : undefined
                          : '摸牌'
                      }
                      badgeTone={isAnswered ? (isBest ? 'jade' : 'red') : 'gold'}
                    />
                  </button>
                );
              })()}

              {q.offeredTile !== undefined && q.turnPhase === 'react' && (
                <div className="ml-3 inline-flex flex-col items-center gap-1">
                  <MahjongTile
                    code={q.offeredTile}
                    size="sm"
                    backStyle={backStyle}
                    highlighted
                    badge="来牌"
                    badgeTone="gold"
                  />
                </div>
              )}
            </div>

            {/* 自己已有副露 */}
            {q.melds.length > 0 && (
              <div className="flex flex-wrap items-end gap-2">
                {q.melds.map((m, mi) => (
                  <MahjongMeld
                    key={mi}
                    meld={m}
                    ownerSeat={q.mySeat}
                    size="xs"
                    backStyle={backStyle}
                  />
                ))}
              </div>
            )}
          </div>

          {/* 确认切牌条 + 特殊动作按钮（吃/碰/杠/开骰/海底/过） */}
          {!isAnswered && (
            <div className="mt-2 flex flex-wrap items-center justify-center gap-2 border-t border-white/10 pt-2.5">
              {pendingOpt && (
                <button
                  type="button"
                  onClick={() => void handleSubmitChoice(q, pendingOpt.id)}
                  className="th-btn-primary inline-flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-xs font-black"
                >
                  <Check className="h-4 w-4" />
                  确认选择：{pendingOpt.label}
                </button>
              )}
              {nonDiscardOptions.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => void handleSubmitChoice(q, opt.id)}
                  className={`rounded-lg border px-3.5 py-1.5 text-xs font-bold transition-colors ${
                    opt.actionType === 'pass'
                      ? 'border-[#7a634b] bg-[#2a1d14] text-[#e8d5b8] hover:border-[#cfa044]'
                      : opt.actionType === 'kai_shai'
                        ? 'border-[#d67bc5] bg-[#4a1a40] text-[#ffd9f7] hover:bg-[#5e2252]'
                        : 'border-[#54b88e] bg-[#164230] text-[#d5ffeb] hover:bg-[#1c543d]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* ==================== 答后解析面板 ==================== */}
        {isAnswered && (
          <div className="space-y-2.5">
            {/* 1) 分级判定横幅（自定义摆牌跳过对错横幅直接展示 AI 首选） */}
            {chosenOpt && (
              <div className={`rounded-xl border px-3.5 py-2.5 ${RATING_BANNER[chosenOpt.rating].cls}`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-2 font-display text-sm font-black">
                      <span>{RATING_BANNER[chosenOpt.rating].title}</span>
                      {chosenOpt.trapTag && (
                        <span className="rounded bg-black/35 px-2 py-0.5 text-[10px] font-bold text-[#ffd2cb]">
                          陷阱：{chosenOpt.trapTag}
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 text-[11px] opacity-90">
                      你选了「{chosenOpt.label}」（AI 偏好 {formatPolicyPreference(chosenOpt.prob)}
                      {chosenOpt.qLoss !== undefined && chosenOpt.qLoss > 0
                        ? ` · 预期少赚 ${chosenOpt.qLoss.toFixed(1)} 分`
                        : ''}
                      ） · AI 首选「{bestOpt.label}」（{formatPolicyPreference(bestOpt.prob)}）
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {q.mistakeMeta && (
                      <button
                        type="button"
                        onClick={() => void handleToggleMastered(q)}
                        className="inline-flex items-center gap-1 rounded-md border border-white/30 bg-black/25 px-2.5 py-1 text-[11px] font-bold hover:bg-black/40"
                      >
                        <Check className="h-3.5 w-3.5" />
                        {masteredSet.has(
                          buildMistakeKey(q.mistakeMeta.paipuId, q.mistakeMeta.step),
                        )
                          ? '已掌握（点此取消）'
                          : '标记已掌握'}
                      </button>
                    )}
                    {q.source !== 'daily' && (
                      <button
                        type="button"
                        onClick={() =>
                          setSelectedActionByQ((prev) => {
                            const copy = { ...prev };
                            delete copy[q.id];
                            return copy;
                          })
                        }
                        className="inline-flex items-center gap-1 rounded-md border border-white/25 bg-black/20 px-2 py-1 text-[11px] font-semibold hover:bg-black/35"
                      >
                        <RotateCcw className="h-3 w-3" />
                        重做
                      </button>
                    )}
                  </div>
                </div>

                {q.mistakeMeta && (
                  <div className="mt-1.5 border-t border-white/15 pt-1.5 text-[11px] opacity-90">
                    历史实战回顾：当时你选了「{q.mistakeMeta.originalActionLabel}」
                    {chosenOpt.id === q.bestActionId
                      ? '，这次已经成功纠偏命中 AI 一选！'
                      : chosenOpt.id === q.mistakeMeta.originalActionId
                        ? '，和实战一样再次踩坑，建议重点消化下方教练点评。'
                        : '。'}
                  </div>
                )}
              </div>
            )}

            {/* 2) 教练深度点评 */}
            <div className="rounded-xl border border-[#7c5c2d]/80 bg-[#23170c] px-3.5 py-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1 text-[11px] font-black text-[#f6d584]">
                  <Lightbulb className="h-3.5 w-3.5" />
                  AI 教练核心点评
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {chosenOpt && chosenOpt.id !== bestOpt.id && (
                    <button
                      type="button"
                      disabled={sandboxLoading}
                      onClick={() => void handleStartSandbox(q, chosenOpt.id, 'player')}
                      className="inline-flex items-center gap-1 rounded-md border border-[#8a5d3b] bg-[#2e1d11] px-2 py-0.5 text-[10px] font-bold text-[#f3cf98] hover:border-[#cfa044]"
                    >
                      <Play className="h-3 w-3" />
                      按「我的打法」接管打完
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={sandboxLoading}
                    onClick={() => void handleStartSandbox(q, bestOpt.id, 'ai')}
                    className="inline-flex items-center gap-1 rounded-md border border-[#48a87e]/80 bg-[#143a2a] px-2 py-0.5 text-[10px] font-bold text-[#9cf5cb] hover:bg-[#1a4b36]"
                  >
                    <Swords className="h-3 w-3" />
                    按「AI 一选」接管打完
                  </button>
                </div>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-[#f2e2c6]">{q.coachSummary}</p>
            </div>

            {/* 3) 每日一题全服牌友选牌分布 */}
            {q.communityStats && q.communityStats.totalSubmissions > 0 && (
              <div className="rounded-xl border border-[#4c3825] bg-[#18100a] p-3 space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-bold text-[#f2cf78]">全服茶馆牌友选牌分布</span>
                  <span className="font-num text-[10px] text-[#a78f70]">
                    共 {q.communityStats.totalSubmissions} 人作答
                  </span>
                </div>
                <div className="space-y-1">
                  {q.options.slice(0, 5).map((opt) => {
                    const cnt = q.communityStats!.byActionId[String(opt.id)] ?? 0;
                    const pct = Math.round((cnt / q.communityStats!.totalSubmissions) * 100);
                    return (
                      <div key={opt.id} className="flex items-center gap-2 text-[11px]">
                        <span className="w-24 shrink-0 truncate font-semibold text-[#e6d3b3]">
                          {opt.id === q.bestActionId ? '★ ' : ''}
                          {opt.label}
                        </span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#2a1c12]">
                          <div
                            className={`h-full rounded-full ${
                              opt.id === q.bestActionId ? 'bg-[#4ade80]' : 'bg-[#cfa044]'
                            }`}
                            style={{ width: `${Math.max(2, pct)}%` }}
                          />
                        </div>
                        <span className="font-num w-14 text-right text-[10px] text-[#c7b08e]">
                          {pct}% ({cnt})
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* 4) 全手候选评分雷达对比表 + 点击切换进张明细 */}
            <div className="rounded-xl border border-[#4a3322] bg-[#160e09] p-3 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-bold text-[#f2dfb9]">
                  全选项评分与牌理对比（点击任意一行查看具体进张与五路线）
                </span>
                {q.expectedValue !== undefined && (
                  <span className="font-num text-[10px] text-[#a78f70]">
                    局面基准预期 {q.expectedValue >= 0 ? '+' : ''}
                    {q.expectedValue.toFixed(1)} 分
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
                {q.options.slice(0, 8).map((opt) => {
                  const active = inspectedOpt?.id === opt.id;
                  const isMine = chosenId === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setInspectOptionId(opt.id)}
                      className={`flex flex-wrap items-center justify-between gap-1.5 rounded-lg border px-2.5 py-1.5 text-left text-[11px] transition-colors ${
                        active
                          ? 'border-[#e4c06b] bg-[#2c1c10]'
                          : 'border-[#3a271a] bg-[#1b120b] hover:border-[#6e4f32]'
                      }`}
                    >
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`rounded px-1 py-[1px] text-[9px] font-bold ${RATING_BANNER[opt.rating].badgeCls}`}
                        >
                          {opt.id === q.bestActionId
                            ? '一选'
                            : opt.rating === 'good'
                              ? '次选'
                              : opt.rating === 'inaccuracy'
                                ? '疑问'
                                : '恶手'}
                        </span>
                        <span className="font-bold text-[#fff0d4] truncate">{opt.label}</span>
                        {isMine && (
                          <span className="rounded bg-[#682620] px-1 text-[9px] font-bold text-[#ffd2cc]">
                            你选
                          </span>
                        )}
                        {opt.trapTag && (
                          <span className="truncate rounded bg-[#3b1815] px-1 text-[9px] text-[#ffaaa0]">
                            {opt.trapTag}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5 font-num text-[10px]">
                        <span className="text-[#9ef0c8]">{formatPolicyPreference(opt.prob)}</span>
                        {opt.qLoss !== undefined && opt.qLoss > 0 && (
                          <span className="text-[#ff9f96]">-{opt.qLoss.toFixed(1)}分</span>
                        )}
                        {opt.ukeire && (
                          <span className="text-[#cbb390]">
                            {formatShantenText(opt.ukeire.shanten)}·{opt.ukeire.totalCount}张
                          </span>
                        )}
                        {opt.danger !== undefined && opt.danger >= 0.08 && (
                          <span className="text-[#fda4af]">
                            炮{Math.round(opt.danger * 100)}%
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>

              {inspectedOpt?.ukeire && (
                <div className="border-t border-[#362417] pt-2">
                  <UkeireRow
                    label={`「${inspectedOpt.label}」有效进张与大胡路线`}
                    labelTone={inspectedOpt.id === q.bestActionId ? 'ai' : 'whatif'}
                    summary={inspectedOpt.ukeire}
                    backStyle={backStyle}
                  />
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-2 sm:p-4">
      <div className="th-panel th-animate-modal flex h-[min(93vh,810px)] w-full max-w-5xl flex-col overflow-hidden rounded-xl">
        {/* 顶部栏 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#4c3422] bg-[#170e09]/95 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#56b88e]/70 bg-[#143a29] text-[#8ef5c6]">
              <Flame className="h-4 w-4" />
            </div>
            <div>
              <h2 className="font-display text-base font-bold text-[#fff3dd]">
                长沙麻将 · 何切训练营
              </h2>
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#bba384]">
                <span>Gen 4.1 神经网 + 精确牌理 + 残局沙盘</span>
                {answeredTotal > 0 && (
                  <>
                    <span>·</span>
                    <span className="font-num text-[#8ef5c6]">
                      本次正确 {goodTotal}/{answeredTotal} · 连胜 {streak}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="关闭何切训练营"
            className="th-pill rounded-lg p-1.5 text-[#dfd0b8] hover:border-[#dfc070]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* 五大模式切换条 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#3a2719] bg-[#140c08] px-4 py-2">
          <div className="flex flex-wrap items-center gap-1">
            {(
              [
                ['daily', '每日一题'],
                ['mistakes', `我的错题本${mistakeList.length > 0 ? ` (${mistakeList.length})` : ''}`],
                ['curated', `专题闯关 (${curatedAll.length})`],
                ['random', '无尽实战抽题'],
                ['custom', '自由摆牌问 AI'],
              ] as [HeqieTabId, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setTab(id);
                  setErrorMsg(null);
                  if (id !== 'mistakes') setPinnedQuestion(null);
                }}
                className={`rounded-md px-3 py-1.5 text-xs font-bold transition-colors ${
                  tab === id
                    ? 'bg-[#cfa044] text-[#1a1007]'
                    : 'bg-[#24160e] text-[#c7b08e] hover:bg-[#342014] hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* 主体内容区 */}
        <div className="teahouse-scroll flex-1 overflow-y-auto p-3.5 sm:p-4 space-y-3">
          {errorMsg && (
            <div className="rounded-lg border border-[#a13c34] bg-[#361412] px-3 py-2 text-xs text-[#f8b8b0]">
              {errorMsg}
            </div>
          )}

          {/* Tab 1 顶部控制条：每日一题 */}
          {tab === 'daily' && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#4a3322] bg-[#18100a] px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <Trophy className="h-4 w-4 text-[#f2cf78]" />
                <span className="font-bold text-[#fff0d4]">
                  {dailyBundle?.dateKey ?? '今日'} 全服同题挑战
                </span>
                <span className="text-[11px] text-[#b49c7c]">
                  已完成 {dailyBundle?.completedCount ?? 0} / {dailyBundle?.questions.length ?? 3}
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                {(dailyBundle?.questions ?? []).map((dq, idx) => {
                  const done = dq.userPreviousActionId !== undefined || selectedActionByQ[dq.id] !== undefined;
                  return (
                    <button
                      key={dq.id}
                      type="button"
                      onClick={() => setDailyIdx(idx)}
                      className={`rounded-md border px-2.5 py-1 text-[11px] font-bold ${
                        dailyIdx === idx
                          ? 'border-[#e4c06b] bg-[#3a2610] text-[#ffe5a3]'
                          : done
                            ? 'border-[#48a87e]/70 bg-[#133325] text-[#8ef5c6]'
                            : 'border-[#442e1f] bg-[#21150c] text-[#bfa888]'
                      }`}
                    >
                      第 {idx + 1} 题{done ? ' ✓' : ''}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Tab 2 顶部控制条：我的错题本 */}
          {tab === 'mistakes' && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#4a3322] bg-[#18100a] px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-bold text-[#fff0d4]">
                  {pinnedQuestion
                    ? '单手定向特训（来自牌谱复盘）'
                    : `实战恶手 / 疑问手错题本（${mistakeList.length} 题）`}
                </span>
                {pinnedQuestion && (
                  <button
                    type="button"
                    onClick={() => setPinnedQuestion(null)}
                    className="rounded border border-[#5a4229] bg-[#26180f] px-2 py-0.5 text-[10px] text-[#e6c478]"
                  >
                    返回全部错题本
                  </button>
                )}
              </div>
              {!pinnedQuestion && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setShowMastered((v) => !v)}
                    className="rounded border border-[#4a3322] bg-[#23160d] px-2 py-1 text-[10px] text-[#c7b08e]"
                  >
                    {showMastered ? '隐藏已掌握' : '显示已掌握'}
                  </button>
                  <button
                    type="button"
                    disabled={mistakeList.length <= 1}
                    onClick={() =>
                      setMistakeIdx((i) => (i - 1 + mistakeList.length) % Math.max(1, mistakeList.length))
                    }
                    className="rounded border border-[#5a4229] bg-[#24160e] px-2 py-1 text-[11px] font-bold text-[#efd9b2] disabled:opacity-40"
                  >
                    <ChevronLeft className="inline h-3.5 w-3.5" />
                    上一题
                  </button>
                  <span className="font-num text-[11px] text-[#f2cf78]">
                    {mistakeList.length > 0 ? `${Math.min(mistakeIdx + 1, mistakeList.length)} / ${mistakeList.length}` : '0 / 0'}
                  </span>
                  <button
                    type="button"
                    disabled={mistakeList.length <= 1}
                    onClick={() => setMistakeIdx((i) => (i + 1) % Math.max(1, mistakeList.length))}
                    className="rounded border border-[#5a4229] bg-[#24160e] px-2 py-1 text-[11px] font-bold text-[#efd9b2] disabled:opacity-40"
                  >
                    下一题
                    <ChevronRight className="inline h-3.5 w-3.5" />
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Tab 3 顶部控制条：专题闯关 */}
          {tab === 'curated' && (
            <div className="space-y-2 rounded-lg border border-[#4a3322] bg-[#18100a] p-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                {CURATED_FILTERS.map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => {
                      setCuratedFilter(f.id);
                      const nextList =
                        f.id === 'all' ? curatedAll : curatedAll.filter((q) => q.category === f.id);
                      if (nextList[0]) setCuratedId(nextList[0].id);
                    }}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-bold ${
                      curatedFilter === f.id
                        ? 'bg-[#cfa044] text-[#1a1007]'
                        : 'bg-[#24160e] text-[#c7b08e] hover:bg-[#342014]'
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-1">
                {curatedFiltered.map((cq, idx) => {
                  const done = selectedActionByQ[cq.id] !== undefined;
                  const active = activeQuestion?.id === cq.id;
                  return (
                    <button
                      key={cq.id}
                      type="button"
                      onClick={() => setCuratedId(cq.id)}
                      className={`rounded border px-2 py-0.5 text-[10px] font-bold ${
                        active
                          ? 'border-[#e4c06b] bg-[#3b2710] text-[#ffe8ad]'
                          : done
                            ? 'border-[#48a87e]/65 bg-[#123123] text-[#8ef5c6]'
                            : 'border-[#3d291b] bg-[#1e130c] text-[#b9a180]'
                      }`}
                    >
                      {idx + 1}. {cq.title.split('：')[0]}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Tab 4 顶部控制条：无尽实战抽题 */}
          {tab === 'random' && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#4a3322] bg-[#18100a] px-3 py-2">
              <div className="flex flex-wrap items-center gap-1">
                {RANDOM_TOPICS.map((rt) => (
                  <button
                    key={rt.id}
                    type="button"
                    onClick={() => {
                      setRandomTopic(rt.id);
                      void fetchNextRandom(rt.id);
                    }}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-bold ${
                      randomTopic === rt.id
                        ? 'bg-[#cfa044] text-[#1a1007]'
                        : 'bg-[#24160e] text-[#c7b08e] hover:bg-[#342014]'
                    }`}
                  >
                    {rt.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                disabled={randomLoading}
                onClick={() => void fetchNextRandom()}
                className="th-btn-primary inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-bold disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${randomLoading ? 'animate-spin' : ''}`} />
                {randomLoading ? '正在 AI 挑题…' : '下一道实战题'}
              </button>
            </div>
          )}

          {/* Tab 5 专属：自由摆牌问 AI 面板 */}
          {tab === 'custom' && (
            <div className="rounded-xl border border-[#4e3622] bg-[#18100a] p-3.5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-display text-sm font-black text-[#fff2d9]">
                    自由摆牌计算器（线下争议手牌一键问 AI）
                  </div>
                  <div className="text-[11px] text-[#b49c7c]">
                    点击下方牌库添加暗手/副露/已见牌；点下方已摆好的牌即可移除。
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setCustomHand([]);
                      setCustomMelds([]);
                      setCustomDiscards([]);
                      setCustomResult(null);
                    }}
                    className="inline-flex items-center gap-1 rounded-md border border-[#5a352d] bg-[#261210] px-2.5 py-1 text-[11px] font-semibold text-[#df8c83]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    清空
                  </button>
                  <button
                    type="button"
                    disabled={customLoading || customHand.length !== customExpectedHandCount}
                    onClick={() => void handleAnalyzeCustom()}
                    className="th-btn-primary inline-flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-xs font-black disabled:opacity-50"
                  >
                    <Zap className="h-3.5 w-3.5" />
                    {customLoading
                      ? 'AI 诊断中…'
                      : `请 AI 诊断（${customHand.length}/${customExpectedHandCount}张）`}
                  </button>
                </div>
              </div>

              {/* 规则与对手设定行 */}
              <div className="flex flex-wrap items-center gap-3 rounded-lg border border-[#3a271a] bg-[#130c07] px-3 py-2 text-[11px]">
                <button
                  type="button"
                  onClick={() => setCustomKamo((v) => !v)}
                  className={`rounded px-2.5 py-1 font-bold ${
                    customKamo ? 'bg-[#4c1c3e] text-[#ffd4f2]' : 'bg-[#1b2e3d] text-[#bae6fd]'
                  }`}
                >
                  {customKamo ? '卡摸模式' : '常规模式'}
                </button>
                <label className="flex items-center gap-1 text-[#cbb390]">
                  <span>扎鸟:</span>
                  <select
                    value={customBird}
                    onChange={(e) => setCustomBird(Number(e.target.value) as 0 | 2 | 4 | 6)}
                    className="rounded border border-[#4a3322] bg-[#22160e] px-1.5 py-0.5 text-[#fff0d4]"
                  >
                    <option value={0}>0鸟</option>
                    <option value={2}>2鸟</option>
                    <option value={4}>4鸟</option>
                    <option value={6}>6鸟</option>
                  </select>
                </label>
                <label className="flex items-center gap-1 text-[#cbb390]">
                  <span>余墙:</span>
                  <input
                    type="number"
                    min={4}
                    max={55}
                    value={customWall}
                    onChange={(e) => setCustomWall(Math.max(4, Math.min(55, Number(e.target.value) || 32)))}
                    className="font-num w-14 rounded border border-[#4a3322] bg-[#22160e] px-1.5 py-0.5 text-center text-[#fff0d4]"
                  />
                </label>
                <div className="flex flex-wrap items-center gap-1.5 text-[#cbb390]">
                  <span>对手威胁:</span>
                  {(['下家', '对家', '上家'] as const).map((name, idx) => (
                    <button
                      key={name}
                      type="button"
                      onClick={() =>
                        setCustomOppMelds((prev) => {
                          const next = [...prev] as [number, number, number];
                          next[idx] = (next[idx] + 1) % 4;
                          return next;
                        })
                      }
                      onContextMenu={(e) => {
                        e.preventDefault();
                        setCustomOppLocked((prev) => {
                          const next = [...prev] as [boolean, boolean, boolean];
                          next[idx] = !next[idx];
                          return next;
                        });
                      }}
                      title="左键切换副露数(0~3)，右键切换开骰锁听"
                      className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${
                        customOppLocked[idx]
                          ? 'border-[#d67bc5] bg-[#4a1a40] text-[#ffd9f7]'
                          : customOppMelds[idx] >= 2
                            ? 'border-[#d6a244] bg-[#3a2610] text-[#ffe19c]'
                            : 'border-[#3d291b] bg-[#21150c] text-[#b9a180]'
                      }`}
                    >
                      {name} {customOppMelds[idx]}露{customOppLocked[idx] ? '·锁听' : ''}
                    </button>
                  ))}
                </div>
              </div>

              {/* 添加目标切换 + 27 牌点选盘 */}
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span className="text-[#b49c7c]">点击牌库添加到：</span>
                  {(
                    [
                      ['hand', `暗手 (${customHand.length}/${customExpectedHandCount})`],
                      ['peng', '碰副露 (3张)'],
                      ['chi', '吃顺子 (3张)'],
                      ['discard', `牌河已见 (${customDiscards.length})`],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setCustomAddTarget(id)}
                      className={`rounded px-2 py-0.5 font-bold ${
                        customAddTarget === id
                          ? 'bg-[#cfa044] text-[#1a1007]'
                          : 'bg-[#26180f] text-[#c7b08e]'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="space-y-1.5 rounded-lg border border-[#3a271a] bg-[#130c07] p-2">
                  {[0, 1, 2].map((suit) => (
                    <div key={suit} className="flex flex-wrap items-center gap-1">
                      <span className="w-6 text-[10px] font-bold text-[#c7ae8b]">
                        {suit === 0 ? '万' : suit === 1 ? '条' : '筒'}
                      </span>
                      {Array.from({ length: 9 }, (_, r) => suit * 9 + r).map((code) => {
                        const used = customTileCounts[code];
                        return (
                          <button
                            key={code}
                            type="button"
                            disabled={used >= 4}
                            onClick={() => handleCustomPickPaletteTile(code)}
                            className="inline-flex flex-col items-center gap-[1px] hover:-translate-y-0.5 disabled:opacity-35"
                          >
                            <MahjongTile code={code} size="xs" backStyle={backStyle} />
                            <span className="font-num text-[9px] text-[#9c8468]">
                              余{4 - used}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </div>

              {/* 当前已摆手牌 / 副露 / 已见牌预览 */}
              <div className="space-y-2 rounded-lg border border-[#3d2b1d] bg-[#15241d] p-2.5">
                <div className="flex flex-wrap items-end gap-1">
                  {customHand.length === 0 ? (
                    <span className="text-xs text-[#9ac2ae]">请从上方点选 14 张手牌…</span>
                  ) : (
                    customHand.map((code, idx) => (
                      <button
                        key={`${code}_${idx}`}
                        type="button"
                        onClick={() => setCustomHand((prev) => prev.filter((_, i) => i !== idx))}
                        title="点击移除这张牌"
                        className="hover:opacity-75"
                      >
                        <MahjongTile
                          code={code}
                          size="xs"
                          backStyle={backStyle}
                          badge={idx === customHand.length - 1 && customHand.length === customExpectedHandCount ? '摸' : undefined}
                        />
                      </button>
                    ))
                  )}
                  {customMelds.map((m, mi) => (
                    <button
                      key={mi}
                      type="button"
                      onClick={() => setCustomMelds((prev) => prev.filter((_, i) => i !== mi))}
                      title="点击移除该副露"
                      className="ml-2 hover:opacity-75"
                    >
                      <MahjongMeld meld={m} ownerSeat={0} size="xxs" backStyle={backStyle} />
                    </button>
                  ))}
                </div>
                {customDiscards.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1 border-t border-white/10 pt-1.5 text-[10px] text-[#9ac2ae]">
                    <span>已见牌河（点可删）：</span>
                    {customDiscards.map((t, ti) => (
                      <button
                        key={`${t}_${ti}`}
                        type="button"
                        onClick={() => setCustomDiscards((prev) => prev.filter((_, i) => i !== ti))}
                      >
                        <MahjongTile code={t} size="xxs" backStyle={backStyle} />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 加载与空态 */}
          {((tab === 'daily' && dailyLoading) ||
            (tab === 'mistakes' && mistakesLoading) ||
            (tab === 'random' && randomLoading && !randomQuestion)) && (
            <div className="rounded-xl border border-[#452f1f] bg-[#19100a] py-14 text-center text-xs text-[#b59d7e]">
              正在调用神经网络与牌理引擎准备题目…
            </div>
          )}

          {tab === 'mistakes' && !mistakesLoading && !activeQuestion && (
            <div className="rounded-xl border border-[#452f1f] bg-[#19100a] py-14 text-center space-y-2">
              <div className="text-sm font-bold text-[#f3dfb8]">
                {paipuRecords.length === 0
                  ? '暂无牌谱错题，打完几局后恶手会自动收录进来！'
                  : '太棒了！当前所有牌谱错题都已全部掌握！'}
              </div>
              <div className="text-xs text-[#a78f70]">
                可以先去「专题闯关」或「无尽实战抽题」保持手感。
              </div>
            </div>
          )}

          {/* 题目主体 */}
          {activeQuestion && renderQuestionBoard(activeQuestion)}

          {/* ==================== 残局接管试打内嵌沙盘 ==================== */}
          {sandbox && (
            <div className="rounded-xl border-2 border-[#cfa044]/85 bg-[#121e19] p-3.5 space-y-3 shadow-[0_8px_30px_rgba(0,0,0,0.6)]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2 font-display text-sm font-black text-[#ffe6a8]">
                    <span>
                      残局接管试打（{sandbox.mode === 'ai' ? 'AI 路线' : '你的路线'} · 初始：
                      {sandbox.initialActionLabel}）
                    </span>
                    <span className="font-num rounded bg-black/35 px-2 py-0.5 text-[10px] text-[#9ef0c8]">
                      余 {sandbox.wallRemaining} 张 · 已走 {sandbox.stepsPlayed} 步
                    </span>
                  </div>
                  <div className="text-[10px] text-[#9bc6b1]">
                    采用相同无透视牌山种子，可随时切换另一路线进行 A/B 同牌山对比！
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  {sandboxSourceQ && (
                    <button
                      type="button"
                      disabled={sandboxLoading}
                      onClick={() => {
                        const altMode = sandbox.mode === 'ai' ? 'player' : 'ai';
                        const altId =
                          altMode === 'ai'
                            ? sandboxSourceQ.bestActionId
                            : selectedActionByQ[sandboxSourceQ.id] ?? sandboxSourceQ.options[1]?.id ?? sandboxSourceQ.bestActionId;
                        void handleStartSandbox(sandboxSourceQ, altId, altMode);
                      }}
                      className="rounded-md border border-[#cfa044]/80 bg-[#3a2610] px-2.5 py-1 text-[10px] font-bold text-[#ffe5a3]"
                    >
                      同牌山换「{sandbox.mode === 'ai' ? '你的路线' : 'AI 路线'}」重打
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setSandbox(null)}
                    className="rounded-md border border-white/20 bg-black/30 px-2 py-1 text-[10px] text-[#d5e8de]"
                  >
                    关闭沙盘
                  </button>
                </div>
              </div>

              {/* 实时事件流 */}
              <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-[#b9d9c8]">
                {sandbox.recentEvents.map((ev, i) => (
                  <span key={i} className="rounded bg-black/30 px-1.5 py-0.5">
                    {ev}
                  </span>
                ))}
              </div>

              {/* 终局结算 OR 当前可交互手牌/操作 */}
              {sandbox.isTerminal && sandbox.result ? (
                <div className="rounded-lg border border-[#e4c06b]/70 bg-[#23180c] p-3 text-center space-y-1">
                  <div className="font-display text-base font-black text-[#fff0d0]">
                    残局结束 · 本局净分{' '}
                    <span
                      className={
                        sandbox.result.myNet > 0
                          ? 'text-[#72cf97]'
                          : sandbox.result.myNet < 0
                            ? 'text-[#eb786e]'
                            : 'text-[#d2be9e]'
                      }
                    >
                      {sandbox.result.myNet > 0 ? `+${sandbox.result.myNet}` : sandbox.result.myNet} 分
                    </span>
                  </div>
                  <div className="text-xs text-[#d7c09e]">
                    {sandbox.result.fanNames.length > 0
                      ? `胡牌牌型：${sandbox.result.fanNames.join(' · ')}`
                      : '荒庄流局'}
                  </div>
                </div>
              ) : (
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-end justify-center gap-1">
                    {sandbox.hand.map((code, idx) => {
                      const act = sandbox.legalActions.find(
                        (a) => a.actionType === 'discard' && a.tile === code,
                      );
                      return (
                        <button
                          key={`${code}_${idx}`}
                          type="button"
                          disabled={!act || sandboxLoading}
                          onClick={() => act && void handleStepSandbox(act.id)}
                          className={act ? 'cursor-pointer hover:-translate-y-1 transition-transform' : 'cursor-default'}
                        >
                          <MahjongTile code={code} size="sm" backStyle={backStyle} />
                        </button>
                      );
                    })}
                    {sandbox.drawnTile !== null && (() => {
                      const act = sandbox.legalActions.find(
                        (a) => a.actionType === 'discard' && a.tile === sandbox.drawnTile,
                      );
                      return (
                        <button
                          type="button"
                          disabled={!act || sandboxLoading}
                          onClick={() => act && void handleStepSandbox(act.id)}
                          className={`ml-2 ${act ? 'cursor-pointer hover:-translate-y-1 transition-transform' : 'cursor-default'}`}
                        >
                          <MahjongTile
                            code={sandbox.drawnTile}
                            size="sm"
                            backStyle={backStyle}
                            badge="摸"
                          />
                        </button>
                      );
                    })()}
                    {sandbox.offeredTile !== undefined && sandbox.turnPhase === 'react' && (
                      <div className="ml-2">
                        <MahjongTile
                          code={sandbox.offeredTile}
                          size="sm"
                          backStyle={backStyle}
                          highlighted
                          badge="来牌"
                        />
                      </div>
                    )}
                  </div>

                  {/* 沙盘非切牌操作按钮 */}
                  <div className="flex flex-wrap items-center justify-center gap-1.5">
                    {sandbox.legalActions
                      .filter((a) => a.actionType !== 'discard')
                      .map((a) => (
                        <button
                          key={a.id}
                          type="button"
                          disabled={sandboxLoading}
                          onClick={() => void handleStepSandbox(a.id)}
                          className={`rounded-lg border px-3 py-1 text-xs font-bold ${
                            a.actionType === 'hu'
                              ? 'border-[#f87171] bg-[#7f1d1d] text-[#ffe8d6]'
                              : a.actionType === 'pass'
                                ? 'border-[#7a634b] bg-[#2a1d14] text-[#e8d5b8]'
                                : 'border-[#48a87e] bg-[#164230] text-[#d5ffeb]'
                          }`}
                        >
                          {a.label}
                        </button>
                      ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
