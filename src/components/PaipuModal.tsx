import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../services/api';
import { formatPolicyPreference } from '../shared/aiPreference';
import { tileLabel } from '../shared/mahjongRules';
import { AIReviewDecisionSnapshot } from './AIReviewDecisionSnapshot';
import { CatAvatar } from './CatAvatar';
import { MahjongBirdTile, MahjongHandSummary, MahjongTile } from './MahjongTile';
import type {
  AIDecisionRating,
  PaipuActionEvent,
  PaipuRecord,
  TileBackStyle,
} from '../shared/types';
import {
  ScrollText,
  X,
  RefreshCw,
  Trash2,
  Sparkles,
  ChevronLeft,
  Filter,
} from './icons';

interface PaipuModalProps {
  backStyle?: TileBackStyle;
  onClose: () => void;
}

const WIND_NAMES = ['东', '南', '西', '北'];

type ListFilter = 'all' | 'win' | 'loss' | 'dahu' | 'draw';
type DetailTab = 'final' | 'opening' | 'flow' | 'ai';

const RATING_META: Record<AIDecisionRating, { label: string; cls: string; dot: string }> = {
  match: {
    label: 'AI一选',
    cls: 'border-[#48a87e]/80 bg-[#133b2a] text-[#8ef5c6]',
    dot: '#4ade80',
  },
  good: {
    label: '合理次选',
    cls: 'border-[#4b94a8]/75 bg-[#123340] text-[#a7e9fa]',
    dot: '#38bdf8',
  },
  inaccuracy: {
    label: '疑问手',
    cls: 'border-[#d6a244]/80 bg-[#3f2b10] text-[#ffe19c]',
    dot: '#f59e0b',
  },
  blunder: {
    label: '恶手',
    cls: 'border-[#e06459]/85 bg-[#4d1713] text-[#ffb5ad]',
    dot: '#f87171',
  },
};

const PHASE_LABELS: Record<'qishou' | 'discard' | 'react' | 'haidi', string> = {
  qishou: '起手',
  discard: '出牌',
  react: '响应',
  haidi: '海底',
};

function displayFan(name: string): string {
  return name === '全球人' ? '全求人' : name;
}

function formatTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function formatSourceLabel(rec: PaipuRecord): string {
  switch (rec.winSource) {
    case 'draw':
      return '荒庄流局';
    case 'flower':
      return '杠上开花';
    case 'gang_pao':
      return '杠上炮';
    case 'rob':
      return '抢杠胡';
    case 'haidi_self':
      return '海底捞月';
    case 'haidi_pao':
      return '海底炮';
    case 'self':
      return '自摸';
    default:
      return '点炮胡';
  }
}

const ACTION_META: Record<PaipuActionEvent['type'], { label: string; cls: string; key: boolean }> = {
  discard: { label: '出牌', cls: 'border-[#5c4530]/70 bg-[#23170f] text-[#d9c4a4]', key: false },
  chi: { label: '吃', cls: 'border-[#4a9c7d]/70 bg-[#153a2d] text-[#a7f0d2]', key: true },
  peng: { label: '碰', cls: 'border-[#4b94a8]/70 bg-[#14343f] text-[#aee8f7]', key: true },
  an_gang: { label: '暗杠', cls: 'border-[#cf9f42]/75 bg-[#3c2910] text-[#ffe39c]', key: true },
  ming_gang: { label: '明杠', cls: 'border-[#cf9f42]/75 bg-[#3c2910] text-[#ffe39c]', key: true },
  bu_gang: { label: '补杠', cls: 'border-[#cf9f42]/75 bg-[#3c2910] text-[#ffe39c]', key: true },
  kai_shai: { label: '开骰', cls: 'border-[#c47ab4]/80 bg-[#3c1934] text-[#f8cdf0]', key: true },
  sixi: { label: '四喜', cls: 'border-[#e0b24e]/85 bg-[#462c0b] text-[#ffe69e]', key: true },
  qishou: { label: '起手胡', cls: 'border-[#e8ba55]/85 bg-[#4a2b0c] text-[#ffeba8]', key: true },
  haidi: { label: '海底', cls: 'border-[#6f97c4]/80 bg-[#17283b] text-[#cde6ff]', key: true },
  hu: { label: '胡牌', cls: 'border-[#e6695e]/85 bg-[#5c1914] text-[#ffe6d6]', key: true },
};

export const PaipuModal: React.FC<PaipuModalProps> = ({ backStyle = 'jade', onClose }) => {
  const [records, setRecords] = useState<PaipuRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<ListFilter>('all');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailTab, setDetailTab] = useState<DetailTab>('final');
  const [onlyKeyActions, setOnlyKeyActions] = useState(false);
  const [onlyMistakes, setOnlyMistakes] = useState(false);
  const [focusedReviewStep, setFocusedReviewStep] = useState<number | null>(null);
  const [mobileDetailOpen, setMobileDetailOpen] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const loadRecords = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getPaipuList();
      setRecords(res.records);
      setSelectedId((prev) =>
        prev && res.records.some((r) => r.id === prev) ? prev : res.records[0]?.id ?? null,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载牌谱失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRecords();
  }, [loadRecords]);

  const filteredRecords = useMemo(() => {
    return records.filter((r) => {
      if (filter === 'win') return r.myScoreDelta > 0;
      if (filter === 'loss') return r.myScoreDelta < 0;
      if (filter === 'draw') return r.winSource === 'draw';
      if (filter === 'dahu') {
        const mySnap = r.playerSnapshots[r.mySeat];
        return Boolean(mySnap && mySnap.winningTile !== null && mySnap.basePoints > 1);
      }
      return true;
    });
  }, [records, filter]);

  const selected = useMemo(
    () =>
      filteredRecords.find((r) => r.id === selectedId) ??
      filteredRecords[0] ??
      null,
    [filteredRecords, selectedId],
  );

  const summaryStats = useMemo(() => {
    let wins = 0;
    let net = 0;
    let daHu = 0;
    for (const r of records) {
      if (r.myScoreDelta > 0) wins += 1;
      net += r.myScoreDelta;
      const mySnap = r.playerSnapshots[r.mySeat];
      if (mySnap && mySnap.winningTile !== null && mySnap.basePoints > 1) daHu += 1;
    }
    return { total: records.length, wins, net, daHu };
  }, [records]);

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await api.deletePaipu(id);
      setRecords((prev) => {
        const next = prev.filter((r) => r.id !== id);
        if (selectedId === id) {
          setSelectedId(next[0]?.id ?? null);
          if (next.length === 0) setMobileDetailOpen(false);
        }
        return next;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除牌谱失败');
    } finally {
      setDeletingId(null);
    }
  };

  const visibleActions = useMemo(() => {
    if (!selected) return [];
    if (!onlyKeyActions) return selected.actions;
    return selected.actions.filter((a) => ACTION_META[a.type]?.key);
  }, [selected, onlyKeyActions]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/72 p-2 sm:p-4">
      <div className="th-panel th-animate-modal flex h-[min(92vh,760px)] w-full max-w-5xl flex-col overflow-hidden rounded-xl">
        {/* 顶部标题栏 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#4c3422] bg-[#170e09]/95 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#e0be6d]/60 bg-[#3a2312] text-[#f2cf78]">
              <ScrollText className="h-4 w-4" />
            </div>
            <div>
              <h2 className="font-display text-base font-bold text-[#fff3dd]">我的牌谱</h2>
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#bba384]">
                <span>共 {summaryStats.total} 局记录</span>
                <span>·</span>
                <span>盈利 {summaryStats.wins} 局</span>
                <span>·</span>
                <span
                  className={`font-num font-bold ${
                    summaryStats.net > 0
                      ? 'text-[#72cf97]'
                      : summaryStats.net < 0
                        ? 'text-[#eb786e]'
                        : 'text-[#d2be9e]'
                  }`}
                >
                  累计 {summaryStats.net > 0 ? `+${summaryStats.net}` : summaryStats.net} 分
                </span>
                {summaryStats.daHu > 0 && (
                  <>
                    <span>·</span>
                    <span className="text-[#f0cf7b]">大胡 {summaryStats.daHu} 次</span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => void loadRecords()}
              disabled={loading}
              aria-label="刷新牌谱"
              title="刷新牌谱"
              className="th-pill rounded-lg p-1.5 text-[#dfd0b8] hover:border-[#dfc070] disabled:opacity-50"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="关闭牌谱"
              className="th-pill rounded-lg p-1.5 text-[#dfd0b8] hover:border-[#dfc070]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* 筛选条 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#3a2719] bg-[#140c08] px-4 py-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ['all', '全部'],
                ['win', '赢分'],
                ['loss', '输分'],
                ['dahu', '我胡大胡'],
                ['draw', '流局'],
              ] as [ListFilter, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFilter(id)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-bold transition-colors ${
                  filter === id
                    ? 'bg-[#cfa044] text-[#1a1007]'
                    : 'bg-[#24160e] text-[#c7b08e] hover:bg-[#342014] hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <span className="text-[11px] text-[#9b8468]">自动保留最近 50 局本人参与的对局</span>
        </div>

        {/* 主体双栏 */}
        <div className="flex min-h-0 flex-1 overflow-hidden">
          {/* 左侧牌谱列表 */}
          <div
            className={`teahouse-scroll w-full shrink-0 space-y-1.5 overflow-y-auto border-r border-[#3d291b] bg-[#130b07] p-2.5 md:w-[290px] ${
              mobileDetailOpen ? 'hidden md:block' : 'block'
            }`}
          >
            {loading && records.length === 0 && (
              <div className="py-12 text-center text-xs text-[#a99173]">正在加载历史牌谱…</div>
            )}
            {error && (
              <div className="rounded-lg border border-[#a13c34] bg-[#361412] p-3 text-xs text-[#f8b8b0]">
                {error}
              </div>
            )}
            {!loading && !error && filteredRecords.length === 0 && (
              <div className="py-14 text-center text-xs text-[#9e876b]">
                <ScrollText className="mx-auto mb-2 h-7 w-7 opacity-45" />
                <div>{records.length === 0 ? '暂无牌谱记录，打完一局后会自动保存' : '该筛选条件下暂无牌谱'}</div>
              </div>
            )}

            {filteredRecords.map((rec) => {
              const active = selected?.id === rec.id;
              const outcomeCls =
                rec.myScoreDelta > 0
                  ? 'border-[#52a674]/70 bg-[#173f2d] text-[#8ef0b8]'
                  : rec.myScoreDelta < 0
                    ? 'border-[#b9574e]/70 bg-[#421815] text-[#ffa9a0]'
                    : 'border-[#6f5d4b]/60 bg-[#271e18] text-[#cbb89f]';
              const outcomeText =
                rec.myScoreDelta > 0 ? '赢' : rec.myScoreDelta < 0 ? '输' : '平';
              const mainFan =
                rec.winSource === 'draw'
                  ? '荒庄流局'
                  : rec.fanNames.length > 0
                    ? rec.fanNames.map(displayFan).join('·')
                    : formatSourceLabel(rec);

              return (
                <button
                  key={rec.id}
                  type="button"
                  onClick={() => {
                    setSelectedId(rec.id);
                    setMobileDetailOpen(true);
                  }}
                  className={`w-full rounded-lg border px-3 py-2 text-left transition-colors ${
                    active
                      ? 'border-[#e4c06b] bg-[#2e1c10] shadow-[0_0_12px_rgba(228,192,107,0.18)]'
                      : 'border-[#3d291a] bg-[#1a110b] hover:border-[#785735] hover:bg-[#24160e]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-bold leading-none ${outcomeCls}`}
                      >
                        {outcomeText}
                      </span>
                      <span className="truncate font-display text-xs font-bold text-[#fff1d5]">
                        {mainFan}
                      </span>
                    </div>
                    <span
                      className={`font-num shrink-0 text-sm font-black ${
                        rec.myScoreDelta > 0
                          ? 'text-[#72cf97]'
                          : rec.myScoreDelta < 0
                            ? 'text-[#eb786e]'
                            : 'text-[#a89479]'
                      }`}
                    >
                      {rec.myScoreDelta > 0 ? `+${rec.myScoreDelta}` : rec.myScoreDelta}分
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center justify-between gap-1 text-[10px] text-[#a79072]">
                    <span>
                      {formatTime(rec.playedAt)} · 第{rec.roundNumber}/{rec.totalRounds}局
                    </span>
                    <span className="flex items-center gap-1.5">
                      {rec.aiReview && (
                        <span className="rounded bg-[#133a29] px-1 py-[1px] font-num text-[9px] font-bold text-[#8cf0c3]">
                          AI {Math.round(rec.aiReview.agreementRate * 100)}%
                        </span>
                      )}
                      <span>
                        {rec.settings.kamoMode ? '卡摸' : '常规'} · 扎{rec.settings.birdCount}鸟
                      </span>
                    </span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* 右侧单局复盘详情 */}
          <div
            className={`teahouse-scroll flex-1 overflow-y-auto p-3 sm:p-4 ${
              mobileDetailOpen ? 'block' : 'hidden md:block'
            }`}
          >
            {!selected ? (
              <div className="flex h-full items-center justify-center text-xs text-[#9c8467]">
                选择左侧一局牌谱查看完整复盘
              </div>
            ) : (
              <div className="space-y-3">
                {/* 详情头部 */}
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#4d3421] bg-[#1a100a] px-3.5 py-2.5">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setMobileDetailOpen(false)}
                      className="th-pill rounded-md p-1 text-[#dfd0b8] md:hidden"
                      aria-label="返回列表"
                    >
                      <ChevronLeft className="h-4 w-4" />
                    </button>
                    <div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-display text-sm font-black text-[#fff3dc]">
                          {selected.winSource === 'draw'
                            ? '荒庄流局'
                            : selected.fanNames.map(displayFan).join(' · ') || formatSourceLabel(selected)}
                        </span>
                        <span className="rounded bg-[#2b1b11] px-1.5 py-0.5 text-[10px] text-[#d5bd99]">
                          {formatSourceLabel(selected)}
                        </span>
                        <span className="rounded bg-[#2b1b11] px-1.5 py-0.5 text-[10px] text-[#c7b08e]">
                          第 {selected.roundNumber}/{selected.totalRounds} 局
                        </span>
                        <span className="rounded bg-[#2b1b11] px-1.5 py-0.5 text-[10px] text-[#c7b08e]">
                          {selected.isSinglePlayer ? '单人猫局' : `房 ${selected.roomCode}`}
                        </span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-[#a79072]">
                        {formatTime(selected.playedAt)} · 我的座位：{WIND_NAMES[selected.mySeat]}位 ·{' '}
                        {selected.settings.kamoMode ? '卡摸模式' : '常规模式'} · 扎
                        {selected.settings.birdCount}鸟
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-2.5">
                    <div className="text-right">
                      <div
                        className={`font-num text-lg font-black leading-none ${
                          selected.myScoreDelta > 0
                            ? 'text-[#72cf97]'
                            : selected.myScoreDelta < 0
                              ? 'text-[#eb786e]'
                              : 'text-[#b5a084]'
                        }`}
                      >
                        {selected.myScoreDelta > 0
                          ? `+${selected.myScoreDelta}`
                          : selected.myScoreDelta}
                        分
                      </div>
                      <div className="mt-0.5 font-num text-[10px] text-[#a99274]">
                        局末 {selected.myFinalScore} 分
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={deletingId === selected.id}
                      onClick={() => void handleDelete(selected.id)}
                      title="删除这条牌谱"
                      aria-label="删除这条牌谱"
                      className="rounded-lg border border-[#5a352d] bg-[#261210] p-1.5 text-[#df8c83] hover:border-[#c65e53] hover:text-white disabled:opacity-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* 复盘子页签 */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="inline-flex items-center gap-1 rounded-lg bg-[#140c08] p-1 border border-[#3e291b]">
                    {(
                      [
                        ['final', '终局牌型'],
                        ['opening', '起手暗牌'],
                        ['flow', `行牌流水 (${selected.actions.length})`],
                        [
                          'ai',
                          selected.aiReview
                            ? `AI 复盘 (${Math.round(selected.aiReview.agreementRate * 100)}%)`
                            : 'AI 复盘',
                        ],
                      ] as [DetailTab, string][]
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => {
                          setDetailTab(id);
                          setFocusedReviewStep(null);
                        }}
                        className={`rounded-md px-3 py-1 text-xs font-bold transition-colors ${
                          detailTab === id
                            ? 'bg-[#cfa044] text-[#1a1007]'
                            : 'text-[#c9b290] hover:text-white'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {detailTab === 'flow' && (
                    <button
                      type="button"
                      onClick={() => setOnlyKeyActions((v) => !v)}
                      className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-semibold ${
                        onlyKeyActions
                          ? 'border-[#e0be6d] bg-[#3a2611] text-[#ffe5a3]'
                          : 'border-[#4a3322] bg-[#1a110b] text-[#baa282]'
                      }`}
                    >
                      <Filter className="h-3 w-3" />
                      {onlyKeyActions ? '仅看吃碰杠四喜胡' : '全部步骤'}
                    </button>
                  )}

                  {detailTab === 'ai' && selected.aiReview && (
                    <button
                      type="button"
                      onClick={() => setOnlyMistakes((v) => !v)}
                      className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-semibold ${
                        onlyMistakes
                          ? 'border-[#e06459] bg-[#451714] text-[#ffb5ad]'
                          : 'border-[#4a3322] bg-[#1a110b] text-[#baa282]'
                      }`}
                    >
                      <Filter className="h-3 w-3" />
                      {onlyMistakes ? '仅看恶手与疑问手' : '全部决策'}
                    </button>
                  )}
                </div>

                {/* Tab 1: 终局牌型 */}
                {detailTab === 'final' && (
                  <div className="space-y-2">
                    {selected.qishouRecords.length > 0 && (
                      <div className="flex flex-wrap items-center gap-2 rounded-lg border border-[#5d4229]/75 bg-[#20130c] px-3 py-1.5 text-xs">
                        <span className="inline-flex items-center gap-1 font-bold text-[#ecc977]">
                          <Sparkles className="h-3.5 w-3.5" />
                          起手/四喜
                        </span>
                        {selected.qishouRecords.map((q, qi) => (
                          <div key={qi} className="flex flex-wrap items-center gap-1.5 text-[#f2dfc0]">
                            <span className="font-semibold">
                              {selected.playerSnapshots[q.seat]?.catConfig.name}（{q.types.join('、')}）
                            </span>
                            <div className="flex items-end gap-[2px]">
                              {q.tiles.slice(0, 4).map((t, ti) => (
                                <MahjongTile key={ti} code={t} size="xs" backStyle={backStyle} />
                              ))}
                            </div>
                            {q.dice && (
                              <span className="font-num rounded bg-[#140c08] px-1.5 py-0.5 text-[10px] font-bold text-[#f2cf78]">
                                骰子 {q.dice[0]}+{q.dice[1]}
                                {q.scoreDeltas ? ` · +${q.scoreDeltas[q.seat]}分` : ''}
                              </span>
                            )}
                          </div>
                        ))}
                      </div>
                    )}

                    {selected.gangRevealTiles && selected.gangRevealTiles.length > 0 && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#5d4229]/75 bg-[#20130c] px-3 py-1.5 text-xs">
                        <span className="font-bold text-[#f0cf80]">
                          {selected.winSource === 'gang_pao' ? '开骰明弃' : '开骰亮牌'}
                          {selected.dice ? `（骰子 ${selected.dice[0]}+${selected.dice[1]}）` : ''}
                        </span>
                        <div className="flex items-end gap-1">
                          {selected.gangRevealTiles.map((c, idx) => (
                            <MahjongTile key={`${c}_${idx}`} code={c} size="xs" backStyle={backStyle} />
                          ))}
                        </div>
                      </div>
                    )}

                    {selected.playerSnapshots.map((p) => {
                      const isMe = p.seatIndex === selected.mySeat;
                      const isWinner = p.winningTile !== null;
                      return (
                        <div
                          key={p.seatIndex}
                          className={`rounded-lg border px-3 py-2 ${
                            isWinner
                              ? 'border-[#dfc070]/75 bg-[#2a180d]'
                              : isMe
                                ? 'border-[#6da88c]/55 bg-[#161e19]'
                                : 'border-[#442e1f]/80 bg-[#160e09]'
                          }`}
                        >
                          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <CatAvatar cat={p.catConfig} size={26} highlight={isWinner} />
                              <span className="rounded bg-[#2e1e14] px-1.5 py-0.5 font-display text-[10px] font-bold text-[#d8b468]">
                                {WIND_NAMES[p.seatIndex]}
                              </span>
                              <span className="font-display text-xs font-bold text-[#fff4de]">
                                {p.catConfig.name}
                              </span>
                              {isMe && (
                                <span className="rounded bg-[#29634b] px-1.5 py-0.5 text-[10px] font-bold text-[#dcfff0]">
                                  我
                                </span>
                              )}
                              {p.isDealer && (
                                <span className="rounded bg-[#8d2720] px-1 py-0.5 text-[10px] font-bold text-[#fff2d2]">
                                  庄
                                </span>
                              )}
                              {isWinner && (
                                <span className="text-[11px] text-[#e5c478]">
                                  · {p.fanNames.map(displayFan).join(' · ')}（基础 {p.basePoints} 分）
                                </span>
                              )}
                            </div>
                            <span
                              className={`font-num text-sm font-black ${
                                p.scoreDelta > 0
                                  ? 'text-[#72cf97]'
                                  : p.scoreDelta < 0
                                    ? 'text-[#eb786e]'
                                    : 'text-[#9d886d]'
                              }`}
                            >
                              {p.scoreDelta > 0 ? `+${p.scoreDelta}` : p.scoreDelta}分
                            </span>
                          </div>

                          <MahjongHandSummary
                            concealedHand={p.concealedHand}
                            melds={p.melds}
                            ownerSeat={p.seatIndex}
                            winningTile={p.winningTile}
                            winningLabel={
                              p.roleTag === 'self_draw' ? '自摸' : isWinner ? '胡' : undefined
                            }
                            handSize="xs"
                            meldSize="xs"
                            backStyle={backStyle}
                            layout="responsive"
                          />

                          {selected.winSource === 'draw' && p.tingWaits && p.tingWaits.length > 0 && (
                            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 border-t border-[#3b2719]/70 pt-1.5 text-[10px] text-[#bfa888]">
                              <span className="rounded bg-[#1f4d3b] px-1.5 py-0.5 font-bold text-[#a6ebd0]">
                                已听牌
                              </span>
                              {p.tingWaits.map((wt) => (
                                <MahjongTile key={wt} code={wt} size="xs" backStyle={backStyle} />
                              ))}
                            </div>
                          )}
                        </div>
                      );
                    })}

                    {selected.birds.length > 0 && selected.winnerSeats.length > 0 && (
                      <div className="rounded-lg border border-[#5d4229]/75 bg-[#150d08] px-3 py-2">
                        <div className="mb-1.5 text-xs font-display font-bold text-[#ecc977]">
                          抓鸟开奖
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {selected.birds.map((bird, bi) => {
                            const wSeat = selected.winnerSeats[0];
                            const hit =
                              bird.targetSeat === wSeat ||
                              selected.loserSeat === null ||
                              bird.targetSeat === selected.loserSeat;
                            const targetName =
                              bird.targetSeat === wSeat
                                ? '赢家'
                                : selected.playerSnapshots[bird.targetSeat]?.catConfig.name ??
                                  `${WIND_NAMES[bird.targetSeat]}位`;
                            return (
                              <MahjongBirdTile
                                key={`${bird.tile}_${bi}`}
                                bird={bird}
                                winnerSeat={wSeat}
                                targetName={targetName}
                                hit={hit}
                                isHaiDiBird={
                                  selected.birds.length === 1 &&
                                  bird.times === 2 &&
                                  (selected.winSource === 'haidi_self' ||
                                    selected.winSource === 'haidi_pao')
                                }
                                backStyle={backStyle}
                              />
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Tab 2: 起手暗牌 */}
                {detailTab === 'opening' && (
                  <div className="space-y-2">
                    {[selected.mySeat, ...[0, 1, 2, 3].filter((s) => s !== selected.mySeat)].map(
                      (seatIdx) => {
                        const snap = selected.playerSnapshots[seatIdx];
                        const hand = selected.openingHands[seatIdx] ?? [];
                        const isMe = seatIdx === selected.mySeat;
                        return (
                          <div
                            key={seatIdx}
                            className={`rounded-lg border px-3 py-2 ${
                              isMe
                                ? 'border-[#e0be6d]/70 bg-[#25170d]'
                                : 'border-[#442e1f]/80 bg-[#160e09]'
                            }`}
                          >
                            <div className="mb-1.5 flex items-center gap-1.5 text-xs">
                              {snap && <CatAvatar cat={snap.catConfig} size={24} highlight={isMe} />}
                              <span className="rounded bg-[#2e1e14] px-1.5 py-0.5 font-display text-[10px] font-bold text-[#d8b468]">
                                {WIND_NAMES[seatIdx]}
                              </span>
                              <span className="font-display font-bold text-[#fff3dd]">
                                {snap?.catConfig.name ?? `${WIND_NAMES[seatIdx]}位`}
                              </span>
                              {isMe && (
                                <span className="rounded bg-[#29634b] px-1.5 py-0.5 text-[10px] font-bold text-[#dcfff0]">
                                  我
                                </span>
                              )}
                              {seatIdx === selected.dealerSeat && (
                                <span className="rounded bg-[#8d2720] px-1 py-0.5 text-[10px] font-bold text-[#fff2d2]">
                                  庄 · 14张
                                </span>
                              )}
                            </div>
                            <div className="flex flex-wrap items-end gap-1">
                              {hand.length > 0 ? (
                                hand.map((code, idx) => (
                                  <MahjongTile
                                    key={`${code}_${idx}`}
                                    code={code}
                                    size="xs"
                                    backStyle={backStyle}
                                  />
                                ))
                              ) : (
                                <span className="text-[11px] text-[#8d775d]">无起手牌记录</span>
                              )}
                            </div>
                          </div>
                        );
                      },
                    )}
                  </div>
                )}

                {/* Tab 3: 行牌流水 */}
                {detailTab === 'flow' && (
                  <div className="space-y-1.5">
                    {visibleActions.length === 0 ? (
                      <div className="rounded-lg border border-[#3d291a] bg-[#160e09] py-8 text-center text-xs text-[#9c8467]">
                        暂无行牌步骤记录
                      </div>
                    ) : (
                      visibleActions.map((act) => {
                        const meta = ACTION_META[act.type];
                        const actor = selected.playerSnapshots[act.seat];
                        const isMe = act.seat === selected.mySeat;
                        const tilesToShow =
                          act.tiles && act.tiles.length > 0
                            ? act.tiles
                            : act.tile !== undefined
                              ? [act.tile]
                              : [];
                        return (
                          <div
                            key={act.seq}
                            className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-xs ${
                              isMe
                                ? 'border-[#5a4229] bg-[#21150c]'
                                : 'border-[#382518] bg-[#150d08]'
                            }`}
                          >
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-num w-7 text-[10px] text-[#8f785e]">
                                #{act.seq}
                              </span>
                              <span className="rounded bg-[#2b1b11] px-1.5 py-0.5 text-[10px] font-bold text-[#d8b468]">
                                {WIND_NAMES[act.seat]}
                              </span>
                              <span
                                className={`font-semibold ${
                                  isMe ? 'text-[#ffe6a8]' : 'text-[#e5d2b3]'
                                }`}
                              >
                                {actor?.catConfig.name ?? `${WIND_NAMES[act.seat]}位`}
                                {isMe ? '（我）' : ''}
                              </span>
                              <span
                                className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${meta.cls}`}
                              >
                                {meta.label}
                              </span>
                              {act.fromSeat !== undefined && act.fromSeat !== act.seat && (
                                <span className="text-[10px] text-[#a78f70]">
                                  ← {selected.playerSnapshots[act.fromSeat]?.catConfig.name}
                                </span>
                              )}
                              {act.label && (
                                <span className="text-[11px] text-[#e4c26b]">{act.label}</span>
                              )}
                              {act.dice && (
                                <span className="font-num rounded bg-[#2a1b10] px-1.5 py-0.5 text-[10px] text-[#f2cf78]">
                                  骰 {act.dice[0]}+{act.dice[1]}
                                </span>
                              )}
                            </div>

                            {tilesToShow.length > 0 && (
                              <div className="flex items-center gap-1">
                                {tilesToShow.map((c, ci) => (
                                  <MahjongTile
                                    key={`${c}_${ci}`}
                                    code={c}
                                    size="xs"
                                    backStyle={backStyle}
                                  />
                                ))}
                                {tilesToShow.length === 1 && (
                                  <span className="text-[10px] text-[#bfa888]">
                                    {tileLabel(tilesToShow[0])}
                                  </span>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>
                )}

                {/* Tab 4: AI 复盘检讨（一致率、恶手标记与每巡局势期望分曲线） */}
                {detailTab === 'ai' && (
                  <div className="space-y-3">
                    {!selected.aiReview ? (
                      <div className="rounded-xl border border-[#452f1f] bg-[#19100a] px-4 py-10 text-center text-xs text-[#b59d7e]">
                        该局暂无 AI 复盘检讨（早期历史牌谱或该局无自由决策）。新打完的对局会自动调用神经网络生成逐巡检讨与期望分走势。
                      </div>
                    ) : (
                      (() => {
                        const review = selected.aiReview;
                        const pts = review.decisions;
                        const maxAbs = Math.max(
                          4,
                          ...pts.map((d) => Math.abs(d.expectedValue)),
                        );
                        const W = 560;
                        const H = 132;
                        const padX = 28;
                        const padY = 16;
                        const xOf = (idx: number) =>
                          pts.length <= 1
                            ? W / 2
                            : padX + (idx / (pts.length - 1)) * (W - padX * 2);
                        const yOf = (val: number) =>
                          H / 2 - (val / maxAbs) * (H / 2 - padY);
                        const polyline = pts
                          .map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.expectedValue).toFixed(1)}`)
                          .join(' ');
                        const filteredDecisions = onlyMistakes
                          ? pts.filter((d) => d.rating === 'blunder' || d.rating === 'inaccuracy')
                          : pts;

                        return (
                          <>
                            {/* 顶部 4 指标概览 */}
                            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                              <div className="rounded-xl border border-[#3d6b56]/70 bg-[#11261d] px-3 py-2">
                                <div className="text-[10px] text-[#92cbb1]">AI 一选一致率</div>
                                <div className="font-num mt-0.5 text-lg font-black text-[#8ef5c6]">
                                  {(review.agreementRate * 100).toFixed(1)}%
                                </div>
                                <div className="text-[10px] text-[#7ca994]">
                                  {review.top1Matches} / {review.totalDecisions} 手
                                </div>
                              </div>
                              <div className="rounded-xl border border-[#3f5f6b]/70 bg-[#102229] px-3 py-2">
                                <div className="text-[10px] text-[#94c4d4]">Top-3 吻合率</div>
                                <div className="font-num mt-0.5 text-lg font-black text-[#a7e9fa]">
                                  {(review.top3Rate * 100).toFixed(1)}%
                                </div>
                                <div className="text-[10px] text-[#78a2b0]">
                                  合理次选 {review.goodCount} 手
                                </div>
                              </div>
                              <div className="rounded-xl border border-[#6e3832]/70 bg-[#2a1210] px-3 py-2">
                                <div className="text-[10px] text-[#dfa098]">恶手 / 疑问手</div>
                                <div className="font-num mt-0.5 text-lg font-black text-[#ff9f96]">
                                  {review.blunderCount}{' '}
                                  <span className="text-xs font-bold text-[#f3ca74]">
                                    / {review.inaccuracyCount}
                                  </span>
                                </div>
                                <div className="text-[10px] text-[#b8867f]">点击下方点位定位</div>
                              </div>
                              <div className="rounded-xl border border-[#563f28]/70 bg-[#20150d] px-3 py-2">
                                <div className="text-[10px] text-[#c7ae8b]">复盘评估引擎</div>
                                <div className="mt-0.5 truncate text-xs font-black text-[#f5d584]">
                                  {review.modelName}
                                </div>
                                <div className="text-[10px] text-[#9f886b]">
                                  171 动作 + 预期净分
                                </div>
                              </div>
                            </div>

                            {/* AI 复盘教练整局总评 */}
                            {review.coachSummary && (
                              <div className="rounded-xl border border-[#7c5c2d]/80 bg-[#23170c] px-3.5 py-2.5">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <span className="text-[11px] font-black tracking-wide text-[#f6d584]">
                                    AI 复盘教练总评
                                  </span>
                                  {review.keyTurningStep !== undefined && (
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setFocusedReviewStep(review.keyTurningStep ?? null)
                                      }
                                      className="rounded-md border border-[#8f6731] bg-[#332110] px-2 py-0.5 text-[10px] font-bold text-[#fbd98b] hover:bg-[#442c15]"
                                    >
                                      定位最大转折 · 第{review.keyTurningStep}手
                                    </button>
                                  )}
                                </div>
                                <p className="mt-1.5 text-xs leading-relaxed text-[#f1e1c4]">
                                  {review.coachSummary}
                                </p>
                              </div>
                            )}

                            {/* 每巡局势期望分走势图 */}
                            <div className="rounded-xl border border-[#4a3322] bg-[#150d08] p-3">
                              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                                <span className="font-bold text-[#f2dfb9]">
                                  每巡局势预期净分走势（点击节点定位该手）
                                </span>
                                <span className="font-num text-[10px] text-[#a78f70]">
                                  纵轴 ±{maxAbs.toFixed(0)} 分
                                </span>
                              </div>
                              <svg
                                viewBox={`0 0 ${W} ${H}`}
                                className="h-[132px] w-full select-none"
                                role="img"
                                aria-label="每巡预期净分曲线"
                              >
                                <line
                                  x1={padX}
                                  y1={H / 2}
                                  x2={W - padX}
                                  y2={H / 2}
                                  stroke="#5e4631"
                                  strokeDasharray="4 4"
                                  strokeWidth="1"
                                />
                                <text x="4" y={padY + 4} fill="#82cf9e" fontSize="9">
                                  +{maxAbs.toFixed(0)}
                                </text>
                                <text x="6" y={H / 2 + 3} fill="#9c8468" fontSize="9">
                                  0
                                </text>
                                <text x="4" y={H - padY + 3} fill="#e88278" fontSize="9">
                                  -{maxAbs.toFixed(0)}
                                </text>
                                {pts.length > 1 && (
                                  <polyline
                                    fill="none"
                                    stroke="#e3bd69"
                                    strokeWidth="2"
                                    strokeLinejoin="round"
                                    strokeLinecap="round"
                                    points={polyline}
                                  />
                                )}
                                {pts.map((d, i) => {
                                  const cx = xOf(i);
                                  const cy = yOf(d.expectedValue);
                                  const active = focusedReviewStep === d.step;
                                  return (
                                    <circle
                                      key={d.step}
                                      cx={cx}
                                      cy={cy}
                                      r={active ? 5.5 : d.rating === 'blunder' ? 4.5 : 3.5}
                                      fill={RATING_META[d.rating].dot}
                                      stroke={active ? '#ffffff' : '#140c08'}
                                      strokeWidth={active ? 1.8 : 1}
                                      className="cursor-pointer"
                                      onClick={() =>
                                        setFocusedReviewStep((cur) =>
                                          cur === d.step ? null : d.step,
                                        )
                                      }
                                    >
                                      <title>
                                        {`第${d.step}手 ${d.playerActionLabel} | 预期 ${d.expectedValue >= 0 ? '+' : ''}${d.expectedValue.toFixed(1)}分 (${RATING_META[d.rating].label})`}
                                      </title>
                                    </circle>
                                  );
                                })}
                              </svg>
                            </div>

                            {/* 逐巡对比列表 */}
                            <div className="space-y-1.5">
                              {filteredDecisions.length > 0 && (
                                <div className="text-[11px] text-[#c8b294]">
                                  动作旁的百分比表示 AI 对该动作的偏好程度。
                                </div>
                              )}
                              {filteredDecisions.length === 0 ? (
                                <div className="rounded-lg border border-[#3d2b1d] bg-[#18100a] py-6 text-center text-xs text-[#9c8468]">
                                  本局零恶手、零疑问手，发挥非常稳健！
                                </div>
                              ) : (
                                filteredDecisions.map((d) => {
                                  const rm = RATING_META[d.rating];
                                  const isFocused = focusedReviewStep === d.step;
                                  return (
                                    <div
                                      key={d.step}
                                      onClick={() =>
                                        setFocusedReviewStep((cur) =>
                                          cur === d.step ? null : d.step,
                                        )
                                      }
                                      className={`cursor-pointer rounded-lg border px-3 py-2 text-xs transition-colors ${
                                        isFocused
                                          ? 'border-[#f0cf7b] bg-[#2a1b10]'
                                          : d.rating === 'blunder'
                                            ? 'border-[#7c3029]/80 bg-[#24100e]'
                                            : 'border-[#3a271a] bg-[#18100a] hover:border-[#694c31]'
                                      }`}
                                    >
                                      <div className="flex flex-wrap items-center justify-between gap-2">
                                        <div className="flex flex-wrap items-center gap-1.5">
                                          <span className="font-num text-[10px] text-[#9b8468]">
                                            第{d.step}手
                                          </span>
                                          <span className="rounded bg-[#2b1b11] px-1.5 py-0.5 text-[10px] text-[#cbb390]">
                                            {PHASE_LABELS[d.turnPhase]} · 余{d.wallRemaining}
                                          </span>
                                          <span
                                            className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${rm.cls}`}
                                          >
                                            {rm.label}
                                          </span>
                                          {d.coachTags?.map((tag) => (
                                            <span
                                              key={tag}
                                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                                tag === '精准防守' || tag === '果断听牌' || tag === '副露精准'
                                                  ? 'bg-[#163a2a] text-[#8ef5c6]'
                                                  : tag === '关键胜负手'
                                                    ? 'bg-[#3b2912] text-[#f8d780]'
                                                    : 'bg-[#3d1b18] text-[#ffaaa0]'
                                              }`}
                                            >
                                              {tag}
                                            </span>
                                          ))}
                                          {d.qLoss !== undefined && d.qLoss >= 0.4 && d.rating !== 'match' && (
                                            <span className="font-num rounded bg-[#331715] px-1.5 py-0.5 text-[10px] text-[#ff9f96]">
                                              约亏 -{d.qLoss.toFixed(1)}分
                                            </span>
                                          )}
                                        </div>

                                        <div className="flex items-center gap-2 font-num text-[11px]">
                                          <span
                                            className={
                                              d.expectedValue >= 0
                                                ? 'text-[#7fdba5]'
                                                : 'text-[#ef8a80]'
                                            }
                                          >
                                            预期 {d.expectedValue >= 0 ? '+' : ''}
                                            {d.expectedValue.toFixed(1)}
                                          </span>
                                          {d.valueDelta !== 0 && (
                                            <span
                                              className={`text-[10px] ${
                                                d.valueDelta > 0
                                                  ? 'text-[#6bc992]'
                                                  : 'text-[#e8796f]'
                                              }`}
                                            >
                                              ({d.valueDelta > 0 ? '+' : ''}
                                              {d.valueDelta.toFixed(1)})
                                            </span>
                                          )}
                                        </div>
                                      </div>

                                      <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                                        <div className="flex flex-wrap items-center gap-2">
                                          <span className="text-[#c8b294]">
                                            你选：
                                            <strong className="text-[#fff0d4]">
                                              {d.playerActionLabel}
                                            </strong>{' '}
                                            <span className="font-num text-[10px] text-[#9c8468]">
                                              ({formatPolicyPreference(d.playerProb)})
                                            </span>
                                            {d.playerDanger !== undefined && d.playerDanger >= 0.08 && (
                                              <span
                                                className={`ml-1 font-num rounded px-1 py-[1px] text-[10px] font-bold ${
                                                  d.playerDanger >= 0.16
                                                    ? 'bg-[#4f1715] text-[#ffb8b0]'
                                                    : 'bg-[#3d260c] text-[#fde68a]'
                                                }`}
                                              >
                                                炮率 {Math.round(d.playerDanger * 100)}%
                                              </span>
                                            )}
                                          </span>
                                          {d.rating !== 'match' && (
                                            <span className="text-[#96d8b9]">
                                              AI 一选：
                                              <strong className="text-[#8ef5c6]">
                                                {d.top1.label}
                                              </strong>{' '}
                                              <span className="font-num text-[10px]">
                                                ({formatPolicyPreference(d.top1.prob)})
                                              </span>
                                              {d.top1Danger !== undefined && d.top1Danger >= 0.08 && (
                                                <span
                                                  className={`ml-1 font-num rounded px-1 py-[1px] text-[10px] font-bold ${
                                                    d.top1Danger >= 0.16
                                                      ? 'bg-[#4f1715] text-[#ffb8b0]'
                                                      : 'bg-[#3d260c] text-[#fde68a]'
                                                  }`}
                                                >
                                                  炮率 {Math.round(d.top1Danger * 100)}%
                                                </span>
                                              )}
                                            </span>
                                          )}
                                        </div>

                                        <div className="flex flex-wrap items-center gap-1">
                                          {d.candidates.map((c, ci) => (
                                            <span
                                              key={c.id}
                                              className={`rounded px-1.5 py-0.5 font-num text-[10px] ${
                                                ci === 0
                                                  ? 'bg-[#173e2c] text-[#9bf5cb]'
                                                  : 'bg-[#231810] text-[#b49d7e]'
                                              }`}
                                            >
                                              {c.label} {formatPolicyPreference(c.prob)}
                                            </span>
                                          ))}
                                        </div>
                                      </div>

                                      <AIReviewDecisionSnapshot
                                        record={selected}
                                        decision={d}
                                        backStyle={backStyle}
                                      />

                                      {d.coachComment && (
                                        <div className="mt-2 rounded-md border border-[#4a3520]/60 bg-[#1f150d]/90 px-2.5 py-1.5 text-[11px] leading-relaxed text-[#ead9ba]">
                                          <span className="mr-1 font-bold text-[#f2cb73]">教练：</span>
                                          {d.coachComment}
                                        </div>
                                      )}
                                    </div>
                                  );
                                })
                              )}
                            </div>
                          </>
                        );
                      })()
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
