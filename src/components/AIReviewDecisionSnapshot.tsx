import React, { useMemo, useState } from 'react';
import { formatPolicyPreference } from '../shared/aiPreference';
import { tileLabel } from '../shared/mahjongRules';
import {
  collectKnownCounts,
  computeAllDiscardUkeire,
  describePromisingRoutes,
  formatShantenText,
  resolveDecisionDangerEntries,
  resolveDecisionHandContext,
} from '../shared/reviewHandAnalysis';
import type {
  HandTileRiskEntry,
  PaipuAIDecisionReview,
  PaipuRecord,
  ReviewActionEval,
  ReviewUkeireSummary,
  TileBackStyle,
  TileCode,
} from '../shared/types';
import { Eye, EyeOff, Flame, Sparkles, Zap } from './icons';
import { MahjongMeld, MahjongTile } from './MahjongTile';

interface AIReviewDecisionSnapshotProps {
  record: PaipuRecord;
  decision: PaipuAIDecisionReview;
  backStyle: TileBackStyle;
  /** 是否以展开牌桌模式显示（含四家河牌/副露、交互式点击手牌 What-If、上帝视角与深度推演） */
  interactive?: boolean;
  rollingOut?: boolean;
  onRunDeepRollout?: (step: number) => void;
  onPracticeStep?: (record: PaipuRecord, decision: PaipuAIDecisionReview) => void;
}

interface TileMarker {
  badge?: string;
  badgeTone?: 'gold' | 'red' | 'jade';
  highlighted?: boolean;
}

function buildDiscardMarkers(
  hand: TileCode[],
  drawnTile: TileCode | null,
  decision: PaipuAIDecisionReview,
): { handMarkers: TileMarker[]; drawnMarker: TileMarker } {
  const handMarkers: TileMarker[] = hand.map(() => ({}));
  let drawnMarker: TileMarker = {};

  if (decision.turnPhase !== 'discard') {
    return { handMarkers, drawnMarker };
  }

  const playerTile = decision.playerTile;
  const top1Tile = decision.top1.actionType === 'discard' ? decision.top1.tile : undefined;

  const markSingle = (
    target: TileCode | undefined,
    marker: TileMarker,
    preferDrawn: boolean,
    avoidHandIdx = -1,
    avoidDrawn = false,
  ): { handIdx: number; usedDrawn: boolean } => {
    if (target === undefined) return { handIdx: -1, usedDrawn: false };
    if (preferDrawn && !avoidDrawn && drawnTile === target) {
      drawnMarker = marker;
      return { handIdx: -1, usedDrawn: true };
    }
    const idx = hand.findIndex((t, i) => t === target && i !== avoidHandIdx);
    if (idx >= 0) {
      handMarkers[idx] = marker;
      return { handIdx: idx, usedDrawn: false };
    }
    if (!avoidDrawn && drawnTile === target) {
      drawnMarker = marker;
      return { handIdx: -1, usedDrawn: true };
    }
    return { handIdx: -1, usedDrawn: false };
  };

  if (decision.rating === 'match') {
    markSingle(playerTile, { badge: '同切', badgeTone: 'jade', highlighted: true }, true);
  } else {
    const pUsed = markSingle(playerTile, { badge: '你切', badgeTone: 'red' }, true);
    markSingle(
      top1Tile,
      { badge: 'AI', badgeTone: 'jade', highlighted: true },
      false,
      pUsed.handIdx,
      pUsed.usedDrawn,
    );
  }

  return { handMarkers, drawnMarker };
}

function formatComparisonDelta(
  player: ReviewUkeireSummary,
  ai: ReviewUkeireSummary,
): { text: string; cls: string } | null {
  if (ai.shanten < player.shanten) {
    return {
      text: `快 ${player.shanten - ai.shanten} 向听`,
      cls: 'text-[#8ef5c6]',
    };
  }
  if (ai.shanten > player.shanten) {
    return {
      text: `慢 ${ai.shanten - player.shanten} 向听`,
      cls: 'text-[#f3ca74]',
    };
  }
  const diff = ai.totalCount - player.totalCount;
  if (diff > 0) {
    return { text: `+${diff}张`, cls: 'text-[#8ef5c6]' };
  }
  if (diff < 0) {
    return { text: `${diff}张`, cls: 'text-[#f3ca74]' };
  }
  return null;
}

export const UkeireRow: React.FC<{
  label: string;
  labelTone: 'neutral' | 'player' | 'ai' | 'whatif';
  summary: ReviewUkeireSummary;
  delta?: { text: string; cls: string } | null;
  backStyle: TileBackStyle;
}> = ({ label, labelTone, summary, delta, backStyle }) => {
  const isTenpai = summary.shanten === 0;
  const labelCls =
    labelTone === 'ai'
      ? 'text-[#8ef5c6]'
      : labelTone === 'player'
        ? 'text-[#f0c79e]'
        : labelTone === 'whatif'
          ? 'text-[#93d5eb]'
          : 'text-[#cbb390]';
  const promisingRoutes = useMemo(
    () => describePromisingRoutes(summary.routes),
    [summary.routes],
  );

  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px]">
        <span className={`font-semibold whitespace-nowrap ${labelCls}`}>{label}</span>
        <span aria-hidden="true" className="text-[#5e4733]">
          ·
        </span>
        {summary.followupDiscard !== undefined && (
          <>
            <span className="text-[#bfa888]">
              切 {tileLabel(summary.followupDiscard)} 后
            </span>
            <span aria-hidden="true" className="text-[#5e4733]">
              ·
            </span>
          </>
        )}
        <span
          className={`font-bold whitespace-nowrap ${
            isTenpai ? 'text-[#f7d77e]' : 'text-[#efe0c4]'
          }`}
        >
          {formatShantenText(summary.shanten)}
        </span>
        <span className="font-num tabular-nums text-[#c8b294]">
          {isTenpai ? '听' : '进张'} {summary.types}门 {summary.totalCount}张
        </span>
        {delta && (
          <span className={`font-num tabular-nums font-semibold ${delta.cls}`}>
            ({delta.text})
          </span>
        )}
        {summary.goodShapeRate !== undefined && summary.shanten === 1 && (
          <span className="rounded bg-[#1a342c] px-1.5 py-[1px] font-num text-[10px] font-semibold text-[#9be7c7]">
            好形率 {Math.round(summary.goodShapeRate * 100)}%
          </span>
        )}
        {promisingRoutes.map((r) => (
          <span
            key={r.label}
            className="rounded border border-[#b58a3b]/55 bg-[#2e200d] px-1.5 py-[1px] text-[10px] font-semibold text-[#f5d484]"
          >
            {r.label} {r.shanten === 0 ? '听' : `${r.shanten}向`}
          </span>
        ))}
      </div>

      {summary.tiles.length > 0 ? (
        <div
          aria-label={`${label}明细`}
          className="flex flex-wrap items-end gap-x-1 gap-y-1.5 pt-0.5"
        >
          {summary.tiles.map((item) => {
            const dead = item.remaining === 0;
            return (
              <div
                key={item.tile}
                title={`${tileLabel(item.tile)}（剩 ${item.remaining} 张${item.isDaHu ? ' · 大胡进张' : ''}）`}
                className="inline-flex flex-col items-center gap-[2px]"
              >
                <MahjongTile
                  code={item.tile}
                  size="xxs"
                  backStyle={backStyle}
                  disabled={dead}
                  highlighted={isTenpai && !dead && Boolean(item.isDaHu)}
                />
                <span
                  className={`font-num tabular-nums text-[9px] leading-none ${
                    dead
                      ? 'text-[#7c6650]'
                      : isTenpai && item.isDaHu
                        ? 'font-bold text-[#f4cf72]'
                        : 'text-[#bba486]'
                  }`}
                >
                  {dead ? '绝' : `×${item.remaining}`}
                </span>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="text-[10px] text-[#8f7960]">
          {isTenpai ? '所听牌已全部见光（绝张）' : '当前无剩余有效进张'}
        </div>
      )}
    </div>
  );
};

export const AIReviewDecisionSnapshot: React.FC<AIReviewDecisionSnapshotProps> = ({
  record,
  decision,
  backStyle,
  interactive = false,
  rollingOut = false,
  onRunDeepRollout,
  onPracticeStep,
}) => {
  const [inspectTile, setInspectTile] = useState<TileCode | null>(null);
  const [showOracle, setShowOracle] = useState(false);

  const ctx = useMemo(
    () => resolveDecisionHandContext(record, decision),
    [record, decision],
  );

  const dangerEntries = useMemo(
    () => resolveDecisionDangerEntries(decision),
    [decision],
  );
  const dangerByTile = useMemo(() => {
    const map = new Map<TileCode, HandTileRiskEntry>();
    for (const item of dangerEntries) {
      map.set(item.tile, item);
    }
    return map;
  }, [dangerEntries]);

  // 按牌码索引当前全部合法切牌的神经网络评分（偏好% / Q差 / 炮率）
  const evalByTile = useMemo(() => {
    const map = new Map<TileCode, ReviewActionEval>();
    for (const a of decision.allActions ?? []) {
      if (a.actionType === 'discard' && a.tile !== undefined) {
        const prev = map.get(a.tile);
        if (!prev || a.prob > prev.prob) map.set(a.tile, a);
      }
    }
    return map;
  }, [decision.allActions]);

  // 按需计算点击任意手牌的 What-If 进张详情
  const allDiscardUkeire = useMemo(() => {
    if (!ctx || decision.turnPhase !== 'discard' || inspectTile === null) return null;
    const opponents = decision.tableContext?.opponents ?? [];
    const known = collectKnownCounts(ctx.hand, ctx.drawnTile, [
      { discards: [], melds: ctx.melds },
      ...opponents.map((o) => ({ discards: o.discards, melds: o.melds })),
    ]);
    return computeAllDiscardUkeire(
      ctx.hand,
      ctx.drawnTile,
      ctx.melds,
      known,
      Boolean(record.settings?.kamoMode),
    );
  }, [ctx, decision.turnPhase, decision.tableContext, inspectTile, record.settings?.kamoMode]);

  if (!ctx) {
    return (
      <div className="mt-2 space-y-1.5 border-t border-[#3b281a]/70 pt-1.5">
        {dangerEntries.length > 0 && (
          <div
            data-testid={`review-danger-step-${decision.step}`}
            className="flex flex-wrap items-center gap-1.5 text-[10px]"
          >
            <span className="font-semibold text-[#ff9f96]">危险张：</span>
            {dangerEntries.map((item) => (
              <span
                key={item.tile}
                className={`inline-flex items-center gap-1 rounded border px-1.5 py-[1px] font-num font-bold ${
                  item.level === 'danger'
                    ? 'border-[#f87171]/75 bg-[#471614] text-[#ffd6d2]'
                    : 'border-[#fbbf24]/70 bg-[#3a240c] text-[#fde68a]'
                }`}
              >
                <span>{item.label}</span>
                <span>{item.level === 'danger' ? '高危' : '警戒'}</span>
                <span className="tabular-nums">{Math.round(item.risk * 100)}%</span>
              </span>
            ))}
          </div>
        )}
        <div className="text-[10px] text-[#8d765c]">
          早期牌谱未保存中盘手牌快照，新打完的对局将自动展示每手手牌、河牌与进张。
        </div>
      </div>
    );
  }

  const { handMarkers, drawnMarker } = buildDiscardMarkers(
    ctx.hand,
    ctx.drawnTile,
    decision,
  );
  const showSeparateTop1 =
    decision.rating !== 'match' &&
    Boolean(ctx.top1Ukeire) &&
    ctx.top1Ukeire !== ctx.playerUkeire;
  const delta =
    showSeparateTop1 && ctx.playerUkeire && ctx.top1Ukeire
      ? formatComparisonDelta(ctx.playerUkeire, ctx.top1Ukeire)
      : null;

  const renderDangerTag = (entry: HandTileRiskEntry | undefined) => {
    if (!entry) return null;
    const pct = Math.round(entry.risk * 100);
    return (
      <span
        title={`${entry.label} 点炮风险约 ${pct}%（${entry.level === 'danger' ? '高危' : '警戒'}）`}
        className={`font-num tabular-nums rounded border px-[3px] py-[1px] text-[8px] font-bold leading-none whitespace-nowrap ${
          entry.level === 'danger'
            ? 'border-[#f87171]/80 bg-[#561614] text-[#ffd9d4]'
            : 'border-[#fbbf24]/75 bg-[#40280c] text-[#fde68a]'
        }`}
      >
        {entry.level === 'danger' ? '危' : '慎'}
        {pct}%
      </span>
    );
  };

  const renderHeatBar = (tile: TileCode) => {
    const ev = evalByTile.get(tile);
    if (!ev) return null;
    const pct = Math.max(4, Math.min(100, Math.round(ev.prob * 100)));
    const barColor =
      ev.id === decision.top1.id
        ? 'bg-[#4ade80]'
        : (ev.qLoss ?? 0) <= 0.45
          ? 'bg-[#38bdf8]'
          : (ev.qLoss ?? 0) >= 1.6
            ? 'bg-[#f87171]'
            : 'bg-[#f59e0b]';
    return (
      <div
        className="h-[4px] w-[26px] overflow-hidden rounded-full bg-[#2c1d13]"
        title={`${tileLabel(tile)} · AI偏好 ${formatPolicyPreference(ev.prob)}${ev.qLoss !== undefined ? ` · Q差 -${ev.qLoss.toFixed(1)}分` : ''}`}
      >
        <div className={`h-full ${barColor}`} style={{ width: `${pct}%` }} />
      </div>
    );
  };

  const inspectedEval = inspectTile !== null ? evalByTile.get(inspectTile) : undefined;
  const inspectedUkeire = inspectTile !== null ? allDiscardUkeire?.get(inspectTile) : undefined;
  const hasTableContext = Boolean(decision.tableContext && decision.tableContext.opponents.length > 0);
  const hasOracle = Boolean(decision.oracleOppWaits && decision.oracleOppWaits.length > 0);

  return (
    <div
      data-testid={`review-hand-step-${decision.step}`}
      className="mt-2 space-y-2 border-t border-[#3d291b]/75 pt-2"
    >
      {/* 1) 四家当时桌面公开上下文（河牌、副露、锁听与模型威胁雷达） */}
      {hasTableContext && (
        <div className="rounded-lg border border-[#3a281b] bg-[#140c07]/90 p-2">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px]">
            <span className="font-bold text-[#e6c478]">当时四家桌面与对手威胁雷达（公开信息）</span>
            <div className="flex items-center gap-1.5">
              {hasOracle && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setShowOracle((v) => !v);
                  }}
                  className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-bold transition-colors ${
                    showOracle
                      ? 'border-[#e6c269] bg-[#3b270e] text-[#ffe5a3]'
                      : 'border-[#4f3825] bg-[#1d120b] text-[#bca484] hover:border-[#88643d]'
                  }`}
                >
                  {showOracle ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                  {showOracle ? '关闭上帝视角' : '事后上帝视角'}
                </button>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
            {decision.tableContext!.opponents.map((opp) => {
              const oracle = decision.oracleOppWaits?.find((o) => o.seatIndex === opp.seatIndex);
              const threatCls =
                opp.threatLevel === 'high'
                  ? 'border-[#8e362e]/85 bg-[#26110e]'
                  : opp.threatLevel === 'medium'
                    ? 'border-[#8a6529]/75 bg-[#22170c]'
                    : 'border-[#3a271a] bg-[#18100a]';
              return (
                <div key={opp.seatIndex} className={`rounded-md border p-1.5 text-[10px] ${threatCls}`}>
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <div className="flex items-center gap-1">
                      <span className="font-bold text-[#f3dfb8]">{opp.relLabel}</span>
                      {opp.seatIndex === decision.tableContext!.dealerSeat && (
                        <span className="rounded bg-[#7e221b] px-1 text-[9px] font-bold text-[#ffe9be]">
                          庄
                        </span>
                      )}
                      {opp.isKaiShaiLocked && (
                        <span className="rounded bg-[#682157] px-1 text-[9px] font-bold text-[#ffd5f5]">
                          开骰锁听
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-1 font-num">
                      {opp.tenpaiProb !== undefined && opp.tenpaiProb >= 0.15 && (
                        <span
                          className={`rounded px-1 py-[1px] text-[9px] font-bold ${
                            opp.tenpaiProb >= 0.5
                              ? 'bg-[#541815] text-[#ffb5ad]'
                              : 'bg-[#3d290f] text-[#fde08d]'
                          }`}
                        >
                          听牌约{Math.round(opp.tenpaiProb * 100)}%
                        </span>
                      )}
                      <span className="text-[#9e876a]">手{opp.handCount}张</span>
                    </div>
                  </div>

                  {/* 对手明副露 */}
                  {opp.melds.length > 0 && (
                    <div className="mt-1 flex flex-wrap items-center gap-1">
                      {opp.melds.map((m, mi) => (
                        <MahjongMeld
                          key={`${m.type}_${mi}`}
                          meld={m}
                          ownerSeat={opp.seatIndex}
                          size="xxs"
                          backStyle={backStyle}
                          revealAnGang={false}
                        />
                      ))}
                    </div>
                  )}

                  {/* 对手河牌 */}
                  <div className="mt-1 flex flex-wrap items-center gap-[2px]">
                    {opp.discards.length > 0 ? (
                      opp.discards.slice(-12).map((dt, di) => (
                        <MahjongTile
                          key={`${dt}_${di}`}
                          code={dt}
                          size="xxs"
                          backStyle={backStyle}
                        />
                      ))
                    ) : (
                      <span className="text-[9px] text-[#7c6650]">牌河暂无弃牌</span>
                    )}
                  </div>

                  {/* 模型公开推导的高危听口 */}
                  {opp.topWaits && opp.topWaits.length > 0 && opp.threatLevel !== 'low' && (
                    <div className="mt-1 flex flex-wrap items-center gap-1 border-t border-[#3b281a]/70 pt-1 text-[9px] text-[#dfba8a]">
                      <span>警戒听口:</span>
                      {opp.topWaits.slice(0, 3).map((w) => (
                        <span
                          key={w.tile}
                          className="rounded bg-[#341c13] px-1 text-[#ffc8a6]"
                        >
                          {w.label}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* 事后上帝视角真实听口 */}
                  {showOracle && oracle && (
                    <div className="mt-1 flex flex-wrap items-center gap-1 border-t border-[#7a5b28]/70 bg-[#2b1d0b]/80 px-1 py-1 text-[9px]">
                      <span className="font-bold text-[#f7d77e]">真实:</span>
                      {oracle.isTenpai ? (
                        <>
                          <span className="font-semibold text-[#ffada4]">已听</span>
                          {oracle.waits.slice(0, 5).map((w) => (
                            <span
                              key={w.tile}
                              className={`rounded px-1 font-bold ${
                                w.isDaHu
                                  ? 'bg-[#5a1a14] text-[#ffd77a]'
                                  : 'bg-[#2a1d13] text-[#f5e3c3]'
                              }`}
                            >
                              {tileLabel(w.tile)}
                              {w.isDaHu ? '★' : ''}
                            </span>
                          ))}
                        </>
                      ) : (
                        <span className="text-[#99c7ad]">未听牌</span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          {showOracle && (
            <div className="mt-1 text-[9px] text-[#b89f7c]">
              注：上帝视角仅展示当时真实暗手听口供事后复盘印证；AI 一选与评分严格基于公开信息，避免结果论偏差。
            </div>
          )}
        </div>
      )}

      {/* 2) 当时手牌 + 摸牌 / 来牌 + 副露（支持点击任意手牌做 What-If 探索） */}
      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-[#a78f70]">
          <div className="flex flex-wrap items-center gap-x-2">
            <span>当时手牌</span>
            {ctx.drawnTile !== null && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#e5c26f]">摸入 {tileLabel(ctx.drawnTile)}</span>
              </>
            )}
            {ctx.offeredTile !== undefined && decision.turnPhase === 'react' && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#93d5eb]">来牌 {tileLabel(ctx.offeredTile)}</span>
              </>
            )}
            {decision.turnPhase === 'discard' && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#8ad8ba]">点击任意手牌可查看「改打它」的进张与评分</span>
              </>
            )}
          </div>
          {inspectTile !== null && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setInspectTile(null);
              }}
              className="rounded border border-[#4f3825] bg-[#1e130c] px-1.5 py-0.5 text-[10px] text-[#d5bd99] hover:border-[#cfa044]"
            >
              取消试看 {tileLabel(inspectTile)}
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-start gap-x-3 gap-y-2 pt-1.5">
          <div className="flex flex-wrap items-start gap-[3px]">
            {ctx.hand.map((code, idx) => {
              const riskEntry = dangerByTile.get(code);
              const isInspected = inspectTile === code;
              const clickable = decision.turnPhase === 'discard';
              return (
                <button
                  key={`${code}_${idx}`}
                  type="button"
                  disabled={!clickable}
                  onClick={(e) => {
                    if (!clickable) return;
                    e.stopPropagation();
                    setInspectTile((cur) => (cur === code ? null : code));
                  }}
                  className={`inline-flex flex-col items-center gap-[2px] rounded p-[1px] transition-transform ${
                    clickable ? 'cursor-pointer hover:-translate-y-1' : 'cursor-default'
                  } ${isInspected ? 'ring-1 ring-[#38bdf8] bg-[#112a36]/70' : ''}`}
                >
                  {renderHeatBar(code)}
                  <MahjongTile
                    code={code}
                    size={interactive ? 'sm' : 'xs'}
                    backStyle={backStyle}
                    badge={handMarkers[idx]?.badge}
                    badgeTone={handMarkers[idx]?.badgeTone}
                    highlighted={handMarkers[idx]?.highlighted || isInspected}
                  />
                  {renderDangerTag(riskEntry)}
                </button>
              );
            })}

            {ctx.drawnTile !== null && (
              <button
                type="button"
                disabled={decision.turnPhase !== 'discard'}
                onClick={(e) => {
                  if (decision.turnPhase !== 'discard') return;
                  e.stopPropagation();
                  setInspectTile((cur) => (cur === ctx.drawnTile ? null : ctx.drawnTile));
                }}
                className={`ml-2 inline-flex flex-col items-center gap-[2px] rounded p-[1px] transition-transform ${
                  decision.turnPhase === 'discard' ? 'cursor-pointer hover:-translate-y-1' : 'cursor-default'
                } ${inspectTile === ctx.drawnTile ? 'ring-1 ring-[#38bdf8] bg-[#112a36]/70' : ''}`}
              >
                {renderHeatBar(ctx.drawnTile)}
                <MahjongTile
                  code={ctx.drawnTile}
                  size={interactive ? 'sm' : 'xs'}
                  backStyle={backStyle}
                  badge={drawnMarker.badge}
                  badgeTone={drawnMarker.badgeTone}
                  highlighted={drawnMarker.highlighted || inspectTile === ctx.drawnTile}
                />
                <span className="text-[9px] font-semibold leading-none text-[#e5c26f]">
                  摸牌
                </span>
                {renderDangerTag(dangerByTile.get(ctx.drawnTile))}
              </button>
            )}

            {ctx.offeredTile !== undefined && decision.turnPhase === 'react' && (
              <div className="ml-2 inline-flex flex-col items-center gap-[2px]">
                <MahjongTile
                  code={ctx.offeredTile}
                  size={interactive ? 'sm' : 'xs'}
                  backStyle={backStyle}
                  highlighted
                />
                <span className="text-[9px] font-semibold leading-none text-[#93d5eb]">
                  来牌
                </span>
              </div>
            )}
          </div>

          {ctx.melds.length > 0 && (
            <div aria-label="当时副露" className="flex flex-wrap items-start gap-2">
              {ctx.melds.map((meld, idx) => (
                <MahjongMeld
                  key={`${meld.type}_${meld.tiles.join('-')}_${idx}`}
                  meld={meld}
                  ownerSeat={record.mySeat}
                  size="xs"
                  backStyle={backStyle}
                />
              ))}
            </div>
          )}
        </div>
      </div>

      {/* 3) 点击手牌的 What-If 探索对比卡 */}
      {inspectTile !== null && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="rounded-lg border border-[#38bdf8]/60 bg-[#0f222d]/90 p-2.5 space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-bold text-[#93d5eb]">
                What-If 试切：打 {tileLabel(inspectTile)}
              </span>
              {inspectedEval && (
                <>
                  <span className="font-num rounded bg-[#153545] px-1.5 py-0.5 text-[10px] text-[#bfefff]">
                    AI 偏好 {formatPolicyPreference(inspectedEval.prob)}
                  </span>
                  {inspectedEval.qLoss !== undefined && (
                    <span
                      className={`font-num rounded px-1.5 py-0.5 text-[10px] font-bold ${
                        inspectedEval.qLoss <= 0.35
                          ? 'bg-[#133b2a] text-[#8ef5c6]'
                          : inspectedEval.qLoss >= 1.5
                            ? 'bg-[#4d1713] text-[#ffb5ad]'
                            : 'bg-[#3f2b10] text-[#ffe19c]'
                      }`}
                    >
                      {inspectedEval.qLoss === 0
                        ? 'AI 最优'
                        : `比 AI 一选少 ${inspectedEval.qLoss.toFixed(1)} 分`}
                    </span>
                  )}
                  {inspectedEval.danger !== undefined && inspectedEval.danger >= 0.08 && (
                    <span className="font-num rounded bg-[#471614] px-1.5 py-0.5 text-[10px] font-bold text-[#ffd6d2]">
                      炮率约 {Math.round(inspectedEval.danger * 100)}%
                    </span>
                  )}
                </>
              )}
            </div>
          </div>
          {inspectedUkeire ? (
            <UkeireRow
              label={`改切 ${tileLabel(inspectTile)} 进张`}
              labelTone="whatif"
              summary={inspectedUkeire}
              backStyle={backStyle}
            />
          ) : (
            <div className="text-[10px] text-[#9ec4d4]">无法计算该切牌进张</div>
          )}
        </div>
      )}

      {/* 4) 手牌危险张摘要条 */}
      {dangerEntries.length > 0 && (
        <div
          data-testid={`review-danger-step-${decision.step}`}
          className="flex flex-wrap items-center gap-1.5 border-t border-[#322115]/80 pt-1.5 text-[10px]"
        >
          <span className="font-semibold text-[#ff9f96]">危险张：</span>
          {dangerEntries.slice(0, 6).map((item) => (
            <span
              key={item.tile}
              className={`inline-flex items-center gap-1 rounded border px-1.5 py-[1px] font-num font-bold ${
                item.level === 'danger'
                  ? 'border-[#f87171]/75 bg-[#471614] text-[#ffd6d2]'
                  : 'border-[#fbbf24]/70 bg-[#3a240c] text-[#fde68a]'
              }`}
            >
              <span>{item.label}</span>
              <span>{item.level === 'danger' ? '高危' : '警戒'}</span>
              <span className="tabular-nums">{Math.round(item.risk * 100)}%</span>
            </span>
          ))}
        </div>
      )}

      {/* 5) 有效进张（含五路线大胡向听 + 1向听好形率） */}
      {(ctx.playerUkeire || ctx.top1Ukeire) && (
        <div
          data-testid={`review-ukeire-step-${decision.step}`}
          className="space-y-1.5 border-t border-[#322115]/80 pt-1.5"
        >
          {ctx.playerUkeire && (
            <UkeireRow
              label={showSeparateTop1 ? '你选后进张' : '切后有效进张'}
              labelTone={showSeparateTop1 ? 'player' : 'neutral'}
              summary={ctx.playerUkeire}
              backStyle={backStyle}
            />
          )}
          {showSeparateTop1 && ctx.top1Ukeire && (
            <UkeireRow
              label="AI 一选进张"
              labelTone="ai"
              summary={ctx.top1Ukeire}
              delta={delta}
              backStyle={backStyle}
            />
          )}
        </div>
      )}

      {/* 6) 32 世界无透视 CRN 深度推演验证结果 */}
      {decision.deepRollout && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="rounded-lg border border-[#6e5225]/80 bg-[#1c130a] p-2 space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
            <span className="inline-flex items-center gap-1 font-bold text-[#f4d17c]">
              <Sparkles className="h-3 w-3" />
              多世界无透视深度推演（{decision.deepRollout.worlds} 组同牌山 CRN · {decision.deepRollout.elapsedMs}ms）
            </span>
          </div>
          <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
            {decision.deepRollout.actions.map((st, idx) => (
              <div
                key={st.actionId}
                className={`flex items-center justify-between gap-2 rounded border px-2 py-1 text-[10px] ${
                  idx === 0
                    ? 'border-[#48a87e]/75 bg-[#123023]'
                    : 'border-[#3a281a] bg-[#160f09]'
                }`}
              >
                <span className="font-bold text-[#f5e5c8]">
                  {idx === 0 ? '★ ' : ''}
                  {st.label}
                </span>
                <div className="flex items-center gap-2 font-num tabular-nums">
                  <span
                    className={
                      st.meanNet >= 0 ? 'font-bold text-[#8ef5c6]' : 'font-bold text-[#ff9f96]'
                    }
                  >
                    均分 {st.meanNet >= 0 ? '+' : ''}
                    {st.meanNet.toFixed(2)}
                  </span>
                  <span className="text-[#c5b08f]">和{Math.round(st.winRate * 100)}%</span>
                  <span className="text-[#e39b91]">铳{Math.round(st.dealInRate * 100)}%</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 7) 底部工具条：按需深度推演 + 用此手刷何切 */}
      {(onRunDeepRollout || onPracticeStep) && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="flex flex-wrap items-center justify-end gap-2 border-t border-[#322115]/80 pt-1.5"
        >
          {onRunDeepRollout && (
            <button
              type="button"
              disabled={rollingOut}
              onClick={() => onRunDeepRollout(decision.step)}
              className="inline-flex items-center gap-1 rounded-md border border-[#6e5225] bg-[#26190d] px-2 py-1 text-[10px] font-bold text-[#f2cf78] hover:border-[#dfc070] disabled:opacity-50"
            >
              <Zap className={`h-3 w-3 ${rollingOut ? 'animate-pulse' : ''}`} />
              {rollingOut
                ? '正在 32 世界推演…'
                : decision.deepRollout
                  ? '重新 32 世界深度推演'
                  : '32 世界深度推演验证'}
            </button>
          )}
          {onPracticeStep && (
            <button
              type="button"
              onClick={() => onPracticeStep(record, decision)}
              className="inline-flex items-center gap-1 rounded-md border border-[#3d7c60] bg-[#143326] px-2 py-1 text-[10px] font-bold text-[#9cf5cb] hover:border-[#62c298]"
            >
              <Flame className="h-3 w-3" />
              拿这手去何切演练
            </button>
          )}
        </div>
      )}
    </div>
  );
};
