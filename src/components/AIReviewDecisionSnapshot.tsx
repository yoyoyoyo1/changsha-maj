import React, { useMemo } from 'react';
import { tileLabel } from '../shared/mahjongRules';
import {
  formatShantenText,
  resolveDecisionDangerEntries,
  resolveDecisionHandContext,
} from '../shared/reviewHandAnalysis';
import type {
  HandTileRiskEntry,
  PaipuAIDecisionReview,
  PaipuRecord,
  ReviewUkeireSummary,
  TileBackStyle,
  TileCode,
} from '../shared/types';
import { MahjongMeld, MahjongTile } from './MahjongTile';

interface AIReviewDecisionSnapshotProps {
  record: PaipuRecord;
  decision: PaipuAIDecisionReview;
  backStyle: TileBackStyle;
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

const UkeireRow: React.FC<{
  label: string;
  labelTone: 'neutral' | 'player' | 'ai';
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
        : 'text-[#cbb390]';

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
}) => {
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
          早期牌谱未保存中盘手牌快照，新打完的对局将自动展示每手手牌与进张。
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

  return (
    <div
      data-testid={`review-hand-step-${decision.step}`}
      className="mt-2 space-y-2 border-t border-[#3d291b]/75 pt-2"
    >
      {/* 当时手牌 + 摸牌 / 来牌 + 副露 */}
      <div className="space-y-1">
        <div className="flex flex-wrap items-center gap-x-2 text-[10px] text-[#a78f70]">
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
          {dangerEntries.length > 0 && (
            <>
              <span aria-hidden="true">·</span>
              <span className="font-semibold text-[#ff9f96]">
                {dangerEntries.length} 张危险牌已标注
              </span>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-start gap-x-3 gap-y-2 pt-1.5">
          <div className="flex flex-wrap items-start gap-[2px]">
            {ctx.hand.map((code, idx) => {
              const riskEntry = dangerByTile.get(code);
              return (
                <div
                  key={`${code}_${idx}`}
                  className="inline-flex flex-col items-center gap-[2px]"
                >
                  <MahjongTile
                    code={code}
                    size="xs"
                    backStyle={backStyle}
                    badge={handMarkers[idx]?.badge}
                    badgeTone={handMarkers[idx]?.badgeTone}
                    highlighted={handMarkers[idx]?.highlighted}
                  />
                  {renderDangerTag(riskEntry)}
                </div>
              );
            })}

            {ctx.drawnTile !== null && (
              <div className="ml-2 inline-flex flex-col items-center gap-[2px]">
                <MahjongTile
                  code={ctx.drawnTile}
                  size="xs"
                  backStyle={backStyle}
                  badge={drawnMarker.badge}
                  badgeTone={drawnMarker.badgeTone}
                  highlighted={drawnMarker.highlighted}
                />
                <span className="text-[9px] font-semibold leading-none text-[#e5c26f]">
                  摸牌
                </span>
                {renderDangerTag(dangerByTile.get(ctx.drawnTile))}
              </div>
            )}

            {ctx.offeredTile !== undefined && decision.turnPhase === 'react' && (
              <div className="ml-2 inline-flex flex-col items-center gap-[2px]">
                <MahjongTile
                  code={ctx.offeredTile}
                  size="xs"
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

      {/* 手牌危险张摘要条 */}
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

      {/* 有效进张（按当时手牌与场上已见牌精确算出） */}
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
    </div>
  );
};
