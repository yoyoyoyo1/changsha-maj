import React from 'react';
import { sortTiles } from '../shared/mahjongRules';
import { CatAvatar } from './CatAvatar';
import { MahjongBirdTile, MahjongHandSummary, MahjongTile } from './MahjongTile';
import type {
  Meld,
  RoomStateSnapshot,
  SettlementPlayerSnapshot,
  TileBackStyle,
  WinDetail,
} from '../shared/types';
import { Trophy, RotateCw, Home, Crown, Sparkles } from 'lucide-react';

interface SettlementModalProps {
  room: RoomStateSnapshot;
  myUserId: string;
  backStyle?: TileBackStyle;
  onNextRound: () => void;
  onReturnLobby: () => void;
}

const WIND_NAMES = ['东', '南', '西', '北'];
const REL_LABELS = ['本家', '下家', '对家', '上家'];

/** 统一规范化番型名称展示（不改动底层规则键，仅在 UI 层修正「全求人」） */
function displayFan(name: string): string {
  return name === '全球人' ? '全求人' : name;
}

const MiniDieSvg: React.FC<{ value: number }> = ({ value }) => {
  const isRed = value === 1 || value === 4;
  const fill = isRed ? '#c22922' : '#1f1c1a';
  const pips: Record<number, [number, number][]> = {
    1: [[14, 14]],
    2: [[8, 8], [20, 20]],
    3: [[7, 7], [14, 14], [21, 21]],
    4: [[8, 8], [20, 8], [8, 20], [20, 20]],
    5: [[8, 8], [20, 8], [14, 14], [8, 20], [20, 20]],
    6: [[8, 7], [20, 7], [8, 14], [20, 14], [8, 21], [20, 21]],
  };
  return (
    <svg viewBox="0 0 28 28" className="h-5 w-5 shrink-0 drop-shadow" aria-label={`${value}点骰子`}>
      <rect x="1" y="1" width="26" height="26" rx="5" fill="#f5efe2" stroke="#c9b899" strokeWidth="1.6" />
      {(pips[value] ?? pips[1]).map(([cx, cy], idx) => (
        <circle key={idx} cx={cx} cy={cy} r={value === 1 ? 3.8 : 2.3} fill={fill} />
      ))}
    </svg>
  );
};

function buildPlayerSnapshots(room: RoomStateSnapshot): SettlementPlayerSnapshot[] {
  const st = room.settlement!;
  if (st.playerSnapshots && st.playerSnapshots.length === 4) {
    return st.playerSnapshots;
  }
  const dealerSeat = st.roundDealerSeat ?? room.dealerSeat;
  return room.players.map((p, idx) => {
    const win = st.wins.find((w) => w.winnerSeat === idx);
    const rawHand = [...(st.allHands[idx] ?? [])];
    if (win) {
      const rmIdx = rawHand.lastIndexOf(win.winningTile);
      if (rmIdx !== -1) rawHand.splice(rmIdx, 1);
    }
    const melds: Meld[] = st.allMelds[idx] ?? p.melds ?? [];
    const roleTag: SettlementPlayerSnapshot['roleTag'] = win
      ? st.isSelfDraw
        ? 'self_draw'
        : 'catch_hu'
      : st.loserSeat === idx
        ? 'loser'
        : 'none';
    return {
      seatIndex: idx,
      username: p.username,
      catConfig: p.catConfig,
      isDealer: idx === dealerSeat,
      finalScore: p.score,
      scoreDelta: st.scoreDeltas[idx] ?? 0,
      concealedHand: sortTiles(rawHand),
      melds,
      finalDrawnTile: p.drawnTile,
      winningTile: win ? win.winningTile : null,
      roleTag,
      fanNames: win ? win.fanNames : [],
      basePoints: win ? win.basePoints : 0,
    };
  });
}

function getHeroHeadline(room: RoomStateSnapshot): { title: string; subtitle: string } {
  const st = room.settlement!;
  const totalRounds = room.settings.totalRounds ?? 4;
  const roundMeta = `第 ${room.roundNumber} / ${totalRounds} 局 · 本局结算`;

  if (st.wins.length === 0) {
    return { title: '荒庄流局', subtitle: `${roundMeta} · 无人和牌，展示四家真实牌型与听口` };
  }
  if (st.wins.length > 1) {
    const loserName = st.loserSeat !== null ? room.players[st.loserSeat]?.catConfig.name : '';
    const prefix = st.winSource === 'gang_pao' ? '杠上炮 · ' : '';
    return {
      title: `${prefix}一炮${st.wins.length === 2 ? '双' : '三'}响`,
      subtitle: `${roundMeta}${loserName ? ` · ${loserName} 放炮` : ''}`,
    };
  }
  const win = st.wins[0];
  const primaryFan = displayFan(win.fanNames[0] ?? (st.isSelfDraw ? '自摸胡牌' : '点炮胡牌'));
  const sourceLabel =
    st.winSource === 'haidi_self'
      ? '海底捞月 · 双鸟'
      : st.winSource === 'haidi_pao'
        ? '海底炮 · 双鸟'
        : st.winSource === 'flower'
          ? '杠上开花'
          : st.winSource === 'gang_pao'
            ? '抢杠上炮'
            : st.winSource === 'rob'
              ? '抢杠胡'
              : st.isSelfDraw
                ? '自摸'
                : '点炮胡';
  return {
    title: primaryFan,
    subtitle: `${roundMeta} · ${sourceLabel}`,
  };
}

function buildPayoutBreakdown(
  win: WinDetail,
  loserSeat: number | null,
  snapshots: SettlementPlayerSnapshot[],
): { seat: number; relLabel: string; name: string; formula: string; delta: number }[] {
  const rows: { seat: number; relLabel: string; name: string; formula: string; delta: number }[] = [];
  for (let offset = 1; offset <= 3; offset++) {
    const seat = (win.winnerSeat + offset) % 4;
    if (loserSeat !== null && seat !== loserSeat) continue;
    let hits = 0;
    for (const b of win.birds) {
      if (b.targetSeat === win.winnerSeat || b.targetSeat === seat) hits += b.times;
    }
    const multChain = hits > 0 ? Array.from({ length: hits }, () => '× 2').join(' ') : '× 1';
    const amount = Math.abs(win.scoreDeltas[seat] ?? 0);
    rows.push({
      seat,
      relLabel: REL_LABELS[offset],
      name: snapshots[seat]?.catConfig.name ?? `座位${seat + 1}`,
      formula: `${win.basePoints} ${multChain} = ${amount}分`,
      delta: win.scoreDeltas[seat] ?? 0,
    });
  }
  return rows;
}

export const SettlementModal: React.FC<SettlementModalProps> = ({
  room,
  myUserId,
  backStyle = 'jade',
  onNextRound,
  onReturnLobby,
}) => {
  const st = room.settlement;
  if (!st) return null;

  const snapshots = buildPlayerSnapshots(room);
  const canRestart = room.isSinglePlayer || room.isWatchAIOnly || room.hostUserId === myUserId;
  const totalRounds = room.settings.totalRounds ?? 4;
  const isMatchOver = Boolean(st.isMatchOver || room.roundNumber >= totalRounds);
  const topScore = Math.max(...snapshots.map((p) => p.finalScore));
  const { title, subtitle } = getHeroHeadline(room);

  const orderedSnapshots = [...snapshots].sort((a, b) => {
    const aWin = a.winningTile !== null ? 0 : 1;
    const bWin = b.winningTile !== null ? 0 : 1;
    if (aWin !== bWin) return aWin - bWin;
    return a.seatIndex - b.seatIndex;
  });

  const isHaiDiRound = st.winSource === 'haidi_self' || st.winSource === 'haidi_pao' || st.seaTile != null;
  const hasGangReveal = Boolean(st.gangRevealTiles && st.gangRevealTiles.length > 0);
  const winsWithBirds = st.wins.filter((w) => w.birds.length > 0);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/68 p-2 sm:p-3.5">
      <div className="th-panel th-animate-modal flex max-h-[95vh] w-full max-w-5xl flex-col overflow-hidden rounded-xl">
        {/* 终局总榜条 */}
        {isMatchOver && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#d6b262]/45 bg-gradient-to-r from-[#4b1a14] via-[#5e2118] to-[#4b1a14] px-4 py-1.5 text-xs font-bold text-[#ffecc0]">
            <span className="inline-flex items-center gap-1.5">
              <Crown className="h-3.5 w-3.5 text-[#f3ca64]" />
              本场 {totalRounds} 局终局总榜
            </span>
            <span className="text-[#ffd875]">
              本场雀神：
              {snapshots
                .filter((p) => p.finalScore === topScore)
                .map((p) => p.catConfig.name)
                .join('、')}
              （{topScore} 分）
            </span>
          </div>
        )}

        {/* 精炼结算抬头（留出充裕 padding 保证角标永不裁切） */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#4c3422] bg-[#170e09]/92 px-4 py-2.5 sm:px-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#e0be6d]/55 bg-[#8a231c] text-[#fae09e] shadow">
              <Trophy className="h-4 w-4" />
            </div>
            <div>
              <h2 className="font-display text-xl font-black tracking-wide text-[#fff4de]">
                {title}
              </h2>
              <div className="text-[11px] text-[#c7b08e]">{subtitle}</div>
            </div>
          </div>

          {hasGangReveal && (
            <div className="flex flex-wrap items-center gap-2.5 rounded-lg border border-[#c9a45c]/35 bg-[#23150d] px-3 py-1.5">
              <div className="text-right text-[11px] leading-tight">
                <div className="font-bold text-[#f0cf80]">
                  {st.winSource === 'gang_pao' ? '开骰明弃' : '开骰亮牌'}
                  {st.gangRevealSeat !== null && st.gangRevealSeat !== undefined
                    ? ` · ${snapshots[st.gangRevealSeat]?.catConfig.name}`
                    : ''}
                </div>
                {st.dice && (
                  <div className="mt-0.5 flex items-center justify-end gap-1">
                    <MiniDieSvg value={st.dice[0]} />
                    <MiniDieSvg value={st.dice[1]} />
                  </div>
                )}
              </div>
              <div className="flex items-end gap-1.5 pt-1.5 pr-1">
                {st.gangRevealTiles!.map((code, idx) => {
                  const hitWin = st.wins.some((w) => w.winningTile === code);
                  return (
                    <MahjongTile
                      key={`${code}_${idx}`}
                      code={code}
                      size="xs"
                      backStyle={backStyle}
                      highlighted={hitWin}
                      badge={hitWin ? '胡' : undefined}
                      badgeTone="red"
                    />
                  );
                })}
              </div>
            </div>
          )}

          {!hasGangReveal && isHaiDiRound && st.seaTile !== null && st.seaTile !== undefined && (
            <div className="flex items-center gap-2.5 rounded-lg border border-[#c9a45c]/45 bg-[#26160e] px-3 py-1.5">
              <div className="text-right text-[11px] leading-tight">
                <div className="font-bold text-[#f4d487]">海底牌</div>
                <div className="text-[#c8b290]">海底大胡 · 双鸟 ×4</div>
              </div>
              <div className="pt-1.5 pr-1">
                <MahjongTile
                  code={st.seaTile}
                  size="xs"
                  backStyle={backStyle}
                  highlighted
                  badge="海底"
                  badgeTone="red"
                />
              </div>
            </div>
          )}
        </div>

        {/* 主体区域：横向紧凑排布，1920×1080 与 1280×720 均可舒展容纳四家牌型 + 抓鸟开奖 + 得分明细 */}
        <div className="teahouse-scroll flex-1 space-y-2 overflow-y-auto px-4 py-2.5 sm:px-5 [@media(max-height:760px)]:space-y-1.5 [@media(max-height:760px)]:py-1.5">
          {st.qishouRecords.length > 0 && (
            <div className="flex flex-wrap items-center gap-2.5 rounded-lg border border-[#61452b]/70 bg-[#23150d] px-3 py-1.5 text-xs">
              <span className="inline-flex items-center gap-1 font-bold text-[#ecc977]">
                <Sparkles className="h-3.5 w-3.5" />
                起手胡
              </span>
              {st.qishouRecords.map((q, qi) => (
                <div key={qi} className="flex flex-wrap items-center gap-1.5 text-[#f2dfc0]">
                  <span className="font-semibold">
                    {snapshots[q.seat]?.catConfig.name}（{q.types.join('、')}）
                  </span>
                  <div className="flex items-end gap-[2px]">
                    {q.tiles.slice(0, 4).map((t, ti) => (
                      <MahjongTile key={ti} code={t} size="xs" backStyle={backStyle} />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* 四家完整真实牌型 + 独立 Sub 副露分组 */}
          <div className="space-y-1.5">
            {orderedSnapshots.map((p) => {
              const isWinner = p.winningTile !== null;
              const isLoser = p.roleTag === 'loser';
              const winBadgeLabel =
                isHaiDiRound && isWinner
                  ? '海底'
                  : p.roleTag === 'self_draw'
                    ? '自摸'
                    : '胡';

              return (
                <div
                  key={p.seatIndex}
                  className={`rounded-lg border px-3 py-2 sm:px-3.5 [@media(max-height:760px)]:py-1.5 ${
                    isWinner
                      ? 'border-[#dfc070]/75 bg-gradient-to-r from-[#341d11] via-[#2b180e] to-[#23140c]'
                      : isLoser
                        ? 'border-[#7c352d]/65 bg-[#1d110c]'
                        : 'border-[#442e1f]/80 bg-[#160e09]'
                  }`}
                >
                  {/* 紧凑头部行 */}
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <CatAvatar cat={p.catConfig} size={isWinner ? 32 : 28} highlight={isWinner} />
                      <span className="rounded bg-[#2e1e14] px-1.5 py-0.5 font-display text-[10px] font-bold text-[#d8b468]">
                        {WIND_NAMES[p.seatIndex]}
                      </span>
                      <span className="font-display text-sm font-bold text-[#fff4de]">
                        {p.catConfig.name}
                      </span>
                      {p.isDealer && (
                        <span className="rounded border border-[#e0b85e]/70 bg-[#8d2720] px-1 py-0.5 text-[10px] font-bold leading-none text-[#fff2d2]">
                          庄
                        </span>
                      )}
                      {p.roleTag === 'self_draw' && (
                        <span className="rounded bg-[#225d47] px-1.5 py-0.5 text-[10px] font-bold leading-none text-[#e6fff4]">
                          自摸胡牌
                        </span>
                      )}
                      {p.roleTag === 'catch_hu' && (
                        <span className="rounded bg-[#9e2b23] px-1.5 py-0.5 text-[10px] font-bold leading-none text-[#fff3dd]">
                          点炮胡牌
                        </span>
                      )}
                      {p.roleTag === 'loser' && (
                        <span className="rounded border border-[#a8433b]/60 bg-[#3a1715] px-1.5 py-0.5 text-[10px] font-semibold leading-none text-[#f5a49d]">
                          放炮
                        </span>
                      )}
                      {isMatchOver && p.finalScore === topScore && (
                        <span className="rounded bg-[#cfa24a] px-1.5 py-0.5 text-[10px] font-black leading-none text-[#1a1008]">
                          本场雀神
                        </span>
                      )}
                      {isWinner && (
                        <span className="text-[11px] text-[#e5c478]">
                          · {p.fanNames.map(displayFan).join(' · ')}（基础 {p.basePoints} 分
                          {isHaiDiRound ? ' · 海底双鸟' : ''}）
                        </span>
                      )}
                    </div>

                    <div className="flex items-baseline gap-2.5">
                      {typeof p.bonusDelta === 'number' && p.bonusDelta !== 0 && (
                        <span className="rounded border border-[#cfa75b]/40 bg-[#27180f] px-1.5 py-0.5 text-[10px] font-medium text-[#e6c785]">
                          含起手/四喜 {p.bonusDelta > 0 ? `+${p.bonusDelta}` : p.bonusDelta}
                        </span>
                      )}
                      <span
                        className={`font-num text-lg font-black leading-none ${
                          p.scoreDelta > 0
                            ? 'text-[#72cf97]'
                            : p.scoreDelta < 0
                              ? 'text-[#eb786e]'
                              : 'text-[#9d886d]'
                        }`}
                      >
                        {p.scoreDelta > 0 ? `+${p.scoreDelta}` : p.scoreDelta}分
                      </span>
                      <span className="font-num text-[11px] text-[#baa485]">总 {p.finalScore}</span>
                    </div>
                  </div>

                  {/* 主手牌 + 独立 Sub 副露区域（桌面端左右独立排布、窄屏自动折行下方） */}
                  <MahjongHandSummary
                    concealedHand={p.concealedHand}
                    melds={p.melds}
                    ownerSeat={p.seatIndex}
                    winningTile={p.winningTile}
                    winningLabel={winBadgeLabel}
                    handSize={isWinner ? 'sm' : 'xs'}
                    meldSize="xs"
                    backStyle={backStyle}
                    layout="responsive"
                  />

                  {/* 流局真实听牌听口 */}
                  {st.winSource === 'draw' && (
                    <div className="mt-1.5 flex flex-wrap items-center gap-2 border-t border-[#3b2719]/70 pt-1.5 text-[11px]">
                      {p.tingWaits && p.tingWaits.length > 0 ? (
                        <>
                          <span className="rounded bg-[#1f4d3b] px-1.5 py-0.5 font-bold text-[#a6ebd0]">
                            已听牌
                          </span>
                          <span className="text-[#bfa888]">听口：</span>
                          <div className="flex flex-wrap items-end gap-1">
                            {p.tingWaits.map((wt) => (
                              <MahjongTile key={wt} code={wt} size="xs" backStyle={backStyle} />
                            ))}
                          </div>
                        </>
                      ) : (
                        <span className="text-[#8a755c]">未听牌</span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* 抓鸟开奖与逐家算分明细（紧凑横向并排，1080p 无需滚动一屏尽收眼底！） */}
          {winsWithBirds.length > 0 && (
            <div className="space-y-2 rounded-lg border border-[#5d4229]/75 bg-[#150d08] px-3.5 py-2.5">
              {winsWithBirds.map((win) => {
                const winSnap = snapshots[win.winnerSeat];
                const breakdown = buildPayoutBreakdown(win, st.loserSeat, snapshots);
                const isSeaDoubleBird =
                  win.birds.length === 1 && win.birds[0].times === 2 && isHaiDiRound;

                return (
                  <div
                    key={win.winnerSeat}
                    className="flex flex-col gap-2 border-b border-[#3a2618] pb-2 last:border-b-0 last:pb-0 lg:flex-row lg:items-center lg:justify-between"
                  >
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-display font-bold text-[#ecc977]">
                          {isSeaDoubleBird ? '海底抓鸟开奖' : '抓鸟开奖'}
                        </span>
                        {st.wins.length > 1 && winSnap && (
                          <span className="text-[#d6c2a2]">
                            · 赢家 {winSnap.catConfig.name}（{win.fanNames.map(displayFan).join('/')}）
                          </span>
                        )}
                      </div>
                      <div className="flex flex-wrap items-start gap-2">
                        {win.birds.map((bird, bi) => {
                          const hit =
                            bird.targetSeat === win.winnerSeat ||
                            st.loserSeat === null ||
                            bird.targetSeat === st.loserSeat;
                          const targetName =
                            bird.targetSeat === win.winnerSeat
                              ? '赢家'
                              : snapshots[bird.targetSeat]?.catConfig.name ?? `座位${bird.targetSeat + 1}`;
                          return (
                            <MahjongBirdTile
                              key={`${bird.tile}_${bi}`}
                              bird={bird}
                              winnerSeat={win.winnerSeat}
                              targetName={targetName}
                              hit={hit}
                              isHaiDiBird={isSeaDoubleBird}
                              backStyle={backStyle}
                            />
                          );
                        })}
                      </div>
                    </div>

                    {/* 得分明细表 */}
                    <div className="min-w-[240px] shrink-0 rounded-lg border border-[#3e2a1c] bg-[#1e130c] px-3 py-1.5 text-[11px]">
                      <div className="mb-1 flex items-center justify-between font-semibold text-[#c9b18d]">
                        <span>得分明细（基础 {win.basePoints} 分）</span>
                        <span className="font-num font-bold text-[#72cf97]">
                          +{win.scoreDeltas[win.winnerSeat]}分
                        </span>
                      </div>
                      <div className="space-y-0.5">
                        {breakdown.map((row) => (
                          <div key={row.seat} className="flex items-center justify-between gap-3">
                            <span className="text-[#d7c4a5]">
                              {row.relLabel}（{row.name}）
                            </span>
                            <span className="font-num text-[#f0d8a5]">{row.formula}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* 底部操作栏 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#4c3422] bg-[#170e09]/95 px-4 py-2.5 sm:px-5">
          <span className="hidden text-[11px] text-[#9c856b] sm:inline">
            {st.wins.length > 0
              ? '抓鸟规则：1/5/9 命中赢家，2/6 下家，3/7 对家，4/8 上家，每中一次翻倍'
              : '荒庄流局自动顺延下一位庄家'}
          </span>
          <div className="ml-auto flex items-center gap-2.5">
            <button
              type="button"
              onClick={onReturnLobby}
              className="th-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-xs font-semibold sm:text-sm"
            >
              <Home className="h-4 w-4" />
              返回大厅
            </button>
            {canRestart && (
              <button
                type="button"
                data-start="true"
                onClick={onNextRound}
                className="th-btn-primary inline-flex items-center gap-1.5 rounded-lg px-5 py-1.5 text-xs font-bold sm:text-sm"
              >
                <RotateCw className="h-4 w-4" />
                {isMatchOver
                  ? `再来一场（${totalRounds} 局）`
                  : `继续下一局（第 ${room.roundNumber + 1}/${totalRounds} 局）`}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
