import React from 'react';
import { tileLabel } from '../shared/mahjongRules';
import { BREED_MAP } from '../shared/catBreeds';
import type { RoomStateSnapshot } from '../shared/types';
import { Trophy, RotateCw, Home } from 'lucide-react';

interface SettlementModalProps {
  room: RoomStateSnapshot;
  myUserId: string;
  onNextRound: () => void;
  onReturnLobby: () => void;
}

export const SettlementModal: React.FC<SettlementModalProps> = ({
  room,
  myUserId,
  onNextRound,
  onReturnLobby,
}) => {
  const st = room.settlement;
  if (!st) return null;

  const winner = st.winnerSeat !== null ? room.players[st.winnerSeat] : null;
  const loser = st.loserSeat !== null ? room.players[st.loserSeat] : null;
  const canRestart = room.isSinglePlayer || room.isWatchAIOnly || room.hostUserId === myUserId;
  const totalRounds = room.settings.totalRounds ?? 4;
  const isMatchOver = Boolean(st.isMatchOver || room.roundNumber >= totalRounds);
  const topScore = Math.max(...room.players.map((p) => p.score));

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div className="max-h-[94vh] overflow-y-auto w-full max-w-2xl rounded-xl border border-[#d6ad58]/60 bg-[#1e130c] p-5 shadow-2xl">
        {/* Match Finale Banner when all selected rounds complete */}
        {isMatchOver && (
          <div className="mb-3.5 flex items-center justify-between rounded-lg border border-[#ffd875]/70 bg-[#4a1c15] px-4 py-2 text-xs font-bold text-[#ffe9ad]">
            <span>本场 {totalRounds} 局牌局已全部结束 · 终局总榜</span>
            <span className="text-[#ffd875]">
              本场雀神：{room.players.filter((p) => p.score === topScore).map((p) => p.catConfig.name).join('、')}
            </span>
          </div>
        )}

        {/* Title */}
        <div className="mb-4 flex items-center justify-between border-b border-[#4c3422] pb-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[#8f2720] text-[#ffd97d]">
              <Trophy className="h-5 w-5" />
            </div>
            <div>
              <h2 className="font-display text-xl font-bold text-[#fff3de]">
                {st.wins.length > 1 ? `一炮${st.wins.length === 2 ? '双' : '三'}响` : winner
                  ? `${winner.catConfig.name} ${st.isSelfDraw ? '自摸胡牌！' : '抓炮胡牌！'}`
                  : '本局荒庄流局'}
              </h2>
              <div className="mt-0.5 text-xs text-[#cbb38e]">
                第 {room.roundNumber} / {totalRounds} 局结算
                {winner && st.wins.length === 1 && st.winningTile !== null && (
                  <>
                    {' · '}胡牌：{tileLabel(st.winningTile)}
                    {loser ? `（${loser.catConfig.name} 点炮）` : '（三家同付）'}
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="text-right">
            <div className="text-xs text-[#bda584]">番型</div>
            <div className="font-display text-base font-bold text-[#ffd875]">
              {st.wins.length > 1 ? `${loser?.catConfig.name} 点炮` : st.fanNames.join(' · ')}
            </div>
          </div>
        </div>

        {/* 一炮多响时按每位赢家的座位显示命中对象。 */}
        {st.wins.filter(win => win.birds.length > 0 || st.wins.length > 1).map(win => (
          <div key={win.winnerSeat} className="mb-4 rounded-lg border border-[#4c3422] bg-[#140c07] p-3">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-[#e6c37a]">{st.wins.length === 1 ? '扎鸟开奖' :
                `${room.players[win.winnerSeat].catConfig.name} · ${tileLabel(win.winningTile)} · ${win.fanNames.join(' / ')}`}</span>
              <span className="font-bold text-[#ffd875] tabular-nums">{win.basePoints} 分起 · +{win.scoreDeltas[win.winnerSeat]} 分</span>
            </div>
            <div className="flex flex-wrap gap-2">
              {win.birds.map((b, i) => {
                const hit = b.targetSeat === win.winnerSeat || st.loserSeat === null || b.targetSeat === st.loserSeat;
                return (
                  <div
                    key={i}
                    className={`rounded border px-2.5 py-1 text-xs font-bold ${
                      hit
                        ? 'border-[#e8c266] bg-[#7c231c] text-[#fff4d6]'
                        : 'border-[#3d291b] bg-[#21150e] text-[#9c8468]'
                    }`}
                  >
                    {tileLabel(b.tile)} · {b.targetSeat === win.winnerSeat ? '全家' : room.players[b.targetSeat].catConfig.name}
                    {hit ? (b.times === 2 ? ' 双鸟 ×4' : ' ×2') : ' 未中'}
                  </div>
                );
              })}
            </div>
          </div>
        ))}

        {/* Qishou Hu bonuses if any */}
        {st.qishouRecords.length > 0 && (
          <div className="mb-4 rounded-lg bg-[#291910] px-3 py-2 text-xs text-[#f0d290]">
            起手胡记录：
            {st.qishouRecords
              .map((q) => `${room.players[q.seat].catConfig.name}（${q.types.join('、')}）`)
              .join('；')}
          </div>
        )}

        {/* 4 Players Score & Hand Breakdown */}
        <div className="mb-5 space-y-2">
          {room.players.map((p, idx) => {
            const delta = st.scoreDeltas[idx];
            const isWin = st.wins.some(w => w.winnerSeat === idx);
            return (
              <div
                key={idx}
                className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3.5 py-2.5 ${
                  isWin
                    ? 'border-[#e0b85e] bg-[#362013]'
                    : 'border-[#3d281a] bg-[#150d08]'
                }`}
              >
                <div className="min-w-[140px]">
                  <div className="flex items-center gap-2 text-sm font-bold text-[#fff2dc]">
                    <span>{p.catConfig.name}</span>
                    {isMatchOver && p.score === topScore && (
                      <span className="rounded bg-[#c99b44] px-1.5 py-0.5 text-[10px] font-black text-[#1a1008]">
                        本场雀神
                      </span>
                    )}
                    <span className="text-[11px] font-normal text-[#a99173]">
                      {BREED_MAP[p.catConfig.breed]?.name ?? '橘猫'}
                    </span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#bda584] tabular-nums">
                    当前总分：{p.score}
                  </div>
                </div>

                <div className="flex flex-1 flex-wrap gap-1 text-[11px] text-[#e5d2b5]">
                  {st.allHands[idx]?.slice(0, 14).map((t, ti) => (
                    <span
                      key={ti}
                      className="rounded border border-[#5a402b] bg-[#261810] px-1.5 py-0.5 font-medium"
                    >
                      {tileLabel(t)}
                    </span>
                  ))}
                </div>

                <div
                  className={`min-w-[60px] text-right font-mono text-base font-bold tabular-nums ${
                    delta > 0
                      ? 'text-[#7fd49c]'
                      : delta < 0
                        ? 'text-[#f27c74]'
                        : 'text-[#9c8468]'
                  }`}
                >
                  {delta > 0 ? `+${delta}` : delta}
                </div>
              </div>
            );
          })}
        </div>

        {/* Actions */}
        <div className="flex items-center justify-end gap-3">
          <button
            type="button"
            onClick={onReturnLobby}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#6e5032] bg-[#24160e] px-4 py-2 text-sm font-medium text-[#e7d2b1] hover:bg-[#382316]"
          >
            <Home className="h-4 w-4" />
            返回茶馆大厅
          </button>
          {canRestart && (
            <button
              type="button"
              data-start="true"
              onClick={onNextRound}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#a82c24] px-5 py-2 text-sm font-bold text-[#fff5e4] hover:bg-[#c2362d]"
            >
              <RotateCw className="h-4 w-4" />
              {isMatchOver
                ? `再来一场（新开 ${totalRounds} 局）`
                : `下一局（第 ${room.roundNumber + 1}/${totalRounds} 局）`}
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
