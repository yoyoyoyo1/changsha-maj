import React, { useState } from 'react';
import { BREED_MAP } from '../shared/catBreeds';
import { VALID_TOTAL_ROUNDS } from '../shared/matchConfig';
import type { RoomSettings, RoomStateSnapshot } from '../shared/types';
import { Copy, Check, Eye, Play, Users, LogOut, Sparkles } from 'lucide-react';

interface RoomLobbyModalProps {
  room: RoomStateSnapshot;
  myUserId: string;
  onSelectSeat: (seat: number | 'spectator') => void;
  onUpdateSettings: (patch: Partial<RoomSettings>) => void;
  onStartMatch: () => void;
  onLeave: () => void;
}

const WIND_LABELS = ['东位', '南位', '西位', '北位'];

export const RoomLobbyModal: React.FC<RoomLobbyModalProps> = ({
  room,
  myUserId,
  onSelectSeat,
  onUpdateSettings,
  onStartMatch,
  onLeave,
}) => {
  const [copied, setCopied] = useState(false);
  const isHost = room.hostUserId === myUserId;

  const inviteUrl = `${window.location.origin}${window.location.pathname}?room=${room.roomCode}`;

  const handleCopyInvite = () => {
    navigator.clipboard?.writeText(inviteUrl).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/65 p-4">
      <div className="w-full max-w-3xl rounded-xl border border-[#c9a25c]/50 bg-[#1e130c]/96 p-5 shadow-2xl">
        {/* Header */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#4c3422] pb-3.5">
          <div>
            <h2 className="font-display text-xl font-bold text-[#f9ebd4]">岳麓茶馆 · 好友联机包厢</h2>
            <div className="mt-1 flex items-center gap-3 text-xs text-[#cbb38e]">
              <span>
                房间号：<strong className="font-mono text-base tracking-widest text-[#ffd875]">{room.roomCode}</strong>
              </span>
              <span aria-hidden="true">·</span>
              <span>不足 4 人开局自动由 AI 猫咪补位</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopyInvite}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#c9a25c]/60 bg-[#321f13] px-3.5 py-2 text-xs font-semibold text-[#fbe4b4] hover:bg-[#462b1a] whitespace-nowrap"
            >
              {copied ? <Check className="h-4 w-4 text-[#79c496]" /> : <Copy className="h-4 w-4" />}
              {copied ? '已复制邀请链接' : '复制邀请链接'}
            </button>
            <button
              type="button"
              onClick={onLeave}
              className="inline-flex items-center gap-1 rounded-lg border border-[#5e3f2b] px-3 py-2 text-xs text-[#cbb38e] hover:bg-[#322014] whitespace-nowrap"
            >
              <LogOut className="h-3.5 w-3.5" />
              退出包厢
            </button>
          </div>
        </div>

        {/* Settings Strip */}
        <div className="mb-5 grid grid-cols-1 gap-3 rounded-lg border border-[#442e1e] bg-[#150d08] p-3.5 sm:grid-cols-2 lg:grid-cols-4">
          {/* Match round limit */}
          <div>
            <div className="mb-1.5 text-xs font-semibold text-[#e6c37a]">牌局局数（开几局）</div>
            <div className="flex gap-1">
              {VALID_TOTAL_ROUNDS.map((rounds) => (
                <button
                  key={rounds}
                  type="button"
                  disabled={!isHost}
                  onClick={() => onUpdateSettings({ totalRounds: rounds })}
                  className={`flex-1 rounded py-1 text-xs font-bold tabular-nums transition-colors ${
                    room.settings.totalRounds === rounds
                      ? 'bg-[#c99b44] text-[#1a1008]'
                      : 'bg-[#26180f] text-[#bca585] hover:bg-[#382417]'
                  } disabled:cursor-not-allowed disabled:opacity-75`}
                >
                  {rounds}局
                </button>
              ))}
            </div>
          </div>

          {/* Bird count */}
          <div>
            <div className="mb-1.5 text-xs font-semibold text-[#e6c37a]">抓鸟数（按赢家方位，每中一次翻倍）</div>
            <div className="flex gap-1">
              {([0, 2, 4, 6] as const).map((cnt) => (
                <button
                  key={cnt}
                  type="button"
                  disabled={!isHost}
                  onClick={() => onUpdateSettings({ birdCount: cnt })}
                  className={`flex-1 rounded py-1 text-xs font-bold tabular-nums transition-colors ${
                    room.settings.birdCount === cnt
                      ? 'bg-[#b33227] text-[#fff6e6]'
                      : 'bg-[#26180f] text-[#bca585] hover:bg-[#382417]'
                  } disabled:cursor-not-allowed disabled:opacity-75`}
                >
                  {cnt}鸟
                </button>
              ))}
            </div>
          </div>

          {/* KaMo mode */}
          <div className="flex flex-col justify-between">
            <div className="text-xs font-semibold text-[#e6c37a]">卡摸模式（小胡禁抓炮）</div>
            <button
              type="button"
              disabled={!isHost}
              onClick={() => onUpdateSettings({ kamoMode: !room.settings.kamoMode })}
              className={`mt-1.5 rounded py-1.5 text-xs font-bold transition-colors ${
                room.settings.kamoMode
                  ? 'bg-[#a82c24] text-[#fff4df]'
                  : 'bg-[#26180f] text-[#bca585]'
              } disabled:cursor-not-allowed`}
            >
              {room.settings.kamoMode ? '卡摸（小胡仅自摸）' : '常规（小胡可抓炮）'}
            </button>
          </div>

          {/* Spectator peek */}
          <div className="flex flex-col justify-between">
            <div className="text-xs font-semibold text-[#e6c37a]">观众侧后看牌权限</div>
            <button
              type="button"
              disabled={!isHost}
              onClick={() => onUpdateSettings({ spectatorCanPeek: !room.settings.spectatorCanPeek })}
              className={`mt-1.5 rounded py-1.5 text-xs font-bold transition-colors ${
                room.settings.spectatorCanPeek
                  ? 'bg-[#28634a] text-[#ecfff5]'
                  : 'bg-[#26180f] text-[#bca585]'
              } disabled:cursor-not-allowed`}
            >
              {room.settings.spectatorCanPeek ? '仅看所坐方位手牌' : '隐藏手牌（防透视）'}
            </button>
          </div>
        </div>

        {/* 4 Seats Grid */}
        <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {room.players.map((p) => {
            const isMine = p.userId === myUserId;
            const breed = BREED_MAP[p.catConfig.breed];
            return (
              <div
                key={p.seatIndex}
                className={`flex flex-col justify-between rounded-lg border p-3 ${
                  isMine
                    ? 'border-[#e8c266] bg-[#362113]'
                    : p.isAI
                      ? 'border-[#3d291b] bg-[#160e09]'
                      : 'border-[#6d4f32] bg-[#24160e]'
                }`}
              >
                <div>
                  <div className="mb-1 flex items-center justify-between text-xs text-[#bda584]">
                    <span>{WIND_LABELS[p.seatIndex]}</span>
                    <span>{p.isAI ? 'AI 补位' : isMine ? '我' : '真人茶客'}</span>
                  </div>
                  <div className="truncate font-display text-sm font-bold text-[#fff3de]">
                    {p.catConfig.name}
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#a99173]">
                    {breed?.name ?? '橘猫'} · {p.isAI ? '自动补位' : p.username}
                  </div>
                </div>
                <div className="mt-3">
                  {p.isAI ? (
                    <button
                      type="button"
                      onClick={() => onSelectSeat(p.seatIndex)}
                      className="w-full rounded bg-[#3b2618] py-1.5 text-xs font-semibold text-[#f3d48c] hover:bg-[#523522]"
                    >
                      坐此牌位
                    </button>
                  ) : isMine ? (
                    <div className="text-center text-xs font-semibold text-[#89cf9e]">已入座</div>
                  ) : (
                    <div className="text-center text-xs text-[#9c8468]">已有牌友</div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Spectator Row & Start CTA */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#4c3422] pt-4">
          <div className="flex flex-wrap items-center gap-2 text-xs text-[#cbb38e]">
            <Users className="h-4 w-4 text-[#e4be70]" />
            <span>茶馆围观观众（{room.spectators.length} 人）：</span>
            {room.spectators.length === 0 ? (
              <span className="text-[#877158]">暂无观众</span>
            ) : (
              room.spectators.map((s) => (
                <span key={s.id} className="font-medium text-[#f5dba0]">
                  [观] {s.catConfig.name}
                </span>
              ))
            )}
            <button
              type="button"
              onClick={() => onSelectSeat('spectator')}
              className="ml-1 inline-flex items-center gap-1 rounded border border-[#6e5032] bg-[#24160e] px-2.5 py-1 text-xs text-[#f0d6a0] hover:bg-[#382316] whitespace-nowrap"
            >
              <Eye className="h-3.5 w-3.5" />
              切换为侧后观战席
            </button>
          </div>

          {isHost ? (
            <button
              type="button"
              onClick={onStartMatch}
              className="inline-flex items-center gap-2 rounded-lg bg-[#a82c24] px-6 py-2.5 text-sm font-bold text-[#fff5e4] hover:bg-[#c2362d] whitespace-nowrap"
            >
              <Play className="h-4 w-4" />
              开始长沙麻将牌局
            </button>
          ) : (
            <div className="inline-flex items-center gap-1.5 text-xs text-[#e0bc72]">
              <Sparkles className="h-4 w-4" />
              等待房主开启牌局...
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
