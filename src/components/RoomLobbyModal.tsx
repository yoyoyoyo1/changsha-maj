import React, { useState } from 'react';
import { BREED_MAP } from '../shared/catBreeds';
import {
  AI_PROFILE_CATALOG,
  DEFAULT_AI_PROFILE,
  getAIProfileShortLabel,
  getSeatAIDifficulty,
  isUniformSeatAIProfiles,
  normalizeAIProfile,
  normalizeSeatAIProfiles,
  VALID_TOTAL_ROUNDS,
} from '../shared/matchConfig';
import { CatAvatar } from './CatAvatar';
import type {
  AIDifficultyId,
  AIProfileOption,
  RoomSettings,
  RoomStateSnapshot,
  SeatAIDifficulties,
} from '../shared/types';
import { Copy, Check, Eye, Play, Users, LogOut, Sparkles } from './icons';

interface RoomLobbyModalProps {
  room: RoomStateSnapshot;
  myUserId: string;
  aiProfiles?: AIProfileOption[];
  onSelectSeat: (seat: number | 'spectator') => void;
  onUpdateSettings: (patch: Partial<RoomSettings>) => void;
  onStartMatch: () => void;
  onLeave: () => void;
  /** 等待时朝某个座位的猫偷丢纸团 */
  onThrowPaper: (seat: number) => void;
}

const WIND_LABELS = ['东位', '南位', '西位', '北位'];

export const RoomLobbyModal: React.FC<RoomLobbyModalProps> = ({
  room,
  myUserId,
  aiProfiles,
  onSelectSeat,
  onUpdateSettings,
  onStartMatch,
  onLeave,
  onThrowPaper,
}) => {
  const [copiedMode, setCopiedMode] = useState<'code' | 'link' | null>(null);
  // 收起后露出牌桌，可直接点猫丢纸团、看它们对峙
  const [collapsed, setCollapsed] = useState(false);
  const mySeat = room.players.find((p) => p.userId === myUserId)?.seatIndex;
  const isHost = room.hostUserId === myUserId;
  const availableAIProfiles = (
    aiProfiles ??
    AI_PROFILE_CATALOG.map((item) => ({
      ...item,
      available: true,
      isDefault: item.id === DEFAULT_AI_PROFILE,
    }))
  ).filter((p) => p.available);
  const currentAIProfile = normalizeAIProfile(room.settings.aiProfile);
  const seatAIProfiles = normalizeSeatAIProfiles(room.settings.seatAIProfiles, currentAIProfile);
  const aiSeats = room.players.filter((p) => p.isAI).map((p) => p.seatIndex);
  const allSeatsUniform =
    aiSeats.length > 0
      ? aiSeats.every((seat) => seatAIProfiles[seat] === seatAIProfiles[aiSeats[0]])
      : isUniformSeatAIProfiles(seatAIProfiles);
  const uniformProfileId: AIDifficultyId | null = allSeatsUniform
    ? aiSeats.length > 0
      ? seatAIProfiles[aiSeats[0]]
      : seatAIProfiles[0]
    : null;

  const handleSeatDifficultyChange = (seatIdx: number, diffId: AIDifficultyId) => {
    const nextSeats = [...seatAIProfiles] as SeatAIDifficulties;
    nextSeats[seatIdx] = diffId;
    onUpdateSettings({ seatAIProfiles: nextSeats });
  };

  const inviteUrl = `${window.location.origin}${window.location.pathname}?room=${room.roomCode}`;

  const handleCopy = (mode: 'code' | 'link') => {
    const text = mode === 'code' ? room.roomCode : inviteUrl;
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedMode(mode);
    setTimeout(() => setCopiedMode(null), 1800);
  };

  if (collapsed) {
    return (
      <div className="pointer-events-none fixed inset-x-0 bottom-4 z-40 flex justify-center px-3">
        <div className="th-panel pointer-events-auto flex items-center gap-3 rounded-xl px-4 py-2.5">
          <span className="text-xs text-[#cbb38e]">点桌上的猫偷丢纸团</span>
          <button
            type="button"
            onClick={() => setCollapsed(false)}
            className="th-btn-primary rounded-lg px-4 py-1.5 text-xs font-bold whitespace-nowrap"
          >
            展开包厢
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/62 p-3 sm:p-4">
      <div className="th-panel th-animate-modal max-h-[92vh] w-full max-w-3xl overflow-y-auto rounded-xl p-5 teahouse-scroll">
        {/* Header */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#4c3422] pb-3.5">
          <div>
            <h2 className="font-display text-xl font-bold text-[#f9ebd4]">岳麓茶馆 · 好友包厢</h2>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-[#cbb38e]">
              <span>房号</span>
              <button
                type="button"
                onClick={() => handleCopy('code')}
                title="点击复制房间号"
                className="inline-flex items-center gap-1.5 rounded-md border border-[#d6b262]/60 bg-[#2b1a10] px-2.5 py-0.5 font-num text-base font-bold tracking-widest text-[#ffe18c] hover:bg-[#3e2618]"
              >
                {room.roomCode}
                {copiedMode === 'code' ? (
                  <Check className="h-3.5 w-3.5 text-[#72cf97]" />
                ) : (
                  <Copy className="h-3.5 w-3.5 text-[#d6b262]" />
                )}
              </button>
              <span className="text-[#8e775c]">· 不足 4 人开局自动由茶馆 AI 猫咪补位</span>
              <span className="text-[#e5bf74]">· 每局净输分的猫贴一张纸条，本场累计</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setCollapsed(true)}
              className="th-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold whitespace-nowrap"
            >
              <Eye className="h-3.5 w-3.5 text-[#dfc070]" />
              收起看猫
            </button>
            <button
              type="button"
              onClick={() => handleCopy('link')}
              className="th-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold whitespace-nowrap"
            >
              {copiedMode === 'link' ? (
                <Check className="h-3.5 w-3.5 text-[#72cf97]" />
              ) : (
                <Copy className="h-3.5 w-3.5 text-[#dfc070]" />
              )}
              {copiedMode === 'link' ? '已复制链接' : '复制邀请链接'}
            </button>
            <button
              type="button"
              onClick={onLeave}
              className="inline-flex items-center gap-1 rounded-lg border border-[#5a3d28] bg-[#1a100a] px-3 py-1.5 text-xs text-[#cbb38e] hover:bg-[#2d1c12] whitespace-nowrap"
            >
              <LogOut className="h-3.5 w-3.5" />
              退出
            </button>
          </div>
        </div>

        {/* 统一对齐的玩法规则选项区 */}
        <div className="mb-4 grid grid-cols-1 gap-3 rounded-lg border border-[#442e1e] bg-[#140c08] p-3.5 sm:grid-cols-2 lg:grid-cols-4">
          <div className="flex flex-col justify-between">
            <div className="mb-1.5 text-xs font-semibold text-[#e6c37a]">牌局局数</div>
            <div className="grid grid-cols-4 gap-1">
              {VALID_TOTAL_ROUNDS.map((rounds) => (
                <button
                  key={rounds}
                  type="button"
                  disabled={!isHost}
                  onClick={() => onUpdateSettings({ totalRounds: rounds })}
                  className={`font-num rounded py-1.5 text-xs font-bold transition-colors ${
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

          <div className="flex flex-col justify-between">
            <div className="mb-1.5 text-xs font-semibold text-[#e6c37a]">抓鸟规则</div>
            <div className="font-num flex items-center justify-center rounded border border-[#4a3320] bg-[#1e130c] py-1.5 text-xs font-bold text-[#e6c37a]">
              固定扎 2 鸟
            </div>
          </div>

          <div className="flex flex-col justify-between">
            <div className="mb-1.5 text-xs font-semibold text-[#e6c37a]">胡牌模式</div>
            <button
              type="button"
              disabled={!isHost}
              onClick={() => onUpdateSettings({ kamoMode: !room.settings.kamoMode })}
              className={`rounded py-1.5 text-xs font-bold transition-colors ${
                room.settings.kamoMode
                  ? 'bg-[#c99b44] text-[#1a1008]'
                  : 'bg-[#26180f] text-[#bca585] hover:bg-[#382417]'
              } disabled:cursor-not-allowed`}
            >
              {room.settings.kamoMode ? '卡摸（小胡自摸）' : '常规（可抓炮）'}
            </button>
          </div>

          <div className="flex flex-col justify-between">
            <div className="mb-1.5 text-xs font-semibold text-[#e6c37a]">观战看牌</div>
            <button
              type="button"
              disabled={!isHost}
              onClick={() => onUpdateSettings({ spectatorCanPeek: !room.settings.spectatorCanPeek })}
              className={`rounded py-1.5 text-xs font-bold transition-colors ${
                room.settings.spectatorCanPeek
                  ? 'bg-[#c99b44] text-[#1a1008]'
                  : 'bg-[#26180f] text-[#bca585] hover:bg-[#382417]'
              } disabled:cursor-not-allowed`}
            >
              {room.settings.spectatorCanPeek ? '仅看所坐方位' : '防透视隐藏'}
            </button>
          </div>

          <div className="border-t border-[#2e1e13] pt-2.5 sm:col-span-2 lg:col-span-4">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1 text-xs">
              <span className="font-semibold text-[#e6c37a]">AI 难度（一键统一 / 下方可按座位单设）</span>
              <span className="text-[11px] text-[#9b8366]">
                {uniformProfileId === null
                  ? '当前各 AI 座位为混搭强度'
                  : (
                      availableAIProfiles.find((p) => p.id === uniformProfileId) ??
                      availableAIProfiles.find((p) => p.isDefault) ??
                      availableAIProfiles[0]
                    )?.description ?? ''}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-5">
              {availableAIProfiles.map((profile) => {
                const active = uniformProfileId === profile.id;
                const isSaobi = profile.id === 'saobi';
                return (
                  <button
                    key={profile.id}
                    type="button"
                    disabled={!isHost}
                    onClick={() =>
                      onUpdateSettings({
                        aiProfile: profile.id,
                        seatAIProfiles: [profile.id, profile.id, profile.id, profile.id],
                      })
                    }
                    className={`flex items-center justify-between gap-1 rounded px-2 py-1.5 text-xs font-bold transition-colors ${
                      active
                        ? isSaobi
                          ? 'bg-[#c74f97] text-[#fff2fa]'
                          : 'bg-[#c99b44] text-[#1a1008]'
                        : isSaobi
                          ? 'border border-[#6a2c53]/70 bg-[#2c1524] text-[#e6a6cd] hover:bg-[#3f1c33]'
                          : 'bg-[#26180f] text-[#bca585] hover:bg-[#382417]'
                    } disabled:cursor-not-allowed disabled:opacity-75`}
                  >
                    <span className="truncate">{profile.label}</span>
                    <span
                      className={`shrink-0 rounded px-1 py-0.5 text-[10px] leading-none ${
                        active
                          ? isSaobi
                            ? 'bg-[#1a1008]/25 text-[#fff2fa]'
                            : 'bg-[#1a1008]/20 text-[#1a1008]'
                          : isSaobi
                            ? 'bg-[#461b39] text-[#ff9ed8]'
                            : 'bg-[#3a2518] text-[#dfc070]'
                      }`}
                    >
                      {profile.badge}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* 四方牌位卡片（关联对应猫咪头像） */}
        <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {room.players.map((p) => {
            const isMine = p.userId === myUserId;
            const breed = BREED_MAP[p.catConfig.breed];
            const seatDiff = getSeatAIDifficulty(room.settings, p.seatIndex);
            return (
              <div
                key={p.seatIndex}
                className={`flex flex-col justify-between rounded-lg border p-3 ${
                  isMine
                    ? 'border-[#dfc070] bg-[#331f12]'
                    : p.isAI
                      ? 'border-[#3d291b] bg-[#160e09]'
                      : 'border-[#6d4f32] bg-[#24160e]'
                }`}
              >
                <div>
                  <div className="mb-2 flex items-center justify-between text-[11px] text-[#bda584]">
                    <span className="font-display font-bold text-[#dfc070]">
                      {WIND_LABELS[p.seatIndex]}
                    </span>
                    <span>
                      {p.isAI
                        ? `AI · ${getAIProfileShortLabel(seatDiff)}`
                        : isMine
                          ? '我'
                          : '茶客'}
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <CatAvatar cat={p.catConfig} size={38} highlight={isMine} />
                    <div className="min-w-0">
                      <div className="truncate font-display text-sm font-bold text-[#fff3de]">
                        {p.catConfig.name}
                      </div>
                      <div className="truncate text-[11px] text-[#a99173]">
                        {breed?.name ?? '橘猫'}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="mt-3 space-y-1.5">
                  {p.isAI && (
                    <div className="grid grid-cols-5 gap-1" role="group" aria-label={`${WIND_LABELS[p.seatIndex]} AI 强度`}>
                      {availableAIProfiles.map((profile) => {
                        const seatActive = seatDiff === profile.id;
                        const isSaobi = profile.id === 'saobi';
                        return (
                          <button
                            key={profile.id}
                            type="button"
                            disabled={!isHost}
                            aria-label={`${WIND_LABELS[p.seatIndex]} AI 设为${profile.label}`}
                            aria-pressed={seatActive}
                            onClick={() => handleSeatDifficultyChange(p.seatIndex, profile.id)}
                            className={`rounded py-1 text-[10px] font-bold transition-colors ${
                              seatActive
                                ? isSaobi
                                  ? 'bg-[#c74f97] text-[#fff2fa]'
                                  : 'bg-[#c99b44] text-[#1a1008]'
                                : isSaobi
                                  ? 'bg-[#2c1524] text-[#e6a6cd] hover:bg-[#3f1c33]'
                                  : 'bg-[#26180f] text-[#bca585] hover:bg-[#382417]'
                            } disabled:cursor-not-allowed disabled:opacity-75`}
                          >
                            {profile.shortLabel}
                          </button>
                        );
                      })}
                    </div>
                  )}
                  {!isMine && p.seatIndex !== mySeat && (
                    <button
                      type="button"
                      onClick={() => {
                        onThrowPaper(p.seatIndex);
                        setCollapsed(true);
                      }}
                      className="w-full rounded border border-[#5a3d28] bg-[#1a100a] py-1 text-[11px] text-[#e7cf9f] hover:bg-[#2d1c12]"
                    >
                      偷丢纸团
                    </button>
                  )}
                  {p.isAI ? (
                    <button
                      type="button"
                      onClick={() => onSelectSeat(p.seatIndex)}
                      className="th-btn-secondary w-full rounded py-1.5 text-xs font-semibold"
                    >
                      坐此牌位
                    </button>
                  ) : isMine ? (
                    <div className="py-1 text-center text-xs font-semibold text-[#72cf97]">已入座</div>
                  ) : (
                    <div className="py-1 text-center text-xs text-[#9c8468]">已有牌友</div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* 观众与开局栏 */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#4c3422] pt-4">
          <div className="flex flex-wrap items-center gap-2 text-xs text-[#cbb38e]">
            <Users className="h-4 w-4 text-[#dfc070]" />
            <span>围观（{room.spectators.length}）</span>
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
              className="th-btn-secondary ml-1 inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs whitespace-nowrap"
            >
              <Eye className="h-3.5 w-3.5" />
              侧后观战
            </button>
          </div>

          {isHost ? (
            <button
              type="button"
              onClick={onStartMatch}
              className="th-btn-primary inline-flex items-center gap-2 rounded-lg px-6 py-2.5 text-sm font-bold whitespace-nowrap"
            >
              <Play className="h-4 w-4" />
              开始长沙麻将牌局
            </button>
          ) : (
            <div className="inline-flex items-center gap-1.5 text-xs text-[#dfc070]">
              <Sparkles className="h-4 w-4" />
              等待房主开启牌局...
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
