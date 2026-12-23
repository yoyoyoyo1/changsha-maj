import React, { useEffect, useMemo, useState } from 'react';
import { renderTileFaceCanvas } from '../engine/tileTextures';
import { calculateTingInfo, tileLabel } from '../shared/mahjongRules';
import { teahouseAudio } from '../engine/audio';
import type { ProjectedLabel } from '../engine/mahjongSceneController';
import type {
  SelfAction,
  ReactionAction,
  CameraPreset,
  FightEvent,
  FightMoveId,
  RoomStateSnapshot,
  TauntId,
  TileBackStyle,
  TileCode,
} from '../shared/types';
import {
  Camera,
  Volume2,
  VolumeX,
  Swords,
  Smile,
  Shield,
  Flame,
  EyeOff,
  Eye,
  Copy,
  Check,
  Pause,
  Sparkles,
  Hand,
} from 'lucide-react';

interface GameHudProps {
  room: RoomStateSnapshot;
  myUserId: string;
  labels: ProjectedLabel[];
  selectedHandKey: string | null;
  cameraPreset: CameraPreset;
  tileBackStyle: TileBackStyle;
  focusMode: boolean;
  muted: boolean;
  dialectBubblesEnabled: boolean;
  incomingFight: FightEvent | null;
  fightTarget: { type: 'seat' | 'spectator'; id: string; name: string } | null;
  onSetCameraPreset: (p: CameraPreset) => void;
  onSetTileBackStyle: (s: TileBackStyle) => void;
  onToggleFocusMode: () => void;
  onToggleMute: () => void;
  onToggleDialectBubbles: () => void;
  onOpenPause: () => void;
  onSelectHandKey: (key: string | null) => void;
  onDiscardTile: (tile: TileCode) => void;
  onSelfAction: (
    action: SelfAction,
    tile?: TileCode,
  ) => void;
  onReact: (action: ReactionAction, chiPair?: [TileCode, TileCode]) => void;
  onOpenFightTarget: (target: { type: 'seat' | 'spectator'; id: string; name: string } | null) => void;
  onTriggerFight: (move: FightMoveId, targetType: 'seat' | 'spectator', targetId: string) => void;
  onParryFight: (fightId: string, counterBrawl: boolean) => void;
  onTriggerTaunt: (tauntId: TauntId, bubbleText: string | null) => void;
  onSelectSpectatorSeat: (seat: number) => void;
}

const FIGHT_MOVES: { id: FightMoveId; label: string; desc: string }[] = [
  { id: 'table_punch', label: '贴脸重拳', desc: '沿红木框或下桌冲过去啪一巴掌！' },
  { id: 'throw_mouse', label: '丢大老鼠', desc: '抓只灰老鼠狠狠丢脸，吓到原地炸毛！' },
  { id: 'tea_splash', label: '推杯泼茶', desc: '推歪茶杯泼对方一身滚烫茶水！' },
  { id: 'dust_brawl', label: '烟尘球扭打', desc: '地板抱团滚成漫天卡通白烟球！' },
];

const TAUNT_ACTIONS: { id: TauntId; label: string; line: string }[] = [
  { id: 'tap_table', label: '莫墨迹咯！', line: '莫墨迹咯，搞快点打撒！' },
  { id: 'laugh_cover', label: '策不策得咯！', line: '哈哈，你这手牌策不策得咯！' },
  { id: 'scorn_paws', label: '霸得蛮哦！', line: '霸得蛮哦，看你胡不胡得到！' },
  { id: 'sip_tea', label: '恰口茶稳哒！', line: '莫急莫急，恰口茶这把稳哒！' },
];

const WIND_NAMES = ['东', '南', '西', '北'];

type CalloutTone = 'hu' | 'gang' | 'peng' | 'chi' | 'sixi' | 'pass';

const CALLOUT_STYLES: Record<
  CalloutTone,
  { bg: string; border: string; glow: string; text: string; sub: string }
> = {
  hu: {
    bg: 'bg-gradient-to-b from-[#e03226] via-[#b81b15] to-[#6e0d0a]',
    border: 'border-[#ffe082]',
    glow: 'shadow-[0_10px_28px_rgba(214,38,29,0.55),inset_0_1px_0_rgba(255,244,204,0.65)]',
    text: 'text-[#fff7dc]',
    sub: 'bg-[#4d0907]/85 text-[#ffe69c] border-[#ffd875]/60',
  },
  gang: {
    bg: 'bg-gradient-to-b from-[#b83b8c] via-[#892467] to-[#4f113b]',
    border: 'border-[#f5a8de]',
    glow: 'shadow-[0_10px_28px_rgba(168,50,121,0.55),inset_0_1px_0_rgba(255,220,245,0.6)]',
    text: 'text-[#fff4fc]',
    sub: 'bg-[#360b29]/85 text-[#ffd2f1] border-[#f5a8de]/55',
  },
  peng: {
    bg: 'bg-gradient-to-b from-[#238a67] via-[#17644b] to-[#0d3b2c]',
    border: 'border-[#92ebca]',
    glow: 'shadow-[0_10px_26px_rgba(27,118,88,0.52),inset_0_1px_0_rgba(210,255,238,0.55)]',
    text: 'text-[#f0fff9]',
    sub: 'bg-[#09291f]/85 text-[#b6f5de] border-[#8ce0c1]/55',
  },
  chi: {
    bg: 'bg-gradient-to-b from-[#cf8221] via-[#a36012] to-[#5e3407]',
    border: 'border-[#ffe294]',
    glow: 'shadow-[0_10px_26px_rgba(184,115,31,0.5),inset_0_1px_0_rgba(255,239,189,0.6)]',
    text: 'text-[#fff9e8]',
    sub: 'bg-[#3d2104]/85 text-[#ffe7a8] border-[#f2ca68]/55',
  },
  sixi: {
    bg: 'bg-gradient-to-b from-[#d99b26] via-[#a66d11] to-[#633d06]',
    border: 'border-[#ffea9c]',
    glow: 'shadow-[0_10px_26px_rgba(201,139,30,0.5),inset_0_1px_0_rgba(255,244,199,0.6)]',
    text: 'text-[#fff9e2]',
    sub: 'bg-[#3d2403]/85 text-[#ffeaa3] border-[#ffd875]/60',
  },
  pass: {
    bg: 'bg-gradient-to-b from-[#544c45] via-[#38322d] to-[#1f1c19]',
    border: 'border-[#c4b49d]',
    glow: 'shadow-[0_8px_22px_rgba(0,0,0,0.65),inset_0_1px_0_rgba(255,244,227,0.35)]',
    text: 'text-[#f2e8da]',
    sub: 'bg-[#1a1613]/85 text-[#d4c3ab] border-[#9c8c76]/50',
  },
};

/** 复用三维牌面原图，避免倒计时刷新时重复绘制。 */
function TilePreview({ tile }: { tile: TileCode }) {
  const ref = React.useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    ref.current?.getContext('2d')?.drawImage(renderTileFaceCanvas(tile), 0, 0, 160, 210);
  }, [tile]);
  return <canvas width={160} height={210} className="w-[clamp(44px,5vw,76px)] rounded-md shadow-lg" ref={ref} aria-label={tileLabel(tile)} />;
}

const CalloutActionRibbon: React.FC<{
  label: string;
  subLabel?: string;
  tone: CalloutTone;
  onClick: () => void;
  disabled?: boolean;
  ariaLabel?: string;
}> = ({ label, subLabel, tone, onClick, disabled, ariaLabel }) => {
  const s = CALLOUT_STYLES[tone];
  const isCompactPass = tone === 'pass';
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      aria-label={ariaLabel ?? (subLabel ? `${label} ${subLabel}` : label)}
      className="group relative flex flex-col items-center disabled:grayscale disabled:opacity-60 focus-visible:outline-amber-300"
    >
      <div
        className={`relative flex items-center justify-center border-2 ${s.bg} ${s.border} ${s.glow} -skew-x-[15deg] rounded-md px-5 transition-transform duration-150 group-hover:scale-105 group-active:scale-95 ${
          isCompactPass
            ? 'h-11 min-w-[108px] sm:h-[52px] sm:min-w-[126px]'
            : 'h-12 min-w-[120px] sm:h-[58px] sm:min-w-[144px]'
        }`}
      >
        {/* Subtle ceremonial lacquer inner highlight */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-2 top-1 h-[2px] rounded-full bg-white/30"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute left-2 top-1/2 h-2 w-2 -translate-y-1/2 rotate-45 border border-white/40 bg-white/15"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute right-2 top-1/2 h-2 w-2 -translate-y-1/2 rotate-45 border border-white/40 bg-white/15"
        />
        <span
          className={`skew-x-[15deg] font-display font-black tracking-[0.08em] drop-shadow-[0_3px_5px_rgba(0,0,0,0.92)] ${s.text} ${
            isCompactPass ? 'text-xl sm:text-[26px]' : 'text-2xl sm:text-[34px]'
          }`}
        >
          {label}
        </span>
      </div>
      {subLabel && (
        <span
          className={`-mt-2 z-10 rounded border px-2 py-0.5 text-[11px] font-bold shadow-md whitespace-nowrap ${s.sub}`}
        >
          {subLabel}
        </span>
      )}
    </button>
  );
};

export const GameHud: React.FC<GameHudProps> = ({
  room,
  labels,
  selectedHandKey,
  cameraPreset,
  tileBackStyle,
  focusMode,
  muted,
  dialectBubblesEnabled,
  incomingFight,
  fightTarget,
  onSetCameraPreset,
  onSetTileBackStyle,
  onToggleFocusMode,
  onToggleMute,
  onToggleDialectBubbles,
  onOpenPause,
  onSelectHandKey,
  onDiscardTile,
  onSelfAction,
  onReact,
  onOpenFightTarget,
  onTriggerFight,
  onParryFight,
  onTriggerTaunt,
  onSelectSpectatorSeat,
}) => {
  const [showDiscardPreview, setShowDiscardPreview] = useState(false);
  // 按出牌序号计时，后续摸牌、吃碰不会取消上一张牌的提示。
  const [discard, setDiscard] = useState<RoomStateSnapshot['lastDiscard']>(null);
  useEffect(() => {
    if (!showDiscardPreview || room.phase !== 'playing') setDiscard(null);
    else if (room.lastDiscard) setDiscard(room.lastDiscard);
  }, [room.lastDiscard?.id, room.phase, showDiscardPreview]);
  useEffect(() => {
    if (!discard) return;
    const timer = window.setTimeout(() => setDiscard(null), discard.dice ? 2600 : 1450);
    return () => clearTimeout(timer);
  }, [discard]);
  const [nowMs, setNowMs] = useState(Date.now());
  const [showTauntWheel, setShowTauntWheel] = useState(false);
  const [copiedRoom, setCopiedRoom] = useState(false);
  const [lastTickSec, setLastTickSec] = useState<number>(-1);

  // Smooth countdown timer tick at 4Hz
  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 250);
    return () => clearInterval(id);
  }, []);

  const remainingMs = Math.max(0, room.turnDeadline - nowMs);
  const remainingSec = Math.ceil(remainingMs / 1000);
  const progress = Math.min(1, remainingMs / Math.max(1000, room.turnDurationSec * 1000));
  const isUrgent = remainingSec <= 5 && remainingSec > 0 && room.phase === 'playing';

  // Audible countdown tick in final 5 seconds
  useEffect(() => {
    if (room.phase !== 'playing') return;
    if (remainingSec <= 5 && remainingSec > 0 && remainingSec !== lastTickSec) {
      setLastTickSec(remainingSec);
      teahouseAudio.playCountdownTick(remainingSec <= 3);
    } else if (remainingSec > 5 && lastTickSec !== -1) {
      setLastTickSec(-1);
    }
  }, [remainingSec, room.phase, lastTickSec]);

  const myPlayer = room.viewerRole === 'player' ? room.players[room.viewerSeat] : null;
  const isMyDiscardTurn =
    room.phase === 'playing' &&
    room.turnPhase === 'discard' &&
    room.viewerRole === 'player' &&
    room.currentTurnSeat === room.viewerSeat;

  // Compute live Ting-Pai analysis (either on current 13-tile hand OR simulating discarding selected tile!)
  const tingList = useMemo(() => {
    if (!myPlayer?.hand || myPlayer.gangRevealTiles?.length) return [];
    const visible: TileCode[] = [];
    for (const p of room.players) {
      visible.push(...p.discards, ...(p.gangRevealTiles ?? []));
      for (const m of p.melds) {
        visible.push(...m.tiles);
      }
    }
    const baseHand = [...myPlayer.hand];
    const fullHand = myPlayer.drawnTile !== null ? [...baseHand, myPlayer.drawnTile] : baseHand;
    if (fullHand.length % 3 === 2) {
      // 3n+2 hand (after draw OR right after Peng/Chi): simulate discarding the selected tile!
      if (selectedHandKey) {
        let dropIdx = -1;
        if (selectedHandKey === 'drawn' && myPlayer.drawnTile !== null) {
          dropIdx = fullHand.length - 1;
        } else if (selectedHandKey.startsWith('h:')) {
          dropIdx = Number(selectedHandKey.slice(2));
        }
        if (dropIdx >= 0 && dropIdx < fullHand.length) {
          const nextHand = fullHand.slice();
          visible.push(...nextHand.splice(dropIdx, 1));
          return calculateTingInfo(nextHand, myPlayer.melds, visible, room.settings.kamoMode);
        }
      }
      return [];
    }
    return calculateTingInfo(fullHand, myPlayer.melds, visible, room.settings.kamoMode);
  }, [myPlayer, room.players, room.settings.kamoMode, selectedHandKey]);

  const isAllJiangJiangTing =
    tingList.length > 0 && tingList.every((t) => t.fanNames.includes('将将胡'));
  const totalTingRemaining = tingList.reduce((sum, t) => sum + t.remaining, 0);

  const handleCopyInvite = () => {
    const url = `${window.location.origin}${window.location.pathname}?room=${room.roomCode}`;
    navigator.clipboard?.writeText(url).catch(() => {});
    setCopiedRoom(true);
    setTimeout(() => setCopiedRoom(false), 1600);
  };

  // Seated players strip: in player mode show the 3 opponents; in spectator mode show all 4 seats so spectator can pick who to sit behind or slap!
  const sidePanelSeats =
    room.viewerRole === 'spectator'
      ? [0, 1, 2, 3].map((serverIdx) => ({ offset: serverIdx, player: room.players[serverIdx] }))
      : [1, 2, 3].map((offset) => {
          const serverIdx = (room.viewerSeat + offset) % 4;
          return { offset, player: room.players[serverIdx] };
        });

  const watchedPlayer = room.players[room.viewerSeat] ?? room.players[0];

  const cameraButtons: { id: CameraPreset; label: string }[] =
    room.viewerRole === 'spectator'
      ? [
          { id: 'spectator_follow', label: '侧后观战' },
          { id: 'spectator_overview', label: '茶馆全景' },
          { id: 'panoramic', label: '四猫全景' },
          { id: 'topdown', label: '俯视牌面' },
        ]
      : [
          { id: 'classic', label: '经典' },
          { id: 'panoramic', label: '全景' },
          { id: 'topdown', label: '俯视' },
          { id: 'closeup', label: '特写' },
        ];

  const backButtons: { id: TileBackStyle; label: string; dot: string }[] = [
    { id: 'jade', label: '翡翠', dot: '#2e805e' },
    { id: 'amber', label: '琥珀', dot: '#c88b32' },
    { id: 'azure', label: '霁蓝', dot: '#316296' },
  ];

  const circumference = 2 * Math.PI * 22;

  return (
    <div className="pointer-events-none fixed inset-0 z-20 flex flex-col justify-between">
      {discard && room.phase === 'playing' && (
        <div key={discard.id} role="status" className="pointer-events-none absolute left-[32%] top-[12%] z-30 flex -translate-x-1/2 items-center gap-2 rounded-xl border border-[#edc16e]/75 bg-[#211209]/95 p-2 pl-4 shadow-xl">
          <div className="pr-1 text-sm font-bold text-[#ffe2a6]">
            {room.players[discard.seat].catConfig.name}
            <div className="text-[#fff6de]">{discard.dice ? `开骰 ${discard.dice.join('+')} · 弃${discard.tiles.length}张` : `打出 ${tileLabel(discard.tile)}`}</div>
          </div>
          {discard.tiles.map((tile, i) => <TilePreview tile={tile} key={i} />)}
        </div>
      )}
      {/* ==================== TOP SLIM BAR ==================== */}
      <div className="pointer-events-auto flex flex-wrap items-center justify-between gap-2 border-b border-[#c9a25c]/25 bg-[#180f0a]/90 px-3 py-1.5 text-xs">
        {/* Left: Match info & KaMo Mode indicator */}
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="font-display text-sm font-bold text-[#f7e7c8] whitespace-nowrap">
            岳麓茶馆
          </span>
          <span className="text-[#856b50]" aria-hidden="true">·</span>
          <span className="tabular-nums text-[#dfd0b8] whitespace-nowrap">
            第 {Math.max(1, room.roundNumber)} / {room.settings.totalRounds ?? 4} 局 · 余牌{' '}
            <strong className="text-[#ffd875]">{room.wallRemaining}</strong>
          </span>
          <span className="text-[#856b50]" aria-hidden="true">·</span>
          <span
            className={`font-bold whitespace-nowrap ${
              room.settings.kamoMode ? 'text-[#ff9c78]' : 'text-[#89cf9e]'
            }`}
          >
            {room.settings.kamoMode ? '卡摸模式（小胡仅自摸）' : '常规模式（可抓炮）'}
          </span>
          <span className="text-[#856b50]" aria-hidden="true">·</span>
          <span className="tabular-nums text-[#cbb38e] whitespace-nowrap">
            扎 {room.settings.birdCount} 鸟
          </span>
          {!room.isSinglePlayer && !room.isWatchAIOnly && (
            <button
              type="button"
              onClick={handleCopyInvite}
              className="inline-flex items-center gap-1 rounded border border-[#c9a25c]/45 bg-[#2d1c11] px-2 py-0.5 font-mono text-[11px] text-[#fbe09e] hover:bg-[#3f2718] whitespace-nowrap"
            >
              {copiedRoom ? <Check className="h-3 w-3 text-[#79c496]" /> : <Copy className="h-3 w-3" />}
              房号 {room.roomCode}
            </button>
          )}
        </div>

        {/* Right: Camera, Tile Back, Focus Mode, Audio, Pause */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="flex items-center gap-0.5 rounded bg-[#261810] p-0.5">
            <Camera className="mx-1 h-3.5 w-3.5 text-[#c9a25c]" />
            {cameraButtons.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onSetCameraPreset(c.id)}
                className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors whitespace-nowrap ${
                  cameraPreset === c.id
                    ? 'bg-[#c99b44] text-[#1a1008]'
                    : 'text-[#cbb38e] hover:text-white'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>

          <div className="hidden items-center gap-0.5 rounded bg-[#261810] p-0.5 sm:flex">
            {backButtons.map((b) => (
              <button
                key={b.id}
                type="button"
                onClick={() => onSetTileBackStyle(b.id)}
                className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium whitespace-nowrap ${
                  tileBackStyle === b.id
                    ? 'bg-[#3e281a] text-[#fff2dc]'
                    : 'text-[#a89072] hover:text-[#f5ead6]'
                }`}
              >
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: b.dot }} />
                {b.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onToggleFocusMode}
            title="专注模式：屏蔽对方打架时的格挡弹窗"
            className={`inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium whitespace-nowrap ${
              focusMode ? 'bg-[#385241] text-[#e0ffeb]' : 'bg-[#261810] text-[#cbb38e] hover:text-white'
            }`}
          >
            {focusMode ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            专注
          </button>

          <button
            type="button"
            onClick={onToggleMute}
            aria-label={muted ? '开启音效' : '静音'}
            className="rounded bg-[#261810] p-1 text-[#dfd0b8] hover:bg-[#3a2518]"
          >
            {muted ? <VolumeX className="h-4 w-4 text-[#e0746c]" /> : <Volume2 className="h-4 w-4" />}
          </button>

          <button
            type="button"
            onClick={onOpenPause}
            aria-label="暂停或退出菜单"
            className="inline-flex items-center gap-1 rounded bg-[#3b2416] px-2.5 py-1 text-[11px] font-semibold text-[#f5e3c2] hover:bg-[#52321f] whitespace-nowrap"
          >
            <Pause className="h-3.5 w-3.5" />
            菜单
          </button>
        </div>
      </div>

      {/* ==================== 3D PROJECTED CAT NAME TAGS & SPEECH BUBBLES ==================== */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        {labels.map(
          (lb) =>
            lb.visible && (
              <div
                key={lb.key}
                style={{
                  transform: `translate3d(${Math.round(lb.x)}px, ${Math.round(lb.y)}px, 0) translate(-50%, -100%)`,
                }}
                className="absolute left-0 top-0 flex flex-col items-center gap-1"
              >
                {lb.bubbleText && dialectBubblesEnabled && (
                  <div className="max-w-[200px] rounded-lg border border-[#d6ad58]/70 bg-[#fff7e6] px-2.5 py-1 text-center text-xs font-bold text-[#2b180e] shadow-lg">
                    {lb.bubbleText}
                  </div>
                )}
                <div
                  className={`flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-bold shadow ${
                    lb.isSpectator
                      ? 'border-[#7ec4a8]/60 bg-[#162820]/90 text-[#c9f5e1]'
                      : lb.isTurn
                        ? 'border-[#ffd875] bg-[#5c1e18]/92 text-[#fff3d6]'
                        : 'border-[#c9a25c]/45 bg-[#1b110b]/88 text-[#f2e2c6]'
                  }`}
                >
                  <span className="whitespace-nowrap">{lb.name}</span>
                  {!lb.isSpectator &&
                    lb.seatIndex !== undefined &&
                    (room.viewerRole === 'spectator' || lb.seatIndex !== room.viewerSeat) && (
                      <button
                        type="button"
                        onClick={() =>
                          onOpenFightTarget({
                            type: 'seat',
                            id: String(lb.seatIndex),
                            name: lb.name,
                          })
                        }
                        aria-label={`与 ${lb.name} 打架互动`}
                        className="pointer-events-auto rounded bg-[#a82c24] px-1 py-0.5 text-[10px] text-[#fff4de] hover:bg-[#cc382f]"
                      >
                        揍TA
                      </button>
                    )}
                </div>
              </div>
            ),
        )}
      </div>

      {/* ==================== PERIMETER OPPONENT COMPACT CLUSTERS + CIRCULAR TIMER ==================== */}
      <div className="pointer-events-none relative flex-1">
        {/* Top-Right Circular Countdown Dial */}
        {room.phase === 'playing' && (
          <div className="absolute right-4 top-3 flex items-center gap-2 rounded-lg border border-[#c9a25c]/35 bg-[#180f0a]/90 px-3 py-1.5">
            <div className="relative h-12 w-12">
              <svg viewBox="0 0 52 52" className="h-full w-full -rotate-90">
                <circle
                  cx="26"
                  cy="26"
                  r="22"
                  fill="none"
                  stroke="rgba(255,255,255,0.12)"
                  strokeWidth="4"
                />
                <circle
                  cx="26"
                  cy="26"
                  r="22"
                  fill="none"
                  stroke={isUrgent ? '#ef4444' : '#e0b85e'}
                  strokeWidth="4"
                  strokeDasharray={circumference}
                  strokeDashoffset={circumference * (1 - progress)}
                  strokeLinecap="round"
                />
              </svg>
              <span
                className={`absolute inset-0 flex items-center justify-center font-mono text-base font-bold tabular-nums ${
                  isUrgent ? 'text-[#ff6b6b]' : 'text-[#ffe4a3]'
                }`}
              >
                {remainingSec}
              </span>
            </div>
            <div className="text-xs">
              <div className="font-bold text-[#f7ead3]">
                {room.turnPhase === 'react'
                  ? '等待响应'
                  : `${room.players[room.currentTurnSeat]?.catConfig.name}`}
              </div>
              <div className="text-[11px] text-[#b89f7d]">
                {room.turnPhase === 'react' ? '吃/碰/杠/胡' : room.turnPhase === 'haidi' ? '是否摸海底' : '思考出牌中'}
              </div>
            </div>
          </div>
        )}

        {/* Compact Opponent / 4-Seat Score Strip (Top-Left, unobtrusive) */}
        <div className="pointer-events-auto absolute left-3 top-3 flex flex-col gap-1.5">
          {sidePanelSeats.map(({ player }) => {
            const isWatchedBySpectator =
              room.viewerRole === 'spectator' && room.viewerSeat === player.seatIndex;
            return (
              <div
                key={player.seatIndex}
                className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1 text-xs ${
                  isWatchedBySpectator
                    ? 'border-[#7ec4a8] bg-[#163026]/94'
                    : room.currentTurnSeat === player.seatIndex && room.phase === 'playing'
                      ? 'border-[#ffd875] bg-[#3b1c14]/92'
                      : 'border-[#5a3f28]/60 bg-[#180f0a]/88'
                }`}
              >
                <div className="flex items-center gap-1.5">
                  <span className="font-display font-bold text-[#d8b05c]">
                    {WIND_NAMES[player.seatIndex]}
                  </span>
                  <span className="max-w-[84px] truncate font-semibold text-[#f8ebd4]">
                    {player.catConfig.name}
                  </span>
                  {player.isKaiShaiLocked && <span className="text-amber-300">锁听</span>}
                  <span className="font-mono text-[11px] text-[#e0c48d] tabular-nums">
                    {player.score}分
                  </span>
                </div>
                <div className="flex items-center gap-1">
                  {room.viewerRole === 'spectator' && (
                    <button
                      type="button"
                      onClick={() => onSelectSpectatorSeat(player.seatIndex)}
                      aria-label={`坐到 ${player.catConfig.name} 侧后观战`}
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold whitespace-nowrap ${
                        isWatchedBySpectator
                          ? 'bg-[#2c7a5b] text-[#eafff4]'
                          : 'bg-[#26382f] text-[#a9dec8] hover:bg-[#334f41]'
                      }`}
                    >
                      {isWatchedBySpectator ? '观战中' : '坐TA后'}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() =>
                      onOpenFightTarget({
                        type: 'seat',
                        id: String(player.seatIndex),
                        name: player.catConfig.name,
                      })
                    }
                    aria-label={`向 ${player.catConfig.name} 发起互动`}
                    className="inline-flex items-center gap-1 rounded bg-[#7c241d] px-1.5 py-0.5 text-[10px] font-semibold text-[#ffe9c4] hover:bg-[#9c2e25]"
                  >
                    <Swords className="h-3 w-3" />
                    互动
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {/* Last Action Callout Banner (起手胡 / 吃 / 碰 / 杠) */}
        {room.lastAnim?.label && room.lastAnim.type !== 'discard' && !tingList.length && nowMs - room.lastAnim.timestamp < 1900 && (
          <div className="absolute left-1/2 top-5 -translate-x-1/2 rounded-lg border border-[#f0c766] bg-[#7c1f19]/95 px-5 py-1.5 font-display text-lg font-black tracking-wider text-[#fff2cf] shadow-xl">
            {room.players[room.lastAnim.seat]?.catConfig.name} · {room.lastAnim.label}
          </div>
        )}

        {/* INCOMING FIGHT PARRY / COUNTER PROMPT */}
        {incomingFight && incomingFight.outcome === 'pending' && !focusMode && (
          <div className="pointer-events-auto absolute left-1/2 top-1/3 z-30 -translate-x-1/2 rounded-xl border-2 border-[#ffd466] bg-[#2a110e]/95 px-5 py-3.5 text-center shadow-2xl">
            <div className="mb-2 text-sm font-bold text-[#ffe59e]">
              有猫猫正冲过来揍你！快反击！
            </div>
            <div className="flex items-center justify-center gap-2.5">
              <button
                type="button"
                onClick={() => onParryFight(incomingFight.id, false)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#29729e] px-4 py-2 text-xs font-bold text-white hover:bg-[#358bc0]"
              >
                <Shield className="h-4 w-4" />
                双爪格挡！
              </button>
              <button
                type="button"
                onClick={() => onParryFight(incomingFight.id, true)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#b82d24] px-4 py-2 text-xs font-bold text-white hover:bg-[#d6382d]"
              >
                <Flame className="h-4 w-4" />
                抱团滚烟尘球！
              </button>
            </div>
          </div>
        )}

        {/* FIGHT MOVE WHEEL POPUP */}
        {fightTarget && (
          <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-80 -translate-x-1/2 -translate-y-1/2 rounded-xl border border-[#e0b85e]/70 bg-[#1e120b]/96 p-4 shadow-2xl">
            <div className="mb-2.5 flex items-center justify-between border-b border-[#4c3422] pb-2">
              <div className="flex items-center gap-1.5 text-sm font-bold text-[#ffe3a3]">
                <Swords className="h-4 w-4 text-[#e06a52]" />
                猫猫打架轮盘 → {fightTarget.name}
              </div>
              <button
                type="button"
                onClick={() => onOpenFightTarget(null)}
                className="text-xs text-[#bfa786] hover:text-white"
              >
                关闭
              </button>
            </div>
            <div className="space-y-1.5">
              {FIGHT_MOVES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => {
                    onTriggerFight(m.id, fightTarget.type, fightTarget.id);
                    onOpenFightTarget(null);
                  }}
                  className="flex w-full items-center justify-between rounded-lg border border-[#4a3221] bg-[#2a1a10] px-3 py-2 text-left transition-colors hover:border-[#e0b85e] hover:bg-[#3e2517]"
                >
                  <div>
                    <div className="text-xs font-bold text-[#fff1d6]">{m.label}</div>
                    <div className="text-[11px] text-[#baa281]">{m.desc}</div>
                  </div>
                  <Flame className="h-4 w-4 shrink-0 text-[#e88a45]" />
                </button>
              ))}
            </div>
            <div className="mt-2 text-center text-[10px] text-[#9b8468]">
              铁律守护：沿红木桌沿或茶馆地板绕行，绝不碰歪桌面麻将牌
            </div>
          </div>
        )}

        {/* TAUNT & CHANGSHA DIALECT POPUP (FIXED 4 AUTHENTIC LINES) */}
        {showTauntWheel && (
          <div className="pointer-events-auto absolute bottom-20 right-4 z-30 w-80 rounded-xl border border-[#d6ad58]/65 bg-[#1e120b]/96 p-3.5 shadow-2xl">
            <div className="mb-2 flex items-center justify-between border-b border-[#4c3422] pb-2">
              <span className="text-xs font-bold text-[#ffe3a3]">长沙话嘲讽</span>
              <div className="flex items-center gap-2">
                <label className="inline-flex cursor-pointer items-center gap-1 text-[11px] text-[#cbb38e]">
                  <input
                    type="checkbox"
                    checked={dialectBubblesEnabled}
                    onChange={onToggleDialectBubbles}
                    className="accent-[#d9a648]"
                  />
                  长沙话语音与气泡
                </label>
                <button
                  type="button"
                  onClick={() => setShowTauntWheel(false)}
                  className="text-xs text-[#bfa786] hover:text-white"
                >
                  关闭
                </button>
              </div>
            </div>
            <div className="mb-3 flex items-center justify-between text-[11px] text-[#cbb38e]">
              <label className="inline-flex items-center gap-1">
                <input type="checkbox" checked={showDiscardPreview} className="accent-[#d9a648]"
                  onChange={e => setShowDiscardPreview(e.target.checked)} />
                出牌大图提示
              </label>
              <label className="inline-flex items-center gap-2">
                音量
                <input type="range" min={0} max={1} step={0.05} defaultValue={teahouseAudio.getVolume()}
                  aria-label="游戏音量" className="w-20 accent-[#d9a648]" onChange={e => teahouseAudio.setVolume(Number(e.target.value))} />
              </label>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {TAUNT_ACTIONS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => {
                    onTriggerTaunt(t.id, dialectBubblesEnabled ? t.line : null);
                    setShowTauntWheel(false);
                  }}
                  className="rounded-lg border border-[#442e1e] bg-[#291910] p-2.5 text-left transition-colors hover:border-[#e0b85e] hover:bg-[#3d2517]"
                >
                  <div className="text-xs font-bold text-[#fff1d6]">{t.label}</div>
                  <div className="mt-0.5 text-[10px] leading-snug text-[#b59c7c]">{t.line}</div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* ==================== TOP-CENTER TING-PAI HINT STRIP (ABOVE NORTH WALL, ZERO TILE OVERLAP) ==================== */}
      {room.viewerRole === 'player' && room.phase === 'playing' && tingList.length > 0 && (
        <div className="pointer-events-none fixed inset-x-4 top-12 z-20 flex justify-center">
          <div className="pointer-events-auto flex max-w-3xl flex-wrap items-center justify-center gap-1.5 rounded-lg border border-[#e0b85e]/70 bg-[#1a1009]/92 px-3.5 py-1 text-xs shadow-2xl">
            <span className="inline-flex items-center gap-1 font-bold text-[#ffd875]">
              <Sparkles className="h-3.5 w-3.5" />
              {isAllJiangJiangTing ? '将将胡听牌（任意2/5/8皆可胡）' : '听牌提示：'}
            </span>
            {isAllJiangJiangTing && (
              <span className="rounded bg-[#214533] px-1.5 py-0.5 text-[11px] font-bold text-[#9be8b8] tabular-nums">
                大胡可抓炮 · 共余{totalTingRemaining}张
              </span>
            )}
            {tingList.map((t) => (
              <div
                key={t.tile}
                className="flex items-center gap-1.5 rounded border border-[#5e422a] bg-[#2a1a10] px-2 py-0.5"
              >
                <strong className="text-[#fff3dc]">{tileLabel(t.tile)}</strong>
                <span className="text-[11px] text-[#cbb38e] tabular-nums">余{t.remaining}张</span>
                {!isAllJiangJiangTing && t.isDaHu && t.fanNames[0] && (
                  <span className="text-[10px] font-bold text-[#ffd875]">{t.fanNames[0]}</span>
                )}
                {!isAllJiangJiangTing && room.settings.kamoMode && (
                  <span
                    className={`text-[10px] font-bold ${
                      t.modeTag === 'dahu_can_catch' ? 'text-[#89cf9e]' : 'text-[#ff9c78]'
                    }`}
                  >
                    {t.modeTag === 'dahu_can_catch' ? '大胡可抓炮' : '仅自摸'}
                  </span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ==================== BOTTOM-CENTER HU / CHI / PENG / GANG DOCK (STRICTLY BELOW 3D TABLE RAIL, NEVER COVERS TILES!) ==================== */}
      {room.viewerRole === 'player' && room.phase === 'playing' && (
        <div className="pointer-events-none fixed inset-x-2 bottom-14 md:inset-x-[156px] md:bottom-2.5 z-30 flex flex-col items-center gap-1.5">
          {/* 显示开骰实际亮出的牌。 */}
          {isMyDiscardTurn && myPlayer?.gangRevealTiles && myPlayer.gangRevealTiles.length > 0 && (
            <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-2.5 rounded-xl border-2 border-[#f5c25b] bg-[#2a120a]/96 px-3.5 py-1.5 text-center shadow-2xl">
              <div className="flex items-center gap-1.5 text-xs font-bold text-[#ffe5a3]">
                <span>
                  开骰 {room.dice[0]}+{room.dice[1]} · 亮{' '}
                  {myPlayer.gangRevealTiles.length} 张
                </span>
                <span className="rounded bg-[#5e1d16] px-1.5 py-0.5 text-[10px] text-[#ffd6c9]">
                  过胡后锁听
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                {myPlayer.gangRevealTiles.map((tile, idx) => {
                  const isWinTile =
                    room.mySelfActions?.canHu && room.mySelfActions.gangHuTile === tile;
                  return (
                    <div
                      key={`${tile}_${idx}`}
                      className={`flex items-center gap-1 rounded border px-2 py-0.5 text-xs font-black shadow ${
                        isWinTile
                          ? 'border-[#ffe484] bg-[#a81d18] text-[#fff8dc]'
                          : 'border-[#c9a25c]/60 bg-[#f0e6d2] text-[#23170e]'
                      }`}
                    >
                      <span>{tileLabel(tile)}</span>
                      {isWinTile && (
                        <span className="rounded bg-[#ffd86b] px-1 text-[10px] font-black text-[#470b08]">
                          胡
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* 海底和开骰锁定只允许摸切。 */}
          {isMyDiscardTurn &&
            (!myPlayer?.gangRevealTiles || myPlayer.gangRevealTiles.length === 0) &&
            myPlayer?.mustDiscardDrawnTile &&
            myPlayer.drawnTile !== null && (
              <div className="pointer-events-auto rounded-lg border border-[#f5b951] bg-[#361c0c]/95 px-3.5 py-1 text-xs font-bold text-[#ffe5a3] shadow-xl">
                {room.wallRemaining === 0 ? '海底' : '开骰锁定'} · {room.mySelfActions?.canHu ? '过胡后' : ''}自动打出「
                {tileLabel(myPlayer.drawnTile)}」
              </div>
            )}

          {/* LARGE SLANTED CALLIGRAPHY ACTION RIBBONS (胡 / 吃 / 碰 / 杠 / 跳过 + 倒计时) */}
          <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-4 sm:gap-5">
            {room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat && <>
              <CalloutActionRibbon label="摸海底" tone="gang" onClick={() => onSelfAction('haidi')} />
              <CalloutActionRibbon label="过" subLabel="不摸" tone="pass" onClick={() => onSelfAction('pass')} />
            </>}
            {isMyDiscardTurn && room.mySelfActions && (
              <>
                {room.mySelfActions.canHu && (
                  <CalloutActionRibbon
                    label="胡"
                    subLabel={room.mySelfActions.huFans?.join('·')}
                    tone="hu"
                    onClick={() => onSelfAction('hu')}
                  />
                )}
                {room.mySelfActions.canHu && (
                  <CalloutActionRibbon label="过" subLabel="不胡" tone="pass" onClick={() => onSelfAction('pass')} />
                )}
                {[...room.mySelfActions.anGangTiles, ...room.mySelfActions.buGangTiles].map(tile => {
                  const concealed = room.mySelfActions!.anGangTiles.includes(tile);
                  const enabled = room.mySelfActions!.kaiShaiTiles.includes(tile);
                  return <React.Fragment key={tile}>
                    <CalloutActionRibbon label="补张" tone="gang" subLabel={tileLabel(tile) + ' · 补一张'}
                      onClick={() => onSelfAction(concealed ? 'an_gang' : 'bu_gang', tile)} />
                    <CalloutActionRibbon label="开骰" tone="gang" disabled={!enabled}
                      subLabel={tileLabel(tile) + (enabled ? ' · 锁听' : ' · 需听牌')}
                      onClick={() => onSelfAction('kai_shai', tile)} />
                  </React.Fragment>;
                })}
                {room.mySelfActions.canMidwaySiXi && (
                  <CalloutActionRibbon
                    label="四喜"
                    subLabel="中途四喜 +6"
                    tone="sixi"
                    onClick={() => onSelfAction('midway_sixi')}
                  />
                )}
              </>
            )}

            {/* Reaction actions on opponent discard (strictly below 3D table rail, zero overlap with tiles!) */}
            {room.myReaction && (
              <div className="flex flex-wrap items-center justify-center gap-3 sm:gap-4">
                <div className="rounded-lg border border-[#e0b85e]/70 bg-[#1a1009]/92 px-3 py-1.5 text-xs font-bold text-[#f3dcb0] shadow-lg whitespace-nowrap">
                  响应：<span className="text-sm text-[#ffd875]">{tileLabel(room.myReaction.discardedTile)}</span>
                </div>
                {room.myReaction.canHu && (
                  <CalloutActionRibbon
                    label="胡"
                    subLabel={room.myReaction.huFans?.join('·')}
                    tone="hu"
                    onClick={() => onReact('hu')}
                  />
                )}
                {room.myReaction.canGang && (
                  <CalloutActionRibbon
                    label="补张"
                    subLabel={`明杠 ${tileLabel(room.myReaction.discardedTile)}`}
                    tone="gang"
                    onClick={() => onReact('gang')}
                  />
                )}
                {room.myReaction.canGang && (
                  <CalloutActionRibbon label="开骰" tone="gang" disabled={!room.myReaction.canKaiShai}
                    subLabel={room.myReaction.canKaiShai ? '明杠 · 锁听' : '需听牌'} onClick={() => onReact('kai_shai')} />
                )}
                {room.myReaction.canPeng && (
                  <CalloutActionRibbon
                    label="碰"
                    subLabel={tileLabel(room.myReaction.discardedTile)}
                    tone="peng"
                    onClick={() => onReact('peng')}
                  />
                )}
                {room.myReaction.chiOptions.map((pair, idx) => (
                  <CalloutActionRibbon
                    key={idx}
                    label="吃"
                    subLabel={`${tileLabel(pair[0])}·${tileLabel(pair[1])}`}
                    tone="chi"
                    onClick={() => onReact('chi', pair)}
                  />
                ))}
                <CalloutActionRibbon
                  label="过"
                  tone="pass"
                  onClick={() => onReact('pass')}
                />
                {/* Bold golden numeric reaction countdown right next to 跳过 */}
                <span
                  aria-label={`剩余 ${remainingSec} 秒`}
                  className={`font-display text-3xl sm:text-4xl font-black italic tabular-nums drop-shadow-[0_4px_10px_rgba(0,0,0,0.95)] ${
                    isUrgent ? 'text-[#ff6b57]' : 'text-[#ffb938]'
                  }`}
                >
                  {remainingSec}
                </span>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ==================== BOTTOM MINIMAL PLAYER CORNERS OR FIXED SPECTATOR DOCK (NO 2D MINI TILES!) ==================== */}
      <div className="pointer-events-none flex w-full items-end justify-between gap-2 px-3 pb-2.5">
        {room.viewerRole === 'player' && myPlayer && room.phase === 'playing' && (
          <>
            {/* Bottom-Left Compact Self Identity Badge (never covers 3D hand tiles!) */}
            <div className="pointer-events-auto flex items-center gap-2.5 rounded-lg border border-[#c9a25c]/45 bg-[#180f0a]/90 px-3 py-1.5 shadow-xl">
              <span className="flex h-7 w-7 items-center justify-center rounded bg-[#8a241d] font-display text-sm font-black text-[#ffe6a6]">
                {WIND_NAMES[myPlayer.seatIndex]}
              </span>
              <div className="leading-tight">
                <div className="font-display text-xs font-bold text-[#ffd875]">{myPlayer.catConfig.name}</div>
                <div className="font-mono text-[11px] text-[#cbb38e] tabular-nums">{myPlayer.score} 分{myPlayer.isKaiShaiLocked ? ' · 锁听' : ''}</div>
              </div>
            </div>

            {/* Bottom-Right Quick Discard & Taunt Actions */}
            <div className="pointer-events-auto flex items-center gap-2">
              {isMyDiscardTurn && !room.mySelfActions?.canHu && !myPlayer.mustDiscardDrawnTile &&
                selectedHandKey &&
                myPlayer.hand && (
                  <button
                    type="button"
                    onClick={() => {
                      let code: TileCode | null = null;
                      if (selectedHandKey === 'drawn') code = myPlayer.drawnTile;
                      else if (selectedHandKey.startsWith('h:')) {
                        code = myPlayer.hand![Number(selectedHandKey.slice(2))] ?? null;
                      }
                      if (code !== null) {
                        onSelectHandKey(null);
                        onDiscardTile(code);
                      }
                    }}
                    className="rounded-lg border border-[#ffd875]/75 bg-[#b82820] px-4 py-2 text-xs font-bold text-[#fff7e0] shadow-xl hover:bg-[#d4332a] whitespace-nowrap"
                  >
                    打出选中牌
                  </button>
                )}
              <button
                type="button"
                onClick={() => setShowTauntWheel((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#c9a25c]/55 bg-[#26170e]/92 px-3.5 py-2 text-xs font-semibold text-[#f8e1a9] shadow-xl hover:bg-[#3d2517] whitespace-nowrap"
              >
                <Smile className="h-4 w-4" />
                嘲讽
              </button>
            </div>
          </>
        )}

        {/* FIXED-SEAT SPECTATOR ACTION DOCK (Side-rear seat switcher + working run-out attacks, NO 2D tiles) */}
        {room.viewerRole === 'spectator' && (
          <div className="pointer-events-auto mx-auto flex flex-wrap items-center justify-center gap-2 rounded-xl border border-[#7ec4a8]/45 bg-[#121d17]/92 px-3.5 py-2 shadow-2xl">
            {/* Current watched seat status */}
            <span className="text-xs font-bold text-[#9de3c6] whitespace-nowrap">
              侧后观战 · {WIND_NAMES[room.viewerSeat]}位「{watchedPlayer?.catConfig.name}」
              <span className="ml-1 font-normal text-[#c5dfd2]">
                {watchedPlayer?.hand !== null ? '（仅看此家手牌）' : '（防透视已隐藏手牌）'}
              </span>
            </span>

            {/* 4 Fixed Side-Rear Seat Switchers */}
            <div className="flex items-center gap-1 rounded-lg bg-[#0d1511] p-0.5">
              {room.players.map((p) => {
                const active = room.viewerSeat === p.seatIndex;
                return (
                  <button
                    key={p.seatIndex}
                    type="button"
                    onClick={() => onSelectSpectatorSeat(p.seatIndex)}
                    className={`rounded px-2 py-1 text-xs font-bold transition-colors whitespace-nowrap ${
                      active
                        ? 'bg-[#2e8562] text-[#f0fff7]'
                        : 'text-[#a3c9b7] hover:bg-[#1e3328] hover:text-white'
                    }`}
                  >
                    坐{WIND_NAMES[p.seatIndex]}
                  </button>
                );
              })}
            </div>

            {/* 4 Fixed Working Run-Out Interactions (贴脸重拳 / 丢大老鼠 / 推杯泼茶 / 烟尘球) */}
            <button
              type="button"
              onClick={() => onTriggerFight('table_punch', 'seat', String(room.viewerSeat))}
              className="inline-flex items-center gap-1 rounded-lg bg-[#963620] px-2.5 py-1.5 text-xs font-bold text-[#fff1dc] hover:bg-[#b54228] whitespace-nowrap"
            >
              <Hand className="h-3.5 w-3.5" />
              贴脸重拳
            </button>
            <button
              type="button"
              onClick={() => onTriggerFight('throw_mouse', 'seat', String(room.viewerSeat))}
              className="rounded-lg bg-[#734d1d] px-2.5 py-1.5 text-xs font-bold text-[#fff2d4] hover:bg-[#8f6025] whitespace-nowrap"
            >
              丢大老鼠
            </button>
            <button
              type="button"
              onClick={() => onTriggerFight('tea_splash', 'seat', String(room.viewerSeat))}
              className="rounded-lg bg-[#24597a] px-2.5 py-1.5 text-xs font-bold text-[#e6f6ff] hover:bg-[#2f719c] whitespace-nowrap"
            >
              推杯泼茶
            </button>
            <button
              type="button"
              onClick={() => onTriggerFight('dust_brawl', 'seat', String(room.viewerSeat))}
              className="rounded-lg bg-[#782f57] px-2.5 py-1.5 text-xs font-bold text-[#ffe8f4] hover:bg-[#943b6c] whitespace-nowrap"
            >
              烟尘球
            </button>
            <button
              type="button"
              onClick={() => setShowTauntWheel((v) => !v)}
              className="inline-flex items-center gap-1 rounded-lg border border-[#c9a25c]/50 bg-[#2d1c11] px-2.5 py-1.5 text-xs font-semibold text-[#f8e1a9] hover:bg-[#422919] whitespace-nowrap"
            >
              <Smile className="h-3.5 w-3.5" />
              长沙话
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
