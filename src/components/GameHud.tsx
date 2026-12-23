import React, { useEffect, useMemo, useState } from 'react';
import { calculateTingInfo, sortTiles, tileLabel } from '../shared/mahjongRules';
import { teahouseAudio } from '../engine/audio';
import { CatAvatar } from './CatAvatar';
import { MahjongTile } from './MahjongTile';
import type { ProjectedLabel } from '../engine/mahjongSceneController';
import type {
  SelfAction,
  ReactionAction,
  CameraPreset,
  ClientPlayerView,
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
  Sliders,
  Sparkles,
  Hand,
  Lock,
  X,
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
  showDiscardPreview: boolean;
  showTingHelper: boolean;
  serverClockOffsetMs?: number;
  incomingFight: FightEvent | null;
  fightTarget: { type: 'seat' | 'spectator'; id: string; name: string } | null;
  onSetCameraPreset: (p: CameraPreset) => void;
  onToggleFocusMode: () => void;
  onToggleMute: () => void;
  onOpenSettings: () => void;
  onOpenPause: () => void;
  onSelectHandKey: (key: string | null) => void;
  onDiscardTile: (tile: TileCode) => void;
  onSelfAction: (action: SelfAction, tile?: TileCode) => void;
  onReact: (action: ReactionAction, chiPair?: [TileCode, TileCode]) => void;
  onOpenFightTarget: (target: { type: 'seat' | 'spectator'; id: string; name: string } | null) => void;
  onTriggerFight: (move: FightMoveId, targetType: 'seat' | 'spectator', targetId: string) => void;
  onParryFight: (fightId: string, counterBrawl: boolean) => void;
  onTriggerTaunt: (tauntId: TauntId, bubbleText: string | null) => void;
  onSelectSpectatorSeat: (seat: number) => void;
}

const FIGHT_MOVES: { id: FightMoveId; label: string; desc: string }[] = [
  { id: 'table_punch', label: '贴脸重拳', desc: '沿红木框或下桌冲过去啪一巴掌' },
  { id: 'throw_mouse', label: '丢大老鼠', desc: '抓只灰老鼠狠狠丢脸，吓到原地炸毛' },
  { id: 'tea_splash', label: '推杯泼茶', desc: '推歪茶杯泼对方一身热茶' },
  { id: 'dust_brawl', label: '烟尘球扭打', desc: '地板抱团滚成一团卡通白烟球' },
];

const TAUNT_ACTIONS: { id: TauntId; label: string; line: string }[] = [
  { id: 'tap_table', label: '莫墨迹咯！', line: '莫墨迹咯，搞快点打撒！' },
  { id: 'laugh_cover', label: '策不策得咯！', line: '哈哈，你这手牌策不策得咯！' },
  { id: 'scorn_paws', label: '霸得蛮哦！', line: '霸得蛮哦，看你胡不胡得到！' },
  { id: 'sip_tea', label: '恰口茶稳哒！', line: '莫急莫急，恰口茶这把稳哒！' },
];

const WIND_NAMES = ['东', '南', '西', '北'];
const displayFan = (n: string) => (n === '全球人' ? '全求人' : n);

const CAMERA_LABEL_MAP: Record<CameraPreset, string> = {
  classic: '经典视角',
  panoramic: '四猫全景',
  topdown: '俯视全局',
  closeup: '手牌特写',
  spectator_follow: '侧后观战',
  spectator_overview: '茶馆全景',
};

function useTurnClock(
  deadline: number,
  durationSec: number,
  active: boolean,
  clockOffsetMs: number,
) {
  const read = () => {
    const raw = Math.max(0, deadline - (Date.now() + clockOffsetMs));
    const clampedMs = Math.min(Math.max(1000, durationSec * 1000), raw);
    const sec = Math.ceil(clampedMs / 1000);
    const progress = Math.min(1, clampedMs / Math.max(1000, durationSec * 1000));
    return { sec, progress, urgent: sec <= 5 && sec > 0 };
  };
  const [clock, setClock] = useState(read);
  useEffect(() => {
    setClock(read());
    if (!active) return;
    const id = window.setInterval(() => setClock(read()), 250);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [deadline, durationSec, active, clockOffsetMs]);
  return clock;
}

const CountdownSoundDriver: React.FC<{
  active: boolean;
  deadline: number;
  durationSec: number;
  clockOffsetMs: number;
}> = ({ active, deadline, durationSec, clockOffsetMs }) => {
  const { sec } = useTurnClock(deadline, durationSec, active, clockOffsetMs);
  const lastSecRef = React.useRef(-1);
  useEffect(() => {
    if (!active) {
      lastSecRef.current = -1;
      return;
    }
    if (sec <= 5 && sec > 0 && sec !== lastSecRef.current) {
      lastSecRef.current = sec;
      teahouseAudio.playCountdownTick(sec <= 3);
    } else if (sec > 5 && lastSecRef.current !== -1) {
      lastSecRef.current = -1;
    }
  }, [sec, active]);
  return null;
};

const SeatCountdownRing: React.FC<{
  deadline: number;
  durationSec: number;
  clockOffsetMs: number;
}> = ({ deadline, durationSec, clockOffsetMs }) => {
  const { sec, progress, urgent } = useTurnClock(deadline, durationSec, true, clockOffsetMs);
  if (sec <= 0) return null;
  const ringR = 14;
  const ringC = 2 * Math.PI * ringR;
  return (
    <svg
      viewBox="0 0 36 36"
      className="pointer-events-none absolute -inset-[2px] h-[34px] w-[34px] -rotate-90"
      aria-hidden="true"
    >
      <circle cx="18" cy="18" r={ringR + 2} fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth="2.2" />
      <circle
        cx="18"
        cy="18"
        r={ringR + 2}
        fill="none"
        stroke={urgent ? '#e85848' : '#e6c46d'}
        strokeWidth="2.4"
        strokeDasharray={ringC * (16 / 14)}
        strokeDashoffset={ringC * (16 / 14) * (1 - progress)}
        strokeLinecap="round"
      />
    </svg>
  );
};

const SeatCountdownBadge: React.FC<{
  deadline: number;
  durationSec: number;
  clockOffsetMs: number;
}> = ({ deadline, durationSec, clockOffsetMs }) => {
  const { sec, urgent } = useTurnClock(deadline, durationSec, true, clockOffsetMs);
  if (sec <= 0) return null;
  return (
    <span
      className={`font-num rounded px-1 py-[0.5px] text-[10px] font-bold ${
        urgent ? 'animate-pulse bg-[#691c17] text-[#ffbcb6]' : 'bg-[#362214] text-[#f0cf7b]'
      }`}
    >
      {sec}s
    </span>
  );
};

const ReactionCountdownPill: React.FC<{
  deadline: number;
  durationSec: number;
  clockOffsetMs: number;
}> = ({ deadline, durationSec, clockOffsetMs }) => {
  const { sec, urgent } = useTurnClock(deadline, durationSec, true, clockOffsetMs);
  if (sec <= 0) return null;
  return (
    <span
      aria-label={`剩余 ${sec} 秒`}
      className={`th-pill font-num inline-flex h-[40px] min-w-[44px] items-center justify-center rounded-lg px-2 text-lg font-black max-sm:h-[34px] max-sm:text-sm [@media(max-height:520px)]:h-[34px] [@media(max-height:520px)]:min-w-[36px] [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:text-xs ${
        urgent ? 'animate-pulse border-[#e85848]/70 text-[#ff867a]' : 'border-[#dfc070]/45 text-[#f2cd70]'
      }`}
    >
      {sec}s
    </span>
  );
};

type TokenTone = 'hu' | 'chi' | 'peng' | 'bu' | 'kaishai' | 'sixi' | 'pass';

const TOKEN_STYLES: Record<TokenTone, { shell: string; inner: string; text: string; sub: string }> = {
  hu: {
    shell:
      'bg-gradient-to-b from-[#c72c22] via-[#9f1d17] to-[#6d120e] border-[#f0cf7b] shadow-[0_6px_20px_rgba(168,35,26,0.52),inset_0_1px_0_rgba(255,240,200,0.45)]',
    inner: 'border-[#f0cf7b]/45',
    text: 'text-[#fff7e2]',
    sub: 'text-[#ffe6a3]',
  },
  chi: {
    shell:
      'bg-gradient-to-b from-[#23755d] via-[#195a47] to-[#103c2f] border-[#8fd6bc]/80 shadow-[0_5px_14px_rgba(20,86,66,0.42),inset_0_1px_0_rgba(214,255,238,0.28)]',
    inner: 'border-[#9ce0c7]/35',
    text: 'text-[#f2fff9]',
    sub: 'text-[#b7eed8]',
  },
  peng: {
    shell:
      'bg-gradient-to-b from-[#1d6e7a] via-[#15535e] to-[#0e3941] border-[#8ad0dc]/80 shadow-[0_5px_14px_rgba(18,76,86,0.42),inset_0_1px_0_rgba(210,248,255,0.28)]',
    inner: 'border-[#96dae6]/35',
    text: 'text-[#f2fcff]',
    sub: 'text-[#bcecf5]',
  },
  bu: {
    shell:
      'bg-gradient-to-b from-[#b9842b] via-[#92651c] to-[#63420e] border-[#f0cf7e]/85 shadow-[0_5px_14px_rgba(146,101,28,0.42),inset_0_1px_0_rgba(255,244,208,0.35)]',
    inner: 'border-[#f5d88f]/40',
    text: 'text-[#fff9e8]',
    sub: 'text-[#ffeab3]',
  },
  kaishai: {
    shell:
      'bg-gradient-to-b from-[#7f366c] via-[#5f2450] to-[#3f1635] border-[#dfaad4]/80 shadow-[0_5px_14px_rgba(95,36,80,0.42),inset_0_1px_0_rgba(255,226,248,0.3)]',
    inner: 'border-[#e8bae0]/35',
    text: 'text-[#fff5fc]',
    sub: 'text-[#f6d2ee]',
  },
  sixi: {
    shell:
      'bg-gradient-to-b from-[#c28926] via-[#946414] to-[#613f08] border-[#f2d482]/85 shadow-[0_5px_14px_rgba(148,100,20,0.42)]',
    inner: 'border-[#f5db94]/40',
    text: 'text-[#fff8e4]',
    sub: 'text-[#ffeaa6]',
  },
  pass: {
    shell:
      'bg-gradient-to-b from-[#45382f] via-[#312720] to-[#201914] border-[#a9947b]/60 shadow-[0_4px_12px_rgba(0,0,0,0.48)]',
    inner: 'border-[#c4b097]/25',
    text: 'text-[#e8dac6]',
    sub: 'text-[#b7a58d]',
  },
};

/**
 * 统一基线中式令牌操作按钮：
 * - 副标题内嵌于牌面下方，杜绝高低错落；
 * - 不可用态采用低饱和度暗灰石纹 + 锁图标，绝不与可点按钮混淆；
 * - 矮屏/手机横屏自动紧凑缩放，绝不遮挡 3D 手牌。
 */
const ActionToken: React.FC<{
  label: string;
  subLabel?: string;
  tone: TokenTone;
  onClick: () => void;
  disabled?: boolean;
  disabledReason?: string;
  children?: React.ReactNode;
}> = ({ label, subLabel, tone, onClick, disabled, disabledReason, children }) => {
  const s = TOKEN_STYLES[tone];
  const isHu = tone === 'hu';
  const isPass = tone === 'pass';

  const shellClass = disabled
    ? 'bg-[#26201c]/90 border-[#5e5146]/65 border-dashed shadow-none'
    : s.shell;
  const innerClass = disabled ? 'border-[#5c4f44]/25' : s.inner;
  const textClass = disabled ? 'text-[#8c7e70]' : s.text;
  const subClass = disabled ? 'text-[#7e7164]' : s.sub;

  return (
    <button
      type="button"
      disabled={disabled}
      title={disabled ? disabledReason : subLabel ? `${label} · ${subLabel}` : label}
      onClick={onClick}
      className={`th-animate-callout group relative inline-flex items-center justify-center gap-1.5 sm:gap-2 rounded-lg border-[1.5px] transition-transform duration-100 active:scale-95 focus-visible:outline-amber-300 ${shellClass} ${
        disabled ? 'cursor-not-allowed opacity-70' : 'hover:-translate-y-0.5'
      } ${
        isHu
          ? 'h-[54px] min-w-[96px] px-4 sm:min-w-[104px] sm:px-5 max-sm:h-[40px] max-sm:min-w-[74px] max-sm:px-3 [@media(max-height:520px)]:h-[34px] [@media(max-height:520px)]:min-w-[54px] [@media(max-height:520px)]:px-2'
          : isPass
            ? 'h-[48px] min-w-[64px] px-3 sm:min-w-[68px] sm:px-3.5 max-sm:h-[38px] max-sm:min-w-[50px] max-sm:px-2.5 [@media(max-height:520px)]:h-[34px] [@media(max-height:520px)]:min-w-[42px] [@media(max-height:520px)]:px-2'
            : 'h-[48px] min-w-[74px] px-2.5 sm:min-w-[82px] sm:px-3.5 max-sm:h-[38px] max-sm:min-w-[58px] max-sm:px-2 [@media(max-height:520px)]:h-[34px] [@media(max-height:520px)]:min-w-[48px] [@media(max-height:520px)]:px-1.5'
      }`}
    >
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute inset-[3px] rounded-[5px] border ${innerClass}`}
      />
      <div className="relative z-10 flex flex-col items-center justify-center leading-none">
        <span
          className={`inline-flex items-center gap-1 font-display font-black tracking-wider drop-shadow-[0_2px_3px_rgba(0,0,0,0.7)] ${textClass} ${
            isHu
              ? 'text-2xl max-sm:text-lg [@media(max-height:520px)]:text-lg'
              : isPass
                ? 'text-lg max-sm:text-sm [@media(max-height:520px)]:text-sm'
                : 'text-xl max-sm:text-base [@media(max-height:520px)]:text-base'
          }`}
        >
          {disabled && <Lock className="h-3.5 w-3.5 shrink-0 opacity-80" />}
          {label}
        </span>
        {subLabel && (
          <span
            className={`mt-0.5 max-w-[116px] truncate text-[10px] font-semibold leading-none whitespace-nowrap max-sm:hidden [@media(max-height:520px)]:hidden ${subClass}`}
          >
            {subLabel}
          </span>
        )}
      </div>
      {children && <div className="relative z-10 flex items-end">{children}</div>}
    </button>
  );
};

/** 精致茶馆玩家名牌（支持桌面 / 720p / 390×844 竖屏 / 844×390 横屏自动瘦身，绝不遮挡猫咪或铜包角） */
const SeatNameplate: React.FC<{
  player: ClientPlayerView;
  isDealer: boolean;
  isActiveTurn: boolean;
  isSelf: boolean;
  isSpectatorViewer: boolean;
  isWatchedSeat: boolean;
  turnDeadline: number;
  turnDurationSec: number;
  clockOffsetMs: number;
  compact?: boolean;
  onFight?: () => void;
  onWatchSeat?: () => void;
}> = ({
  player,
  isDealer,
  isActiveTurn,
  isSelf,
  isSpectatorViewer,
  isWatchedSeat,
  turnDeadline,
  turnDurationSec,
  clockOffsetMs,
  compact = false,
  onFight,
  onWatchSeat,
}) => {
  return (
    <div
      className={`pointer-events-auto flex items-center gap-1.5 rounded-lg border px-2 py-1 transition-colors duration-200 max-sm:gap-1 max-sm:px-1.5 max-sm:py-0.5 [@media(max-height:760px)]:px-1.5 [@media(max-height:760px)]:py-0.5 [@media(max-height:520px)]:gap-1 [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:py-0.5 ${
        isActiveTurn
          ? 'border-[#e6c46d] bg-[#2c1910]/94 shadow-[0_0_0_1px_rgba(230,196,109,0.28),0_5px_16px_rgba(0,0,0,0.52)]'
          : isWatchedSeat
            ? 'border-[#7bc2a4] bg-[#142c22]/92 shadow-lg'
            : 'border-[#c9a45c]/30 bg-[#180f0a]/86 shadow-md'
      }`}
    >
      <div className="relative shrink-0 max-sm:scale-90 [@media(max-height:520px)]:scale-90">
        <CatAvatar cat={player.catConfig} size={compact ? 26 : 30} highlight={isActiveTurn} />
        {isActiveTurn && (
          <SeatCountdownRing
            deadline={turnDeadline}
            durationSec={turnDurationSec}
            clockOffsetMs={clockOffsetMs}
          />
        )}
      </div>

      <div className="min-w-0 leading-tight">
        <div className="flex items-center gap-1">
          <span
            className={`inline-flex h-4 min-w-[16px] items-center justify-center rounded px-1 font-display text-[10px] font-bold ${
              isDealer ? 'bg-[#a62a22] text-[#fff2d2]' : 'bg-[#2f1e14] text-[#d6b36a]'
            }`}
          >
            {isDealer ? '庄' : WIND_NAMES[player.seatIndex]}
          </span>
          <span className="max-w-[78px] truncate text-xs font-bold text-[#f8eedb] max-sm:max-w-[46px] max-sm:text-[10px] [@media(max-height:520px)]:max-w-[56px] [@media(max-height:520px)]:text-[10px]">
            {player.catConfig.name}
          </span>
          {player.isKaiShaiLocked && (
            <span className="rounded bg-[#4a2e12] px-1 py-[0.5px] text-[9px] font-bold text-[#f6cf76]">
              锁听
            </span>
          )}
          {!player.isAI && player.isManaged && (
            <span className="rounded bg-[#3c2419] px-1 py-[0.5px] text-[9px] font-semibold text-[#e6b385]">
              托管
            </span>
          )}
          {!player.isAI && !player.isConnected && (
            <span className="rounded bg-[#3a1d1b] px-1 py-[0.5px] text-[9px] font-semibold text-[#eda09a]">
              离线
            </span>
          )}
        </div>
        <div className="mt-0.5 flex items-center gap-1.5 text-[11px] max-sm:text-[10px] [@media(max-height:520px)]:text-[10px]">
          <span className="font-num font-semibold text-[#d9c198]">{player.score}分</span>
          {isActiveTurn && (
            <SeatCountdownBadge
              deadline={turnDeadline}
              durationSec={turnDurationSec}
              clockOffsetMs={clockOffsetMs}
            />
          )}
        </div>
      </div>

      {isSpectatorViewer && onWatchSeat && (
        <button
          type="button"
          onClick={onWatchSeat}
          className={`ml-0.5 rounded px-1.5 py-1 text-[10px] font-bold whitespace-nowrap transition-colors ${
            isWatchedSeat
              ? 'bg-[#256b4f] text-[#ecfff6]'
              : 'bg-[#24362d] text-[#a9dcc6] hover:bg-[#314c3e]'
          }`}
        >
          {isWatchedSeat ? '观战' : '坐后'}
        </button>
      )}
      {!isSelf && onFight && (
        <button
          type="button"
          onClick={onFight}
          aria-label={`与 ${player.catConfig.name} 互动`}
          title={`与 ${player.catConfig.name} 互动`}
          className="ml-0.5 inline-flex items-center gap-0.5 rounded border border-[#a83b32]/65 bg-[#6e1f19] px-1.5 py-1 text-[10px] font-semibold text-[#ffe8c7] transition-colors hover:bg-[#8d2921] whitespace-nowrap max-sm:px-1 [@media(max-height:520px)]:px-1"
        >
          <Swords className="h-3 w-3" />
          <span className="max-sm:hidden [@media(max-height:520px)]:hidden">互动</span>
        </button>
      )}
    </div>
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
  showDiscardPreview,
  showTingHelper,
  serverClockOffsetMs = 0,
  incomingFight,
  fightTarget,
  onSetCameraPreset,
  onToggleFocusMode,
  onToggleMute,
  onOpenSettings,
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
  const [discard, setDiscard] = useState<RoomStateSnapshot['lastDiscard']>(null);
  const [visibleAnimId, setVisibleAnimId] = useState<number | null>(null);
  const [showTauntWheel, setShowTauntWheel] = useState(false);
  const [showCamMenu, setShowCamMenu] = useState(false);
  const [copiedRoom, setCopiedRoom] = useState(false);

  useEffect(() => {
    if (!showDiscardPreview || room.phase !== 'playing') setDiscard(null);
    else if (room.lastDiscard) setDiscard(room.lastDiscard);
  }, [room.lastDiscard?.id, room.phase, showDiscardPreview]);

  useEffect(() => {
    if (!discard) return;
    const timer = window.setTimeout(() => setDiscard(null), discard.dice ? 2500 : 1450);
    return () => clearTimeout(timer);
  }, [discard]);

  useEffect(() => {
    if (
      room.phase !== 'playing' ||
      !room.lastAnim?.label ||
      room.lastAnim.type === 'discard'
    ) {
      setVisibleAnimId(null);
      return;
    }
    const id = room.lastAnim.id;
    setVisibleAnimId(id);
    const timer = window.setTimeout(() => {
      setVisibleAnimId((cur) => (cur === id ? null : cur));
    }, 1850);
    return () => clearTimeout(timer);
  }, [room.lastAnim?.id, room.lastAnim?.label, room.lastAnim?.type, room.phase]);

  const myPlayer = room.viewerRole === 'player' ? room.players[room.viewerSeat] : null;
  const isMyDiscardTurn =
    room.phase === 'playing' &&
    room.turnPhase === 'discard' &&
    room.viewerRole === 'player' &&
    room.currentTurnSeat === room.viewerSeat;

  // 听牌辅助默认关闭，仅玩家在设置中开启后才计算（节省 CPU 并保持纯粹手感）
  const tingList = useMemo(() => {
    if (!showTingHelper || !myPlayer?.hand || myPlayer.gangRevealTiles?.length) return [];
    const visible: TileCode[] = [];
    for (const p of room.players) {
      visible.push(...p.discards, ...(p.gangRevealTiles ?? []));
      for (const m of p.melds) visible.push(...m.tiles);
    }
    const baseHand = [...myPlayer.hand];
    const fullHand = myPlayer.drawnTile !== null ? [...baseHand, myPlayer.drawnTile] : baseHand;
    if (fullHand.length % 3 === 2) {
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
  }, [showTingHelper, myPlayer, room.players, room.settings.kamoMode, selectedHandKey]);

  const isAllJiangJiangTing =
    tingList.length > 0 && tingList.every((t) => t.fanNames.includes('将将胡'));
  const totalTingRemaining = tingList.reduce((sum, t) => sum + t.remaining, 0);

  const handleCopyInvite = () => {
    const url = `${window.location.origin}${window.location.pathname}?room=${room.roomCode}`;
    navigator.clipboard?.writeText(url).catch(() => {});
    setCopiedRoom(true);
    setTimeout(() => setCopiedRoom(false), 1600);
  };

  const seatAtLocal = (localOffset: number) =>
    room.players[(room.viewerSeat + localOffset) % 4];
  const selfSeatPlayer = seatAtLocal(0);
  const rightSeatPlayer = seatAtLocal(1);
  const topSeatPlayer = seatAtLocal(2);
  const leftSeatPlayer = seatAtLocal(3);

  const cameraButtons: { id: CameraPreset; label: string }[] =
    room.viewerRole === 'spectator'
      ? [
          { id: 'spectator_follow', label: '侧后观战' },
          { id: 'spectator_overview', label: '茶馆全景' },
          { id: 'panoramic', label: '四猫全景' },
          { id: 'topdown', label: '俯视全局' },
        ]
      : [
          { id: 'classic', label: '经典视角' },
          { id: 'panoramic', label: '四猫全景' },
          { id: 'topdown', label: '俯视全局' },
          { id: 'closeup', label: '手牌特写' },
        ];

  const activeCameraLabel = CAMERA_LABEL_MAP[cameraPreset] ?? '经典视角';

  const hasKaiShaiReveal = Boolean(
    isMyDiscardTurn && myPlayer?.gangRevealTiles && myPlayer.gangRevealTiles.length > 0,
  );

  const hasBottomActionRow = Boolean(
    room.viewerRole === 'player' &&
      room.phase === 'playing' &&
      (room.myReaction ||
        (room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat) ||
        (isMyDiscardTurn &&
          (room.mySelfActions?.canHu ||
            (room.mySelfActions?.anGangTiles.length ?? 0) > 0 ||
            (room.mySelfActions?.buGangTiles.length ?? 0) > 0 ||
            room.mySelfActions?.canMidwaySiXi))),
  );

  return (
    <div className="pointer-events-none fixed inset-0 z-20 flex flex-col justify-between">
      <CountdownSoundDriver
        active={room.phase === 'playing'}
        deadline={room.turnDeadline}
        durationSec={room.turnDurationSec}
        clockOffsetMs={serverClockOffsetMs}
      />

      {/* 可选出牌大图提示 */}
      {discard && room.phase === 'playing' && (
        <div
          key={discard.id}
          role="status"
          className="th-panel th-animate-callout pointer-events-none fixed left-1/2 top-16 z-30 flex -translate-x-1/2 items-center gap-3 rounded-xl px-3.5 py-2 max-sm:top-24"
        >
          <CatAvatar cat={room.players[discard.seat].catConfig} size={32} />
          <div className="text-xs leading-snug">
            <div className="font-bold text-[#e6c474]">{room.players[discard.seat].catConfig.name}</div>
            <div className="font-semibold text-[#fff5e2]">
              {discard.dice
                ? `开骰 ${discard.dice.join('+')} · 亮 ${discard.tiles.length} 张`
                : `打出 ${tileLabel(discard.tile)}`}
            </div>
          </div>
          <div className="flex items-end gap-1">
            {discard.tiles.map((tile, i) => (
              <MahjongTile key={i} code={tile} size="md" backStyle={tileBackStyle} />
            ))}
          </div>
        </div>
      )}

      {/* ==================== 顶部极简悬浮条（按 16:9 视高比例自适配，兼顾 QHD / 21:9 / 390×844 竖屏） ==================== */}
      <div className="pointer-events-none mx-auto flex w-full max-w-[177.78vh] items-start justify-between gap-2 px-3 pt-2 max-sm:gap-1 max-sm:px-2 max-sm:pt-1.5 [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:pt-1">
        <div className="pointer-events-auto flex min-w-0 flex-wrap items-center gap-1.5 max-sm:gap-1">
          <div className="th-pill flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs max-sm:gap-1 max-sm:px-2 max-sm:py-0.5 max-sm:text-[10px] [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-0.5 [@media(max-height:520px)]:text-[10px]">
            <span className="font-display font-bold text-[#f4e4c4] whitespace-nowrap">
              {Math.max(1, room.roundNumber)}/{room.settings.totalRounds ?? 4}局
            </span>
            <span className="text-[#6f5840]">·</span>
            <span className="text-[#d6c2a2] whitespace-nowrap">
              余<strong className="font-num mx-0.5 text-[#f2ce72]">{room.wallRemaining}</strong>张
            </span>
            <span className="hidden text-[#6f5840] sm:inline">·</span>
            <span className="font-num hidden text-[#cbb697] whitespace-nowrap sm:inline">
              扎{room.settings.birdCount}鸟
            </span>
            <span className="text-[#6f5840]">·</span>
            <span
              className={`font-semibold whitespace-nowrap ${
                room.settings.kamoMode ? 'text-[#f09e7e]' : 'text-[#89d1a5]'
              }`}
            >
              {room.settings.kamoMode ? '卡摸' : '常规'}
            </span>
          </div>

          {!room.isSinglePlayer && !room.isWatchAIOnly && (
            <button
              type="button"
              onClick={handleCopyInvite}
              title={`房间号 ${room.roomCode}（点击复制邀请链接）`}
              className="th-pill inline-flex items-center gap-1 rounded-lg px-2 py-1 font-num text-xs text-[#f0d48f] hover:border-[#dfc070] whitespace-nowrap max-sm:px-1.5 max-sm:py-0.5 max-sm:text-[10px] [@media(max-height:520px)]:hidden"
            >
              <span className="max-sm:hidden">房</span> {room.roomCode}
              {copiedRoom ? (
                <Check className="h-3.5 w-3.5 text-[#72cf97] max-sm:h-3 max-sm:w-3" />
              ) : (
                <Copy className="h-3.5 w-3.5 text-[#c9a45c] max-sm:h-3 max-sm:w-3" />
              )}
            </button>
          )}
        </div>

        <div className="pointer-events-auto relative flex shrink-0 items-center gap-1 max-sm:gap-0.5">
          <div className="relative">
            <button
              type="button"
              onClick={() => setShowCamMenu((v) => !v)}
              aria-label="切换视角"
              className="th-pill inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-[#efe0c4] hover:border-[#dfc070] whitespace-nowrap max-sm:px-1.5 max-sm:py-1 [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-0.5 [@media(max-height:520px)]:text-[10px]"
            >
              <Camera className="h-3.5 w-3.5 text-[#dfc070]" />
              <span className="max-sm:hidden [@media(max-height:520px)]:hidden">{activeCameraLabel}</span>
            </button>
            {showCamMenu && (
              <div className="th-panel th-animate-callout absolute right-0 top-9 z-40 w-28 rounded-lg p-1">
                {cameraButtons.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => {
                      onSetCameraPreset(c.id);
                      setShowCamMenu(false);
                    }}
                    className={`block w-full rounded-md px-2.5 py-1.5 text-left text-xs font-medium transition-colors ${
                      cameraPreset === c.id
                        ? 'bg-[#c99b44] font-bold text-[#1a1008]'
                        : 'text-[#e5d4b6] hover:bg-[#342115]'
                    }`}
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onToggleFocusMode}
            title="专注模式：屏蔽打架格挡弹窗"
            aria-label={focusMode ? '关闭专注模式' : '开启专注模式'}
            className={`th-pill rounded-lg p-1.5 transition-colors max-sm:p-1 [@media(max-height:520px)]:p-1 ${
              focusMode
                ? 'border-[#7ec4a8]/65 bg-[#1b3a2d]/90 text-[#b7f3da]'
                : 'text-[#dfd0b8] hover:border-[#dfc070]'
            }`}
          >
            {focusMode ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
          </button>

          <button
            type="button"
            onClick={onToggleMute}
            aria-label={muted ? '开启声音' : '静音'}
            title={muted ? '开启声音' : '静音'}
            className="th-pill rounded-lg p-1.5 text-[#dfd0b8] hover:border-[#dfc070] max-sm:p-1 [@media(max-height:520px)]:p-1"
          >
            {muted ? <VolumeX className="h-3.5 w-3.5 text-[#eb786e]" /> : <Volume2 className="h-3.5 w-3.5" />}
          </button>

          <button
            type="button"
            onClick={onOpenSettings}
            aria-label="游戏设置"
            title="游戏设置"
            className="th-pill rounded-lg p-1.5 text-[#dfd0b8] hover:border-[#dfc070] max-sm:p-1 [@media(max-height:520px)]:p-1"
          >
            <Sliders className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onOpenPause}
            aria-label="茶馆菜单"
            title="茶馆菜单与规则"
            className="th-pill rounded-lg p-1.5 text-[#f2dfb9] hover:border-[#dfc070] max-sm:p-1 [@media(max-height:520px)]:p-1"
          >
            <Pause className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* ==================== 四方位稳健名牌（按 177.78vh 比例锁幅；手机竖屏上下错开绝不重叠） ==================== */}
      {room.phase === 'playing' && (
        <div className="pointer-events-none fixed inset-y-0 left-1/2 z-20 w-full max-w-[177.78vh] -translate-x-1/2">
          {/* 对家名牌（手机竖屏退至 top-[42px] 让出顶部信息栏与菜单） */}
          <div className="pointer-events-none absolute left-1/2 top-2 -translate-x-1/2 max-sm:top-[40px] [@media(max-height:520px)]:top-1">
            <SeatNameplate
              player={topSeatPlayer}
              isDealer={room.dealerSeat === topSeatPlayer.seatIndex}
              isActiveTurn={room.currentTurnSeat === topSeatPlayer.seatIndex}
              isSelf={false}
              isSpectatorViewer={room.viewerRole === 'spectator'}
              isWatchedSeat={room.viewerRole === 'spectator' && room.viewerSeat === topSeatPlayer.seatIndex}
              turnDeadline={room.turnDeadline}
              turnDurationSec={room.turnDurationSec}
              clockOffsetMs={serverClockOffsetMs}
              compact
              onFight={() =>
                onOpenFightTarget({
                  type: 'seat',
                  id: String(topSeatPlayer.seatIndex),
                  name: topSeatPlayer.catConfig.name,
                })
              }
              onWatchSeat={() => onSelectSpectatorSeat(topSeatPlayer.seatIndex)}
            />
          </div>

          {/* 上家名牌（手机竖屏上提至 19% 紧凑徽章，留出中央牌桌与猫咪视野） */}
          <div className="pointer-events-none absolute left-3 top-[38%] -translate-y-1/2 max-sm:left-1.5 max-sm:top-[19%] [@media(max-height:520px)]:left-1.5 [@media(max-height:520px)]:top-[44%]">
            <SeatNameplate
              player={leftSeatPlayer}
              isDealer={room.dealerSeat === leftSeatPlayer.seatIndex}
              isActiveTurn={room.currentTurnSeat === leftSeatPlayer.seatIndex}
              isSelf={false}
              isSpectatorViewer={room.viewerRole === 'spectator'}
              isWatchedSeat={room.viewerRole === 'spectator' && room.viewerSeat === leftSeatPlayer.seatIndex}
              turnDeadline={room.turnDeadline}
              turnDurationSec={room.turnDurationSec}
              clockOffsetMs={serverClockOffsetMs}
              onFight={() =>
                onOpenFightTarget({
                  type: 'seat',
                  id: String(leftSeatPlayer.seatIndex),
                  name: leftSeatPlayer.catConfig.name,
                })
              }
              onWatchSeat={() => onSelectSpectatorSeat(leftSeatPlayer.seatIndex)}
            />
          </div>

          {/* 下家名牌 */}
          <div className="pointer-events-none absolute right-3 top-[38%] -translate-y-1/2 max-sm:right-1.5 max-sm:top-[19%] [@media(max-height:520px)]:right-1.5 [@media(max-height:520px)]:top-[44%]">
            <SeatNameplate
              player={rightSeatPlayer}
              isDealer={room.dealerSeat === rightSeatPlayer.seatIndex}
              isActiveTurn={room.currentTurnSeat === rightSeatPlayer.seatIndex}
              isSelf={false}
              isSpectatorViewer={room.viewerRole === 'spectator'}
              isWatchedSeat={room.viewerRole === 'spectator' && room.viewerSeat === rightSeatPlayer.seatIndex}
              turnDeadline={room.turnDeadline}
              turnDurationSec={room.turnDurationSec}
              clockOffsetMs={serverClockOffsetMs}
              onFight={() =>
                onOpenFightTarget({
                  type: 'seat',
                  id: String(rightSeatPlayer.seatIndex),
                  name: rightSeatPlayer.catConfig.name,
                })
              }
              onWatchSeat={() => onSelectSpectatorSeat(rightSeatPlayer.seatIndex)}
            />
          </div>
        </div>
      )}

      {/* ==================== 3D 投影方言吐槽气泡与观众标 ==================== */}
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
                  <div className="max-w-[200px] rounded-lg border border-[#d6b262]/75 bg-[#fbf4e4] px-2.5 py-1 text-center text-xs font-bold text-[#2b180e] shadow-lg">
                    {lb.bubbleText}
                  </div>
                )}
                {lb.isSpectator && (
                  <div className="rounded border border-[#7bc2a4]/55 bg-[#152820]/90 px-2 py-0.5 text-[10px] font-bold text-[#c7f2df] shadow">
                    {lb.name}
                  </div>
                )}
              </div>
            ),
        )}
      </div>

      {/* ==================== 中上部提示带：开骰亮 0~4 张牌 / 海底锁听 / 听牌辅助（绝不占用底部操作栏高度！） ==================== */}
      {room.viewerRole === 'player' && room.phase === 'playing' && (
        <div className="pointer-events-none fixed inset-x-4 top-[56px] z-20 flex flex-col items-center gap-1.5 max-sm:top-[90px] [@media(max-height:520px)]:top-[40px]">
          {hasKaiShaiReveal && (
            <div className="th-panel th-animate-callout pointer-events-auto flex flex-wrap items-center justify-center gap-3 rounded-xl border-[#e4c26b]/80 px-4 py-2">
              <div className="text-left text-xs leading-tight">
                <div className="font-display text-sm font-bold text-[#f2cf78]">
                  开骰 {room.dice[0]} + {room.dice[1]} · 亮出 {myPlayer!.gangRevealTiles!.length} 张
                </div>
                <div className="text-[11px] text-[#d5c1a3]">过胡后将进入锁听状态</div>
              </div>
              <div className="flex items-end gap-2 pt-1.5 pr-1">
                {myPlayer!.gangRevealTiles!.map((tile, idx) => {
                  const isWinTile =
                    room.mySelfActions?.canHu && room.mySelfActions.gangHuTile === tile;
                  return (
                    <MahjongTile
                      key={`${tile}_${idx}`}
                      code={tile}
                      size="sm"
                      backStyle={tileBackStyle}
                      highlighted={Boolean(isWinTile)}
                      badge={isWinTile ? '胡' : undefined}
                      badgeTone="red"
                    />
                  );
                })}
              </div>
            </div>
          )}

          {!hasKaiShaiReveal &&
            isMyDiscardTurn &&
            myPlayer?.mustDiscardDrawnTile &&
            myPlayer.drawnTile !== null && (
              <div className="th-panel pointer-events-auto flex items-center gap-2 rounded-lg border-[#e0be6d]/65 px-3 py-1 text-xs font-semibold text-[#f5dfa6]">
                <span>
                  {room.wallRemaining === 0 ? '海底摸牌' : '开骰锁听'} ·{' '}
                  {room.mySelfActions?.canHu ? '过胡后自动打出' : '自动打出'}
                </span>
                <MahjongTile code={myPlayer.drawnTile} size="xs" backStyle={tileBackStyle} />
              </div>
            )}

          {!hasKaiShaiReveal && tingList.length > 0 && (
            <div className="th-panel th-animate-callout pointer-events-auto flex max-w-3xl flex-wrap items-center justify-center gap-2 rounded-xl px-3 py-1.5 text-xs">
              <span className="inline-flex items-center gap-1 font-display font-bold text-[#f0cf7b]">
                <Sparkles className="h-3.5 w-3.5" />
                {isAllJiangJiangTing ? `将将胡听牌（共余 ${totalTingRemaining} 张）` : '听牌'}
              </span>
              <div className="flex flex-wrap items-end gap-1.5">
                {tingList.slice(0, 9).map((t) => (
                  <div
                    key={t.tile}
                    className="flex items-center gap-1 rounded-md border border-[#523925] bg-[#160e09] px-1.5 py-1"
                  >
                    <MahjongTile code={t.tile} size="xs" backStyle={tileBackStyle} />
                    <div className="leading-tight">
                      <div className="font-num text-[10px] font-bold text-[#f0dfc0]">余{t.remaining}</div>
                      {!isAllJiangJiangTing && room.settings.kamoMode && (
                        <div
                          className={`text-[9px] font-bold ${
                            t.modeTag === 'dahu_can_catch' ? 'text-[#72cf97]' : 'text-[#ef9b7c]'
                          }`}
                        >
                          {t.modeTag === 'dahu_can_catch' ? '大胡' : '自摸'}
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ==================== 动作横幅 / 打架格挡 / 打架轮盘 / 嘲讽菜单 ==================== */}
      <div className="pointer-events-none relative flex-1">
        {room.lastAnim?.label &&
          room.lastAnim.type !== 'discard' &&
          visibleAnimId === room.lastAnim.id &&
          !tingList.length &&
          !hasKaiShaiReveal && (
            <div className="th-animate-callout absolute left-1/2 top-16 -translate-x-1/2 rounded-lg border border-[#e0be6d]/75 bg-[#6d1c16]/94 px-4 py-1.5 font-display text-base font-bold tracking-wider text-[#fff4dc] shadow-xl">
              {room.players[room.lastAnim.seat]?.catConfig.name} · {room.lastAnim.label}
            </div>
          )}

        {incomingFight && incomingFight.outcome === 'pending' && !focusMode && (
          <div className="th-panel th-animate-callout pointer-events-auto absolute left-1/2 top-1/3 z-30 -translate-x-1/2 rounded-xl border-2 border-[#e6c46d] px-5 py-3.5 text-center">
            <div className="mb-2.5 text-sm font-bold text-[#ffe5a3]">
              有猫猫冲过来揍你！立刻反击！
            </div>
            <div className="flex items-center justify-center gap-2.5">
              <button
                type="button"
                onClick={() => onParryFight(incomingFight.id, false)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#235f7d] px-4 py-2 text-xs font-bold text-white hover:bg-[#2c779c]"
              >
                <Shield className="h-4 w-4" />
                双爪格挡
              </button>
              <button
                type="button"
                onClick={() => onParryFight(incomingFight.id, true)}
                className="th-btn-primary inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-bold"
              >
                <Flame className="h-4 w-4" />
                抱团滚烟尘球
              </button>
            </div>
          </div>
        )}

        {fightTarget && (
          <div className="th-panel th-animate-modal pointer-events-auto absolute left-1/2 top-1/2 z-30 w-80 -translate-x-1/2 -translate-y-1/2 rounded-xl p-4">
            <div className="mb-2.5 flex items-center justify-between border-b border-[#4c3422] pb-2">
              <div className="flex items-center gap-1.5 text-sm font-bold text-[#f5da98]">
                <Swords className="h-4 w-4 text-[#d9694f]" />
                猫咪互动 → {fightTarget.name}
              </div>
              <button
                type="button"
                onClick={() => onOpenFightTarget(null)}
                aria-label="关闭互动菜单"
                className="rounded p-0.5 text-[#bfa786] hover:text-white"
              >
                <X className="h-4 w-4" />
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
                  className="flex w-full items-center justify-between rounded-lg border border-[#4a3221] bg-[#24160e] px-3 py-2 text-left transition-colors hover:border-[#dfc070] hover:bg-[#352014]"
                >
                  <div>
                    <div className="text-xs font-bold text-[#fff1d6]">{m.label}</div>
                    <div className="text-[11px] text-[#b39c7d]">{m.desc}</div>
                  </div>
                  <Flame className="h-4 w-4 shrink-0 text-[#de8343]" />
                </button>
              ))}
            </div>
          </div>
        )}

        {showTauntWheel && (
          <div className="th-panel th-animate-callout pointer-events-auto absolute bottom-16 right-3 z-30 w-72 rounded-xl p-3.5">
            <div className="mb-2 flex items-center justify-between border-b border-[#4c3422] pb-2">
              <span className="font-display text-xs font-bold text-[#f0cf7b]">茶馆长沙话</span>
              <button
                type="button"
                onClick={() => setShowTauntWheel(false)}
                aria-label="关闭长沙话菜单"
                className="rounded p-0.5 text-[#bfa786] hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {TAUNT_ACTIONS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => {
                    onTriggerTaunt(t.id, dialectBubblesEnabled ? t.line : null);
                    setShowTauntWheel(false);
                  }}
                  className="rounded-lg border border-[#442e1e] bg-[#24160e] p-2 text-left transition-colors hover:border-[#dfc070] hover:bg-[#352014]"
                >
                  <div className="text-xs font-bold text-[#fff1d6]">{t.label}</div>
                  <div className="mt-0.5 text-[10px] leading-snug text-[#b09778]">{t.line}</div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* ==================== 单行统一基线底部操作栏（严格贴底不遮挡 3D 手牌与角落名牌） ==================== */}
      {hasBottomActionRow && (
        <div className="pointer-events-none fixed inset-x-2 bottom-2.5 z-30 flex justify-center max-sm:bottom-11 md:inset-x-[195px] [@media(max-height:520px)]:inset-x-[112px] [@media(max-height:520px)]:bottom-1">
          <div className="pointer-events-auto flex max-w-full flex-wrap items-center justify-center gap-2 sm:gap-2.5 max-sm:gap-1.5 [@media(max-height:520px)]:gap-1">
            {room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat && (
              <>
                <ActionToken
                  label="摸海底"
                  subLabel="最后一张 · 双鸟"
                  tone="kaishai"
                  onClick={() => onSelfAction('haidi')}
                />
                <ActionToken
                  label="过"
                  subLabel="放弃摸牌"
                  tone="pass"
                  onClick={() => onSelfAction('pass')}
                />
              </>
            )}

            {isMyDiscardTurn && room.mySelfActions && (
              <>
                {room.mySelfActions.canHu && (
                  <ActionToken
                    label="胡"
                    subLabel={room.mySelfActions.huFans?.map(displayFan).join('·') || '自摸胡牌'}
                    tone="hu"
                    onClick={() => onSelfAction('hu')}
                  />
                )}
                {room.mySelfActions.canHu && (
                  <ActionToken
                    label="过"
                    subLabel="放弃胡牌"
                    tone="pass"
                    onClick={() => onSelfAction('pass')}
                  />
                )}
                {[...room.mySelfActions.anGangTiles, ...room.mySelfActions.buGangTiles].map(
                  (tile) => {
                    const concealed = room.mySelfActions!.anGangTiles.includes(tile);
                    const enabled = room.mySelfActions!.kaiShaiTiles.includes(tile);
                    return (
                      <React.Fragment key={tile}>
                        <ActionToken
                          label="补张"
                          subLabel={concealed ? '暗杠补一张' : '加杠补一张'}
                          tone="bu"
                          onClick={() => onSelfAction(concealed ? 'an_gang' : 'bu_gang', tile)}
                        >
                          <MahjongTile code={tile} size="xs" backStyle={tileBackStyle} />
                        </ActionToken>
                        <ActionToken
                          label="开骰"
                          subLabel={enabled ? '杠上锁听' : '需先听牌'}
                          tone="kaishai"
                          disabled={!enabled}
                          disabledReason="杠前后均需处于听牌状态方可开骰"
                          onClick={() => onSelfAction('kai_shai', tile)}
                        >
                          <MahjongTile code={tile} size="xs" backStyle={tileBackStyle} disabled={!enabled} />
                        </ActionToken>
                      </React.Fragment>
                    );
                  },
                )}
                {room.mySelfActions.canMidwaySiXi && (
                  <ActionToken
                    label="四喜"
                    subLabel="中途四喜 +6"
                    tone="sixi"
                    onClick={() => onSelfAction('midway_sixi')}
                  />
                )}
              </>
            )}

            {room.myReaction && (
              <>
                <div className="th-panel flex h-[48px] items-center gap-2 rounded-lg px-2.5 [@media(max-height:520px)]:h-[38px] [@media(max-height:520px)]:px-1.5">
                  <MahjongTile
                    code={room.myReaction.discardedTile}
                    size="xs"
                    backStyle={tileBackStyle}
                    highlighted
                  />
                  <div className="text-left leading-tight [@media(max-height:520px)]:hidden">
                    <div className="text-[10px] text-[#bfa786]">
                      {room.players[room.myReaction.fromSeat]?.catConfig.name}打出
                    </div>
                    <div className="font-display text-xs font-bold text-[#f7e5be]">
                      {tileLabel(room.myReaction.discardedTile)}
                    </div>
                  </div>
                </div>

                {room.myReaction.canHu && (
                  <ActionToken
                    label="胡"
                    subLabel={room.myReaction.huFans?.map(displayFan).join('·') || '点炮胡'}
                    tone="hu"
                    onClick={() => onReact('hu')}
                  />
                )}
                {room.myReaction.canGang && (
                  <ActionToken
                    label="补张"
                    subLabel="明杠补一张"
                    tone="bu"
                    onClick={() => onReact('gang')}
                  />
                )}
                {room.myReaction.canGang && (
                  <ActionToken
                    label="开骰"
                    subLabel={room.myReaction.canKaiShai ? '明杠锁听' : '需先听牌'}
                    tone="kaishai"
                    disabled={!room.myReaction.canKaiShai}
                    disabledReason="杠前后均需听牌方可开骰"
                    onClick={() => onReact('kai_shai')}
                  />
                )}
                {room.myReaction.canPeng && (
                  <ActionToken
                    label="碰"
                    subLabel={tileLabel(room.myReaction.discardedTile)}
                    tone="peng"
                    onClick={() => onReact('peng')}
                  />
                )}
                {room.myReaction.chiOptions.map((pair, idx) => {
                  const seq = sortTiles([pair[0], pair[1], room.myReaction!.discardedTile]);
                  return (
                    <ActionToken
                      key={idx}
                      label="吃"
                      tone="chi"
                      onClick={() => onReact('chi', pair)}
                    >
                      <div className="flex items-end gap-[3px]">
                        {seq.map((c, ci) => (
                          <MahjongTile
                            key={ci}
                            code={c}
                            size="xs"
                            backStyle={tileBackStyle}
                            highlighted={c === room.myReaction!.discardedTile}
                          />
                        ))}
                      </div>
                    </ActionToken>
                  );
                })}
                <ActionToken label="过" tone="pass" onClick={() => onReact('pass')} />

                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}
          </div>
        </div>
      )}

      {/* ==================== 底部左右极简角标 / 观战控台 ==================== */}
      <div className="pointer-events-none mx-auto flex w-full max-w-[177.78vh] items-end justify-between gap-2 px-3 pb-2 [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:pb-1">
        {room.viewerRole === 'player' && myPlayer && room.phase === 'playing' && (
          <>
            <SeatNameplate
              player={selfSeatPlayer}
              isDealer={room.dealerSeat === selfSeatPlayer.seatIndex}
              isActiveTurn={room.currentTurnSeat === selfSeatPlayer.seatIndex}
              isSelf
              isSpectatorViewer={false}
              isWatchedSeat={false}
              turnDeadline={room.turnDeadline}
              turnDurationSec={room.turnDurationSec}
              clockOffsetMs={serverClockOffsetMs}
              compact
            />

            <div className="pointer-events-auto flex items-center gap-1.5">
              {isMyDiscardTurn &&
                !room.mySelfActions?.canHu &&
                !myPlayer.mustDiscardDrawnTile &&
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
                    className="th-btn-primary rounded-lg px-3.5 py-1.5 text-xs font-bold shadow-xl whitespace-nowrap"
                  >
                    出牌
                  </button>
                )}
              <button
                type="button"
                onClick={() => setShowTauntWheel((v) => !v)}
                className="th-pill inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#f3dfb6] hover:border-[#dfc070] whitespace-nowrap [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-1 [@media(max-height:520px)]:text-[10px]"
              >
                <Smile className="h-3.5 w-3.5 text-[#dfc070]" />
                <span className="[@media(max-height:520px)]:hidden">长沙话</span>
              </button>
            </div>
          </>
        )}

        {room.viewerRole === 'spectator' && (
          <div className="th-panel pointer-events-auto mx-auto flex flex-wrap items-center justify-center gap-2 rounded-xl border-[#7bc2a4]/45 px-3 py-1.5">
            <span className="text-xs font-bold text-[#9de3c6] whitespace-nowrap">
              侧后观战 · {WIND_NAMES[room.viewerSeat]}位「{selfSeatPlayer?.catConfig.name}」
            </span>

            <div className="flex items-center gap-1 rounded-lg bg-[#110b08] p-0.5">
              {room.players.map((p) => {
                const active = room.viewerSeat === p.seatIndex;
                return (
                  <button
                    key={p.seatIndex}
                    type="button"
                    onClick={() => onSelectSpectatorSeat(p.seatIndex)}
                    className={`rounded px-2 py-1 text-xs font-bold transition-colors whitespace-nowrap ${
                      active
                        ? 'bg-[#266d50] text-[#f0fff7]'
                        : 'text-[#a3c9b7] hover:bg-[#1e3328] hover:text-white'
                    }`}
                  >
                    坐{WIND_NAMES[p.seatIndex]}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => onTriggerFight('table_punch', 'seat', String(room.viewerSeat))}
              className="th-btn-primary inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-bold whitespace-nowrap"
            >
              <Hand className="h-3.5 w-3.5" />
              贴脸重拳
            </button>
            <button
              type="button"
              onClick={() => onTriggerFight('throw_mouse', 'seat', String(room.viewerSeat))}
              className="th-btn-secondary rounded-lg px-2.5 py-1 text-xs font-bold whitespace-nowrap"
            >
              丢老鼠
            </button>
            <button
              type="button"
              onClick={() => onTriggerFight('tea_splash', 'seat', String(room.viewerSeat))}
              className="th-btn-secondary rounded-lg px-2.5 py-1 text-xs font-bold whitespace-nowrap"
            >
              泼热茶
            </button>
            <button
              type="button"
              onClick={() => setShowTauntWheel((v) => !v)}
              className="th-btn-secondary inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold whitespace-nowrap"
            >
              <Smile className="h-3.5 w-3.5 text-[#dfc070]" />
              长沙话
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
