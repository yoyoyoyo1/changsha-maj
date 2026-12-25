import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../services/api';
import { formatPolicyPreference } from '../shared/aiPreference';
import {
  calculateDiscardTingOptions,
  calculateTingInfo,
  sortTiles,
  tileLabel,
  type DiscardTingOption,
} from '../shared/mahjongRules';
import { formatRoomAISummary } from '../shared/matchConfig';
import { teahouseAudio } from '../engine/audio';
import { CatAvatar } from './CatAvatar';
import { MahjongTile } from './MahjongTile';
import type {
  ProjectedHandTileAnchor,
  ProjectedLabel,
} from '../engine/mahjongSceneController';
import type {
  AIAdviceResult,
  SelfAction,
  ReactionAction,
  CameraPreset,
  ClientPlayerView,
  FightEvent,
  FightMoveId,
  LastActionAnim,
  RoomStateSnapshot,
  TauntId,
  TileBackStyle,
  TileCode,
  TileReadingRadar,
} from '../shared/types';
import {
  Activity,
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
  Lightbulb,
  Sparkles,
  Hand,
  Lock,
  X,
  LogOut,
} from './icons';

interface GameHudProps {
  gangAction: LastActionAnim | null;
  room: RoomStateSnapshot;
  myUserId: string;
  labels: ProjectedLabel[];
  handActionBottomPx?: number | null;
  handTileAnchors?: ProjectedHandTileAnchor[];
  selectedHandKey: string | null;
  hoveredHandKey?: string | null;
  onTingMarkersChange?: (active: boolean) => void;
  cameraPreset: CameraPreset;
  tileBackStyle: TileBackStyle;
  focusMode: boolean;
  muted: boolean;
  dialectBubblesEnabled: boolean;
  showDiscardPreview: boolean;
  showTingHelper: boolean;
  trainingMode: boolean;
  serverClockOffsetMs?: number;
  incomingFight: FightEvent | null;
  fightTarget: { type: 'seat' | 'spectator'; id: string; name: string } | null;
  onSetCameraPreset: (p: CameraPreset) => void;
  onToggleTrainingMode: () => void;
  onToggleFocusMode: () => void;
  onToggleMute: () => void;
  onOpenSettings: () => void;
  onOpenPause: () => void;
  /** 围观时工具栏直接给出退出入口，不必先进菜单 */
  onLeaveRoom: () => void;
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

const FIGHT_MOVES: { id: FightMoveId; label: string; desc: string; seatOnly?: boolean }[] = [
  { id: 'paper_ball', label: '偷丢纸团', desc: '悄悄砸它一下，它会以为是旁边的猫干的', seatOnly: true },
  { id: 'dog_bark', label: '狗叫', desc: '噗的一声变成白狗，冲着牌桌狂吠', seatOnly: true },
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
      className={`th-pill font-num inline-flex h-[48px] min-w-[52px] items-center justify-center rounded-xl px-2.5 text-xl font-black max-sm:h-[40px] max-sm:min-w-[44px] max-sm:text-base [@media(max-height:520px)]:h-[38px] [@media(max-height:520px)]:min-w-[40px] [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:text-sm ${
        urgent ? 'animate-pulse border-[#e85848]/70 text-[#ff867a]' : 'border-[#dfc070]/45 text-[#f2cd70]'
      }`}
    >
      {sec}s
    </span>
  );
};

const DiscardCountdownPill: React.FC<{
  deadline: number;
  durationSec: number;
  clockOffsetMs: number;
}> = ({ deadline, durationSec, clockOffsetMs }) => {
  const { sec, progress, urgent } = useTurnClock(deadline, durationSec, true, clockOffsetMs);
  if (sec <= 0) return null;
  return (
    <div
      aria-label={`出牌倒计时 ${sec} 秒`}
      className={`th-panel pointer-events-none inline-flex items-center gap-2 rounded-full border px-3 py-1 shadow-lg max-sm:px-2.5 max-sm:py-0.5 [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-0.5 ${
        urgent
          ? 'animate-pulse border-[#e85848]/80 bg-[#3a1210]/92'
          : 'border-[#e0be6d]/65 bg-[#1b110a]/90'
      }`}
    >
      <span className="text-[11px] font-bold tracking-wide text-[#efe0c0] [@media(max-height:520px)]:text-[10px]">
        请出牌
      </span>
      <div className="h-1.5 w-14 overflow-hidden rounded-full bg-[#332114] max-sm:w-10">
        <div
          className={`h-full rounded-full transition-[width] duration-200 ${
            urgent ? 'bg-[#ef6154]' : 'bg-[#e6c46d]'
          }`}
          style={{ width: `${Math.max(4, Math.round(progress * 100))}%` }}
        />
      </div>
      <span
        className={`font-num min-w-[26px] text-right text-sm font-black leading-none [@media(max-height:520px)]:text-xs ${
          urgent ? 'text-[#ff8578]' : 'text-[#f6d378]'
        }`}
      >
        {sec}s
      </span>
    </div>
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
  recommended?: boolean;
  children?: React.ReactNode;
}> = ({ label, subLabel, tone, onClick, disabled, disabledReason, recommended, children }) => {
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
      className={`th-animate-callout group relative inline-flex items-center justify-center gap-2 sm:gap-2.5 rounded-xl border-2 transition-transform duration-100 active:scale-95 focus-visible:outline-amber-300 ${shellClass} ${
        disabled ? 'cursor-not-allowed opacity-70' : 'hover:-translate-y-0.5'
      } ${
        recommended && !disabled
          ? 'ring-2 ring-[#7cf2be] shadow-[0_0_18px_rgba(92,235,170,0.72)]'
          : ''
      } ${
        isHu
          ? 'h-[66px] min-w-[116px] px-5 sm:min-w-[126px] sm:px-6 max-sm:h-[48px] max-sm:min-w-[86px] max-sm:px-3.5 [@media(max-height:520px)]:h-[42px] [@media(max-height:520px)]:min-w-[68px] [@media(max-height:520px)]:px-2.5'
          : isPass
            ? 'h-[56px] min-w-[78px] px-4 sm:min-w-[84px] sm:px-4 max-sm:h-[44px] max-sm:min-w-[60px] max-sm:px-3 [@media(max-height:520px)]:h-[38px] [@media(max-height:520px)]:min-w-[50px] [@media(max-height:520px)]:px-2'
            : 'h-[62px] min-w-[96px] px-4 sm:min-w-[108px] sm:px-5 max-sm:h-[46px] max-sm:min-w-[72px] max-sm:px-3 [@media(max-height:520px)]:h-[40px] [@media(max-height:520px)]:min-w-[60px] [@media(max-height:520px)]:px-2'
      }`}
    >
      {recommended && !disabled && (
        <span className="pointer-events-none absolute -top-2.5 left-1/2 z-20 -translate-x-1/2 whitespace-nowrap rounded-full border border-[#a8ffe0] bg-gradient-to-b from-[#1e8760] to-[#0f4f37] px-1.5 py-[1px] text-[9px] font-black tracking-wide text-[#effff8] shadow-md">
          AI一选
        </span>
      )}
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute inset-[3px] rounded-[7px] border ${innerClass}`}
      />
      <div className="relative z-10 flex flex-col items-center justify-center leading-none">
        <span
          className={`inline-flex items-center gap-1 font-display font-black tracking-wider drop-shadow-[0_2px_3px_rgba(0,0,0,0.7)] ${textClass} ${
            isHu
              ? 'text-3xl max-sm:text-xl [@media(max-height:520px)]:text-lg'
              : isPass
                ? 'text-xl max-sm:text-base [@media(max-height:520px)]:text-sm'
                : 'text-2xl max-sm:text-lg [@media(max-height:520px)]:text-base'
          }`}
        >
          {disabled && <Lock className="h-4 w-4 shrink-0 opacity-80" />}
          {label}
        </span>
        {subLabel && (
          <span
            className={`mt-1 max-w-[144px] truncate text-[11px] font-semibold leading-none whitespace-nowrap max-sm:hidden [@media(max-height:520px)]:hidden ${subClass}`}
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
        <CatAvatar cat={player.catConfig} paperStripCount={player.paperStripCount} size={compact ? 26 : 30} highlight={isActiveTurn} />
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
          {player.qishouRevealTiles && player.qishouRevealTiles.length > 0 && (
            <span className="rounded bg-[#5c3910] px-1 py-[0.5px] text-[9px] font-bold text-[#ffe394]">
              亮牌
            </span>
          )}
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
  gangAction,
  room,
  labels,
  handActionBottomPx = null,
  handTileAnchors = [],
  selectedHandKey,
  hoveredHandKey = null,
  onTingMarkersChange,
  cameraPreset,
  tileBackStyle,
  focusMode,
  muted,
  dialectBubblesEnabled,
  showDiscardPreview,
  showTingHelper,
  trainingMode,
  serverClockOffsetMs = 0,
  incomingFight,
  fightTarget,
  onSetCameraPreset,
  onToggleTrainingMode,
  onToggleFocusMode,
  onToggleMute,
  onOpenSettings,
  onOpenPause,
  onLeaveRoom,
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
  const [nnAdvice, setNnAdvice] = useState<AIAdviceResult | null>(null);
  const [nnAdviceLoading, setNnAdviceLoading] = useState(false);
  const [nnAdviceError, setNnAdviceError] = useState<string | null>(null);
  const [nnAdviceDismissedTurn, setNnAdviceDismissedTurn] = useState<number | null>(null);
  const [tileRadar, setTileRadar] = useState<TileReadingRadar | null>(null);
  const [tileRadarLoading, setTileRadarLoading] = useState(false);

  useEffect(() => {
    setNnAdvice(null);
    setNnAdviceError(null);
    setNnAdviceLoading(false);
    setNnAdviceDismissedTurn(null);
    setTileRadar(null);
    setTileRadarLoading(false);
  }, [room.turnId, room.turnPhase, room.phase, room.roomCode]);

  const handleRequestNNAdvice = useCallback(async () => {
    const reqTurnId = room.turnId;
    setNnAdviceDismissedTurn(null);
    setNnAdviceLoading(true);
    setNnAdviceError(null);
    try {
      const res = await api.getRoomAIAdvice(room.roomCode, false);
      if (res.advice.turnId === reqTurnId) {
        setNnAdvice(res.advice);
        if (res.advice.radar) {
          setTileRadar(res.advice.radar);
        }
      }
    } catch (err) {
      setNnAdviceError(err instanceof Error ? err.message : '获取 AI 一选失败');
    } finally {
      setNnAdviceLoading(false);
    }
  }, [room.roomCode, room.turnId]);

  const handleRequestTileRadar = useCallback(async () => {
    if (tileRadar && tileRadar.turnId === room.turnId) {
      setTileRadar(null);
      return;
    }
    const reqTurnId = room.turnId;
    setTileRadarLoading(true);
    setNnAdviceError(null);
    try {
      const res = await api.getRoomTileRadar(room.roomCode);
      if (res.radar.turnId === reqTurnId) {
        setTileRadar(res.radar);
      }
    } catch (err) {
      setNnAdviceError(err instanceof Error ? err.message : '获取读牌雷达失败');
    } finally {
      setTileRadarLoading(false);
    }
  }, [room.roomCode, room.turnId, tileRadar]);
  const [showTauntWheel, setShowTauntWheel] = useState(false);
  const [showTingPopover, setShowTingPopover] = useState(false);
  const [showCamMenu, setShowCamMenu] = useState(false);
  const [copiedRoom, setCopiedRoom] = useState(false);

  useEffect(() => {
    if (!showDiscardPreview || room.phase !== 'playing') setDiscard(null);
    else if (room.lastDiscard) setDiscard(room.lastDiscard);
  }, [room.lastDiscard?.id, room.phase, showDiscardPreview]);

  // 开骰落河紧跟在 gang 之后，已在同一提示展示，不要在提示结束后再次闪现。
  useEffect(() => {
    if (gangAction && discard && (discard.id <= gangAction.id || discard.dice)) setDiscard(null);
  }, [gangAction, discard]);

  useEffect(() => {
    if (!discard) return;
    // 1.45 秒一闪而过看不清，留到 3.5 秒；下一张牌打出时会直接替换
    const timer = window.setTimeout(() => setDiscard(null), discard.dice ? 4000 : 3500);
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
    const isDiceCallout = Boolean(room.lastAnim.dice || room.lastAnim.type === 'qishou');
    setVisibleAnimId(id);
    const timer = window.setTimeout(() => {
      setVisibleAnimId((cur) => (cur === id ? null : cur));
    }, isDiceCallout ? 2900 : 1950);
    return () => clearTimeout(timer);
  }, [room.lastAnim?.id, room.lastAnim?.label, room.lastAnim?.type, Boolean(room.lastAnim?.dice), room.phase]);

  const myPlayer = room.viewerRole === 'player' ? room.players[room.viewerSeat] : null;
  const isMyDiscardTurn =
    room.phase === 'playing' &&
    room.turnPhase === 'discard' &&
    room.viewerRole === 'player' &&
    room.currentTurnSeat === room.viewerSeat;

  const hasKaiShaiReveal = Boolean(
    isMyDiscardTurn && myPlayer?.gangRevealTiles && myPlayer.gangRevealTiles.length > 0,
  );

  // 开骰不能胡时服务端会立即落河并推进摸牌，独立事件保留本次亮牌，重连时以快照恢复。
  const liveGang = room.lastAnim?.type === 'gang' ? room.lastAnim : null;
  const gang = gangAction ?? (liveGang && (liveGang.id === visibleAnimId || hasKaiShaiReveal) ? liveGang : null);
  const gangPlayer = gang && room.players[gang.seat];
  const revealed = hasKaiShaiReveal ? myPlayer!.gangRevealTiles! : gang?.gangTiles ?? [];

  // 听牌辅助：14 张自由出牌阶段枚举全部「打哪张可听牌」，13 张/锁听阶段计算当前听口
  const { currentTingList, discardTingOptions, discardTingMap } = useMemo(() => {
    const emptyMap = new Map<TileCode, DiscardTingOption>();
    if (
      !showTingHelper ||
      room.phase !== 'playing' ||
      room.viewerRole !== 'player' ||
      !myPlayer?.hand ||
      hasKaiShaiReveal
    ) {
      return { currentTingList: [], discardTingOptions: [], discardTingMap: emptyMap };
    }

    const visible: TileCode[] = [];
    for (const p of room.players) {
      visible.push(...p.discards, ...(p.gangRevealTiles ?? []));
      if (p.seatIndex !== myPlayer.seatIndex && p.qishouRevealTiles?.length) {
        visible.push(...p.qishouRevealTiles);
      }
      for (const m of p.melds) visible.push(...m.tiles);
    }

    const baseHand = [...myPlayer.hand];
    const fullHand = myPlayer.drawnTile !== null ? [...baseHand, myPlayer.drawnTile] : baseHand;
    const lockedHand = Boolean(myPlayer.mustDiscardDrawnTile || myPlayer.isKaiShaiLocked);

    if (
      isMyDiscardTurn &&
      !lockedHand &&
      !room.mySelfActions?.canHu &&
      fullHand.length % 3 === 2
    ) {
      const options = calculateDiscardTingOptions(
        fullHand,
        myPlayer.melds,
        visible,
        room.settings.kamoMode,
      );
      const map = new Map<TileCode, DiscardTingOption>();
      for (const opt of options) map.set(opt.discardTile, opt);
      return { currentTingList: [], discardTingOptions: options, discardTingMap: map };
    }

    if (baseHand.length % 3 === 1 && (lockedHand || fullHand.length % 3 === 1)) {
      const waits = calculateTingInfo(baseHand, myPlayer.melds, visible, room.settings.kamoMode);
      return { currentTingList: waits, discardTingOptions: [], discardTingMap: emptyMap };
    }

    return { currentTingList: [], discardTingOptions: [], discardTingMap: emptyMap };
  }, [
    showTingHelper,
    room.phase,
    room.viewerRole,
    room.players,
    room.settings.kamoMode,
    room.mySelfActions?.canHu,
    myPlayer,
    isMyDiscardTurn,
    hasKaiShaiReveal,
  ]);

  const isCurrentTingMode = currentTingList.length > 0;
  const hasTingMarkers = discardTingOptions.length > 0;
  const hasTingLightbulb = isCurrentTingMode || hasTingMarkers;
  const isAllJiangJiangTing =
    isCurrentTingMode && currentTingList.every((t) => t.fanNames.includes('将将胡'));
  const currentTingTotalRemaining = (currentTingList as readonly { remaining: number }[]).reduce(
    (sum, t) => sum + t.remaining,
    0,
  );
  const bestDiscardRemaining = discardTingOptions[0]?.totalRemaining ?? 0;

  const focusedTileCode = useMemo<TileCode | null>(() => {
    if (!myPlayer?.hand) return null;
    const focusKey = selectedHandKey ?? hoveredHandKey;
    if (!focusKey) return null;
    if (focusKey === 'drawn') return myPlayer.drawnTile;
    if (focusKey.startsWith('h:')) return myPlayer.hand[Number(focusKey.slice(2))] ?? null;
    return null;
  }, [myPlayer, selectedHandKey, hoveredHandKey]);

  const activeDiscardOption = useMemo(() => {
    if (!hasTingMarkers || focusedTileCode === null) return null;
    return discardTingMap.get(focusedTileCode) ?? null;
  }, [hasTingMarkers, focusedTileCode, discardTingMap]);

  const activeNNAdvice =
    nnAdvice && nnAdvice.turnId === room.turnId && room.phase === 'playing' ? nnAdvice : null;
  const activeTileRadar =
    tileRadar && tileRadar.turnId === room.turnId && room.phase === 'playing' ? tileRadar : null;
  const nnTop1 = activeNNAdvice?.candidates[0] ?? null;

  const canRequestNNAdvice = Boolean(
    room.phase === 'playing' &&
      room.viewerRole === 'player' &&
      (isMyDiscardTurn ||
        Boolean(room.myReaction) ||
        (room.turnPhase === 'qishou' && Boolean(room.myQishouTypes?.length)) ||
        (room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat)),
  );

  // 训练模式开启时自动请求神经网络 AI 一选（不再展示老规则启发式一选）
  useEffect(() => {
    if (
      !trainingMode ||
      !canRequestNNAdvice ||
      activeNNAdvice ||
      nnAdviceLoading ||
      nnAdviceError ||
      nnAdviceDismissedTurn === room.turnId
    ) {
      return;
    }
    void handleRequestNNAdvice();
  }, [
    trainingMode,
    canRequestNNAdvice,
    activeNNAdvice,
    nnAdviceLoading,
    nnAdviceError,
    nnAdviceDismissedTurn,
    room.turnId,
    handleRequestNNAdvice,
  ]);

  const hasHandTopMarkers =
    hasTingMarkers || Boolean(nnTop1?.actionType === 'discard');

  useEffect(() => {
    onTingMarkersChange?.(hasHandTopMarkers);
    return () => onTingMarkersChange?.(false);
  }, [hasHandTopMarkers, onTingMarkersChange]);

  useEffect(() => {
    if (!hasTingLightbulb) setShowTingPopover(false);
  }, [hasTingLightbulb]);

  const selectDiscardOptionTile = (code: TileCode) => {
    if (!myPlayer?.hand) return;
    if (myPlayer.drawnTile === code) {
      onSelectHandKey('drawn');
      return;
    }
    const idx = myPlayer.hand.indexOf(code);
    if (idx !== -1) onSelectHandKey(`h:${idx}`);
  };

  const formatWaitBadge = (wait: { isDaHu: boolean; fanNames: string[]; modeTag: string }) => {
    if (wait.isDaHu) {
      const primary = wait.fanNames[0] ? displayFan(wait.fanNames[0]) : '大胡';
      return {
        text: wait.fanNames.length > 1 ? `${primary}+` : primary,
        cls: 'text-[#72cf97]',
      };
    }
    if (room.settings.kamoMode && wait.modeTag === 'self_draw_only') {
      return { text: '仅自摸', cls: 'text-[#ef9b7c]' };
    }
    return { text: '平胡', cls: 'text-[#ccb693]' };
  };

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

  const hasSpecialSelfActions = Boolean(
    isMyDiscardTurn &&
      (room.mySelfActions?.canHu ||
        (room.mySelfActions?.anGangTiles.length ?? 0) > 0 ||
        (room.mySelfActions?.buGangTiles.length ?? 0) > 0 ||
        room.mySelfActions?.canMidwaySiXi),
  );

  const hasBottomActionRow = Boolean(
    room.viewerRole === 'player' &&
      room.phase === 'playing' &&
      (room.myReaction ||
        (room.turnPhase === 'qishou' && Boolean(room.myQishouTypes?.length)) ||
        (room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat) ||
        isMyDiscardTurn),
  );

  return (
    <div className="pointer-events-none fixed inset-0 z-20 flex flex-col justify-between">
      <CountdownSoundDriver
        active={room.phase === 'playing'}
        deadline={room.turnDeadline}
        durationSec={room.turnDurationSec}
        clockOffsetMs={serverClockOffsetMs}
      />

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
            {room.players.some((p) => p.isAI) && (
              <>
                <span className="hidden text-[#6f5840] sm:inline">·</span>
                <span className="hidden font-semibold text-[#8ee6bd] whitespace-nowrap sm:inline">
                  {formatRoomAISummary(
                    room.settings,
                    room.players.filter((p) => p.isAI).map((p) => p.seatIndex),
                  )}
                </span>
              </>
            )}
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

          {room.viewerRole === 'player' && (
            <button
              type="button"
              onClick={onToggleTrainingMode}
              title="AI 训练模式：轮到行动时自动显示神经网络 AI 一选"
              aria-label={trainingMode ? '关闭 AI 训练模式' : '开启 AI 训练模式'}
              className={`th-pill inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-bold transition-colors whitespace-nowrap max-sm:px-1.5 [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:py-0.5 [@media(max-height:520px)]:text-[10px] ${
                trainingMode
                  ? 'border-[#6ad0a4]/75 bg-[#163f2e]/95 text-[#bff8de] shadow-[0_0_10px_rgba(92,208,158,0.28)]'
                  : 'text-[#dfd0b8] hover:border-[#dfc070]'
              }`}
            >
              <Lightbulb className="h-3.5 w-3.5" />
              <span>训练</span>
            </button>
          )}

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

          {room.viewerRole === 'spectator' && (
            <button
              type="button"
              onClick={onLeaveRoom}
              aria-label="退出围观"
              title="退出围观，返回大厅"
              className="th-btn-primary inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-bold whitespace-nowrap max-sm:px-2 max-sm:py-1 max-sm:text-xs [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-1 [@media(max-height:520px)]:text-xs"
            >
              <LogOut className="h-4 w-4 max-sm:h-3.5 max-sm:w-3.5" />
              退出围观
            </button>
          )}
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

      {/* ==================== 手牌上方可听打张角标、AI 一选角标与亮牌角标 ==================== */}
      {handTileAnchors.length > 0 &&
        (hasTingMarkers ||
          Boolean(nnTop1?.actionType === 'discard') ||
          handTileAnchors.some((a) => a.qishouRevealed)) && (
          <div className="pointer-events-none fixed inset-0 z-[22] overflow-hidden">
            {handTileAnchors.map((anchor) => {
              const opt =
                hasTingMarkers && anchor.playable !== false
                  ? discardTingMap.get(anchor.code)
                  : undefined;
              const isNNTop1Tile =
                Boolean(nnTop1 && nnTop1.actionType === 'discard' && nnTop1.tile === anchor.code) &&
                anchor.playable !== false;
              const isRevealedTile = Boolean(anchor.qishouRevealed);
              if (!opt && !isNNTop1Tile && !isRevealedTile) return null;
              const isActive = anchor.key === selectedHandKey || anchor.key === hoveredHandKey;
              const isBest =
                Boolean(opt) &&
                discardTingOptions.length > 1 &&
                opt!.totalRemaining > 0 &&
                opt!.totalRemaining === bestDiscardRemaining;
              return (
                <div
                  key={anchor.key}
                  style={{
                    transform: `translate3d(${anchor.x}px, ${anchor.y}px, 0) translate(-50%, calc(-100% - 3px))`,
                  }}
                  className="absolute left-0 top-0 flex flex-col items-center"
                >
                  <div className="flex items-center gap-0.5">
                    {isNNTop1Tile && (
                      <span className="inline-flex items-center rounded-full border border-[#8cf0c3]/95 bg-gradient-to-b from-[#1f7a58] to-[#114a34] px-1.5 py-[2px] text-[10px] leading-none font-extrabold tracking-tight text-[#ecfff6] shadow-[0_2px_8px_rgba(45,190,130,0.55)] [@media(max-height:520px)]:px-1 [@media(max-height:520px)]:text-[9px]">
                        AI一选
                      </span>
                    )}
                    {isRevealedTile && (
                      <span className="inline-flex items-center rounded-full border border-[#f5d88b]/90 bg-[#6b3c0e]/95 px-1.5 py-[2px] text-[10px] leading-none font-extrabold tracking-tight text-[#fff2c6] shadow-md [@media(max-height:520px)]:px-1 [@media(max-height:520px)]:text-[9px]">
                        亮
                      </span>
                    )}
                    {opt && (
                      <span
                        className={`inline-flex items-center gap-0.5 rounded-full border px-1.5 py-[2px] text-[10px] leading-none font-extrabold tracking-tight shadow-md transition-transform [@media(max-height:520px)]:px-1 [@media(max-height:520px)]:text-[9px] ${
                          isActive
                            ? 'scale-110 border-[#fff1b8] bg-gradient-to-b from-[#e4b34a] to-[#a97217] text-[#1c1005] shadow-[0_0_12px_rgba(246,208,112,0.8)]'
                            : isBest
                              ? 'border-[#f5d57c] bg-gradient-to-b from-[#b98126]/95 to-[#794d0e]/95 text-[#fff6dc] shadow-[0_2px_8px_rgba(240,196,90,0.45)]'
                              : 'border-[#d6b164]/85 bg-[#291b0c]/92 text-[#f6dc93]'
                        }`}
                      >
                        听
                      </span>
                    )}
                  </div>
                  <span
                    aria-hidden="true"
                    className={`h-0 w-0 border-x-[4px] border-t-[4px] border-x-transparent ${
                      isNNTop1Tile
                        ? 'border-t-[#8cf0c3]'
                        : opt
                          ? isActive
                            ? 'border-t-[#fff1b8]'
                            : isBest
                              ? 'border-t-[#f5d57c]'
                              : 'border-t-[#d6b164]/85'
                          : 'border-t-[#f5d88b]/90'
                    }`}
                  />
                </div>
              );
            })}
          </div>
        )}

      {/* ==================== 中上部提示带：起手胡/中途四喜亮牌一回合 · 开骰亮牌 · 海底锁听 ==================== */}
      {room.phase === 'playing' && (
        <div className="pointer-events-none fixed inset-x-4 top-[56px] z-20 flex flex-col items-center gap-1.5 max-sm:top-[90px] [@media(max-height:520px)]:top-[40px]">
          {room.players
            .filter((p) => p.qishouRevealTiles && p.qishouRevealTiles.length > 0)
            .map((p) => {
              const rel = (p.seatIndex - room.viewerSeat + 4) % 4;
              const relLabel =
                room.viewerRole === 'player'
                  ? rel === 0
                    ? '本家'
                    : rel === 1
                      ? '下家'
                      : rel === 2
                        ? '对家'
                        : '上家'
                  : `${WIND_NAMES[p.seatIndex]}家`;
              const typeText =
                p.qishouRevealTypes && p.qishouRevealTypes.length > 0
                  ? p.qishouRevealTypes.join('·')
                  : '起手胡';
              const turnsLeft = p.qishouRevealTurnsLeft ?? 1;
              return (
                <div
                  key={`qishou_reveal_${p.seatIndex}`}
                  className="th-panel th-animate-callout pointer-events-none flex max-w-[92vw] flex-wrap items-center justify-center gap-2 rounded-xl border-[#e4c26b]/70 bg-[#1b110a]/88 px-3 py-1.5 shadow-lg max-sm:gap-1.5 max-sm:px-2 max-sm:py-1"
                >
                  <div className="flex items-center gap-1.5 text-xs leading-tight max-sm:text-[10px]">
                    <span className="rounded bg-[#6b3c0e] px-1.5 py-0.5 font-bold text-[#ffe6a3]">
                      {relLabel} · {p.catConfig.name}
                    </span>
                    <span className="font-display font-bold text-[#f4d27d]">{typeText}</span>
                    <span className="text-[10px] text-[#cbb697]">
                      亮牌一回合（余{turnsLeft}手）
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center justify-center gap-0.5">
                    {p.qishouRevealTiles!.map((tile, idx) => (
                      <MahjongTile
                        key={`qr_${p.seatIndex}_${tile}_${idx}`}
                        code={tile}
                        size="xs"
                        backStyle={tileBackStyle}
                      />
                    ))}
                  </div>
                </div>
              );
            })}

          {gang && gangPlayer && (
            <div
              key={gang.id}
              role="status"
              className="th-panel th-animate-callout flex max-w-full flex-wrap items-center justify-center gap-2 rounded-xl border-[#e4c26b]/80 px-3 py-1.5 text-xs max-sm:px-2"
            >
              <div className="leading-snug">
                <div className="max-w-36 truncate font-bold text-[#f2cf78]">{gangPlayer.catConfig.name}</div>
                <div>{gang.label?.split(' · ')[0] ?? '杠'}{gang.tile != null && ` · ${tileLabel(gang.tile)}`}</div>
              </div>
              <MahjongTile code={gang.tile} faceDown={gang.tile == null} size="xs" backStyle={tileBackStyle} />
              <div className="border-l border-[#e4c26b]/40 pl-2 text-[#f5dfa6]">
                {gang.dice ? `开骰 ${gang.dice.join('+')}` : '补张'}
                {gang.dice && !revealed.length && ' · 未亮牌'}
                {hasKaiShaiReveal && <div className="text-[11px] text-[#d5c1a3]">过胡后锁听</div>}
              </div>
              <div className="flex items-end gap-1.5">
                {revealed.map((tile, idx) => {
                  const hit = hasKaiShaiReveal && room.mySelfActions?.gangHuTile === tile;
                  return (
                    <div key={idx} className="flex flex-col items-center gap-0.5 text-[11px]">
                      <MahjongTile code={tile} size="xs" backStyle={tileBackStyle}
                        highlighted={hit} badge={hit ? '胡' : undefined} badgeTone="red" />
                      <span className={hit ? 'font-bold text-[#ffcb64]' : undefined}>{tileLabel(tile)}</span>
                    </div>
                  );
                })}
                {!gang.dice && !revealed.length && <MahjongTile faceDown size="xs" backStyle={tileBackStyle} />}
              </div>
            </div>
          )}

          {/* 可选出牌大图提示 */}
          {discard && (!gang || (!discard.dice && discard.id > gang.id)) && (
            <div
              key={discard.id}
              role="status"
              className="th-panel th-animate-callout pointer-events-none flex max-w-full flex-wrap items-center justify-center gap-3 rounded-xl px-3.5 py-2"
            >
              <CatAvatar cat={room.players[discard.seat].catConfig} paperStripCount={room.players[discard.seat].paperStripCount} size={32} />
              <div className="text-xs leading-snug">
                <div className="font-bold text-[#e6c474]">{room.players[discard.seat].catConfig.name}</div>
                <div className="font-semibold text-[#fff5e2]">
                  {discard.dice
                    ? `开骰 ${discard.dice.join('+')} · ${discard.tiles.map(tileLabel).join('、')}`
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
          {room.viewerRole === 'player' &&
            !hasKaiShaiReveal &&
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
        </div>
      )}

      {/* ==================== 动作横幅 / 打架格挡 / 打架轮盘 / 嘲讽菜单 ==================== */}
      <div className="pointer-events-none relative flex-1">
        {room.lastAnim?.label &&
          room.lastAnim.type !== 'discard' && room.lastAnim.type !== 'gang' &&
          visibleAnimId === room.lastAnim.id &&
          !hasKaiShaiReveal && (
            <div
              className={`th-animate-callout absolute left-1/2 top-16 flex -translate-x-1/2 items-center gap-2.5 rounded-xl border px-4 py-2 shadow-2xl ${
                room.lastAnim.dice
                  ? 'border-[#f4d177] bg-gradient-to-r from-[#5a1912]/96 via-[#7a2419]/96 to-[#5a1912]/96 shadow-[0_0_24px_rgba(244,209,119,0.45)]'
                  : 'border-[#e0be6d]/75 bg-[#6d1c16]/94'
              }`}
            >
              {room.players[room.lastAnim.seat] && (
                <CatAvatar
                  cat={room.players[room.lastAnim.seat].catConfig}
                  paperStripCount={room.players[room.lastAnim.seat].paperStripCount}
                  size={room.lastAnim.dice ? 32 : 24}
                  highlight={Boolean(room.lastAnim.dice)}
                />
              )}
              <span className="font-display text-base font-bold tracking-wider text-[#fff4dc] whitespace-nowrap">
                {room.players[room.lastAnim.seat]?.catConfig.name} · {room.lastAnim.label}
              </span>
              {room.lastAnim.dice && (
                <div className="flex items-center gap-1 rounded-lg border border-[#f4d177]/60 bg-[#2b100b]/85 px-2 py-1 font-num text-sm font-black text-[#ffe494]">
                  <span>🎲 {room.lastAnim.dice[0]}</span>
                  <span className="text-[#cfa458]">+</span>
                  <span>{room.lastAnim.dice[1]}</span>
                </div>
              )}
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
              {FIGHT_MOVES.filter((m) => !m.seatOnly || fightTarget.type === 'seat').map((m) => (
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

      {/* ==================== 手牌上方：AI 训练教练 + 出牌倒计时 + 操作栏（动态贴合 3D 手牌上沿） ==================== */}
      {hasBottomActionRow && (
        <div
          style={
            handActionBottomPx !== null
              ? { bottom: `${handActionBottomPx}px` }
              : undefined
          }
          className={`pointer-events-none fixed inset-x-3 z-[25] flex flex-col items-center gap-2 sm:inset-x-8 md:inset-x-[120px] [@media(max-height:520px)]:inset-x-10 [@media(max-height:520px)]:gap-1 ${
            handActionBottomPx === null
              ? 'bottom-[33%] max-sm:bottom-[45%] [@media(max-height:520px)]:bottom-[33%]'
              : ''
          }`}
        >
          {/* 三家读牌雷达浮层（100% 无透视公开视角多世界推演：听牌率、牌型倾向与高危听口） */}
          {activeTileRadar && (
            <div className="pointer-events-auto mb-1 w-[min(calc(100vw-24px),410px)] rounded-xl border border-[#63b3ed]/75 bg-[#0c1b29]/95 px-3 py-2 shadow-[0_8px_24px_rgba(0,0,0,0.58)] backdrop-blur-sm">
              <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-1.5">
                  <span className="rounded bg-[#1a4b78] px-1.5 py-0.5 text-[10px] font-black text-[#e0f2ff]">
                    读牌雷达
                  </span>
                  {activeTileRadar.modelName && (
                    <span className="text-[10px] text-[#a6d4f7]">{activeTileRadar.modelName}</span>
                  )}
                  <span className="font-num text-[10px] text-[#8ec5ef]">
                    {activeTileRadar.worlds} 组无透视推演 · {activeTileRadar.radarMs}ms
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setTileRadar(null)}
                  className="text-[11px] text-[#8ab4d8] hover:text-white"
                  aria-label="收起读牌雷达"
                >
                  ✕
                </button>
              </div>
              <div className="space-y-1">
                {activeTileRadar.opponents.map((opp) => {
                  const player = room.players[opp.seatIndex];
                  const tenpaiPct = Math.round(opp.tenpaiProb * 100);
                  const threatCls =
                    opp.threatLevel === 'high'
                      ? 'border-[#f87171]/70 bg-[#3b1518]/85 text-[#fecaca]'
                      : opp.threatLevel === 'medium'
                        ? 'border-[#fbbf24]/60 bg-[#35250e]/85 text-[#fde68a]'
                        : 'border-[#335775]/60 bg-[#112639]/80 text-[#bfdbfe]';
                  return (
                    <div
                      key={opp.seatIndex}
                      className={`flex flex-wrap items-center justify-between gap-1.5 rounded-lg border px-2 py-1 text-[11px] ${threatCls}`}
                    >
                      <div className="flex items-center gap-1.5">
                        <span className="font-bold">{opp.relLabel}</span>
                        <span className="max-w-[74px] truncate text-[10px] opacity-80">
                          {player?.catConfig.name ?? ''}
                        </span>
                        <span className="rounded bg-black/25 px-1 py-0.5 text-[10px]">
                          {opp.styleTag}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5 font-num text-[10px]">
                        <span className="font-bold">听 {tenpaiPct}%</span>
                        {opp.topWaits.length > 0 ? (
                          <span className="opacity-90">
                            防 {opp.topWaits.map((w) => w.label).join(' ')}
                          </span>
                        ) : (
                          <span className="opacity-65">暂未成型</span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
              {activeTileRadar.dangerHandTiles.length > 0 && (
                <div className="mt-1.5 flex flex-wrap items-center gap-1.5 border-t border-[#244462]/80 pt-1.5 text-[10px]">
                  <span className="text-[#8ec5ef]">手牌预警:</span>
                  {activeTileRadar.dangerHandTiles.map((ht) => (
                    <button
                      key={ht.tile}
                      type="button"
                      onClick={() => selectDiscardOptionTile(ht.tile)}
                      className={`rounded px-1.5 py-0.5 font-num font-bold ${
                        ht.level === 'danger'
                          ? 'bg-[#7f1d1d]/90 text-[#fecaca]'
                          : ht.level === 'warn'
                            ? 'bg-[#78350f]/90 text-[#fde68a]'
                            : 'bg-[#1e3a5f]/80 text-[#bfdbfe]'
                      }`}
                    >
                      {ht.label} {Math.round(ht.risk * 100)}%
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 神经网络 AI 一选 / MC 深度思考浮层（展示 Top-3 动作偏好、预期净分与模拟放铳率） */}
          {(activeNNAdvice || nnAdviceError) && (
            <div
              className={`pointer-events-auto mb-1 w-[min(calc(100vw-24px),392px)] rounded-xl border px-3 py-2 shadow-[0_8px_24px_rgba(0,0,0,0.55)] backdrop-blur-sm ${
                activeNNAdvice?.mode === 'mc'
                  ? 'border-[#f0c56e]/80 bg-[#1e150b]/95'
                  : 'border-[#5ed8a5]/75 bg-[#0f241b]/94'
              }`}
            >
              {nnAdviceError ? (
                <div className="flex items-center justify-between gap-2 text-[11px] text-[#ffb8ae]">
                  <span>{nnAdviceError}</span>
                  <button
                    type="button"
                    onClick={() => {
                      setNnAdviceDismissedTurn(room.turnId);
                      setNnAdviceError(null);
                    }}
                    className="text-[#c8b296] hover:text-white"
                  >
                    ✕
                  </button>
                </div>
              ) : activeNNAdvice ? (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-black ${
                          activeNNAdvice.mode === 'mc'
                            ? 'bg-[#8f5b14] text-[#fff2cf]'
                            : 'bg-[#1a6849] text-[#e6fff4]'
                        }`}
                      >
                        {activeNNAdvice.mode === 'mc' ? 'MC 深度思考' : 'AI 一选'}
                      </span>
                      <span
                        className={`text-[10px] ${
                          activeNNAdvice.mode === 'mc' ? 'text-[#e3c38a]' : 'text-[#98d8bd]'
                        }`}
                      >
                        {activeNNAdvice.modelName}
                      </span>
                      {activeNNAdvice.candidates.length > 1 && (
                        <span className="text-[10px] text-[#c8b296]">
                          {activeNNAdvice.mode === 'mc' ? '候选内偏好' : 'AI 偏好'} %
                        </span>
                      )}
                      {activeNNAdvice.mode === 'mc' && activeNNAdvice.simulations ? (
                        <span className="font-num text-[10px] text-[#c7a976]">
                          {activeNNAdvice.simulations} 局 · {activeNNAdvice.searchMs ?? 0}ms
                        </span>
                      ) : null}
                    </div>
                    <div className="flex items-center gap-2">
                      <span
                        className={`font-num text-[11px] font-bold ${
                          activeNNAdvice.expectedValue > 0.2
                            ? 'text-[#7bf0b8]'
                            : activeNNAdvice.expectedValue < -0.2
                              ? 'text-[#ff9c90]'
                              : 'text-[#d8c6a8]'
                        }`}
                      >
                        预期 {activeNNAdvice.expectedValue >= 0 ? '+' : ''}
                        {activeNNAdvice.expectedValue.toFixed(1)} 分
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setNnAdviceDismissedTurn(room.turnId);
                          setNnAdvice(null);
                        }}
                        className="text-[11px] text-[#8eb6a3] hover:text-white"
                        aria-label="收起 AI 一选"
                      >
                        ✕
                      </button>
                    </div>
                  </div>
                  <div className="space-y-1">
                    {activeNNAdvice.candidates.map((cand, idx) => {
                      const isDiscard = cand.actionType === 'discard' && cand.tile !== undefined;
                      const isMC = activeNNAdvice.mode === 'mc' && cand.mcValue !== undefined;
                      const dealInPct = Math.round((cand.mcDealInRate ?? 0) * 100);
                      const winPct = Math.round((cand.mcWinRate ?? 0) * 100);
                      return (
                        <button
                          key={cand.id}
                          type="button"
                          onClick={() => {
                            if (isDiscard && cand.tile !== undefined) {
                              selectDiscardOptionTile(cand.tile);
                            }
                          }}
                          className={`group flex w-full flex-col gap-1 rounded-lg border px-2 py-1 text-left transition-colors ${
                            idx === 0
                              ? isMC
                                ? 'border-[#f0c56e]/75 bg-[#38250e]/90 text-[#fff5dc]'
                                : 'border-[#6ee7b7]/70 bg-[#153c2b]/90 text-[#ecfff6]'
                              : isMC
                                ? 'border-[#5c411d]/65 bg-[#24180b]/75 text-[#e6d2ae] hover:border-[#b5873e]'
                                : 'border-[#2b5241]/60 bg-[#102b20]/70 text-[#c6e4d6] hover:border-[#4c8f73]'
                          }`}
                        >
                          <div className="flex w-full items-center gap-2">
                            <span
                              className={`font-num w-4 text-[10px] font-black ${
                                idx === 0
                                  ? isMC
                                    ? 'text-[#ffd884]'
                                    : 'text-[#8cf0c3]'
                                  : isMC
                                    ? 'text-[#b59462]'
                                    : 'text-[#7ea996]'
                              }`}
                            >
                              #{idx + 1}
                            </span>
                            <span className="min-w-[84px] text-xs font-bold">{cand.label}</span>
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#0a1a13]">
                              <div
                                className={`h-full rounded-full ${
                                  idx === 0
                                    ? isMC
                                      ? 'bg-gradient-to-r from-[#d99b32] to-[#ffe19c]'
                                      : 'bg-gradient-to-r from-[#34d399] to-[#a7f3d0]'
                                    : isMC
                                      ? 'bg-[#946b2f]'
                                      : 'bg-[#4f8f75]'
                                }`}
                                style={{ width: `${cand.prob * 100}%` }}
                              />
                            </div>
                            <span className="font-num w-14 shrink-0 whitespace-nowrap text-right text-[11px] font-bold tabular-nums">
                              {activeNNAdvice.candidates.length === 1
                                ? '仅一项'
                                : formatPolicyPreference(cand.prob)}
                            </span>
                          </div>
                          {isMC && (
                            <div className="flex items-center justify-end gap-2 pl-6 font-num text-[10px]">
                              <span
                                className={
                                  (cand.mcValue ?? 0) >= 0 ? 'text-[#8cf0c3]' : 'text-[#ff9c90]'
                                }
                              >
                                推演 {(cand.mcValue ?? 0) >= 0 ? '+' : ''}
                                {(cand.mcValue ?? 0).toFixed(1)} 分
                              </span>
                              {winPct > 0 && (
                                <span className="text-[#8ef2c5]">胡 {winPct}%</span>
                              )}
                              {dealInPct > 0 && (
                                <span className="font-bold text-[#ff8b7e]">铳 {dealInPct}%</span>
                              )}
                            </div>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : null}
            </div>
          )}

          <div className="pointer-events-auto flex max-w-full flex-wrap items-center justify-center gap-2.5 sm:gap-3 max-sm:gap-2 [@media(max-height:520px)]:gap-1.5">
            {canRequestNNAdvice && (
              <button
                type="button"
                disabled={nnAdviceLoading}
                onClick={() => void handleRequestNNAdvice()}
                title="调用神经网络快速查询当前回合 AI 一选与 Top-3 推荐"
                className={`inline-flex h-[40px] items-center gap-1.5 rounded-xl border px-3 text-xs font-bold shadow-md transition-all active:scale-95 disabled:opacity-60 max-sm:h-[36px] max-sm:px-2.5 [@media(max-height:520px)]:h-[34px] ${
                  activeNNAdvice
                    ? 'border-[#7cf2be] bg-[#16523a] text-[#ecfff6]'
                    : 'border-[#48a87e]/80 bg-[#123628]/92 text-[#b8f5da] hover:border-[#7cf2be] hover:bg-[#184b36]'
                }`}
              >
                <Lightbulb
                  className={`h-3.5 w-3.5 ${nnAdviceLoading ? 'animate-pulse' : ''}`}
                />
                <span>{nnAdviceLoading ? '算牌中…' : 'AI 一选'}</span>
              </button>
            )}
            {room.phase === 'playing' && room.viewerRole === 'player' && (
              <button
                type="button"
                disabled={tileRadarLoading}
                onClick={() => void handleRequestTileRadar()}
                title="基于公开信息无透视推演三家听口概率、牌型倾向与当前手牌放铳预警（约 5ms）"
                className={`inline-flex h-[40px] items-center gap-1.5 rounded-xl border px-3 text-xs font-bold shadow-md transition-all active:scale-95 disabled:opacity-60 max-sm:h-[36px] max-sm:px-2.5 [@media(max-height:520px)]:h-[34px] ${
                  activeTileRadar
                    ? 'border-[#7cc4ff] bg-[#164166] text-[#e6f5ff]'
                    : 'border-[#4a8ec2]/80 bg-[#10273b]/92 text-[#b8dffb] hover:border-[#7cc4ff] hover:bg-[#173854]'
                }`}
              >
                <Activity className={`h-3.5 w-3.5 ${tileRadarLoading ? 'animate-pulse' : ''}`} />
                <span>{tileRadarLoading ? '扫描中…' : '读牌雷达'}</span>
              </button>
            )}

            {room.turnPhase === 'qishou' && room.myQishouTypes && room.myQishouTypes.length > 0 && (
              <>
                <ActionToken
                  label="起手胡"
                  subLabel={`${room.myQishouTypes.join('·')} · 摇骰`}
                  tone="hu"
                  recommended={nnTop1?.actionType === 'qishou_hu'}
                  onClick={() => onSelfAction('qishou_hu')}
                />
                <ActionToken
                  label="不胡"
                  subLabel="放弃起手胡"
                  tone="pass"
                  recommended={nnTop1?.actionType === 'pass'}
                  onClick={() => onSelfAction('pass')}
                />
                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}

            {room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat && (
              <>
                <ActionToken
                  label="摸海底"
                  subLabel="最后一张 · 双鸟"
                  tone="kaishai"
                  recommended={nnTop1?.actionType === 'haidi'}
                  onClick={() => onSelfAction('haidi')}
                />
                <ActionToken
                  label="过"
                  subLabel="放弃摸牌"
                  tone="pass"
                  recommended={nnTop1?.actionType === 'pass'}
                  onClick={() => onSelfAction('pass')}
                />
                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}

            {isMyDiscardTurn && hasSpecialSelfActions && room.mySelfActions && (
              <>
                {room.mySelfActions.canHu && (
                  <ActionToken
                    label="胡"
                    subLabel={room.mySelfActions.huFans?.map(displayFan).join('·') || '自摸胡牌'}
                    tone="hu"
                    recommended={nnTop1?.actionType === 'hu'}
                    onClick={() => onSelfAction('hu')}
                  />
                )}
                {room.mySelfActions.canHu && (
                  <ActionToken
                    label="过"
                    subLabel="放弃胡牌"
                    tone="pass"
                    recommended={nnTop1?.actionType === 'pass'}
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
                          recommended={
                            nnTop1?.actionType === (concealed ? 'an_gang' : 'bu_gang') &&
                            nnTop1?.tile === tile
                          }
                          onClick={() => onSelfAction(concealed ? 'an_gang' : 'bu_gang', tile)}
                        >
                          <MahjongTile code={tile} size="xs" backStyle={tileBackStyle} />
                        </ActionToken>
                        <ActionToken
                          label="开骰"
                          subLabel={enabled ? '杠上锁听' : '需先听牌'}
                          tone="kaishai"
                          disabled={!enabled}
                          disabledReason="开杠后需处于听牌状态方可开骰"
                          recommended={nnTop1?.actionType === 'kai_shai' && nnTop1?.tile === tile}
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
                    subLabel="摇骰算分"
                    tone="sixi"
                    recommended={nnTop1?.actionType === 'midway_sixi'}
                    onClick={() => onSelfAction('midway_sixi')}
                  />
                )}
                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}

            {isMyDiscardTurn && !hasSpecialSelfActions && (
              <DiscardCountdownPill
                deadline={room.turnDeadline}
                durationSec={room.turnDurationSec}
                clockOffsetMs={serverClockOffsetMs}
              />
            )}

            {room.myReaction && (
              <>
                <div className="th-panel flex h-[62px] items-center gap-2.5 rounded-xl px-3 max-sm:h-[46px] max-sm:px-2 [@media(max-height:520px)]:h-[40px] [@media(max-height:520px)]:px-2">
                  <MahjongTile
                    code={room.myReaction.discardedTile}
                    size="sm"
                    backStyle={tileBackStyle}
                    highlighted
                  />
                  <div className="text-left leading-tight [@media(max-height:520px)]:hidden">
                    <div className="text-[11px] text-[#bfa786]">
                      {room.players[room.myReaction.fromSeat]?.catConfig.name}打出
                    </div>
                    <div className="font-display text-sm font-bold text-[#f7e5be]">
                      {tileLabel(room.myReaction.discardedTile)}
                    </div>
                  </div>
                </div>

                {room.myReaction.canHu && (
                  <ActionToken
                    label="胡"
                    subLabel={room.myReaction.huFans?.map(displayFan).join('·') || '点炮胡'}
                    tone="hu"
                    recommended={nnTop1?.actionType === 'hu'}
                    onClick={() => onReact('hu')}
                  />
                )}
                {room.myReaction.canGang && (
                  <ActionToken
                    label="补张"
                    subLabel="明杠补一张"
                    tone="bu"
                    recommended={nnTop1?.actionType === 'gang'}
                    onClick={() => onReact('gang')}
                  />
                )}
                {room.myReaction.canGang && (
                  <ActionToken
                    label="开骰"
                    subLabel={room.myReaction.canKaiShai ? '明杠锁听' : '需先听牌'}
                    tone="kaishai"
                    disabled={!room.myReaction.canKaiShai}
                    disabledReason="开杠后需处于听牌状态方可开骰"
                    recommended={nnTop1?.actionType === 'kai_shai'}
                    onClick={() => onReact('kai_shai')}
                  />
                )}
                {room.myReaction.canPeng && (
                  <ActionToken
                    label="碰"
                    subLabel={tileLabel(room.myReaction.discardedTile)}
                    tone="peng"
                    recommended={nnTop1?.actionType === 'peng'}
                    onClick={() => onReact('peng')}
                  />
                )}
                {room.myReaction.chiOptions.map((pair, idx) => {
                  const seq = sortTiles([pair[0], pair[1], room.myReaction!.discardedTile]);
                  const isRecChi =
                    nnTop1?.actionType === 'chi' &&
                    Boolean(nnTop1.chiPair) &&
                    ((nnTop1.chiPair![0] === pair[0] && nnTop1.chiPair![1] === pair[1]) ||
                      (nnTop1.chiPair![0] === pair[1] && nnTop1.chiPair![1] === pair[0]));
                  return (
                    <ActionToken
                      key={idx}
                      label="吃"
                      tone="chi"
                      recommended={isRecChi}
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
                <ActionToken
                  label="过"
                  tone="pass"
                  recommended={nnTop1?.actionType === 'pass'}
                  onClick={() => onReact('pass')}
                />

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

            <div className="pointer-events-auto relative flex items-center gap-1.5">
              {/* 悬停或选中「可听」手牌时的即时听口预览卡片（灯泡面板关闭时自动展示） */}
              {!showTingPopover && !showTauntWheel && activeDiscardOption && (
                <div className="th-panel th-animate-callout pointer-events-none absolute bottom-full right-0 z-30 mb-2 w-[min(calc(100vw-24px),380px)] rounded-xl border-[#e5c16a]/80 px-3 py-2 shadow-2xl">
                  <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
                    <span className="inline-flex items-center gap-1 font-bold text-[#f5d887]">
                      打 <span className="text-[#fff5dc]">{tileLabel(activeDiscardOption.discardTile)}</span> 后听口
                    </span>
                    <span className="font-num rounded bg-[#f0cf7b]/15 px-1.5 py-0.5 text-[10px] font-bold text-[#f4d78b]">
                      共余 {activeDiscardOption.totalRemaining} 张
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {activeDiscardOption.waits.map((w) => {
                      const badge = formatWaitBadge(w);
                      return (
                        <div
                          key={w.tile}
                          className={`flex items-center gap-1 rounded-md border px-1.5 py-1 ${
                            w.remaining > 0
                              ? 'border-[#5c4128] bg-[#19100a]'
                              : 'border-[#3a2a1e] bg-[#140d09]/70 opacity-60'
                          }`}
                        >
                          <MahjongTile code={w.tile} size="xs" backStyle={tileBackStyle} />
                          <div className="leading-tight">
                            <div className="font-num text-[10px] font-bold text-[#f0dfc0]">
                              余{w.remaining}
                            </div>
                            <div className={`text-[9px] font-bold ${badge.cls}`}>{badge.text}</div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* 点击灯泡弹出的完整听口 / 可听打张面板 */}
              {showTingPopover && hasTingLightbulb && (
                <div className="th-panel th-animate-callout pointer-events-auto absolute bottom-full right-0 z-30 mb-2 max-h-[min(56vh,420px)] w-[min(calc(100vw-24px),410px)] overflow-y-auto rounded-xl border-[#e8c670]/85 p-3 shadow-2xl">
                  <div className="mb-2 flex items-center justify-between gap-2 border-b border-[#4c3422] pb-2">
                    <div className="flex items-center gap-1.5">
                      <Lightbulb className="h-4 w-4 fill-[#f5d26f]/45 text-[#ffe182]" />
                      <span className="font-display text-xs font-bold text-[#f6d98a]">
                        {isCurrentTingMode
                          ? isAllJiangJiangTing
                            ? '将将胡听牌'
                            : '当前听口'
                          : '打哪张可听牌'}
                      </span>
                      <span className="font-num rounded bg-[#f0cf7b]/15 px-1.5 py-0.5 text-[10px] font-bold text-[#f5da93]">
                        {isCurrentTingMode
                          ? `共余 ${currentTingTotalRemaining} 张`
                          : `${discardTingOptions.length} 种打法`}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setShowTingPopover(false)}
                      aria-label="关闭听口提示"
                      className="rounded p-0.5 text-[#bfa786] hover:text-white"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {isCurrentTingMode ? (
                    <div className="flex flex-wrap gap-2">
                      {currentTingList.map((t) => {
                        const badge = formatWaitBadge(t);
                        return (
                          <div
                            key={t.tile}
                            className={`flex items-center gap-1.5 rounded-lg border px-2 py-1.5 ${
                              t.remaining > 0
                                ? 'border-[#5a3f28] bg-[#1a110b]'
                                : 'border-[#3a2a1e] bg-[#140d09]/70 opacity-60'
                            }`}
                          >
                            <MahjongTile code={t.tile} size="sm" backStyle={tileBackStyle} />
                            <div className="leading-snug">
                              <div className="text-[11px] font-bold text-[#fff1d4]">
                                {tileLabel(t.tile)}
                              </div>
                              <div className="font-num text-[10px] font-bold text-[#f0d080]">
                                余 {t.remaining} 张
                              </div>
                              <div className={`text-[10px] font-bold ${badge.cls}`}>{badge.text}</div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      <div className="text-[10px] text-[#b49c7d]">
                        点击任意一行即可选中对应手牌，确认后再点出牌
                      </div>
                      {discardTingOptions.map((opt) => {
                        const isBest =
                          discardTingOptions.length > 1 &&
                          opt.totalRemaining > 0 &&
                          opt.totalRemaining === bestDiscardRemaining;
                        const isFocused = activeDiscardOption?.discardTile === opt.discardTile;
                        return (
                          <button
                            key={opt.discardTile}
                            type="button"
                            onClick={() => selectDiscardOptionTile(opt.discardTile)}
                            className={`flex w-full items-center gap-2 rounded-lg border px-2 py-1.5 text-left transition-colors ${
                              isFocused
                                ? 'border-[#f2cf75] bg-[#362210]'
                                : 'border-[#4a3220] bg-[#1a110b] hover:border-[#cfa859] hover:bg-[#27190f]'
                            }`}
                          >
                            <div className="flex shrink-0 flex-col items-center gap-0.5">
                              <div className="flex items-center gap-1">
                                <span className="text-[10px] font-bold text-[#cbb28f]">打</span>
                                <MahjongTile
                                  code={opt.discardTile}
                                  size="xs"
                                  backStyle={tileBackStyle}
                                  highlighted={isFocused}
                                />
                              </div>
                              <div className="flex items-center gap-1">
                                <span className="font-num text-[9px] font-bold text-[#f0cf7b]">
                                  余{opt.totalRemaining}
                                </span>
                                {isBest && (
                                  <span className="rounded bg-[#c89331] px-1 text-[8px] font-extrabold text-[#1a0f06]">
                                    优
                                  </span>
                                )}
                              </div>
                            </div>

                            <span className="shrink-0 text-xs font-bold text-[#a98d68]">→</span>

                            <div className="flex flex-1 flex-wrap items-center gap-1">
                              {opt.waits.map((w) => {
                                const badge = formatWaitBadge(w);
                                return (
                                  <div
                                    key={w.tile}
                                    className={`flex items-center gap-1 rounded border px-1 py-0.5 ${
                                      w.remaining > 0
                                        ? 'border-[#543a24] bg-[#130c08]'
                                        : 'border-[#33241a] bg-[#120b07]/60 opacity-55'
                                    }`}
                                  >
                                    <MahjongTile code={w.tile} size="xs" backStyle={tileBackStyle} />
                                    <div className="leading-tight">
                                      <div className="font-num text-[9px] font-bold text-[#efdec0]">
                                        余{w.remaining}
                                      </div>
                                      <div className={`text-[8px] font-bold ${badge.cls}`}>
                                        {badge.text}
                                      </div>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {hasTingLightbulb && (
                <button
                  type="button"
                  onClick={() => {
                    setShowTauntWheel(false);
                    setShowTingPopover((v) => !v);
                  }}
                  aria-label={isCurrentTingMode ? '查看当前听口' : '查看可听牌方案'}
                  title={isCurrentTingMode ? '点击查看听口' : '点击查看打哪张可听牌及听口'}
                  className={`th-animate-callout inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-bold transition-all whitespace-nowrap [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-1 [@media(max-height:520px)]:text-[10px] ${
                    showTingPopover
                      ? 'border-[#ffe49c] bg-gradient-to-b from-[#d19a38] to-[#906218] text-[#1a0f07] shadow-[0_0_18px_rgba(245,208,112,0.65)]'
                      : 'border-[#f0cf7b]/85 bg-gradient-to-b from-[#614215]/95 to-[#2d1d09]/95 text-[#ffe9ad] shadow-[0_0_14px_rgba(240,207,123,0.4)] hover:border-[#ffe59e] hover:brightness-110'
                  }`}
                >
                  <Lightbulb
                    className={`h-3.5 w-3.5 shrink-0 ${
                      showTingPopover
                        ? 'fill-[#fff5cc] text-[#1a0f07]'
                        : 'fill-[#f6d26e]/45 text-[#ffe17e]'
                    }`}
                  />
                  <span>{isCurrentTingMode ? '听口' : '可听'}</span>
                  <span
                    className={`font-num rounded px-1 py-[1px] text-[10px] leading-none font-extrabold [@media(max-height:520px)]:hidden ${
                      showTingPopover
                        ? 'bg-[#1a0f07]/20 text-[#1a0f07]'
                        : 'bg-[#f0cf7b]/20 text-[#ffe9ad]'
                    }`}
                  >
                    {isCurrentTingMode ? `余${currentTingTotalRemaining}` : `${discardTingOptions.length}张`}
                  </span>
                </button>
              )}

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
                onClick={() => {
                  setShowTingPopover(false);
                  setShowTauntWheel((v) => !v);
                }}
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
