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
import {
  resolveActionStamp,
  resolveSpecialReactionContext,
  type ActionStampTheme,
} from '../shared/actionStamp';
import {
  computePublicRemainingCount,
  copyTextWithFallback,
  triggerHaptic,
} from '../shared/playAssist';
import {
  CAMERA_25D_PRESET_STOPS,
  DEFAULT_CAMERA_25D_HEIGHT,
  clampCamera25dHeight,
  formatCamera25dHeightLabel,
} from '../shared/camera25d';
import { teahouseAudio } from '../engine/audio';
import { CatAvatar } from './CatAvatar';
import { MahjongTile } from './MahjongTile';
import type {
  ProjectedCenterDialAnchor,
  ProjectedHandTileAnchor,
  ProjectedLabel,
} from '../engine/mahjongSceneController';
import type {
  AIAdviceResult,
  HandTileRiskEntry,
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
  ArrowUpDown,
  Ban,
  Bot,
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
  Maximize2,
  Minimize2,
  Pause,
  RefreshCw,
  Settings,
  Sliders,
  Lightbulb,
  Hand,
  Lock,
  Users,
  WifiOff,
  X,
  LogOut,
} from './icons';

interface GameHudProps {
  gangAction: LastActionAnim | null;
  room: RoomStateSnapshot;
  labels: ProjectedLabel[];
  handActionBottomPx?: number | null;
  handTileAnchors?: ProjectedHandTileAnchor[];
  centerDialAnchor?: ProjectedCenterDialAnchor | null;
  selectedHandKey: string | null;
  onTingMarkersChange?: (active: boolean) => void;
  cameraPreset: CameraPreset;
  camera25dHeight?: number;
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
  onSetCamera25dHeight?: (height: number) => void;
  onToggleTrainingMode: () => void;
  onToggleRevealOpponentHands?: () => void;
  onToggleFocusMode: () => void;
  onToggleMute: () => void;
  onOpenSettings: () => void;
  onOpenPause: () => void;
  /** 围观时工具栏直接给出退出入口，不必先进菜单 */
  onLeaveRoom: () => void;
  onSelectHandKey: (key: string | null) => void;
  onDiscardTile: (tile: TileCode) => boolean | void;
  onSelfAction: (action: SelfAction, tile?: TileCode) => boolean | void;
  onReact: (action: ReactionAction, chiPair?: [TileCode, TileCode]) => boolean | void;
  onOpenFightTarget: (target: { type: 'seat' | 'spectator'; id: string; name: string } | null) => void;
  onTriggerFight: (move: FightMoveId, targetType: 'seat' | 'spectator', targetId: string) => void;
  onParryFight: (fightId: string, counterBrawl: boolean) => void;
  onTriggerTaunt: (tauntId: TauntId, bubbleText: string | null) => void;
  onSelectSpectatorSeat: (seat: number) => boolean | void;
  dismissPopoversSeq?: number;
  skipChiPeng: boolean;
  managedMode: boolean;
  onToggleSkipChiPeng: () => void;
  onToggleManagedMode: () => void;
  isFullscreen?: boolean;
  onToggleFullscreen?: () => void;
  connectionStatus?: { state: 'connected' | 'reconnecting' | 'reconnected'; attempt: number };
  onManualReconnect?: () => void;
  onShowNameplatesChange?: (visible: boolean) => void;
}

const FIGHT_MOVES: { id: FightMoveId; label: string; desc: string; seatOnly?: boolean }[] = [
  { id: 'paper_ball', label: '偷丢纸团', desc: '悄悄砸它一下，它会以为是旁边的猫干的', seatOnly: true },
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
  table25d: '2.5D 雀桌',
  classic: '经典 3D',
  spectator_follow: '侧后观战',
};

const DICE_PIPS: Record<number, [number, number][]> = {
  1: [[50, 50]],
  2: [[28, 28], [72, 72]],
  3: [[26, 26], [50, 50], [74, 74]],
  4: [[28, 28], [72, 28], [28, 72], [72, 72]],
  5: [[26, 26], [74, 26], [50, 50], [26, 74], [74, 74]],
  6: [[28, 24], [72, 24], [28, 50], [72, 50], [28, 76], [72, 76]],
};

/** 传统中式象牙骰子 SVG（红一红四，圆角高光，清晰易读） */
const DiceFace: React.FC<{ value: number; size?: 'sm' | 'md'; delayMs?: number }> = ({
  value,
  size = 'md',
  delayMs = 0,
}) => {
  const v = Math.min(6, Math.max(1, Math.round(value)));
  const pips = DICE_PIPS[v] ?? DICE_PIPS[1];
  const isRed = v === 1 || v === 4;
  const px = size === 'sm' ? 22 : 28;
  const radius = v === 1 ? 14 : 9.2;
  return (
    <span
      className="th-animate-dice inline-flex shrink-0 items-center justify-center rounded-[6px] border border-[#d6be96] bg-gradient-to-b from-[#fffdf7] via-[#f7ecd7] to-[#e4d2b2] shadow-[0_3px_8px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.9)]"
      style={{ width: px, height: px, animationDelay: `${delayMs}ms` }}
      aria-label={`骰子${v}点`}
    >
      <svg viewBox="0 0 100 100" className="h-full w-full">
        {pips.map(([cx, cy], idx) => (
          <circle
            key={idx}
            cx={cx}
            cy={cy}
            r={radius}
            fill={isRed ? '#c62828' : '#1f232a'}
          />
        ))}
      </svg>
    </span>
  );
};

const STAMP_THEME_STYLES: Record<
  ActionStampTheme,
  { shell: string; ring: string; text: string; sub: string }
> = {
  jade: {
    shell: 'border-[#7ed4b4]/90 bg-gradient-to-b from-[#174d3b]/95 to-[#0d2d22]/96 shadow-[0_10px_28px_rgba(14,72,52,0.6)]',
    ring: 'border-[#a2e8ce]/35',
    text: 'text-[#e8fff6]',
    sub: 'text-[#aeead3]',
  },
  teal: {
    shell: 'border-[#7fcad8]/90 bg-gradient-to-b from-[#164b57]/95 to-[#0c2b33]/96 shadow-[0_10px_28px_rgba(14,66,78,0.6)]',
    ring: 'border-[#a3e0eb]/35',
    text: 'text-[#ecfbff]',
    sub: 'text-[#b2e5ef]',
  },
  gold: {
    shell: 'border-[#f1cd77]/95 bg-gradient-to-b from-[#7a4b12]/96 to-[#422507]/96 shadow-[0_12px_32px_rgba(136,84,18,0.62)]',
    ring: 'border-[#fae09f]/45',
    text: 'text-[#fff6dc]',
    sub: 'text-[#f8dc93]',
  },
  violet: {
    shell: 'border-[#e8b0df]/95 bg-gradient-to-b from-[#662356]/96 to-[#34102c]/96 shadow-[0_12px_34px_rgba(116,38,98,0.65)]',
    ring: 'border-[#f5cbee]/45',
    text: 'text-[#fff2fc]',
    sub: 'text-[#f6c5ec]',
  },
  crimson: {
    shell: 'border-[#f4cc72]/95 bg-gradient-to-b from-[#9e1d16]/96 via-[#76130e]/96 to-[#490a07]/96 shadow-[0_14px_38px_rgba(168,26,18,0.72)]',
    ring: 'border-[#fde09b]/55',
    text: 'text-[#fff4d8]',
    sub: 'text-[#ffdf94]',
  },
};

function useTurnClock(
  deadline: number,
  durationSec: number,
  active: boolean,
  clockOffsetMs: number,
  trackProgress = false,
) {
  const read = () => {
    const raw = Math.max(0, deadline - (Date.now() + clockOffsetMs));
    const clampedMs = Math.min(Math.max(1000, durationSec * 1000), raw);
    const sec = Math.ceil(clampedMs / 1000);
    const progress = trackProgress
      ? Math.round(Math.min(1, clampedMs / Math.max(1000, durationSec * 1000)) * 40) / 40
      : 0;
    return { sec, progress, urgent: sec <= 5 && sec > 0 };
  };
  const [clock, setClock] = useState(read);
  useEffect(() => {
    setClock(read());
    if (!active) return;
    const id = window.setInterval(() => {
      const next = read();
      setClock((prev) =>
        prev.sec === next.sec &&
        (!trackProgress || prev.progress === next.progress) &&
        prev.urgent === next.urgent
          ? prev
          : next,
      );
    }, trackProgress ? 320 : 400);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [deadline, durationSec, active, clockOffsetMs, trackProgress]);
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
  const { sec, progress, urgent } = useTurnClock(deadline, durationSec, true, clockOffsetMs, true);
  if (sec <= 0) return null;
  const ringR = 14;
  const ringC = 2 * Math.PI * ringR;
  return (
    <svg
      viewBox="0 0 36 36"
      className="pointer-events-none absolute -inset-[2px] h-[calc(100%+4px)] w-[calc(100%+4px)] -rotate-90"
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
  const { sec, progress, urgent } = useTurnClock(deadline, durationSec, true, clockOffsetMs, true);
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
  className?: string;
  children?: React.ReactNode;
}> = ({ label, subLabel, tone, onClick, disabled, disabledReason, recommended, className, children }) => {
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
      onClick={() => {
        if (disabled) return;
        triggerHaptic(isPass ? 'select' : 'action');
        onClick();
      }}
      className={`th-animate-callout group relative inline-flex items-center justify-center gap-2 sm:gap-2.5 rounded-xl border-2 transition-transform duration-100 active:scale-95 focus-visible:outline-amber-300 ${shellClass} ${
        disabled ? 'cursor-not-allowed opacity-70' : 'hover:-translate-y-0.5'
      } ${
        recommended && !disabled
          ? 'ring-2 ring-[#7cf2be] shadow-[0_0_18px_rgba(92,235,170,0.72)]'
          : ''
      } ${
        isHu
          ? 'h-[66px] min-w-[116px] px-5 sm:min-w-[126px] sm:px-6 max-sm:h-[48px] max-sm:min-w-[88px] max-sm:px-3.5 [@media(max-height:520px)]:h-[44px] [@media(max-height:520px)]:min-w-[74px] [@media(max-height:520px)]:px-3 group-data-[virtual-landscape=true]/stage:h-[44px] group-data-[virtual-landscape=true]/stage:min-w-[74px] group-data-[virtual-landscape=true]/stage:px-3'
          : isPass
            ? 'h-[56px] min-w-[78px] px-4 sm:min-w-[84px] sm:px-4 max-sm:h-[44px] max-sm:min-w-[62px] max-sm:px-3 [@media(max-height:520px)]:h-[40px] [@media(max-height:520px)]:min-w-[54px] [@media(max-height:520px)]:px-2.5 group-data-[virtual-landscape=true]/stage:h-[40px] group-data-[virtual-landscape=true]/stage:min-w-[54px] group-data-[virtual-landscape=true]/stage:px-2.5'
            : 'h-[62px] min-w-[96px] px-4 sm:min-w-[108px] sm:px-5 max-sm:h-[46px] max-sm:min-w-[74px] max-sm:px-3 [@media(max-height:520px)]:h-[42px] [@media(max-height:520px)]:min-w-[64px] [@media(max-height:520px)]:px-2.5 group-data-[virtual-landscape=true]/stage:h-[42px] group-data-[virtual-landscape=true]/stage:min-w-[64px] group-data-[virtual-landscape=true]/stage:px-2.5'
      } ${className ?? ''}`}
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
  inline?: boolean;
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
  inline = false,
  onFight,
  onWatchSeat,
}) => {
  return (
    <div
      className={`pointer-events-auto flex items-center rounded-lg border transition-colors duration-200 ${
        inline
          ? 'gap-1.5 px-2 py-0.5 [@media(max-height:520px)]:gap-1 [@media(max-height:520px)]:px-1.5'
          : 'gap-1.5 px-2 py-1 max-sm:gap-1 max-sm:px-1.5 max-sm:py-0.5 [@media(max-height:760px)]:px-1.5 [@media(max-height:760px)]:py-0.5 [@media(max-height:520px)]:gap-1 [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:py-0.5'
      } ${
        isActiveTurn
          ? 'border-[#e6c46d] bg-[#2c1910]/94 shadow-[0_0_0_1px_rgba(230,196,109,0.28),0_5px_16px_rgba(0,0,0,0.52)]'
          : isWatchedSeat
            ? 'border-[#7bc2a4] bg-[#142c22]/92 shadow-lg'
            : 'border-[#c9a45c]/30 bg-[#180f0a]/86 shadow-md'
      }`}
    >
      <div className={`relative shrink-0 ${inline ? '' : 'max-sm:scale-90 [@media(max-height:520px)]:scale-90'}`}>
        <CatAvatar
          cat={player.catConfig}
          paperStripCount={player.paperStripCount}
          size={inline ? 20 : compact ? 24 : 30}
          highlight={isActiveTurn}
        />
        {isActiveTurn && (
          <SeatCountdownRing
            deadline={turnDeadline}
            durationSec={turnDurationSec}
            clockOffsetMs={clockOffsetMs}
          />
        )}
      </div>

      {inline ? (
        <div className="flex min-w-0 items-center gap-1 leading-none">
          <span
            className={`inline-flex h-4 min-w-[16px] items-center justify-center rounded px-1 font-display text-[10px] font-bold ${
              isDealer ? 'bg-[#a62a22] text-[#fff2d2]' : 'bg-[#2f1e14] text-[#d6b36a]'
            }`}
          >
            {isDealer ? '庄' : WIND_NAMES[player.seatIndex]}
          </span>
          <span className="max-w-[68px] truncate text-[11px] font-bold text-[#f8eedb] max-sm:max-w-[48px] max-sm:text-[10px]">
            {player.catConfig.name}
          </span>
          <span className="font-num text-[10px] font-semibold text-[#d9c198] whitespace-nowrap">
            {player.score}分
          </span>
          {isActiveTurn && (
            <SeatCountdownBadge
              deadline={turnDeadline}
              durationSec={turnDurationSec}
              clockOffsetMs={clockOffsetMs}
            />
          )}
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
      ) : (
        <div className="min-w-0 leading-tight">
          <div className="flex items-center gap-1">
            <span
              className={`inline-flex h-4 min-w-[16px] items-center justify-center rounded px-1 font-display text-[10px] font-bold ${
                isDealer ? 'bg-[#a62a22] text-[#fff2d2]' : 'bg-[#2f1e14] text-[#d6b36a]'
              }`}
            >
              {isDealer ? '庄' : WIND_NAMES[player.seatIndex]}
            </span>
            <span className="max-w-[78px] truncate text-xs font-bold text-[#f8eedb] max-sm:max-w-[46px] max-sm:text-[10px] [@media(max-height:520px)]:max-w-[54px] [@media(max-height:520px)]:text-[10px]">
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
      )}

      {isSpectatorViewer && onWatchSeat && (
        <button
          type="button"
          onClick={onWatchSeat}
          className={`ml-0.5 rounded px-1.5 py-0.5 text-[10px] font-bold whitespace-nowrap transition-colors ${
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
          className={`ml-0.5 inline-flex items-center gap-0.5 rounded border border-[#a83b32]/65 bg-[#6e1f19] text-[10px] font-semibold text-[#ffe8c7] transition-colors hover:bg-[#8d2921] whitespace-nowrap ${
            inline ? 'p-1' : 'px-1.5 py-1 max-sm:px-1 [@media(max-height:520px)]:px-1'
          }`}
        >
          <Swords className="h-3 w-3" />
          {!inline && <span className="max-sm:hidden [@media(max-height:520px)]:hidden">互动</span>}
        </button>
      )}
    </div>
  );
};

export const GameHud: React.FC<GameHudProps> = React.memo(({
  gangAction,
  room,
  labels,
  handActionBottomPx = null,
  handTileAnchors = [],
  centerDialAnchor = null,
  selectedHandKey,
  onTingMarkersChange,
  cameraPreset,
  camera25dHeight = DEFAULT_CAMERA_25D_HEIGHT,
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
  onSetCamera25dHeight,
  onToggleTrainingMode,
  onToggleRevealOpponentHands,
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
  dismissPopoversSeq = 0,
  skipChiPeng,
  managedMode,
  onToggleSkipChiPeng,
  onToggleManagedMode,
  isFullscreen = false,
  onToggleFullscreen,
  connectionStatus,
  onManualReconnect,
  onShowNameplatesChange,
}) => {
  const [discard, setDiscard] = useState<RoomStateSnapshot['lastDiscard']>(null);
  const [visibleAnimId, setVisibleAnimId] = useState<number | null>(null);
  const [nnAdvice, setNnAdvice] = useState<AIAdviceResult | null>(null);
  const [nnAdviceShowPanel, setNnAdviceShowPanel] = useState(false);
  const [nnAdviceLoading, setNnAdviceLoading] = useState(false);
  const [nnAdviceError, setNnAdviceError] = useState<string | null>(null);
  const [nnAdviceDismissedTurn, setNnAdviceDismissedTurn] = useState<number | null>(null);
  const [tileRadar, setTileRadar] = useState<TileReadingRadar | null>(null);
  const [tileRadarLoading, setTileRadarLoading] = useState(false);
  const [submittedTurnId, setSubmittedTurnId] = useState<number | null>(null);

  useEffect(() => {
    setNnAdvice(null);
    setNnAdviceShowPanel(false);
    setNnAdviceError(null);
    setNnAdviceLoading(false);
    setNnAdviceDismissedTurn(null);
    setTileRadar(null);
    setTileRadarLoading(false);
    setSubmittedTurnId(null);
  }, [room.turnId, room.turnPhase, room.phase, room.roomCode, room.lastAnim?.id]);

  useEffect(() => {
    if (submittedTurnId === null) return;
    const timer = window.setTimeout(() => setSubmittedTurnId(null), 2200);
    return () => window.clearTimeout(timer);
  }, [submittedTurnId]);

  const isActionSubmitted = submittedTurnId === room.turnId;

  const handleSelfActionClick = useCallback(
    (action: SelfAction, tile?: TileCode) => {
      if (action !== 'midway_sixi' && submittedTurnId === room.turnId) return;
      const sent = onSelfAction(action, tile);
      if (sent === false) return;
      if (action !== 'midway_sixi') setSubmittedTurnId(room.turnId);
    },
    [submittedTurnId, room.turnId, onSelfAction],
  );

  const handleReactClick = useCallback(
    (action: ReactionAction, chiPair?: [TileCode, TileCode]) => {
      if (submittedTurnId === room.turnId) return;
      const sent = onReact(action, chiPair);
      if (sent === false) return;
      setSubmittedTurnId(room.turnId);
    },
    [submittedTurnId, room.turnId, onReact],
  );

  // 仅单人练习局开放 AI 训练 / AI 一选 / 读牌雷达；好友开黑包厢全程禁用
  const aiAssistAllowed = room.isSinglePlayer;

  const handleRequestNNAdvice = useCallback(
    async (openPanel = true) => {
      if (!aiAssistAllowed) return;
      const reqTurnId = room.turnId;
      if (openPanel) {
        setNnAdviceDismissedTurn(null);
        setNnAdviceShowPanel(true);
      }
      setNnAdviceLoading(true);
      setNnAdviceError(null);
      try {
        const res = await api.getRoomAIAdvice(room.roomCode);
        if (res.advice.turnId === reqTurnId) {
          setNnAdvice(res.advice);
        }
      } catch (err) {
        if (openPanel) {
          setNnAdviceError(err instanceof Error ? err.message : '获取 AI 一选失败');
        }
      } finally {
        setNnAdviceLoading(false);
      }
    },
    [aiAssistAllowed, room.roomCode, room.turnId],
  );

  const handleRequestTileRadar = useCallback(async () => {
    if (!aiAssistAllowed) return;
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
  }, [aiAssistAllowed, room.roomCode, room.turnId, tileRadar]);
  const [showTauntWheel, setShowTauntWheel] = useState(false);
  const [showTingPopover, setShowTingPopover] = useState(false);
  const [showGearMenu, setShowGearMenu] = useState(false);
  const [show25dNameplates, setShow25dNameplates] = useState(false);
  const [pendingSpectatorSeat, setPendingSpectatorSeat] = useState<number | null>(null);
  const [copiedRoom, setCopiedRoom] = useState(false);
  const [copyFallbackText, setCopyFallbackText] = useState<string | null>(null);

  useEffect(() => {
    setPendingSpectatorSeat(null);
  }, [room.viewerSeat, room.viewerRole, room.roomCode]);

  useEffect(() => {
    if (pendingSpectatorSeat === null) return;
    const timer = window.setTimeout(() => setPendingSpectatorSeat(null), 2500);
    return () => window.clearTimeout(timer);
  }, [pendingSpectatorSeat]);

  const handleWatchSeatClick = useCallback(
    (seat: number) => {
      if (seat === room.viewerSeat && room.viewerRole === 'spectator') return;
      const sent = onSelectSpectatorSeat(seat);
      if (sent === false) return;
      setPendingSpectatorSeat(seat);
    },
    [room.viewerSeat, room.viewerRole, onSelectSpectatorSeat],
  );

  const showNameplates = cameraPreset !== 'table25d' || show25dNameplates;

  useEffect(() => {
    onShowNameplatesChange?.(showNameplates);
  }, [onShowNameplatesChange, showNameplates]);

  useEffect(() => {
    if (dismissPopoversSeq <= 0) return;
    setShowTauntWheel(false);
    setShowTingPopover(false);
    setShowGearMenu(false);
    setTileRadar(null);
    setCopyFallbackText(null);
  }, [dismissPopoversSeq]);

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
    // 短促清晰地落在中央骰子区，迅速收起不滞留挡牌；下一张牌打出时会直接替换
    const timer = window.setTimeout(() => setDiscard(null), discard.dice ? 2000 : 1050);
    return () => clearTimeout(timer);
  }, [discard]);

  const [activeStamp, setActiveStamp] = useState<{
    id: number;
    seat: number;
    dice?: [number, number];
    stamp: string;
    subtitle?: string;
    theme: ActionStampTheme;
    highImpact: boolean;
  } | null>(null);

  useEffect(() => {
    if (room.phase !== 'playing') {
      setVisibleAnimId(null);
      setActiveStamp(null);
      return;
    }
    const source =
      gangAction && (!room.lastAnim || gangAction.id >= room.lastAnim.id)
        ? gangAction
        : room.lastAnim;
    const desc = resolveActionStamp(source);
    if (!source || !desc) {
      setVisibleAnimId(null);
      return;
    }
    const id = source.id;
    setVisibleAnimId(id);
    setActiveStamp({
      id,
      seat: source.seat,
      dice: source.dice,
      stamp: desc.stamp,
      subtitle: desc.subtitle,
      theme: desc.theme,
      highImpact: desc.highImpact,
    });
    const timer = window.setTimeout(() => {
      setVisibleAnimId((cur) => (cur === id ? null : cur));
      setActiveStamp((cur) => (cur?.id === id ? null : cur));
    }, desc.durationMs);
    return () => window.clearTimeout(timer);
  }, [
    gangAction?.id,
    room.lastAnim?.id,
    room.lastAnim?.label,
    room.lastAnim?.type,
    room.phase,
  ]);

  const myPlayer = room.viewerRole === 'player' ? room.players[room.viewerSeat] : null;
  const isMyDiscardTurn =
    room.phase === 'playing' &&
    room.turnPhase === 'discard' &&
    room.viewerRole === 'player' &&
    room.currentTurnSeat === room.viewerSeat;

  const hasKaiShaiReveal = Boolean(
    isMyDiscardTurn && myPlayer?.gangRevealTiles && myPlayer.gangRevealTiles.length > 0,
  );

  const specialReaction = useMemo(
    () => resolveSpecialReactionContext(room.myReaction),
    [room.myReaction],
  );

  useEffect(() => {
    if (room.phase !== 'playing' || !room.myReaction) return;
    if (specialReaction.kind === 'gang_pao' || specialReaction.kind === 'rob') {
      teahouseAudio.playGangPaoAlert();
    }
  }, [room.phase, room.turnId, specialReaction.kind, Boolean(room.myReaction)]);

  // 开骰不能胡时服务端会立即落河并推进摸牌，独立事件保留本次亮牌，重连时以快照恢复。
  const liveGang = room.lastAnim?.type === 'gang' ? room.lastAnim : null;
  const gang = gangAction ?? (liveGang && (liveGang.id === visibleAnimId || hasKaiShaiReveal) ? liveGang : null);
  const gangPlayer = gang && room.players[gang.seat];
  const revealed = hasKaiShaiReveal ? myPlayer!.gangRevealTiles! : gang?.gangTiles ?? [];

  // 听牌辅助两级缓存：先按本人手牌/副露/卡摸签名计算听口结构，再按公开可见牌轻量扣减余张（对手每次摸打不再重跑 378 次 evaluateHu）
  const myHandTingSig = useMemo(() => {
    if (
      !showTingHelper ||
      room.phase !== 'playing' ||
      room.viewerRole !== 'player' ||
      !myPlayer?.hand ||
      hasKaiShaiReveal
    ) {
      return '';
    }
    const locked = myPlayer.mustDiscardDrawnTile || myPlayer.isKaiShaiLocked ? 1 : 0;
    const meldsSig = myPlayer.melds.map((m) => `${m.type}:${m.tiles.join(',')}`).join('|');
    return [
      myPlayer.hand.join(','),
      myPlayer.drawnTile ?? -1,
      meldsSig,
      room.settings.kamoMode ? 1 : 0,
      isMyDiscardTurn ? 1 : 0,
      locked,
      room.mySelfActions?.canHu ? 1 : 0,
    ].join('#');
  }, [
    showTingHelper,
    room.phase,
    room.viewerRole,
    myPlayer?.hand,
    myPlayer?.drawnTile,
    myPlayer?.melds,
    myPlayer?.mustDiscardDrawnTile,
    myPlayer?.isKaiShaiLocked,
    room.settings.kamoMode,
    isMyDiscardTurn,
    room.mySelfActions?.canHu,
    hasKaiShaiReveal,
  ]);

  const baseTingCalc = useMemo(() => {
    if (!myHandTingSig || !myPlayer?.hand) {
      return { baseWaits: [] as ReturnType<typeof calculateTingInfo>, baseDiscardOpts: [] as DiscardTingOption[] };
    }
    const baseHand = [...myPlayer.hand];
    const fullHand = myPlayer.drawnTile !== null ? [...baseHand, myPlayer.drawnTile] : baseHand;
    const lockedHand = Boolean(myPlayer.mustDiscardDrawnTile || myPlayer.isKaiShaiLocked);
    if (isMyDiscardTurn && !lockedHand && !room.mySelfActions?.canHu && fullHand.length % 3 === 2) {
      return {
        baseWaits: [],
        baseDiscardOpts: calculateDiscardTingOptions(fullHand, myPlayer.melds, [], room.settings.kamoMode),
      };
    }
    if (baseHand.length % 3 === 1 && (lockedHand || fullHand.length % 3 === 1)) {
      return {
        baseWaits: calculateTingInfo(baseHand, myPlayer.melds, [], room.settings.kamoMode),
        baseDiscardOpts: [],
      };
    }
    return { baseWaits: [], baseDiscardOpts: [] };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [myHandTingSig]);

  const visibleCountsSig = useMemo(() => {
    if (baseTingCalc.baseWaits.length === 0 && baseTingCalc.baseDiscardOpts.length === 0) return '';
    const counts = new Uint8Array(27);
    const mySeatIdx = myPlayer?.seatIndex ?? -1;
    for (const p of room.players) {
      for (const d of p.discards) if (d >= 0 && d < 27) counts[d]++;
      if (p.gangRevealTiles) for (const g of p.gangRevealTiles) if (g >= 0 && g < 27) counts[g]++;
      if (p.seatIndex !== mySeatIdx && p.qishouRevealTiles) {
        for (const q of p.qishouRevealTiles) if (q >= 0 && q < 27) counts[q]++;
      }
      for (const m of p.melds) {
        for (const mt of m.tiles) if (mt >= 0 && mt < 27) counts[mt]++;
      }
    }
    return counts.join(',');
  }, [baseTingCalc, room.players, myPlayer?.seatIndex]);

  const { currentTingList, discardTingOptions, discardTingMap } = useMemo(() => {
    const emptyMap = new Map<TileCode, DiscardTingOption>();
    if (!visibleCountsSig) {
      return { currentTingList: [], discardTingOptions: [], discardTingMap: emptyMap };
    }
    const vis = visibleCountsSig.split(',').map(Number);

    if (baseTingCalc.baseDiscardOpts.length > 0) {
      const options: DiscardTingOption[] = baseTingCalc.baseDiscardOpts.map((opt) => {
        let totalRemaining = 0;
        const waits = opt.waits.map((w) => {
          const rem = Math.max(0, w.remaining - (vis[w.tile] ?? 0));
          totalRemaining += rem;
          return { ...w, remaining: rem };
        });
        return { ...opt, waits, totalRemaining };
      });
      options.sort(
        (a, b) =>
          b.totalRemaining - a.totalRemaining ||
          Number(b.hasDaHu) - Number(a.hasDaHu) ||
          b.waits.length - a.waits.length ||
          a.discardTile - b.discardTile,
      );
      const map = new Map<TileCode, DiscardTingOption>();
      for (const opt of options) map.set(opt.discardTile, opt);
      return { currentTingList: [], discardTingOptions: options, discardTingMap: map };
    }

    if (baseTingCalc.baseWaits.length > 0) {
      const waits = baseTingCalc.baseWaits.map((w) => ({
        ...w,
        remaining: Math.max(0, w.remaining - (vis[w.tile] ?? 0)),
      }));
      return { currentTingList: waits, discardTingOptions: [], discardTingMap: emptyMap };
    }

    return { currentTingList: [], discardTingOptions: [], discardTingMap: emptyMap };
  }, [baseTingCalc, visibleCountsSig]);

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

  // 仅点击选中手牌时弹出底部余张/听口浮卡，避免鼠标扫过手牌时反复闪烁遮挡摸牌与副露
  const focusedTileCode = useMemo<TileCode | null>(() => {
    if (!myPlayer?.hand || !selectedHandKey) return null;
    if (selectedHandKey === 'drawn') return myPlayer.drawnTile;
    if (selectedHandKey.startsWith('h:')) return myPlayer.hand[Number(selectedHandKey.slice(2))] ?? null;
    return null;
  }, [myPlayer?.hand, myPlayer?.drawnTile, selectedHandKey]);

  const activeDiscardOption = useMemo(() => {
    if (!hasTingMarkers || focusedTileCode === null) return null;
    return discardTingMap.get(focusedTileCode) ?? null;
  }, [hasTingMarkers, focusedTileCode, discardTingMap]);

  const activeNNAdvice =
    aiAssistAllowed && nnAdvice && nnAdvice.turnId === room.turnId && room.phase === 'playing'
      ? nnAdvice
      : null;
  const showNNAdvicePanel = Boolean(
    activeNNAdvice &&
      (trainingMode || nnAdviceShowPanel) &&
      nnAdviceDismissedTurn !== room.turnId,
  );
  const activeTileRadar =
    aiAssistAllowed && tileRadar && tileRadar.turnId === room.turnId && room.phase === 'playing'
      ? tileRadar
      : null;
  const nnTop1 = showNNAdvicePanel ? (activeNNAdvice?.candidates[0] ?? null) : null;

  const activeDangerHandTiles = useMemo<HandTileRiskEntry[]>(() => {
    if (!aiAssistAllowed || room.phase !== 'playing' || room.viewerRole !== 'player' || !isMyDiscardTurn) {
      return [];
    }
    if (activeTileRadar && activeTileRadar.dangerHandTiles.length > 0) {
      return activeTileRadar.dangerHandTiles;
    }
    return activeNNAdvice?.dangerHandTiles ?? [];
  }, [aiAssistAllowed, room.phase, room.viewerRole, isMyDiscardTurn, activeTileRadar, activeNNAdvice]);

  const dangerTileMap = useMemo(() => {
    const map = new Map<TileCode, HandTileRiskEntry>();
    for (const entry of activeDangerHandTiles) {
      map.set(entry.tile, entry);
    }
    return map;
  }, [activeDangerHandTiles]);

  const canRequestNNAdvice = Boolean(
    aiAssistAllowed &&
      room.phase === 'playing' &&
      room.viewerRole === 'player' &&
      (isMyDiscardTurn ||
        Boolean(room.myReaction) ||
        (room.turnPhase === 'qishou' && Boolean(room.myQishouTypes?.length)) ||
        (room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat)),
  );

  // 单人练习局自动请求：训练模式开时展示 AI 一选+危险张；训练模式关时仅在出牌回合静默拉取手牌危险张预警
  useEffect(() => {
    if (
      !aiAssistAllowed ||
      activeNNAdvice ||
      nnAdviceLoading ||
      nnAdviceError
    ) {
      return;
    }
    if (trainingMode && canRequestNNAdvice && nnAdviceDismissedTurn !== room.turnId) {
      void handleRequestNNAdvice(true);
      return;
    }
    if (!trainingMode && isMyDiscardTurn && room.phase === 'playing' && room.viewerRole === 'player') {
      void handleRequestNNAdvice(false);
    }
  }, [
    aiAssistAllowed,
    trainingMode,
    canRequestNNAdvice,
    isMyDiscardTurn,
    room.phase,
    room.viewerRole,
    activeNNAdvice,
    nnAdviceLoading,
    nnAdviceError,
    nnAdviceDismissedTurn,
    room.turnId,
    handleRequestNNAdvice,
  ]);

  const hasHandTopMarkers =
    hasTingMarkers || Boolean(nnTop1?.actionType === 'discard') || dangerTileMap.size > 0;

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

  const handleCopyInvite = async () => {
    const url = `${window.location.origin}${window.location.pathname}?room=${room.roomCode}`;
    const ok = await copyTextWithFallback(url);
    if (ok) {
      setCopyFallbackText(null);
      setCopiedRoom(true);
      window.setTimeout(() => setCopiedRoom(false), 1600);
    } else {
      setCopyFallbackText(url);
    }
  };

  const seatAtLocal = (localOffset: number) =>
    room.players[(room.viewerSeat + localOffset) % 4];
  const selfSeatPlayer = seatAtLocal(0);
  const rightSeatPlayer = seatAtLocal(1);
  const topSeatPlayer = seatAtLocal(2);
  const leftSeatPlayer = seatAtLocal(3);

  const nextCameraPreset: CameraPreset =
    room.viewerRole === 'spectator'
      ? cameraPreset === 'spectator_follow'
        ? 'table25d'
        : 'spectator_follow'
      : cameraPreset === 'table25d'
        ? 'classic'
        : 'table25d';

  const activeCameraLabel = CAMERA_LABEL_MAP[cameraPreset] ?? '2.5D 雀桌';
  const nextCameraLabel = CAMERA_LABEL_MAP[nextCameraPreset];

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

      {/* ==================== 顶部极简悬浮条（贴近屏幕四角，不挤入对手牌区；全部快捷配置收纳至右侧齿轮菜单） ==================== */}
      <div className="th-safe-top th-safe-x pointer-events-none relative z-30 flex w-full items-start justify-between gap-2 px-3 pt-1.5 max-sm:gap-1 max-sm:px-1.5 max-sm:pt-1 [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:pt-1 group-data-[virtual-landscape=true]/stage:px-2 group-data-[virtual-landscape=true]/stage:pt-1">
        <div className="pointer-events-auto flex min-w-0 flex-wrap items-center gap-1.5 max-sm:gap-1">
          <div className="th-pill flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs max-sm:gap-1 max-sm:px-1.5 max-sm:py-0.5 max-sm:text-[10px] [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:py-0.5 [@media(max-height:520px)]:text-[10px]">
            <span className="font-display font-bold text-[#f4e4c4] whitespace-nowrap">
              {Math.max(1, room.roundNumber)}/{room.settings.totalRounds ?? 4}局
            </span>
            <span className="text-[#6f5840]">·</span>
            <span className="text-[#d6c2a2] whitespace-nowrap">
              余<strong className="font-num mx-0.5 text-[#f2ce72]">{room.wallRemaining}</strong>张
            </span>
            <span className="hidden text-[#6f5840] sm:inline [@media(max-height:520px)]:hidden group-data-[virtual-landscape=true]/stage:hidden">·</span>
            <span className="font-num hidden text-[#cbb697] whitespace-nowrap sm:inline [@media(max-height:520px)]:hidden group-data-[virtual-landscape=true]/stage:hidden">
              扎{room.settings.birdCount}鸟
            </span>
            <span className="hidden text-[#6f5840] sm:inline [@media(max-height:520px)]:inline group-data-[virtual-landscape=true]/stage:inline">·</span>
            <span
              className={`hidden font-semibold whitespace-nowrap sm:inline [@media(max-height:520px)]:inline group-data-[virtual-landscape=true]/stage:inline ${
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
              onClick={() => void handleCopyInvite()}
              title={`房间号 ${room.roomCode}（点击复制邀请链接）`}
              className="th-pill inline-flex items-center gap-1 rounded-lg px-2 py-1 font-num text-xs text-[#f0d48f] hover:border-[#dfc070] whitespace-nowrap max-sm:min-h-[28px] max-sm:px-1.5 max-sm:py-0.5 max-sm:text-[10px] [@media(max-height:520px)]:hidden group-data-[virtual-landscape=true]/stage:hidden"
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

        <div className="pointer-events-auto relative flex shrink-0 items-center gap-1.5">
          {room.viewerRole === 'spectator' && (
            <button
              type="button"
              onClick={onLeaveRoom}
              aria-label="退出围观"
              title="退出围观，返回大厅"
              className="th-btn-primary inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-bold whitespace-nowrap max-sm:px-2 max-sm:py-0.5 max-sm:text-[11px]"
            >
              <LogOut className="h-3.5 w-3.5" />
              退出围观
            </button>
          )}

          {room.viewerRole === 'player' && aiAssistAllowed && onToggleRevealOpponentHands && (
            <button
              type="button"
              data-testid="hud-reveal-opponents-toggle"
              onClick={onToggleRevealOpponentHands}
              aria-pressed={Boolean(room.settings.revealOpponentHands)}
              title={
                room.settings.revealOpponentHands
                  ? '单人练习明牌已开启（点击恢复隐藏对手手牌）'
                  : '单人练习：点击直接显示三家对手手牌'
              }
              className={`th-pill inline-flex h-8 items-center gap-1 rounded-lg px-2 text-xs font-bold transition-colors whitespace-nowrap max-sm:h-7 max-sm:px-1.5 max-sm:text-[10px] [@media(max-height:520px)]:h-7 [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:text-[10px] ${
                room.settings.revealOpponentHands
                  ? 'border-[#e6c46d]/85 bg-[#3d2810]/95 text-[#ffe8ab]'
                  : 'text-[#dfd0b8] hover:border-[#dfc070]'
              }`}
            >
              {room.settings.revealOpponentHands ? (
                <Eye className="h-3.5 w-3.5 text-[#f2cd72]" />
              ) : (
                <EyeOff className="h-3.5 w-3.5 text-[#bba486]" />
              )}
              <span>{room.settings.revealOpponentHands ? '明牌中' : '看对手牌'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setShowGearMenu((v) => !v)}
            aria-label="快捷配置与设置"
            aria-expanded={showGearMenu}
            title="快捷配置与设置"
            className={`th-pill inline-flex h-8 w-8 items-center justify-center rounded-lg transition-colors max-sm:h-7 max-sm:w-7 [@media(max-height:520px)]:h-7 [@media(max-height:520px)]:w-7 ${
              showGearMenu
                ? 'border-[#e6c46d]/85 bg-[#332110]/95 text-[#ffe8ab]'
                : 'text-[#efe0c4] hover:border-[#dfc070]'
            }`}
          >
            <Settings className={`h-4 w-4 text-[#dfc070] transition-transform duration-150 ${showGearMenu ? 'rotate-45' : ''}`} />
          </button>

          {showGearMenu && (
            <div
              role="dialog"
              aria-label="牌局快捷配置"
              className="th-panel th-animate-callout teahouse-scroll absolute right-0 top-full z-40 mt-1.5 max-h-[calc(100vh-52px)] w-64 overflow-y-auto rounded-xl border-[#7c5b34]/90 bg-[#1a110b]/96 p-3 shadow-2xl"
            >
              <div className="mb-2.5 flex items-center justify-between border-b border-[#3d291a] pb-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold text-[#f3dfb6]">
                  <Settings className="h-3.5 w-3.5 text-[#dfc070]" />
                  牌局配置
                </span>
                <button
                  type="button"
                  onClick={() => setShowGearMenu(false)}
                  aria-label="关闭配置菜单"
                  className="rounded p-0.5 text-[#bfa88a] hover:bg-[#322014] hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="space-y-2.5">
                {/* 视角切换 */}
                <button
                  type="button"
                  onClick={() => onSetCameraPreset(nextCameraPreset)}
                  className="flex w-full items-center justify-between rounded-lg border border-[#4a3220] bg-[#24160e] px-2.5 py-1.5 text-xs text-[#efe0c4] transition-colors hover:border-[#d6b262]/70 hover:bg-[#301e13]"
                >
                  <span className="inline-flex items-center gap-1.5 font-semibold">
                    <Camera className="h-3.5 w-3.5 text-[#dfc070]" />
                    视角：{activeCameraLabel}
                  </span>
                  <span className="rounded bg-[#3a2517] px-1.5 py-0.5 text-[10px] font-bold text-[#e6c474]">
                    切 {nextCameraLabel}
                  </span>
                </button>

                {/* 2.5D 镜头高度 */}
                {cameraPreset === 'table25d' && onSetCamera25dHeight && (
                  <div className="rounded-lg border border-[#3d2819] bg-[#140c08]/90 p-2">
                    <div className="mb-1.5 flex items-center justify-between text-[11px]">
                      <span className="inline-flex items-center gap-1 font-semibold text-[#e6cfa3]">
                        <ArrowUpDown className="h-3 w-3 text-[#dfc070]" />
                        2.5D 镜头高度
                      </span>
                      <span className="font-num font-semibold text-[#e6c982]">
                        {formatCamera25dHeightLabel(camera25dHeight)} · {Math.round(camera25dHeight * 100)}%
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] text-[#a79075]">低</span>
                      <input
                        type="range"
                        aria-label="2.5D 实时高度滑条"
                        min={0}
                        max={1}
                        step={0.02}
                        value={camera25dHeight}
                        onChange={(e) => onSetCamera25dHeight(clampCamera25dHeight(Number(e.target.value)))}
                        className="flex-1 accent-[#d6ad58]"
                      />
                      <span className="text-[10px] text-[#a79075]">高</span>
                    </div>
                    <div className="mt-1.5 grid grid-cols-3 gap-1">
                      {CAMERA_25D_PRESET_STOPS.map((stop) => {
                        const active = Math.abs(camera25dHeight - stop.height) <= 0.08;
                        return (
                          <button
                            key={stop.id}
                            type="button"
                            onClick={() => onSetCamera25dHeight(stop.height)}
                            className={`rounded-md py-1 text-[10px] font-semibold transition-colors ${
                              active
                                ? 'bg-[#c99b44] text-[#1a1008]'
                                : 'bg-[#26180f] text-[#bca587] hover:bg-[#382316]'
                            }`}
                          >
                            {stop.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* 常用快捷开关 */}
                <div className="grid grid-cols-2 gap-1.5">
                  {cameraPreset === 'table25d' && (
                    <button
                      type="button"
                      onClick={() => setShow25dNameplates((v) => !v)}
                      className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-semibold transition-colors ${
                        show25dNameplates
                          ? 'border-[#e6c46d]/75 bg-[#332110]/92 text-[#ffe59e]'
                          : 'border-[#4a3220] bg-[#24160e] text-[#dfd0b8] hover:border-[#dfc070]/60'
                      }`}
                    >
                      <Users className="h-3.5 w-3.5 text-[#dfc070]" />
                      <span>{show25dNameplates ? '名牌显示' : '名牌隐藏'}</span>
                    </button>
                  )}

                  {room.viewerRole === 'player' && aiAssistAllowed && (
                    <>
                      <button
                        type="button"
                        onClick={onToggleTrainingMode}
                        className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-bold transition-colors ${
                          trainingMode
                            ? 'border-[#6ad0a4]/75 bg-[#163f2e]/95 text-[#bff8de]'
                            : 'border-[#4a3220] bg-[#24160e] text-[#dfd0b8] hover:border-[#dfc070]/60'
                        }`}
                      >
                        <Lightbulb className="h-3.5 w-3.5" />
                        <span>AI 训练</span>
                      </button>
                      {onToggleRevealOpponentHands && (
                        <button
                          type="button"
                          onClick={onToggleRevealOpponentHands}
                          className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-bold transition-colors ${
                            room.settings.revealOpponentHands
                              ? 'border-[#e6c46d]/80 bg-[#3d2810]/95 text-[#ffe8ab]'
                              : 'border-[#4a3220] bg-[#24160e] text-[#dfd0b8] hover:border-[#dfc070]/60'
                          }`}
                        >
                          {room.settings.revealOpponentHands ? (
                            <Eye className="h-3.5 w-3.5 text-[#f2cd72]" />
                          ) : (
                            <EyeOff className="h-3.5 w-3.5" />
                          )}
                          <span>{room.settings.revealOpponentHands ? '对手明牌' : '看对手牌'}</span>
                        </button>
                      )}
                      {room.phase === 'playing' && (
                        <button
                          type="button"
                          disabled={tileRadarLoading}
                          onClick={() => {
                            setShowGearMenu(false);
                            void handleRequestTileRadar();
                          }}
                          className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-semibold transition-colors disabled:opacity-60 ${
                            activeTileRadar
                              ? 'border-[#7cc4ff] bg-[#164166] text-[#e6f5ff]'
                              : 'border-[#4a3220] bg-[#24160e] text-[#b8dffb] hover:border-[#7cc4ff]/70'
                          }`}
                        >
                          <Activity className="h-3.5 w-3.5" />
                          <span>读牌雷达</span>
                        </button>
                      )}
                    </>
                  )}

                  {onToggleFullscreen && (
                    <button
                      type="button"
                      onClick={onToggleFullscreen}
                      className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-semibold transition-colors ${
                        isFullscreen
                          ? 'border-[#e6c46d]/75 bg-[#332110]/92 text-[#ffe59e]'
                          : 'border-[#4a3220] bg-[#24160e] text-[#dfd0b8] hover:border-[#dfc070]/60'
                      }`}
                    >
                      {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                      <span>{isFullscreen ? '退出全屏' : '全屏'}</span>
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={onToggleFocusMode}
                    className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-semibold transition-colors ${
                      focusMode
                        ? 'border-[#7ec4a8]/65 bg-[#1b3a2d]/90 text-[#b7f3da]'
                        : 'border-[#4a3220] bg-[#24160e] text-[#dfd0b8] hover:border-[#dfc070]/60'
                    }`}
                  >
                    {focusMode ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                    <span>专注模式</span>
                  </button>

                  <button
                    type="button"
                    onClick={onToggleMute}
                    className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-2 py-1.5 text-xs font-semibold transition-colors ${
                      muted
                        ? 'border-[#b84c42]/70 bg-[#3a1714]/90 text-[#ffb8b0]'
                        : 'border-[#4a3220] bg-[#24160e] text-[#dfd0b8] hover:border-[#dfc070]/60'
                    }`}
                  >
                    {muted ? <VolumeX className="h-3.5 w-3.5 text-[#eb786e]" /> : <Volume2 className="h-3.5 w-3.5 text-[#dfc070]" />}
                    <span>{muted ? '已静音' : '声音开启'}</span>
                  </button>
                </div>

                {/* 详细设置与茶馆菜单 */}
                <div className="grid grid-cols-2 gap-1.5 border-t border-[#3d291a] pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      setShowGearMenu(false);
                      onOpenSettings();
                    }}
                    className="th-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs font-semibold"
                  >
                    <Sliders className="h-3.5 w-3.5 text-[#dfc070]" />
                    <span>详细设置</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setShowGearMenu(false);
                      onOpenPause();
                    }}
                    className="th-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-xs font-semibold"
                  >
                    <Pause className="h-3.5 w-3.5 text-[#dfc070]" />
                    <span>茶馆菜单</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 断线重连提示 / 移动端邀请链接降级复制条 */}
      {(connectionStatus?.state === 'reconnecting' ||
        connectionStatus?.state === 'reconnected' ||
        copyFallbackText) && (
        <div className="pointer-events-none fixed inset-x-3 top-[46px] z-30 flex flex-col items-center gap-1.5">
          {connectionStatus?.state === 'reconnecting' && (
            <div
              role="status"
              className="th-panel pointer-events-auto flex items-center gap-2 rounded-lg border-[#e6a44e]/85 bg-[#2e1a0d]/96 px-3 py-1.5 text-xs text-[#ffe3b0] shadow-xl"
            >
              <WifiOff className="h-3.5 w-3.5 shrink-0 text-[#f39b6d]" />
              <span>连接中断，正在重连（第 {Math.max(1, connectionStatus.attempt)} 次）…</span>
              {onManualReconnect && (
                <button
                  type="button"
                  onClick={onManualReconnect}
                  className="inline-flex items-center gap-1 rounded border border-[#e6c46d]/70 bg-[#462913] px-2 py-0.5 text-[11px] font-bold text-[#fff0c6] hover:bg-[#5c361a]"
                >
                  <RefreshCw className="h-3 w-3" />
                  立即重连
                </button>
              )}
            </div>
          )}
          {connectionStatus?.state === 'reconnected' && (
            <div
              role="status"
              className="th-panel pointer-events-none flex items-center gap-1.5 rounded-lg border-[#6cd4a1]/80 bg-[#132c21]/95 px-3 py-1 text-xs font-semibold text-[#c5f9df] shadow-lg"
            >
              <Check className="h-3.5 w-3.5 text-[#72dfaa]" />
              <span>已重新连接并同步最新牌局</span>
            </div>
          )}
          {copyFallbackText && (
            <div className="th-panel pointer-events-auto flex w-[min(calc(100vw-24px),380px)] items-center gap-2 rounded-lg border-[#dfc070]/75 bg-[#20130b]/96 px-3 py-1.5 text-xs">
              <span className="shrink-0 text-[11px] text-[#cbb38e]">长按复制：</span>
              <input
                type="text"
                readOnly
                value={copyFallbackText}
                onFocus={(e) => e.currentTarget.select()}
                className="font-num min-w-0 flex-1 rounded border border-[#5a3d28] bg-[#120b07] px-2 py-0.5 text-xs text-[#ffe6a3] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setCopyFallbackText(null)}
                aria-label="关闭复制条"
                className="rounded p-0.5 text-[#bfa786] hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      )}

      {/* ==================== 四方位稳健名牌（2.5D 视角下默认隐藏专心打牌，可在齿轮菜单按需开启） ==================== */}
      {room.phase === 'playing' && showNameplates && (
        <div className="th-safe-x pointer-events-none fixed inset-0 z-20">
          <div className="relative h-full w-full">
          {/* 对家名牌：超薄单行胶囊置顶，高度仅 ~24px，不遮挡对家手牌与副露 */}
          <div className="pointer-events-none absolute left-1/2 top-1.5 -translate-x-1/2 portrait:top-[38px] [@media(max-height:520px)]:top-1 group-data-[virtual-landscape=true]/stage:top-1">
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
              inline
              onFight={() =>
                onOpenFightTarget({
                  type: 'seat',
                  id: String(topSeatPlayer.seatIndex),
                  name: topSeatPlayer.catConfig.name,
                })
              }
              onWatchSeat={() => handleWatchSeatClick(topSeatPlayer.seatIndex)}
            />
          </div>

          {/* 上家名牌：横屏下移至左侧红凳下方空地并紧贴左缘，完全避开上家猫咪、桌边与手牌 */}
          <div className="pointer-events-none absolute left-2 top-[70%] -translate-y-1/2 portrait:left-1.5 portrait:top-[19%] [@media(max-height:520px)]:left-1.5 [@media(max-height:520px)]:top-[70%] group-data-[virtual-landscape=true]/stage:left-1.5 group-data-[virtual-landscape=true]/stage:top-[70%]">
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
              compact
              onFight={() =>
                onOpenFightTarget({
                  type: 'seat',
                  id: String(leftSeatPlayer.seatIndex),
                  name: leftSeatPlayer.catConfig.name,
                })
              }
              onWatchSeat={() => handleWatchSeatClick(leftSeatPlayer.seatIndex)}
            />
          </div>

          {/* 下家名牌：横屏对称下移至右侧红凳下方空地并紧贴右缘，避开下家猫咪与手牌 */}
          <div className="pointer-events-none absolute right-2 top-[70%] -translate-y-1/2 portrait:right-1.5 portrait:top-[19%] [@media(max-height:520px)]:right-1.5 [@media(max-height:520px)]:top-[70%] group-data-[virtual-landscape=true]/stage:right-1.5 group-data-[virtual-landscape=true]/stage:top-[70%]">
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
              compact
              onFight={() =>
                onOpenFightTarget({
                  type: 'seat',
                  id: String(rightSeatPlayer.seatIndex),
                  name: rightSeatPlayer.catConfig.name,
                })
              }
              onWatchSeat={() => handleWatchSeatClick(rightSeatPlayer.seatIndex)}
            />
          </div>
          </div>
        </div>
      )}

      {/* ==================== 3D 投影方言吐槽气泡与观众标（2.5D 隐藏名牌时同步收起，减少遮挡） ==================== */}
      {showNameplates && (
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
      )}

      {/* ==================== 手牌上方可听打张角标、AI 一选角标、危险张预警与亮牌角标 ==================== */}
      {handTileAnchors.length > 0 &&
        (hasTingMarkers ||
          Boolean(nnTop1?.actionType === 'discard') ||
          dangerTileMap.size > 0 ||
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
              const dangerEntry =
                anchor.playable !== false ? dangerTileMap.get(anchor.code) : undefined;
              const isRevealedTile = Boolean(anchor.qishouRevealed);
              if (!opt && !isNNTop1Tile && !dangerEntry && !isRevealedTile) return null;
              const isActive = anchor.key === selectedHandKey;
              const isBest =
                Boolean(opt) &&
                discardTingOptions.length > 1 &&
                opt!.totalRemaining > 0 &&
                opt!.totalRemaining === bestDiscardRemaining;
              const dangerPct = dangerEntry ? Math.round(dangerEntry.risk * 100) : 0;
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
                    {dangerEntry && (
                      <span
                        data-testid={`hand-danger-badge-${anchor.code}`}
                        className={`font-num tabular-nums inline-flex items-center rounded-full border px-1.5 py-[2px] text-[10px] leading-none font-extrabold tracking-tight shadow-md [@media(max-height:520px)]:px-1 [@media(max-height:520px)]:text-[9px] ${
                          dangerEntry.level === 'danger'
                            ? 'border-[#fca5a5]/95 bg-gradient-to-b from-[#991b1b] to-[#5c1111] text-[#fff1f2] shadow-[0_2px_8px_rgba(220,38,38,0.55)]'
                            : 'border-[#fcd34d]/90 bg-gradient-to-b from-[#78350f] to-[#451a03] text-[#fef3c7] shadow-[0_2px_8px_rgba(217,119,6,0.45)]'
                        }`}
                      >
                        {dangerEntry.level === 'danger' ? '危' : '慎'}
                        {dangerPct}%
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
                        : dangerEntry
                          ? dangerEntry.level === 'danger'
                            ? 'border-t-[#fca5a5]'
                            : 'border-t-[#fcd34d]'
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
                  className="th-panel th-animate-callout pointer-events-none flex max-w-[92vw] flex-wrap items-center justify-center gap-2 rounded-xl border-[#e4c26b]/70 bg-[#1b110a]/88 px-2.5 py-1 shadow-lg max-sm:gap-1.5 max-sm:px-2"
                >
                  <div className="flex items-center gap-1.5 text-xs leading-tight max-sm:text-[10px]">
                    <span className="rounded bg-[#6b3c0e] px-1.5 py-0.5 font-bold text-[#ffe6a3]">
                      {showNameplates ? `${relLabel} · ${p.catConfig.name}` : relLabel}
                    </span>
                    <span className="font-display font-bold text-[#f4d27d]">{typeText}</span>
                    <span className="text-[10px] text-[#cbb697]">
                      亮牌（余{turnsLeft}手）
                    </span>
                  </div>
                  {showNameplates && (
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
                  )}
                </div>
              );
            })}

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

      {/* ==================== 中央骰子区锚定提示：开骰/补张 · 吃/碰/杠/胡印章 · 出牌短促提示（绝不遮挡麻将牌河与副露） ==================== */}
      {room.phase === 'playing' && (() => {
        const showCenterGang = Boolean(gang && gangPlayer);
        const showCenterStamp = !showCenterGang && Boolean(activeStamp && !hasKaiShaiReveal);
        const showCenterDiscard =
          !showCenterGang &&
          !showCenterStamp &&
          Boolean(discard && (!gang || (!discard.dice && discard.id > gang.id)));

        if (!showCenterGang && !showCenterStamp && !showCenterDiscard) return null;

        const centerStyle: React.CSSProperties = centerDialAnchor
          ? { left: `${centerDialAnchor.x}px`, top: `${centerDialAnchor.y}px` }
          : { left: '50%', top: '44%' };

        return (
          <div
            data-testid="center-dial-callout"
            style={centerStyle}
            className="pointer-events-none fixed z-20 flex -translate-x-1/2 -translate-y-1/2 flex-col items-center justify-center"
          >
            {showCenterGang && gang && gangPlayer && (() => {
              const isDiceGang = Boolean(gang.dice);
              const isGangPaoActive = specialReaction.kind === 'gang_pao';
              const isSelfGangFlower = Boolean(hasKaiShaiReveal && room.mySelfActions?.canHu);
              const kindLabel = gang.label?.split(' · ')[0] ?? '杠';
              const diceSum = gang.dice ? gang.dice[0] + gang.dice[1] : null;
              return (
                <div
                  key={gang.id}
                  role="status"
                  className={`th-panel th-animate-callout flex max-w-[min(88vw,320px)] flex-wrap items-center justify-center gap-2 rounded-xl border-2 px-2.5 py-1.5 text-[11px] shadow-2xl ${
                    isGangPaoActive
                      ? 'border-[#f4826e] bg-gradient-to-r from-[#3a0f0c]/96 via-[#521510]/96 to-[#3a0f0c]/96'
                      : isSelfGangFlower
                        ? 'border-[#f5d276] bg-gradient-to-r from-[#4b1a12]/96 via-[#642216]/96 to-[#4b1a12]/96'
                        : isDiceGang
                          ? 'border-[#df9ed2]/85 bg-gradient-to-r from-[#2c1228]/95 via-[#3b1835]/95 to-[#2c1228]/95'
                          : 'border-[#e4c26b]/85 bg-gradient-to-r from-[#29190d]/95 via-[#382311]/95 to-[#29190d]/95'
                  }`}
                >
                  <div className="flex items-center gap-1.5">
                    <CatAvatar
                      cat={gangPlayer.catConfig}
                      paperStripCount={gangPlayer.paperStripCount}
                      size={22}
                      highlight={isDiceGang || isGangPaoActive}
                    />
                    <div className="leading-tight">
                      <div className="flex items-center gap-1">
                        <span className="max-w-20 truncate font-bold text-[#f7e1a8]">
                          {gangPlayer.catConfig.name}
                        </span>
                        <span
                          className={`rounded px-1 py-0.5 text-[10px] font-black tracking-wide ${
                            isGangPaoActive
                              ? 'bg-[#b8281f] text-[#fff2d6]'
                              : isDiceGang
                                ? 'bg-[#742964] text-[#ffe6fa]'
                                : 'bg-[#805519] text-[#fff2d2]'
                          }`}
                        >
                          {isGangPaoActive ? '杠上炮' : isDiceGang ? `${kindLabel}·开骰` : `${kindLabel}·补张`}
                        </span>
                      </div>
                      {gang.tile != null && (
                        <div className="text-[10px] text-[#d9c4a3]">杠 {tileLabel(gang.tile)}</div>
                      )}
                    </div>
                  </div>

                  {gang.dice && (
                    <div className="flex items-center gap-1 border-l border-[#e4c26b]/35 pl-2">
                      <DiceFace value={gang.dice[0]} size="sm" delayMs={0} />
                      <DiceFace value={gang.dice[1]} size="sm" delayMs={70} />
                      <span className="font-num text-[11px] font-black text-[#ffe69e]">
                        ={diceSum}
                      </span>
                    </div>
                  )}

                  {revealed.length > 0 && (
                    <div className="flex items-end gap-1 border-l border-[#e4c26b]/35 pl-2">
                      {revealed.map((tile, idx) => {
                        const hitSelf = hasKaiShaiReveal && room.mySelfActions?.gangHuTile === tile;
                        const hitPao = isGangPaoActive && room.myReaction?.discardedTile === tile;
                        const hit = hitSelf || hitPao;
                        return (
                          <div
                            key={`${gang.id}_${tile}_${idx}`}
                            className="th-animate-tile flex flex-col items-center gap-0.5 text-[10px]"
                            style={{ animationDelay: `${idx * 70}ms` }}
                          >
                            <MahjongTile
                              code={tile}
                              size="xs"
                              backStyle={tileBackStyle}
                              highlighted={hit}
                              badge={hitSelf ? '杠开' : hitPao ? '炮胡' : undefined}
                              badgeTone="red"
                            />
                            <span className={hit ? 'font-bold text-[#ffd26a]' : 'text-[#dcc8a8]'}>
                              {tileLabel(tile)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })()}

            {showCenterStamp && activeStamp && (() => {
              const style = STAMP_THEME_STYLES[activeStamp.theme];
              const actor = room.players[activeStamp.seat];
              return (
                <div
                  key={activeStamp.id}
                  role="status"
                  className="th-animate-stamp flex flex-col items-center"
                >
                  <div
                    className={`relative flex items-center gap-2 rounded-xl border-2 ${
                      activeStamp.highImpact ? 'px-3.5 py-2' : 'px-3 py-1.5'
                    } ${style.shell}`}
                  >
                    <span
                      aria-hidden="true"
                      className={`pointer-events-none absolute inset-[3px] rounded-[9px] border ${style.ring}`}
                    />
                    {actor && (
                      <CatAvatar
                        cat={actor.catConfig}
                        paperStripCount={actor.paperStripCount}
                        size={activeStamp.highImpact ? 26 : 22}
                        highlight={activeStamp.highImpact}
                      />
                    )}
                    <div className="relative z-10 flex flex-col items-start leading-none">
                      <span
                        className={`font-display font-black tracking-[0.1em] drop-shadow-[0_2px_4px_rgba(0,0,0,0.65)] ${style.text} ${
                          activeStamp.highImpact ? 'text-2xl max-sm:text-xl' : 'text-xl max-sm:text-lg'
                        }`}
                      >
                        {activeStamp.stamp}
                      </span>
                      <span className={`mt-0.5 max-w-28 truncate text-[10px] font-semibold ${style.sub}`}>
                        {actor?.catConfig.name}
                        {activeStamp.subtitle ? ` · ${activeStamp.subtitle}` : ''}
                      </span>
                    </div>
                    {activeStamp.dice && (
                      <div className="relative z-10 ml-0.5 flex items-center gap-1">
                        <DiceFace value={activeStamp.dice[0]} size="sm" />
                        <DiceFace value={activeStamp.dice[1]} size="sm" delayMs={70} />
                      </div>
                    )}
                  </div>
                </div>
              );
            })()}

            {showCenterDiscard && discard && (() => {
              const tileCount = discard.tiles.length;
              const dialSide = centerDialAnchor
                ? Math.min(centerDialAnchor.width, centerDialAnchor.height)
                : 58;
              const boxSide =
                tileCount > 1
                  ? Math.round(Math.max(64, Math.min(74, dialSide * 0.94)))
                  : Math.round(Math.max(46, Math.min(62, dialSide * 0.82)));
              const tileSize = tileCount > 1 ? 'xs' : boxSide >= 60 ? 'sm' : 'xs';
              const discardAriaLabel = discard.dice
                ? `${room.players[discard.seat].catConfig.name} 开骰 ${discard.dice.join('+')} ${discard.tiles.map(tileLabel).join('、')}`
                : `${room.players[discard.seat].catConfig.name} 打出 ${tileLabel(discard.tile)}`;
              return (
                <div
                  key={discard.id}
                  role="status"
                  aria-label={discardAriaLabel}
                  data-testid="center-discard-badge"
                  style={{ width: `${boxSide}px`, height: `${boxSide}px` }}
                  className="th-panel th-animate-callout flex aspect-square items-center justify-center rounded-lg border border-[#e0be6d]/75 bg-[#160f09]/92 p-0.5 shadow-xl"
                >
                  <div className="flex items-center justify-center gap-0.5">
                    {discard.tiles.map((tile, i) => (
                      <MahjongTile key={i} code={tile} size={tileSize} backStyle={tileBackStyle} />
                    ))}
                  </div>
                </div>
              );
            })()}
          </div>
        );
      })()}

      {/* ==================== 打架格挡 / 打架轮盘 / 嘲讽菜单 ==================== */}
      <div className="pointer-events-none relative flex-1">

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
          className={`pointer-events-none fixed inset-x-3 z-[25] flex flex-col items-center gap-2 sm:inset-x-8 md:inset-x-[120px] [@media(max-height:520px)]:inset-x-10 [@media(max-height:520px)]:gap-1 group-data-[virtual-landscape=true]/stage:inset-x-10 group-data-[virtual-landscape=true]/stage:gap-1 ${
            handActionBottomPx === null
              ? 'bottom-[33%] max-sm:bottom-[45%] [@media(max-height:520px)]:bottom-[33%] group-data-[virtual-landscape=true]/stage:bottom-[33%]'
              : ''
          }`}
        >
          {/* 三家读牌雷达浮层（100% 无透视公开视角多世界推演：听牌率、牌型倾向与高危听口） */}
          {activeTileRadar && (
            <div className="pointer-events-auto mb-1 w-[min(calc(100vw-24px),410px)] rounded-xl border border-[#63b3ed]/75 bg-[#0c1b29]/97 px-3 py-2 shadow-[0_8px_24px_rgba(0,0,0,0.58)]">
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

          {/* 神经网络 AI 一选浮层（展示 Top-3 动作偏好、预期净分与手牌危险张） */}
          {(showNNAdvicePanel || nnAdviceError) && (
            <div className="pointer-events-auto mb-1 w-[min(calc(100vw-24px),392px)] rounded-xl border border-[#5ed8a5]/75 bg-[#0f241b]/97 px-3 py-2 shadow-[0_8px_24px_rgba(0,0,0,0.55)]">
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
                      <span className="rounded bg-[#1a6849] px-1.5 py-0.5 text-[10px] font-black text-[#e6fff4]">
                        AI 一选
                      </span>
                      <span className="text-[10px] text-[#98d8bd]">
                        {activeNNAdvice.modelName}
                      </span>
                      {activeNNAdvice.candidates.length > 1 && (
                        <span className="text-[10px] text-[#c8b296]">AI 偏好 %</span>
                      )}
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
                          setNnAdviceShowPanel(false);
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
                      const candDanger =
                        isDiscard && cand.tile !== undefined ? dangerTileMap.get(cand.tile) : undefined;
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
                              ? 'border-[#6ee7b7]/70 bg-[#153c2b]/90 text-[#ecfff6]'
                              : 'border-[#2b5241]/60 bg-[#102b20]/70 text-[#c6e4d6] hover:border-[#4c8f73]'
                          }`}
                        >
                          <div className="flex w-full items-center gap-2">
                            <span
                              className={`font-num w-4 text-[10px] font-black ${
                                idx === 0 ? 'text-[#8cf0c3]' : 'text-[#7ea996]'
                              }`}
                            >
                              #{idx + 1}
                            </span>
                            <span className="min-w-[84px] text-xs font-bold">{cand.label}</span>
                            {candDanger && (
                              <span
                                className={`font-num shrink-0 rounded px-1 py-[1px] text-[9px] font-bold ${
                                  candDanger.level === 'danger'
                                    ? 'bg-[#5c1614] text-[#ffd6d2]'
                                    : 'bg-[#452a0c] text-[#fde68a]'
                                }`}
                              >
                                {candDanger.level === 'danger' ? '危' : '慎'}
                                {Math.round(candDanger.risk * 100)}%
                              </span>
                            )}
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#0a1a13]">
                              <div
                                className={`h-full rounded-full ${
                                  idx === 0
                                    ? 'bg-gradient-to-r from-[#34d399] to-[#a7f3d0]'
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
                        </button>
                      );
                    })}
                  </div>
                  {activeDangerHandTiles.length > 0 && (
                    <div
                      data-testid="hud-danger-strip"
                      className="flex flex-wrap items-center gap-1 border-t border-[#26513e]/80 pt-1.5 text-[10px]"
                    >
                      <span className="font-bold text-[#ffb4ac]">危险张：</span>
                      {activeDangerHandTiles.slice(0, 5).map((item) => (
                        <button
                          key={item.tile}
                          type="button"
                          onClick={() => selectDiscardOptionTile(item.tile)}
                          className={`font-num inline-flex items-center gap-0.5 rounded border px-1.5 py-[1px] font-bold transition-transform hover:scale-105 ${
                            item.level === 'danger'
                              ? 'border-[#f87171]/80 bg-[#521614] text-[#ffd6d2]'
                              : 'border-[#fbbf24]/75 bg-[#3d260b] text-[#fde68a]'
                          }`}
                        >
                          <span>{item.label}</span>
                          <span>{item.level === 'danger' ? '危' : '慎'}</span>
                          <span className="tabular-nums">{Math.round(item.risk * 100)}%</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : null}
            </div>
          )}

          {/* 单人练习精简危险张预警条（未展开 AI 一选 / 读牌雷达时自动提示高危与警戒手牌） */}
          {!showNNAdvicePanel &&
            !activeTileRadar &&
            activeDangerHandTiles.length > 0 &&
            isMyDiscardTurn && (
              <div
                data-testid="hud-danger-strip"
                className="pointer-events-auto mb-0.5 flex max-w-[min(calc(100vw-24px),420px)] flex-wrap items-center justify-center gap-1.5 rounded-xl border border-[#f87171]/60 bg-[#251110]/94 px-2.5 py-1.5 text-[11px] shadow-[0_6px_18px_rgba(0,0,0,0.48)]"
              >
                <span className="font-bold text-[#ffb4ac]">危险张预警</span>
                {activeDangerHandTiles.slice(0, 5).map((item) => (
                  <button
                    key={item.tile}
                    type="button"
                    onClick={() => selectDiscardOptionTile(item.tile)}
                    className={`font-num inline-flex items-center gap-0.5 rounded border px-1.5 py-[1px] text-[10px] font-bold transition-transform hover:scale-105 ${
                      item.level === 'danger'
                        ? 'border-[#f87171]/80 bg-[#521614] text-[#ffd6d2]'
                        : 'border-[#fbbf24]/75 bg-[#3d260b] text-[#fde68a]'
                    }`}
                  >
                    <span>{item.label}</span>
                    <span>{item.level === 'danger' ? '高危' : '警戒'}</span>
                    <span className="tabular-nums">{Math.round(item.risk * 100)}%</span>
                  </button>
                ))}
                <button
                  type="button"
                  disabled={tileRadarLoading}
                  onClick={() => void handleRequestTileRadar()}
                  className="rounded border border-[#63b3ed]/50 bg-[#122b40] px-1.5 py-[1px] text-[10px] font-semibold text-[#bae0ff] hover:border-[#7cc4ff]"
                >
                  看三家听口
                </button>
              </div>
            )}

          <div className="pointer-events-auto flex max-w-full flex-wrap items-center justify-center gap-2.5 sm:gap-3 max-sm:gap-2 [@media(max-height:520px)]:gap-1.5">
            {trainingMode && canRequestNNAdvice && (
              <button
                type="button"
                disabled={nnAdviceLoading}
                onClick={() => void handleRequestNNAdvice(true)}
                title="调用神经网络快速查询当前回合 AI 一选与 Top-3 推荐"
                className={`inline-flex h-[40px] items-center gap-1.5 rounded-xl border px-3 text-xs font-bold shadow-md transition-all active:scale-95 disabled:opacity-60 max-sm:h-[36px] max-sm:px-2.5 [@media(max-height:520px)]:h-[34px] ${
                  showNNAdvicePanel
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
            {trainingMode && room.phase === 'playing' && room.viewerRole === 'player' && aiAssistAllowed && (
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

            {!isActionSubmitted && room.turnPhase === 'qishou' && room.myQishouTypes && room.myQishouTypes.length > 0 && (
              <>
                <ActionToken
                  label="起手胡"
                  subLabel={`${room.myQishouTypes.join('·')} · 摇骰`}
                  tone="hu"
                  recommended={nnTop1?.actionType === 'qishou_hu'}
                  onClick={() => handleSelfActionClick('qishou_hu')}
                />
                <ActionToken
                  label="不胡"
                  subLabel="放弃起手胡"
                  tone="pass"
                  recommended={nnTop1?.actionType === 'pass'}
                  onClick={() => handleSelfActionClick('pass')}
                />
                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}

            {!isActionSubmitted && room.turnPhase === 'haidi' && room.currentTurnSeat === room.viewerSeat && (
              <>
                <ActionToken
                  label="摸海底"
                  subLabel="最后一张 · 双鸟"
                  tone="kaishai"
                  recommended={nnTop1?.actionType === 'haidi'}
                  onClick={() => handleSelfActionClick('haidi')}
                />
                <ActionToken
                  label="过"
                  subLabel="放弃摸牌"
                  tone="pass"
                  recommended={nnTop1?.actionType === 'pass'}
                  onClick={() => handleSelfActionClick('pass')}
                />
                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}

            {!isActionSubmitted && isMyDiscardTurn && hasSpecialSelfActions && room.mySelfActions && (
              <>
                {room.mySelfActions.canHu && (
                  <ActionToken
                    label="胡"
                    subLabel={
                      room.mySelfActions.huFans?.map(displayFan).join('·') ||
                      (hasKaiShaiReveal ? '杠上开花 · 大胡' : '自摸胡牌')
                    }
                    tone="hu"
                    recommended={nnTop1?.actionType === 'hu'}
                    onClick={() => handleSelfActionClick('hu')}
                  >
                    {hasKaiShaiReveal && room.mySelfActions.gangHuTile !== undefined && (
                      <MahjongTile
                        code={room.mySelfActions.gangHuTile}
                        size="xs"
                        backStyle={tileBackStyle}
                        highlighted
                      />
                    )}
                  </ActionToken>
                )}
                {room.mySelfActions.canHu && (
                  <ActionToken
                    label="过"
                    subLabel={hasKaiShaiReveal ? '过胡后锁听' : '放弃胡牌'}
                    tone="pass"
                    className="ml-1.5"
                    recommended={nnTop1?.actionType === 'pass'}
                    onClick={() => handleSelfActionClick('pass')}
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
                          onClick={() => handleSelfActionClick(concealed ? 'an_gang' : 'bu_gang', tile)}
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
                          onClick={() => handleSelfActionClick('kai_shai', tile)}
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
                    onClick={() => handleSelfActionClick('midway_sixi')}
                  />
                )}
                <ReactionCountdownPill
                  deadline={room.turnDeadline}
                  durationSec={room.turnDurationSec}
                  clockOffsetMs={serverClockOffsetMs}
                />
              </>
            )}

            {!isActionSubmitted && isMyDiscardTurn && !hasSpecialSelfActions && (
              <DiscardCountdownPill
                deadline={room.turnDeadline}
                durationSec={room.turnDurationSec}
                clockOffsetMs={serverClockOffsetMs}
              />
            )}

            {!isActionSubmitted && room.myReaction && (
              <>
                {specialReaction.kind === 'gang_pao' ? (
                  <div className="th-panel th-animate-callout flex items-center gap-2.5 rounded-xl border-2 border-[#f28a74] bg-gradient-to-r from-[#45110d]/96 via-[#5d1812]/96 to-[#45110d]/96 px-3 py-1.5 shadow-[0_8px_24px_rgba(168,30,20,0.52)] max-sm:gap-1.5 max-sm:px-2">
                    <div className="flex flex-col items-start leading-tight">
                      <span className="rounded bg-[#c42c20] px-1.5 py-0.5 text-[10px] font-black tracking-wider text-[#fff4d8]">
                        杠上炮 · 大胡
                      </span>
                      <span className="mt-1 text-[11px] font-semibold text-[#f8d8be] max-sm:hidden">
                        {room.players[room.myReaction.fromSeat]?.catConfig.name}开骰放炮
                      </span>
                    </div>
                    {(room.lastDiscard?.dice ?? gang?.dice) && (
                      <div className="flex items-center gap-1 max-sm:hidden">
                        <DiceFace value={(room.lastDiscard?.dice ?? gang?.dice)![0]} size="sm" />
                        <DiceFace value={(room.lastDiscard?.dice ?? gang?.dice)![1]} size="sm" delayMs={70} />
                      </div>
                    )}
                    <div className="flex items-end gap-1">
                      {(room.myReaction.revealedTiles?.length
                        ? room.myReaction.revealedTiles
                        : [room.myReaction.discardedTile]
                      ).map((code, ri) => {
                        const isWinTile = code === room.myReaction!.discardedTile;
                        return (
                          <MahjongTile
                            key={`${code}_${ri}`}
                            code={code}
                            size="sm"
                            backStyle={tileBackStyle}
                            highlighted={isWinTile}
                            badge={isWinTile ? '炮胡' : undefined}
                            badgeTone="red"
                          />
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div
                    className={`th-panel flex h-[62px] items-center gap-2.5 rounded-xl px-3 max-sm:h-[46px] max-sm:px-2 [@media(max-height:520px)]:h-[40px] [@media(max-height:520px)]:px-2 ${
                      specialReaction.kind === 'rob'
                        ? 'border-2 border-[#f2c46d] bg-gradient-to-r from-[#451710]/95 to-[#2c120d]/95'
                        : ''
                    }`}
                  >
                    <MahjongTile
                      code={room.myReaction.discardedTile}
                      size="sm"
                      backStyle={tileBackStyle}
                      highlighted
                      badge={specialReaction.kind === 'rob' ? '抢杠' : undefined}
                      badgeTone="red"
                    />
                    <div className="text-left leading-tight [@media(max-height:520px)]:hidden">
                      <div className="text-[11px] text-[#bfa786]">
                        {room.players[room.myReaction.fromSeat]?.catConfig.name}
                        {specialReaction.kind === 'rob' ? '加杠 · 抢杠胡' : '打出'}
                      </div>
                      <div className="font-display text-sm font-bold text-[#f7e5be]">
                        {tileLabel(room.myReaction.discardedTile)}
                      </div>
                    </div>
                  </div>
                )}

                {room.myReaction.canHu && (
                  <ActionToken
                    label="胡"
                    subLabel={specialReaction.huSubLabel.split('·').map(displayFan).join('·')}
                    tone="hu"
                    recommended={nnTop1?.actionType === 'hu'}
                    onClick={() => handleReactClick('hu')}
                  />
                )}
                {room.myReaction.canGang && (
                  <ActionToken
                    label="补张"
                    subLabel="明杠补一张"
                    tone="bu"
                    recommended={nnTop1?.actionType === 'gang'}
                    onClick={() => handleReactClick('gang')}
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
                    onClick={() => handleReactClick('kai_shai')}
                  />
                )}
                {room.myReaction.canPeng && (
                  <ActionToken
                    label="碰"
                    subLabel={tileLabel(room.myReaction.discardedTile)}
                    tone="peng"
                    recommended={nnTop1?.actionType === 'peng'}
                    onClick={() => handleReactClick('peng')}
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
                      onClick={() => handleReactClick('chi', pair)}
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
                  className={room.myReaction.canHu ? 'ml-1.5' : undefined}
                  recommended={nnTop1?.actionType === 'pass'}
                  onClick={() => handleReactClick('pass')}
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
      <div className="th-safe-bottom th-safe-x pointer-events-none flex w-full items-end justify-between gap-2 px-3 pb-2 [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:pb-1 group-data-[virtual-landscape=true]/stage:px-1.5 group-data-[virtual-landscape=true]/stage:pb-1">
        {room.viewerRole === 'player' && myPlayer && room.phase === 'playing' && (
          <>
            {showNameplates ? (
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
            ) : (
              <div className="pointer-events-none" />
            )}

            <div className="pointer-events-auto relative flex items-center gap-1.5 max-sm:gap-1">
              {/* 托管运行状态条：点击任意手牌或取消按钮立即接管 */}
              {managedMode && !showTingPopover && !showTauntWheel && (
                <div className="th-panel th-animate-callout pointer-events-auto absolute bottom-full right-0 z-30 mb-2 flex items-center gap-2 rounded-lg border-[#e0b860]/80 bg-[#2a190d]/96 px-2.5 py-1.5 text-[11px] text-[#ffe8b3] shadow-xl whitespace-nowrap">
                  <Bot className="h-3.5 w-3.5 shrink-0 text-[#f2cd72]" />
                  <span>托管中 · 触碰任意手牌即接管</span>
                  <button
                    type="button"
                    onClick={onToggleManagedMode}
                    className="rounded border border-[#e0b860]/70 bg-[#462913] px-2 py-0.5 text-[10px] font-bold text-[#fff2d2] hover:bg-[#5e371a]"
                  >
                    取消
                  </button>
                </div>
              )}

              {/* 悬停或选中任意手牌（含对手回合预选）时显示公开余张预览，不遮挡手牌 */}
              {!managedMode &&
                !showTingPopover &&
                !showTauntWheel &&
                !activeDiscardOption &&
                focusedTileCode !== null && (
                  <div className="th-panel th-animate-callout pointer-events-none absolute bottom-full right-0 z-30 mb-2 flex items-center gap-2 rounded-xl border-[#d8b768]/65 px-2.5 py-1.5 shadow-xl whitespace-nowrap">
                    <MahjongTile code={focusedTileCode} size="xs" backStyle={tileBackStyle} />
                    <div className="leading-tight">
                      <div className="flex items-center gap-1.5 text-xs font-bold text-[#fff1d4]">
                        <span>{tileLabel(focusedTileCode)}</span>
                        <span className="font-num rounded bg-[#f0cf7b]/15 px-1.5 py-[1px] text-[10px] font-bold text-[#f4d78b]">
                          公开余 {computePublicRemainingCount(room, focusedTileCode)} 张
                        </span>
                        {dangerTileMap.has(focusedTileCode) && (() => {
                          const entry = dangerTileMap.get(focusedTileCode)!;
                          return (
                            <span
                              className={`font-num rounded px-1.5 py-[1px] text-[10px] font-bold ${
                                entry.level === 'danger'
                                  ? 'bg-[#561614] text-[#ffd6d2]'
                                  : 'bg-[#40280c] text-[#fde68a]'
                              }`}
                            >
                              点炮率 {Math.round(entry.risk * 100)}%
                            </span>
                          );
                        })()}
                      </div>
                      <div className="mt-0.5 text-[10px] text-[#bfa888]">
                        {isMyDiscardTurn && selectedHandKey
                          ? '再点或上滑出牌'
                          : isMyDiscardTurn
                            ? '轻点选中 · 同牌已高亮'
                            : '预选预览 · 同牌已高亮'}
                      </div>
                    </div>
                  </div>
                )}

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

              {!isActionSubmitted &&
                isMyDiscardTurn &&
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
                        const sent = onDiscardTile(code);
                        if (sent === false) return;
                        setSubmittedTurnId(room.turnId);
                        triggerHaptic('action');
                        onSelectHandKey(null);
                      }
                    }}
                    className="th-btn-primary min-h-[36px] rounded-lg px-3.5 py-1.5 text-xs font-bold shadow-xl whitespace-nowrap"
                  >
                    出牌
                  </button>
                )}
              <button
                type="button"
                onClick={onToggleSkipChiPeng}
                aria-pressed={skipChiPeng}
                title="免吃碰：自动跳过吃牌与碰牌，胡牌与开杠仍保留手动确认（本局有效）"
                className={`th-pill inline-flex min-h-[34px] items-center gap-1 rounded-lg px-2 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap max-sm:min-h-[30px] max-sm:gap-0.5 max-sm:px-1.5 max-sm:py-1 max-sm:text-[10px] [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:py-1 [@media(max-height:520px)]:text-[10px] ${
                  skipChiPeng
                    ? 'border-[#7ec4a8]/80 bg-[#183b2e]/95 text-[#bef5dc]'
                    : 'text-[#dfd0b8] hover:border-[#dfc070]'
                }`}
              >
                <Ban className="h-3.5 w-3.5 shrink-0 max-sm:h-3 max-sm:w-3" />
                <span>免吃碰</span>
              </button>
              <button
                type="button"
                onClick={onToggleManagedMode}
                aria-pressed={managedMode}
                title="托管：自动摸打且遇胡必胡，点击任意手牌立即取消"
                className={`th-pill inline-flex min-h-[34px] items-center gap-1 rounded-lg px-2 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap max-sm:min-h-[30px] max-sm:gap-0.5 max-sm:px-1.5 max-sm:py-1 max-sm:text-[10px] [@media(max-height:520px)]:px-1.5 [@media(max-height:520px)]:py-1 [@media(max-height:520px)]:text-[10px] ${
                  managedMode
                    ? 'border-[#e6c46d]/85 bg-[#462a11]/95 text-[#ffe6a3]'
                    : 'text-[#dfd0b8] hover:border-[#dfc070]'
                }`}
              >
                <Bot className="h-3.5 w-3.5 shrink-0 max-sm:h-3 max-sm:w-3" />
                <span>托管</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowTingPopover(false);
                  setShowTauntWheel((v) => !v);
                }}
                aria-label="茶馆长沙话"
                title="茶馆长沙话"
                className="th-pill inline-flex min-h-[34px] items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#f3dfb6] hover:border-[#dfc070] whitespace-nowrap max-sm:min-h-[30px] max-sm:min-w-[30px] max-sm:justify-center max-sm:px-1.5 max-sm:py-1 [@media(max-height:520px)]:px-2 [@media(max-height:520px)]:py-1 [@media(max-height:520px)]:text-[10px]"
              >
                <Smile className="h-3.5 w-3.5 text-[#dfc070]" />
                <span className="max-sm:hidden [@media(max-height:520px)]:hidden group-data-[virtual-landscape=true]/stage:hidden">长沙话</span>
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
                const active = (pendingSpectatorSeat ?? room.viewerSeat) === p.seatIndex;
                return (
                  <button
                    key={p.seatIndex}
                    type="button"
                    onClick={() => handleWatchSeatClick(p.seatIndex)}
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
});
