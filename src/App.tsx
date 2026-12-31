import React, { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from '@firebase/auth';
import { auth } from './firebase';
import {
  loadOrCreateCloudProfile,
  recordCloudRoundResult,
  saveCloudCatConfig,
  signOutFirebase,
} from './services/firebaseProfile';
import { api, createGameWebSocket, getAuthToken, setAuthToken } from './services/api';
import type {
  MahjongSceneController,
  ProjectedCenterDialAnchor,
  ProjectedHandTileAnchor,
  ProjectedLabel,
} from './engine/mahjongSceneController';
import { voiceManager } from './engine/VoiceManager';
import { teahouseAudio } from './engine/audio';
import { TitlePanel } from './components/TitlePanel';
import { AuthGatePanel } from './components/AuthGatePanel';
import { CatAvatar } from './components/CatAvatar';
import { RoomLobbyModal } from './components/RoomLobbyModal';
import { GameHud } from './components/GameHud';
import { PerfOverlay } from './components/PerfOverlay';
import { PWAInstallButton } from './components/PWAInstallButton';
import { SettlementModal } from './components/SettlementModal';
import { useMobileFullscreenLandscape } from './hooks/useMobileFullscreenLandscape';
import {
  computeReconnectDelayMs,
  decideManagedAction,
  shouldAutoPassReaction,
} from './shared/playAssist';

const CatWorkshopModal = React.lazy(() =>
  import('./components/CatWorkshopModal').then((m) => ({ default: m.CatWorkshopModal })),
);
const InviteCodeModal = React.lazy(() =>
  import('./components/InviteCodeModal').then((m) => ({ default: m.InviteCodeModal })),
);
const SettingsModal = React.lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal })),
);
const PaipuModal = React.lazy(() =>
  import('./components/PaipuModal').then((m) => ({ default: m.PaipuModal })),
);
const HeqieModal = React.lazy(() =>
  import('./components/HeqieModal').then((m) => ({ default: m.HeqieModal })),
);
import type { HeqieTabId } from './components/HeqieModal';
import { buildHeqieFromPaipuDecision } from './heqie/mistakeExtractor';
import { BREED_MAP } from './shared/catBreeds';
import {
  AI_PROFILE_CATALOG,
  DEFAULT_AI_PROFILE,
  DEFAULT_TOTAL_ROUNDS,
  isUniformSeatAIProfiles,
  normalizeAIProfile,
  normalizeSeatAIProfiles,
  normalizeTotalRounds,
  VALID_TOTAL_ROUNDS,
} from './shared/matchConfig';
import { loadGameSettings, saveGameSettings, type GameSettings } from './shared/gameSettings';
import type {
  AIDifficultyId,
  AIProfileOption,
  CameraPreset,
  CatConfig,
  FightEvent,
  FightMoveId,
  HeqieQuestionItem,
  MatchRoundLimit,
  RoomSettings,
  RoomStateSnapshot,
  SeatAIDifficulties,
  TauntEvent,
  TauntId,
  TileCode,
  LastActionAnim,
  UserProfile,
} from './shared/types';
import type { SeatEmotion } from './shared/catEmotion';
import {
  Play,
  Users,
  Eye,
  Palette,
  KeyRound,
  LogOut,
  Volume2,
  VolumeX,
  Trophy,
  Cloud,
  Sliders,
  ScrollText,
  Flame,
  Shield,
  Maximize2,
  Minimize2,
  X,
} from './components/icons';

function applyRoomSettingsPatch(
  base: RoomSettings,
  patch: Partial<RoomSettings>,
): RoomSettings {
  const next: RoomSettings = {
    ...base,
    ...(base.seatAIProfiles
      ? { seatAIProfiles: [...base.seatAIProfiles] as SeatAIDifficulties }
      : {}),
  };
  if (typeof patch.kamoMode === 'boolean') next.kamoMode = patch.kamoMode;
  if (typeof patch.spectatorCanPeek === 'boolean') next.spectatorCanPeek = patch.spectatorCanPeek;
  if (patch.totalRounds !== undefined) next.totalRounds = normalizeTotalRounds(patch.totalRounds);
  if (patch.aiProfile !== undefined) {
    const nextProfile = normalizeAIProfile(patch.aiProfile);
    next.aiProfile = nextProfile;
    if (patch.seatAIProfiles === undefined) {
      next.seatAIProfiles = [nextProfile, nextProfile, nextProfile, nextProfile];
    }
  }
  if (patch.seatAIProfiles !== undefined) {
    const nextSeats = normalizeSeatAIProfiles(patch.seatAIProfiles, next.aiProfile);
    next.seatAIProfiles = nextSeats;
    if (nextSeats.every((t) => t === nextSeats[0])) {
      next.aiProfile = nextSeats[0];
    }
  }
  if (typeof patch.revealOpponentHands === 'boolean') {
    next.revealOpponentHands = patch.revealOpponentHands;
  }
  return next;
}

function ModalLoading() {
  return (
    <div role="status" className="fixed inset-0 z-50 grid place-items-center bg-black/50">
      <span className="th-pill rounded-lg px-4 py-2 text-sm text-[#f5dca2]">正在加载…</span>
    </div>
  );
}

export default function App() {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [firebaseUser, setFirebaseUser] = useState<User | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const savedRoundKeysRef = useRef<Set<string>>(new Set());
  const [pendingRoomCode, setPendingRoomCode] = useState<string | null>(() => {
    const params = new URLSearchParams(window.location.search);
    const r = params.get('room');
    return r ? r.trim().toUpperCase() : null;
  });

  // 持久化本地设置
  const [settings, setSettings] = useState<GameSettings>(() => loadGameSettings());
  const updateSettings = useCallback((patch: Partial<GameSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      saveGameSettings(next);
      return next;
    });
  }, []);

  // 大厅快捷对局配置（抓鸟固定 2 鸟，AI 支持全桌统一或按座位分别选定强度）
  const [quickKamoMode, setQuickKamoMode] = useState<boolean>(true);
  const [quickTotalRounds, setQuickTotalRounds] = useState<MatchRoundLimit>(DEFAULT_TOTAL_ROUNDS);
  const [aiProfiles, setAIProfiles] = useState<AIProfileOption[]>(() =>
    AI_PROFILE_CATALOG.map((item) => ({
      ...item,
      available: true,
      isDefault: item.id === DEFAULT_AI_PROFILE,
    })),
  );
  const [quickAIProfile, setQuickAIProfile] = useState<AIDifficultyId>(DEFAULT_AI_PROFILE);
  const [quickSeatAIProfiles, setQuickSeatAIProfiles] = useState<SeatAIDifficulties>(() => [
    DEFAULT_AI_PROFILE,
    DEFAULT_AI_PROFILE,
    DEFAULT_AI_PROFILE,
    DEFAULT_AI_PROFILE,
  ]);
  const [joinCodeInput, setJoinCodeInput] = useState('');
  const [joining, setJoining] = useState<'solo' | 'friends' | 'watch' | 'sit' | 'peek' | null>(null);
  const [lobbyError, setLobbyError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .getAIProfiles()
      .then((res) => {
        if (!alive || !Array.isArray(res.profiles) || res.profiles.length === 0) return;
        setAIProfiles(res.profiles);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  // 对局状态
  const [roomState, setRoomState] = useState<RoomStateSnapshot | null>(null);
  // 无人能胡的杠牌会立即落河，不能依赖下一帧快照的 lastAnim。
  const [gangAction, setGangAction] = useState<LastActionAnim | null>(null);
  useEffect(() => {
    if (!gangAction) return;
    const timer = window.setTimeout(() => setGangAction(null), gangAction.dice ? 2400 : 1350);
    return () => window.clearTimeout(timer);
  }, [gangAction]);
  useEffect(() => {
    setGangAction(null);
  }, [roomState?.roomCode, roomState?.roundNumber, roomState?.phase, roomState?.viewerSeat]);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [handActionBottomPx, setHandActionBottomPx] = useState<number | null>(null);
  const [handTileAnchors, setHandTileAnchors] = useState<ProjectedHandTileAnchor[]>([]);
  const [centerDialAnchor, setCenterDialAnchor] = useState<ProjectedCenterDialAnchor | null>(null);
  const [selectedHandKey, setSelectedHandKey] = useState<string | null>(null);
  const [sceneLoadError, setSceneLoadError] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  const [skipChiPeng, setSkipChiPeng] = useState(false);
  const [managedMode, setManagedMode] = useState(false);
  const [dismissPopoversSeq, setDismissPopoversSeq] = useState(0);
  const [serverClockOffsetMs, setServerClockOffsetMs] = useState(0);
  const [connectionStatus, setConnectionStatus] = useState<{
    state: 'connected' | 'reconnecting' | 'reconnected';
    attempt: number;
  }>({ state: 'connected', attempt: 0 });
  const {
    isTouchMobile,
    isFullscreen,
    virtualLandscape,
    enterImmersiveLandscape,
    toggleFullscreen,
  } = useMobileFullscreenLandscape();

  // 弹窗状态
  const [showWorkshop, setShowWorkshop] = useState(false);
  const [inviteModalTab, setInviteModalTab] = useState<'codes' | 'users' | null>(null);
  const [showPaipuModal, setShowPaipuModal] = useState(false);
  const [paipuLaunchOpts, setPaipuLaunchOpts] = useState<{
    recordId?: string | null;
    tab?: 'final' | 'opening' | 'flow' | 'ai';
  }>({});
  const [heqieLaunch, setHeqieLaunch] = useState<{
    tab: HeqieTabId;
    initialQuestion?: HeqieQuestionItem | null;
  } | null>(null);
  const [showSettingsModal, setShowSettingsModal] = useState(false);
  const [showPauseModal, setShowPauseModal] = useState(false);
  const [lobbyCollapsed, setLobbyCollapsed] = useState(false);
  const [settlementReadyId, setSettlementReadyId] = useState<string | null>(null);
  const [peekingSettlementBoard, setPeekingSettlementBoard] = useState(false);
  const [fightTarget, setFightTarget] = useState<{
    type: 'seat' | 'spectator';
    id: string;
    name: string;
  } | null>(null);
  const [incomingFight, setIncomingFight] = useState<FightEvent | null>(null);

  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<MahjongSceneController | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const userRef = useRef<UserProfile | null>(null);
  const roomRef = useRef<RoomStateSnapshot | null>(null);
  const selectedKeyRef = useRef<string | null>(null);
  const reqSeqRef = useRef(0);
  const inFlightRef = useRef<{ turnId: number; expiresAt: number } | null>(null);
  const pendingSettingsRef = useRef<
    Array<{ requestId: string; patch: Partial<RoomSettings>; expiresAt: number }>
  >([]);
  const settingsRef = useRef(settings);
  const virtualLandscapeRef = useRef(virtualLandscape);
  const backgroundCoveredRef = useRef(false);
  const backgroundPausedRef = useRef(false);
  const labelsEnabledRef = useRef(true);
  const tingMarkersRef = useRef(false);
  const titleOverviewRef = useRef(false);

  userRef.current = user;
  roomRef.current = roomState;
  selectedKeyRef.current = selectedHandKey;
  settingsRef.current = settings;
  virtualLandscapeRef.current = virtualLandscape;

  useEffect(() => {
    sceneRef.current?.setSelectedHandKey(selectedHandKey);
  }, [selectedHandKey]);

  useEffect(() => {
    sceneRef.current?.setStageRotated90(virtualLandscape);
  }, [virtualLandscape]);

  const handleTingMarkersChange = useCallback((active: boolean) => {
    tingMarkersRef.current = active;
    sceneRef.current?.setTingMarkersVisible(active);
  }, []);

  const handleShowNameplatesChange = useCallback((visible: boolean) => {
    labelsEnabledRef.current = visible;
    sceneRef.current?.setLabelsEnabled(visible);
  }, []);

  const mySeatHandSig =
    roomState?.phase === 'playing' && roomState.viewerRole === 'player'
      ? `${roomState.players[roomState.viewerSeat]?.hand?.join(',') ?? ''}|${roomState.players[roomState.viewerSeat]?.drawnTile ?? ''}`
      : '';
  const mySeatCanHu = Boolean(roomState?.mySelfActions?.canHu);
  const mySeatMustDiscardDrawn = Boolean(
    roomState?.viewerRole === 'player' && roomState.players[roomState.viewerSeat]?.mustDiscardDrawnTile,
  );

  // 仅在自己手牌变化、进结算或必须胡/锁听时清空选牌；对手摸打期间保留玩家预选牌，轮到自己可一键顺滑出牌
  useEffect(() => {
    setSelectedHandKey(null);
  }, [roomState?.phase, roomState?.roundNumber, mySeatHandSig, mySeatCanHu, mySeatMustDiscardDrawn]);

  // 胡牌/流局后留出短暂牌桌亮牌庆祝节拍（约 720ms / 流局 380ms），再弹出结算弹窗；可点击横幅跳过
  const settlementId =
    roomState?.phase === 'round_end' && roomState.settlement
      ? roomState.settlement.settlementId ?? `${roomState.roomCode}_r${roomState.roundNumber}`
      : null;
  const settlementIsWin = Boolean(roomState?.settlement && roomState.settlement.wins.length > 0);
  useEffect(() => {
    setPeekingSettlementBoard(false);
    if (!settlementId) {
      setSettlementReadyId(null);
      return;
    }
    const delayMs = settlementIsWin ? 520 : 340;
    const timer = window.setTimeout(() => setSettlementReadyId(settlementId), delayMs);
    return () => clearTimeout(timer);
  }, [settlementId, settlementIsWin]);

  useEffect(() => {
    setLobbyCollapsed(false);
  }, [roomState?.roomCode, roomState?.phase]);

  const showSettlementModal = Boolean(
    roomState?.phase === 'round_end' && settlementId && settlementReadyId === settlementId,
  );
  const showRoundEndBeat = Boolean(
    roomState?.phase === 'round_end' && settlementId && settlementReadyId !== settlementId,
  );

  useEffect(() => {
    if (!roomState || roomState.phase === 'lobby') {
      document.body.dataset.state = 'title';
    } else if (showPauseModal) {
      document.body.dataset.state = 'paused';
    } else if (roomState.phase === 'round_end') {
      document.body.dataset.state = 'gameover';
    } else {
      document.body.dataset.state = 'playing';
    }
  }, [roomState, showPauseModal]);

  const sendWs = useCallback((payload: Record<string, unknown>): string | null => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return null;
    const type = String(payload.type ?? '');
    const curTurnId = roomRef.current?.turnId ?? 0;
    const isGame = type.startsWith('game:');
    const needsRequestId =
      isGame ||
      type === 'room:start' ||
      type === 'room:seat' ||
      type === 'room:settings' ||
      type.startsWith('fight:');

    const isMidwaySiXi = type === 'game:self_action' && payload.action === 'midway_sixi';
    if (
      (type === 'game:discard' || type === 'game:self_action' || type === 'game:react') &&
      !isMidwaySiXi
    ) {
      const now = Date.now();
      if (inFlightRef.current && inFlightRef.current.turnId === curTurnId && inFlightRef.current.expiresAt > now) {
        return null;
      }
      inFlightRef.current = { turnId: curTurnId, expiresAt: now + 2500 };
    }

    const out: Record<string, unknown> = { ...payload };
    if (isGame || type === 'room:start') {
      out.turnId = roomRef.current?.turnId;
    }
    let requestId: string | null = null;
    if (needsRequestId) {
      requestId = `r_${Date.now().toString(36)}_${++reqSeqRef.current}`;
      out.requestId = requestId;
    }
    ws.send(JSON.stringify(out));
    return requestId;
  }, []);

  const handleUpdateRoomSettings = useCallback(
    (patch: Partial<RoomSettings>) => {
      const requestId = sendWs({ type: 'room:settings', settings: patch });
      if (!requestId) return;
      const curRoom = roomRef.current;
      const uid = userRef.current?.id;
      const canPatchInPlace = Boolean(
        curRoom &&
          curRoom.hostUserId === uid &&
          (curRoom.phase === 'lobby' ||
            (curRoom.isSinglePlayer && typeof patch.revealOpponentHands === 'boolean')),
      );
      if (!canPatchInPlace) return;
      pendingSettingsRef.current.push({
        requestId,
        patch,
        expiresAt: Date.now() + 3000,
      });
      setRoomState((prev) =>
        prev &&
        prev.hostUserId === uid &&
        (prev.phase === 'lobby' ||
          (prev.isSinglePlayer && typeof patch.revealOpponentHands === 'boolean'))
          ? { ...prev, settings: applyRoomSettingsPatch(prev.settings, patch) }
          : prev,
      );
    },
    [sendWs],
  );

  const applySceneSettings = useCallback((ctrl: MahjongSceneController, s: GameSettings) => {
    ctrl.setCameraPreset(s.cameraPreset);
    ctrl.setCamera25dHeight(s.camera25dHeight);
    ctrl.setTileBackStyle(s.tileBackStyle);
    ctrl.setHandScale(s.handScale);
    ctrl.setQuality(s.quality);
    ctrl.setSameTileHighlight(s.sameTileHighlight);
    ctrl.setAnimationsEnabled(s.animationsEnabled);
  }, []);

  // 同步设置到音频、语音与 3D 场景控制器
  useEffect(() => {
    teahouseAudio.setMix({
      masterVolume: settings.masterVolume,
      sfxVolume: settings.sfxVolume,
      voiceVolume: settings.voiceVolume,
      muted: settings.muted,
    });
    voiceManager.setDialect(settings.dialect === 'changsha');
    if (sceneRef.current) applySceneSettings(sceneRef.current, settings);
  }, [settings, applySceneSettings]);

  // 异步动态加载 3D WebGL 茶馆画布，避免首屏登录/标题面板被 950KB Three.js 阻塞
  useEffect(() => {
    const mountEl = canvasMountRef.current;
    if (!mountEl) return;
    let disposed = false;
    let ctrl: MahjongSceneController | null = null;

    void import('./engine/mahjongSceneController')
      .then(({ MahjongSceneController: SceneCtrl }) => {
        if (disposed || !canvasMountRef.current) return;
        setSceneLoadError(false);
        ctrl = new SceneCtrl(canvasMountRef.current, {
          onSelectHandTile: (index, _code, isDrawn) => {
            setManagedMode(false);
            const key = isDrawn ? 'drawn' : `h:${index}`;
            setSelectedHandKey(key);
          },
          onCancelSelection: () => {
            setSelectedHandKey(null);
          },
          onEmptyTableClick: () => {
            setFightTarget(null);
            setDismissPopoversSeq((n) => n + 1);
          },
          onDiscardHandTile: (code) => {
            const reqId = sendWs({ type: 'game:discard', tile: code });
            if (!reqId) return false;
            setManagedMode(false);
            setSelectedHandKey(null);
            return true;
          },
          onClickOpponentCat: (serverSeat) => {
            const rm = roomRef.current;
            if (!rm) return;
            if (rm.viewerRole === 'player' && serverSeat === rm.viewerSeat) return;
            const p = rm.players[serverSeat];
            if (!p) return;
            // 等待开局时没有互动菜单，点猫直接丢纸团
            if (rm.phase === 'lobby') {
              sendWs({ type: 'fight:trigger', move: 'paper_ball', targetType: 'seat', targetId: String(serverSeat) });
              return;
            }
            setFightTarget({ type: 'seat', id: String(serverSeat), name: p.catConfig.name });
          },
          onClickSpectatorCat: (specId) => {
            const rm = roomRef.current;
            const sp = rm?.spectators.find((s) => s.id === specId);
            if (!sp) return;
            setFightTarget({ type: 'spectator', id: sp.id, name: sp.catConfig.name });
          },
          onLabelsProjected: (nextLabels) => {
            setLabels(nextLabels);
          },
          onHandTopProjected: (bottomPx) => {
            setHandActionBottomPx(bottomPx);
          },
          onHandTilesProjected: (anchors) => {
            setHandTileAnchors(anchors);
          },
          onCenterDialProjected: (anchor) => {
            setCenterDialAnchor(anchor);
          },
          onCamera25dHeightChange: (height) => {
            updateSettings({ camera25dHeight: height });
          },
        });
        applySceneSettings(ctrl, settingsRef.current);
        ctrl.setStageRotated90(virtualLandscapeRef.current);
        ctrl.setBackgroundCovered(backgroundCoveredRef.current);
        ctrl.setBackgroundPaused(backgroundPausedRef.current);
        ctrl.setLabelsEnabled(labelsEnabledRef.current);
        ctrl.setTingMarkersVisible(tingMarkersRef.current);
        ctrl.setTitleOverview(titleOverviewRef.current);
        ctrl.setTitleHeroCat(userRef.current?.catConfig ?? null);
        ctrl.setSelectedHandKey(selectedKeyRef.current);
        sceneRef.current = ctrl;
        if (roomRef.current) {
          ctrl.syncRoomState(roomRef.current, userRef.current?.id ?? null, { silent: true });
        }

        if (import.meta.env.DEV) {
          const qaWindow = window as unknown as {
            __YUELU_QA__?: {
              getRenderStats: () => ReturnType<MahjongSceneController['getRenderStats']>;
              injectState: (state: RoomStateSnapshot | null, mockUser?: UserProfile) => void;
              disconnectLiveWs: () => void;
              setCamera: (preset: CameraPreset) => void;
              openSettings: (open: boolean) => void;
            };
          };
          qaWindow.__YUELU_QA__ = {
            getRenderStats: () => ctrl!.getRenderStats(),
            disconnectLiveWs: () => {
              activeSessionRef.current = null;
              if (wsReconnectRef.current) {
                clearTimeout(wsReconnectRef.current);
                wsReconnectRef.current = null;
              }
              if (wsPingRef.current) {
                clearInterval(wsPingRef.current);
                wsPingRef.current = null;
              }
              if (wsRef.current) {
                const old = wsRef.current;
                wsRef.current = null;
                old.onclose = null;
                old.close();
              }
            },
            injectState: (state, mockUser) => {
              if (mockUser) setUser(mockUser);
              setRoomState(state);
              if (state) ctrl!.syncRoomState(state, mockUser?.id ?? userRef.current?.id ?? null);
              else ctrl!.setMode('title');
            },
            setCamera: (preset) => updateSettings({ cameraPreset: preset }),
            openSettings: (open) => setShowSettingsModal(open),
          };
        }
      })
      .catch((err) => {
        if (!disposed) {
          console.error('[App] Failed to load 3D scene module:', err);
          setSceneLoadError(true);
        }
      });

    return () => {
      disposed = true;
      voiceManager.stop();
      ctrl?.dispose();
      if (sceneRef.current === ctrl) sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sendWs, updateSettings]);

  useEffect(() => {
    sceneRef.current?.setTitleHeroCat(user?.catConfig ?? null);
  }, [user?.catConfig]);

  const handleDiscardTile = useCallback(
    (code: TileCode): boolean => {
      const reqId = sendWs({ type: 'game:discard', tile: code });
      if (!reqId) return false;
      setManagedMode(false);
      sceneRef.current?.startLocalDiscard(code, selectedKeyRef.current);
      setSelectedHandKey(null);
      return true;
    },
    [sendWs],
  );

  const backgroundPaused =
    showWorkshop || showSettingsModal || showPaipuModal || !!heqieLaunch || !!inviteModalTab;
  const backgroundCovered =
    backgroundPaused ||
    showPauseModal ||
    (roomState?.phase === 'lobby' && !lobbyCollapsed) ||
    (showSettlementModal && !peekingSettlementBoard);
  backgroundCoveredRef.current = backgroundCovered;
  backgroundPausedRef.current = backgroundPaused;
  useEffect(() => {
    sceneRef.current?.setBackgroundCovered(backgroundCovered);
    sceneRef.current?.setBackgroundPaused(backgroundPaused);
  }, [backgroundCovered, backgroundPaused]);

  const wsPingRef = useRef<number | null>(null);
  const wsReconnectRef = useRef<number | null>(null);
  const reconnectAttemptRef = useRef(0);
  const reconnectedBannerTimerRef = useRef<number | null>(null);
  const activeSessionRef = useRef<{ roomCode: string; asSpectator: boolean } | null>(null);
  const wsAuthedRef = useRef(false);
  const pendingWsCmdRef = useRef<Record<string, unknown> | null>(null);

  const closeGameSocket = useCallback(() => {
    wsAuthedRef.current = false;
    pendingWsCmdRef.current = null;
    if (wsReconnectRef.current) {
      clearTimeout(wsReconnectRef.current);
      wsReconnectRef.current = null;
    }
    if (wsPingRef.current) {
      clearInterval(wsPingRef.current);
      wsPingRef.current = null;
    }
    if (wsRef.current) {
      const oldWs = wsRef.current;
      wsRef.current = null;
      oldWs.onclose = null;
      oldWs.close();
    }
  }, []);

  const ensureGameSocket = useCallback(
    (command?: Record<string, unknown>, isReconnect = false) => {
      if (!isReconnect) {
        if (wsReconnectRef.current) {
          clearTimeout(wsReconnectRef.current);
          wsReconnectRef.current = null;
        }
        const existing = wsRef.current;
        if (existing && existing.readyState === WebSocket.OPEN) {
          if (command) {
            if (!wsAuthedRef.current) {
              const token = getAuthToken();
              if (token) existing.send(JSON.stringify({ type: 'auth', token }));
            }
            existing.send(JSON.stringify(command));
          }
          return;
        }
        if (existing && existing.readyState === WebSocket.CONNECTING) {
          if (command) pendingWsCmdRef.current = command;
          return;
        }
        reconnectAttemptRef.current = 0;
        setConnectionStatus({ state: 'connected', attempt: 0 });
      }

      if (wsPingRef.current) {
        clearInterval(wsPingRef.current);
        wsPingRef.current = null;
      }
      if (wsRef.current) {
        const oldWs = wsRef.current;
        wsRef.current = null;
        oldWs.onclose = null;
        oldWs.close();
      }

      wsAuthedRef.current = false;
      pendingWsCmdRef.current = command ?? null;
      const ws = createGameWebSocket();
      wsRef.current = ws;
      inFlightRef.current = null;
      pendingSettingsRef.current = [];

      ws.onopen = () => {
        if (wsRef.current !== ws) return;
        const wasReconnecting = reconnectAttemptRef.current > 0;
        reconnectAttemptRef.current = 0;
        if (reconnectedBannerTimerRef.current) {
          clearTimeout(reconnectedBannerTimerRef.current);
          reconnectedBannerTimerRef.current = null;
        }
        if (wasReconnecting) {
          setConnectionStatus({ state: 'reconnected', attempt: 0 });
          reconnectedBannerTimerRef.current = window.setTimeout(() => {
            setConnectionStatus({ state: 'connected', attempt: 0 });
          }, 2200);
        } else {
          setConnectionStatus({ state: 'connected', attempt: 0 });
        }

        const token = getAuthToken();
        if (token) ws.send(JSON.stringify({ type: 'auth', token }));
        const pending = pendingWsCmdRef.current;
        if (pending) {
          pendingWsCmdRef.current = null;
          ws.send(JSON.stringify(pending));
        }

        if (wsPingRef.current) clearInterval(wsPingRef.current);
        wsPingRef.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'ping' }));
        }, 15_000);
      };

      ws.onclose = (ev) => {
        if (wsRef.current !== ws) return;
        wsAuthedRef.current = false;
        pendingWsCmdRef.current = null;
        setJoining(null);
        pendingSettingsRef.current = [];
        if (wsPingRef.current) {
          clearInterval(wsPingRef.current);
          wsPingRef.current = null;
        }
        wsRef.current = null;
        if (ev.code === 4001) {
          activeSessionRef.current = null;
          setConnectionStatus({ state: 'connected', attempt: 0 });
          setLobbyError('账号已在其他窗口接管，当前连接已断开');
          return;
        }
        const sess = activeSessionRef.current;
        if (sess) {
          const attemptIdx = reconnectAttemptRef.current;
          reconnectAttemptRef.current = attemptIdx + 1;
          setConnectionStatus({ state: 'reconnecting', attempt: attemptIdx + 1 });
          const delayMs = computeReconnectDelayMs(attemptIdx);
          wsReconnectRef.current = window.setTimeout(() => {
            if (activeSessionRef.current?.roomCode === sess.roomCode) {
              ensureGameSocket(
                {
                  type: 'room:join',
                  roomCode: sess.roomCode,
                  asSpectator: sess.asSpectator,
                  watchedSeat: roomRef.current?.viewerSeat ?? 0,
                },
                true,
              );
            }
          }, delayMs);
        }
      };

      ws.onmessage = (ev) => {
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(String(ev.data));
        } catch {
          return;
        }
        const type = String(msg.type ?? '');
        if (ws !== wsRef.current) return;
        if (type === 'auth:ok') {
          wsAuthedRef.current = true;
          return;
        }
        if (type === 'game:action') {
          const action = msg.action as LastActionAnim;
          if (action.type === 'gang') setGangAction(action);
          voiceManager.play(action);
          if ((action.type === 'gang' || action.type === 'qishou') && action.dice) {
            sceneRef.current?.rollGangDice(action.dice, action.seat, action.type === 'qishou', action.id);
          }
        } else if (type === 'room:state') {
          setJoining(null);
          if (typeof msg.serverTime === 'number') {
            const nextOffset = msg.serverTime - Date.now();
            setServerClockOffsetMs((prev) =>
              Math.abs(nextOffset - prev) > 250 ? nextOffset : prev,
            );
          }
          const prevRoom = roomRef.current;
          const nextState = msg.state as RoomStateSnapshot;
          activeSessionRef.current = {
            roomCode: nextState.roomCode,
            asSpectator: nextState.viewerRole === 'spectator',
          };
          if (
            prevRoom?.turnId !== nextState.turnId ||
            prevRoom?.phase !== nextState.phase ||
            prevRoom?.lastAnim?.id !== nextState.lastAnim?.id
          ) {
            inFlightRef.current = null;
          }
          // 从结算进入下一局时立即截断上一局胡牌语音与弹窗状态，衔接更干脆
          if (
            prevRoom &&
            nextState.phase === 'playing' &&
            (prevRoom.phase === 'round_end' || prevRoom.roundNumber !== nextState.roundNumber)
          ) {
            voiceManager.stop();
            setPeekingSettlementBoard(false);
            setSettlementReadyId(null);
            setSelectedHandKey(null);
          }
          if (Boolean(msg.silent) && nextState.phase === 'round_end' && nextState.settlement) {
            setSettlementReadyId(
              nextState.settlement.settlementId ?? `${nextState.roomCode}_r${nextState.roundNumber}`,
            );
          }
          let effectiveState = nextState;
          if (nextState.phase !== 'lobby' || prevRoom?.roomCode !== nextState.roomCode) {
            pendingSettingsRef.current = [];
          } else {
            const ackId = typeof msg.ackRequestId === 'string' ? msg.ackRequestId : null;
            if (ackId) {
              const ackIdx = pendingSettingsRef.current.findIndex((p) => p.requestId === ackId);
              if (ackIdx !== -1) pendingSettingsRef.current.splice(0, ackIdx + 1);
            }
            const now = Date.now();
            pendingSettingsRef.current = pendingSettingsRef.current.filter((p) => p.expiresAt > now);
            if (
              pendingSettingsRef.current.length > 0 &&
              nextState.hostUserId === userRef.current?.id
            ) {
              let mergedSettings = nextState.settings;
              for (const entry of pendingSettingsRef.current) {
                mergedSettings = applyRoomSettingsPatch(mergedSettings, entry.patch);
              }
              effectiveState = { ...nextState, settings: mergedSettings };
            }
          }
          setRoomState(effectiveState);
          sceneRef.current?.syncRoomState(effectiveState, userRef.current?.id ?? null, {
            silent: Boolean(msg.silent),
          });
          if (nextState.viewerRole === 'spectator') {
            setSettings((prev) =>
              prev.cameraPreset === 'spectator_follow' ||
              prev.cameraPreset === 'table25d'
                ? prev
                : { ...prev, cameraPreset: 'spectator_follow' },
            );
          } else {
            setSettings((prev) =>
              prev.cameraPreset.startsWith('spectator_')
                ? { ...prev, cameraPreset: 'table25d' }
                : prev,
            );
          }
        } else if (type === 'fight:start') {
          const fight = msg.fight as FightEvent;
          sceneRef.current?.handleFightEvent(fight, 'start');
          const rm = roomRef.current;
          const uid = userRef.current?.id;
          const isMeTarget =
            rm &&
            ((fight.targetType === 'seat' &&
              rm.viewerRole === 'player' &&
              String(rm.viewerSeat) === fight.targetId) ||
              (fight.targetType === 'spectator' && fight.targetId === uid));
          if (isMeTarget && fight.outcome === 'pending') setIncomingFight(fight);
        } else if (type === 'fight:resolve') {
          const fight = msg.fight as FightEvent;
          sceneRef.current?.handleFightEvent(fight, 'resolve');
          setIncomingFight((cur) => (cur?.id === fight.id ? null : cur));
        } else if (type === 'seat:emotion') {
          sceneRef.current?.setSeatEmotions(msg.emotions as (SeatEmotion | null)[]);
        } else if (type === 'taunt:trigger') {
          sceneRef.current?.handleTauntEvent(msg.taunt as TauntEvent);
        } else if (type === 'spectator:moved') {
          const sp = msg.spectator as RoomStateSnapshot['spectators'][number];
          sceneRef.current?.syncSingleSpectator(sp);
        } else if (type === 'spectator:action') {
          sceneRef.current?.handleSpectatorActionEvent(
            String(msg.spectatorId ?? ''),
            String(msg.action ?? ''),
            msg.teasedSeat !== null && msg.teasedSeat !== undefined
              ? Number(msg.teasedSeat)
              : null,
          );
        } else if (type === 'error') {
          setJoining(null);
          inFlightRef.current = null;
          pendingSettingsRef.current = [];
          setLobbyError(String(msg.message ?? '房间连接错误'));
        }
      };
    },
    [],
  );

  // 登录后立即在大厅预建并认证 WebSocket，点“快速开局”时省去 HTTP 建房 + WS 握手双重往返
  useEffect(() => {
    if (!user?.id) return;
    ensureGameSocket();
  }, [user?.id, ensureGameSocket]);

  useEffect(() => {
    return () => closeGameSocket();
  }, [closeGameSocket]);

  const connectAndJoinRoom = useCallback(
    (roomCode: string, asSpectator = false, isReconnect = false) => {
      setLobbyError(null);
      activeSessionRef.current = { roomCode, asSpectator };
      ensureGameSocket(
        {
          type: 'room:join',
          roomCode,
          asSpectator,
          watchedSeat: roomRef.current?.viewerSeat ?? 0,
        },
        isReconnect,
      );
    },
    [ensureGameSocket],
  );

  const handleManualReconnect = useCallback(() => {
    const sess = activeSessionRef.current;
    if (!sess) return;
    connectAndJoinRoom(sess.roomCode, sess.asSpectator, true);
  }, [connectAndJoinRoom]);

  // 单局结束或换房时自动复位「免吃碰」与「托管」，防止误带入下一局
  useEffect(() => {
    setSkipChiPeng(false);
    setManagedMode(false);
  }, [roomState?.roomCode, roomState?.roundNumber, roomState?.phase]);

  // 「免吃碰」仅自动过吃/碰，胡、杠、开骰始终保留手动确认
  useEffect(() => {
    if (managedMode || !roomState || roomState.phase !== 'playing') return;
    if (!shouldAutoPassReaction(roomState.myReaction, skipChiPeng)) return;
    const timer = window.setTimeout(() => {
      sendWs({ type: 'game:react', action: 'pass' });
    }, 260);
    return () => clearTimeout(timer);
  }, [managedMode, skipChiPeng, roomState, sendWs]);

  // 「托管」自动摸打、遇胡必胡，且点击任意手牌即刻取消
  useEffect(() => {
    if (!managedMode || !roomState || roomState.phase !== 'playing') return;
    const decision = decideManagedAction(roomState);
    if (!decision) return;
    const timer = window.setTimeout(() => {
      if (decision.type === 'discard') {
        const reqId = sendWs({ type: 'game:discard', tile: decision.tile });
        if (reqId) {
          sceneRef.current?.startLocalDiscard(decision.tile, null);
          setSelectedHandKey(null);
        }
      } else if (decision.type === 'self_action') {
        sendWs({ type: 'game:self_action', action: decision.action, tile: decision.tile });
      } else {
        sendWs({ type: 'game:react', action: decision.action });
      }
    }, 340);
    return () => clearTimeout(timer);
  }, [managedMode, roomState, sendWs]);

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState === 'visible' && activeSessionRef.current) {
        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'room:sync' }));
        } else {
          connectAndJoinRoom(
            activeSessionRef.current.roomCode,
            activeSessionRef.current.asSpectator,
            true,
          );
        }
      }
    };
    const onOnline = () => {
      if (activeSessionRef.current && (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN)) {
        connectAndJoinRoom(
          activeSessionRef.current.roomCode,
          activeSessionRef.current.asSpectator,
          true,
        );
      }
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('online', onOnline);
    return () => {
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('online', onOnline);
    };
  }, [connectAndJoinRoom]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const autostart = params.get('autostart') === '1';
    let cancelled = false;
    let initialResolved = false;

    const restoreLocalSession = async () => {
      try {
        const res = await api.getMe();
        if (cancelled) return;
        if (res.user && res.token) {
          if (!userRef.current) {
            setAuthToken(res.token);
            setUser(res.user);
          }
          if (autostart) {
            const created = await api.createRoom({
              isSinglePlayer: true,
              settings: { birdCount: 4, kamoMode: true },
            });
            connectAndJoinRoom(created.roomCode, false);
          }
        } else if (autostart && !userRef.current) {
          const demo = await api.quickDemo();
          if (cancelled) return;
          setAuthToken(demo.token);
          setUser(demo.user);
          const created = await api.createRoom({
            isSinglePlayer: true,
            settings: { birdCount: 4, kamoMode: true },
          });
          connectAndJoinRoom(created.roomCode, false);
        }
      } catch {
        // 未登录
      } finally {
        if (!cancelled) {
          initialResolved = true;
          setAuthChecked(true);
        }
      }
    };

    // 先并行恢复本地会话，绝不被外网 Firebase 鉴权阻塞首屏登录态
    void restoreLocalSession();

    const unsubscribe = onAuthStateChanged(auth, async (fbUser) => {
      if (cancelled) return;
      setFirebaseUser(fbUser);

      if (fbUser && !autostart) {
        try {
          const [cloudProfile, idToken] = await Promise.all([
            loadOrCreateCloudProfile(fbUser),
            fbUser.getIdToken(),
          ]);
          if (cancelled) return;
          // 若用户在此期间已手动登录本地账号或已进入房间，不再用云端会话中途顶号
          if (roomRef.current || (userRef.current && userRef.current.id !== fbUser.uid && !userRef.current.id.startsWith('u_guest_'))) {
            return;
          }
          const synced = await api.syncFirebaseSession({ ...cloudProfile, idToken });
          if (cancelled) return;
          if (roomRef.current || (userRef.current && userRef.current.id !== synced.user.id && !userRef.current.id.startsWith('u_guest_'))) {
            return;
          }
          setAuthToken(synced.token);
          setUser(synced.user);
        } catch (err) {
          console.error('Failed to restore cloud profile, keeping local session:', err);
        } finally {
          if (!cancelled && !initialResolved) {
            initialResolved = true;
            setAuthChecked(true);
          }
        }
      }
    });

    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [connectAndJoinRoom]);

  useEffect(() => {
    if (!firebaseUser || !roomState || roomState.phase !== 'round_end' || !roomState.settlement) return;
    if (roomState.viewerRole !== 'player') return;

    const settlement = roomState.settlement;
    const settlementId =
      settlement.settlementId ??
      `${roomState.roomCode}_r${roomState.roundNumber}_t${roomState.turnId}`;
    if (savedRoundKeysRef.current.has(settlementId)) return;
    savedRoundKeysRef.current.add(settlementId);

    const mySeat = roomState.viewerSeat;
    const win = settlement.wins.find((w) => w.winnerSeat === mySeat);
    const won = !!win;
    const daHu = !!win && win.basePoints > 1;
    const scoreDelta = settlement.scoreDeltas[mySeat] ?? 0;
    const fanSummary =
      settlement.winnerSeat === null
        ? '流局'
        : won
          ? win!.fanNames.join('·') || '胡牌'
          : `${roomState.players[settlement.winnerSeat]?.catConfig.name ?? '对手'}胡牌`;

    const curStats = userRef.current?.stats ?? {
      gamesPlayed: 0,
      wins: 0,
      daHuWins: 0,
      totalScore: 0,
      fightsStarted: 0,
      parriesWon: 0,
    };
    const nextStats = {
      ...curStats,
      gamesPlayed: curStats.gamesPlayed + 1,
      wins: curStats.wins + (won ? 1 : 0),
      daHuWins: curStats.daHuWins + (daHu ? 1 : 0),
      totalScore: curStats.totalScore + scoreDelta,
    };

    recordCloudRoundResult(firebaseUser.uid, nextStats, {
      matchId: settlementId,
      roomCode: roomState.roomCode,
      roundNumber: roomState.roundNumber,
      won,
      daHu,
      scoreDelta,
      fanSummary,
    })
      .then((recorded) => {
        if (recorded) setUser((prev) => (prev ? { ...prev, stats: nextStats } : prev));
      })
      .catch((err) => {
        console.error('Cloud round history sync failed:', err);
      });
  }, [firebaseUser, roomState]);

  useEffect(() => {
    if (user && pendingRoomCode && !roomState) {
      const code = pendingRoomCode;
      setPendingRoomCode(null);
      window.history.replaceState({}, '', window.location.pathname);
      connectAndJoinRoom(code, false);
    }
  }, [user, pendingRoomCode, roomState, connectAndJoinRoom]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const activeEl = document.activeElement as HTMLElement | null;
      const tag = activeEl?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || activeEl?.isContentEditable) return;

      if (e.code === 'Escape') {
        if (e.repeat) return;
        if (showSettingsModal) setShowSettingsModal(false);
        else if (heqieLaunch) setHeqieLaunch(null);
        else if (showPaipuModal) setShowPaipuModal(false);
        else if (showWorkshop) setShowWorkshop(false);
        else if (inviteModalTab) setInviteModalTab(null);
        else if (fightTarget) setFightTarget(null);
        else if (roomRef.current && roomRef.current.phase === 'playing') {
          setShowPauseModal((v) => !v);
        }
        return;
      }

      if (showPauseModal || showSettingsModal || showPaipuModal || heqieLaunch || showWorkshop || inviteModalTab || fightTarget || incomingFight) {
        return;
      }
      if ((e.code === 'Enter' || e.code === 'Space') && e.repeat) return;

      const rm = roomRef.current;
      if (!rm && userRef.current) {
        if (tag === 'BUTTON' || tag === 'A') return;
        if (e.code === 'Enter' || e.code === 'Space') {
          e.preventDefault();
          handleStartSinglePlayer();
        }
        return;
      }

      if (!rm || rm.phase !== 'playing' || rm.viewerRole !== 'player') return;
      const myP = rm.players[rm.viewerSeat];
      if (!myP?.hand) return;

      if (
        rm.mySelfActions?.canHu ||
        myP.gangRevealTiles?.length ||
        myP.isKaiShaiLocked ||
        rm.turnPhase === 'haidi' ||
        rm.turnPhase === 'qishou'
      ) {
        return;
      }

      const keys: string[] =
        myP.mustDiscardDrawnTile && myP.drawnTile !== null
          ? ['drawn']
          : [...myP.hand.map((_, i) => `h:${i}`), ...(myP.drawnTile !== null ? ['drawn'] : [])];
      if (keys.length === 0) return;

      if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
        e.preventDefault();
        const curIdx = selectedKeyRef.current ? keys.indexOf(selectedKeyRef.current) : -1;
        const delta = e.code === 'ArrowLeft' ? -1 : 1;
        const nextIdx =
          curIdx === -1 ? keys.length - 1 : (curIdx + delta + keys.length) % keys.length;
        setSelectedHandKey(keys[nextIdx]);
      } else if (e.code === 'Enter') {
        if (rm.turnPhase === 'discard' && rm.currentTurnSeat === rm.viewerSeat) {
          if (myP.mustDiscardDrawnTile && myP.drawnTile !== null) {
            handleDiscardTile(myP.drawnTile);
            return;
          }
          if (!selectedKeyRef.current) return;
          let code: TileCode | null = null;
          if (selectedKeyRef.current === 'drawn') code = myP.drawnTile;
          else if (selectedKeyRef.current.startsWith('h:')) {
            code = myP.hand[Number(selectedKeyRef.current.slice(2))] ?? null;
          }
          if (code !== null) {
            handleDiscardTile(code);
          }
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showPauseModal, showWorkshop, showPaipuModal, heqieLaunch, inviteModalTab, showSettingsModal, fightTarget, incomingFight,
    sendWs, joining, quickKamoMode, quickTotalRounds, quickAIProfile, quickSeatAIProfiles]);

  const handleStartSinglePlayer = () => {
    if (joining) return;
    // 先把单帧建房开局指令立刻发上已预热的 WebSocket，再更新 UI 与音效，零额外 HTTP/握手往返
    ensureGameSocket({
      type: 'room:create_and_join',
      isSinglePlayer: true,
      asSpectator: false,
      settings: {
        birdCount: 2,
        kamoMode: quickKamoMode,
        totalRounds: quickTotalRounds,
        aiProfile: quickAIProfile,
        seatAIProfiles: quickSeatAIProfiles,
        revealOpponentHands: settings.revealOpponentHands,
      },
    });
    setJoining('solo');
    setLobbyError(null);
    if (isTouchMobile && !isFullscreen) void enterImmersiveLandscape();
    window.setTimeout(() => teahouseAudio.playDiceShuffle(), 0);
  };

  const handleStartWatchAIMatch = () => {
    if (joining) return;
    ensureGameSocket({
      type: 'room:create_and_join',
      isWatchAIOnly: true,
      asSpectator: true,
      settings: {
        birdCount: 2,
        kamoMode: quickKamoMode,
        spectatorCanPeek: true,
        totalRounds: quickTotalRounds,
        aiProfile: quickAIProfile,
        seatAIProfiles: quickSeatAIProfiles,
      },
    });
    setJoining('watch');
    setLobbyError(null);
    updateSettings({ cameraPreset: 'spectator_follow' });
    if (isTouchMobile && !isFullscreen) void enterImmersiveLandscape();
    window.setTimeout(() => teahouseAudio.playDiceShuffle(), 0);
  };

  const handleCreateMultiplayerRoom = () => {
    if (joining) return;
    ensureGameSocket({
      type: 'room:create_and_join',
      isSinglePlayer: false,
      asSpectator: false,
      settings: {
        birdCount: 2,
        kamoMode: quickKamoMode,
        spectatorCanPeek: false,
        totalRounds: quickTotalRounds,
        aiProfile: quickAIProfile,
        seatAIProfiles: quickSeatAIProfiles,
      },
    });
    setJoining('friends');
    setLobbyError(null);
    if (isTouchMobile && !isFullscreen) void enterImmersiveLandscape();
  };

  const handleJoinByCode = (asSpectator: boolean) => {
    if (joining) return;
    const code = joinCodeInput.trim().toUpperCase();
    if (code.length < 4) {
      setLobbyError('请输入 6 位房间号');
      return;
    }
    setLobbyError(null);
    setJoining(asSpectator ? 'peek' : 'sit');
    connectAndJoinRoom(code, asSpectator);
    if (isTouchMobile && !isFullscreen) void enterImmersiveLandscape();
  };

  const handleLeaveRoom = useCallback(() => {
    setJoining(null);
    activeSessionRef.current = null;
    pendingWsCmdRef.current = null;
    if (wsReconnectRef.current) {
      clearTimeout(wsReconnectRef.current);
      wsReconnectRef.current = null;
    }
    // 保留已认证的 WebSocket 连接在大厅待命，下次点击“快速开局”继续单帧秒进
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      try {
        wsRef.current.send(JSON.stringify({ type: 'room:leave' }));
      } catch {
        closeGameSocket();
      }
    }
    inFlightRef.current = null;
    pendingSettingsRef.current = [];
    reconnectAttemptRef.current = 0;
    setConnectionStatus({ state: 'connected', attempt: 0 });
    voiceManager.stop();
    setRoomState(null);
    setShowPauseModal(false);
    setFightTarget(null);
    setIncomingFight(null);
    setSelectedHandKey(null);
    setSkipChiPeng(false);
    setManagedMode(false);
    sceneRef.current?.setMode('title');
    api
      .getMe()
      .then((res) => {
        if (res.user) setUser(res.user);
      })
      .catch(() => {});
  }, [closeGameSocket]);

  const handleSetCameraPreset = useCallback(
    (cameraPreset: CameraPreset) => updateSettings({ cameraPreset }),
    [updateSettings],
  );
  const handleSetCamera25dHeight = useCallback(
    (camera25dHeight: number) => updateSettings({ camera25dHeight }),
    [updateSettings],
  );
  const handleToggleTrainingMode = useCallback(() => {
    setSettings((prev) => {
      const next = { ...prev, trainingMode: !prev.trainingMode };
      saveGameSettings(next);
      return next;
    });
  }, []);
  const handleToggleRevealOpponentHands = useCallback(() => {
    const curRoom = roomRef.current;
    if (!curRoom || !curRoom.isSinglePlayer) return;
    const nextReveal = !curRoom.settings.revealOpponentHands;
    updateSettings({ revealOpponentHands: nextReveal });
    handleUpdateRoomSettings({ revealOpponentHands: nextReveal });
  }, [handleUpdateRoomSettings, updateSettings]);
  const handleToggleFocusMode = useCallback(() => setFocusMode((v) => !v), []);
  const handleToggleMute = useCallback(() => {
    setSettings((prev) => {
      const next = { ...prev, muted: !prev.muted };
      saveGameSettings(next);
      return next;
    });
  }, []);
  const handleOpenSettings = useCallback(() => setShowSettingsModal(true), []);
  const handleOpenPause = useCallback(() => setShowPauseModal(true), []);
  const handleSelfAction = useCallback(
    (action: string, tile?: TileCode): boolean =>
      Boolean(sendWs({ type: 'game:self_action', action, tile })),
    [sendWs],
  );
  const handleReactAction = useCallback(
    (action: string, chiPair?: [TileCode, TileCode]): boolean =>
      Boolean(sendWs({ type: 'game:react', action, chiPair })),
    [sendWs],
  );
  const handleTriggerFight = useCallback(
    (move: FightMoveId, targetType: 'seat' | 'spectator', targetId: string) =>
      sendWs({ type: 'fight:trigger', move, targetType, targetId }),
    [sendWs],
  );
  const handleParryFight = useCallback(
    (fightId: string, counterBrawl: boolean) => {
      setIncomingFight(null);
      sendWs({ type: 'fight:parry', fightId, counterBrawl });
    },
    [sendWs],
  );
  const handleTriggerTaunt = useCallback(
    (tauntId: TauntId, bubbleText?: string) =>
      sendWs({ type: 'taunt:trigger', tauntId, bubbleText }),
    [sendWs],
  );
  const handleSelectSpectatorSeat = useCallback(
    (seat: number): boolean => Boolean(sendWs({ type: 'spectator:seat', seat })),
    [sendWs],
  );
  const handleToggleSkipChiPeng = useCallback(() => setSkipChiPeng((v) => !v), []);
  const handleToggleManagedMode = useCallback(() => setManagedMode((v) => !v), []);

  const handleSaveCat = async (catConfig: CatConfig) => {
    // 先落库到游戏服务端并即时刷新本地账号状态，避免云端 Firestore 超时/受限导致无法保存
    const res = await api.saveCatConfig(catConfig);
    setUser(res.user);

    if (firebaseUser) {
      let timerId: number | undefined;
      try {
        await Promise.race([
          saveCloudCatConfig(firebaseUser.uid, res.user.catConfig),
          new Promise<never>((_, reject) => {
            timerId = window.setTimeout(() => reject(new Error('cloud-sync-timeout')), 4000);
          }),
        ]);
      } catch (err) {
        console.warn('[handleSaveCat] Cloud Firestore sync skipped/failed (server save succeeded):', err);
      } finally {
        if (timerId !== undefined) window.clearTimeout(timerId);
      }
    }
  };

  const handleLogout = async () => {
    await Promise.allSettled([api.logout(), signOutFirebase()]);
    setAuthToken(null);
    handleLeaveRoom();
    closeGameSocket();
    setFirebaseUser(null);
    setUser(null);
  };

  const getSceneStats = useCallback(() => sceneRef.current?.getRenderStats() ?? null, []);
  const [perfQueryForced, setPerfQueryForced] = useState(
    () => typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('perf') === '1',
  );
  const showPerfMonitor = settings.showPerfOverlay || perfQueryForced;

  const isInTitle = !roomState;

  return (
    <div
      data-virtual-landscape={virtualLandscape ? 'true' : undefined}
      className={
        virtualLandscape
          ? 'th-stage-rotated-landscape group/stage bg-[#140d09] text-[#f6efe2]'
          : 'relative h-dvh w-screen overflow-hidden group/stage bg-[#140d09] text-[#f6efe2]'
      }
    >
      {/* 全屏 3D 岳麓茶馆实时场景 */}
      <div ref={canvasMountRef} data-testid="teahouse-canvas" className="fixed inset-0 z-0 h-full w-full" />
      {sceneLoadError && (
        <div className="fixed bottom-4 left-1/2 z-50 flex -translate-x-1/2 items-center gap-3 rounded-xl border border-[#d69c5b]/70 bg-[#24140d]/95 px-4 py-2.5 text-xs text-[#f8e7c8] shadow-2xl">
          <span>3D 牌桌模块加载失败（可能刚发布新版本）</span>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="th-btn-primary rounded-md px-3 py-1 text-xs font-bold"
          >
            刷新重试
          </button>
        </div>
      )}

      {/* 极简开关式 WebGPU/WebGL 2 性能监控浮层（生产环境默认关闭，可在设置开启或点击关闭） */}
      {showPerfMonitor && (
        <PerfOverlay
          getStats={getSceneStats}
          positionClass={isInTitle ? 'bottom-3 left-3' : 'top-[52px] left-3'}
          onClose={() => {
            setPerfQueryForced(false);
            updateSettings({ showPerfOverlay: false });
          }}
        />
      )}

      {/* ==================== 岳麓茶馆大厅（标题靠左上留白给 3D 茶馆与四猫） ==================== */}
      {isInTitle && (
        <div className="pointer-events-none fixed inset-0 z-10 flex flex-col gap-2 p-3 sm:p-4 md:p-6 [@media(max-height:500px)]:p-2">
          {/* 顶部栏：左上精致岳麓茶馆牌匾 + 右上克制功能图标 */}
          <div className="flex shrink-0 items-start justify-between gap-2">
            <div className="pointer-events-auto min-w-0 space-y-2.5">
              {/* 中式漆金品牌牌匾（锚定左上，不遮挡茶桌与四猫） */}
              <svg
                viewBox="0 0 420 124"
                className={`w-[260px] max-w-full sm:w-[320px] drop-shadow-[0_10px_24px_rgba(0,0,0,0.75)] ${user ? 'max-sm:hidden [@media(max-height:560px)]:hidden' : ''}`}
                role="img"
                aria-label="岳麓茶馆 · 3D 长沙麻将"
              >
                <rect
                  x="4"
                  y="4"
                  width="412"
                  height="116"
                  rx="10"
                  fill="rgba(24, 14, 9, 0.9)"
                  stroke="#cfa75b"
                  strokeWidth="2"
                />
                <rect
                  x="11"
                  y="11"
                  width="398"
                  height="102"
                  rx="6"
                  fill="none"
                  stroke="rgba(207, 167, 91, 0.3)"
                  strokeWidth="1"
                />
                <rect x="24" y="24" width="34" height="76" rx="4" fill="#a62820" />
                <text
                  x="41"
                  y="54"
                  textAnchor="middle"
                  fill="#fae8c8"
                  fontSize="18"
                  fontWeight="900"
                  fontFamily="Noto Serif SC, Songti SC, serif"
                >
                  湘
                </text>
                <text
                  x="41"
                  y="86"
                  textAnchor="middle"
                  fill="#fae8c8"
                  fontSize="18"
                  fontWeight="900"
                  fontFamily="Noto Serif SC, Songti SC, serif"
                >
                  牌
                </text>
                <text
                  x="76"
                  y="64"
                  fill="#f8e8c6"
                  fontSize="40"
                  fontWeight="900"
                  letterSpacing="6"
                  fontFamily="Noto Serif SC, Songti SC, serif"
                >
                  岳麓茶馆
                </text>
                <text
                  x="78"
                  y="96"
                  fill="#d2af6a"
                  fontSize="15"
                  fontWeight="600"
                  letterSpacing="3"
                  fontFamily="Noto Sans SC, sans-serif"
                >
                  3D 长沙麻将 · 老茶馆猫局
                </text>
              </svg>

              {/* 已登录茶客名片（紧凑展示头像、战绩与猫咪工坊入口） */}
              {user && (
                <div className="th-panel flex w-fit max-w-full flex-wrap items-center gap-2 rounded-xl p-2 text-xs sm:gap-3 sm:px-3.5 sm:py-2.5">
                  <CatAvatar cat={user.catConfig} size={38} highlight />
                  <div>
                    <div className="flex items-center gap-1.5 font-display text-sm font-bold text-[#fff3dd]">
                      <span>{user.catConfig.name}</span>
                      {firebaseUser && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-[#183529] px-1.5 py-0.5 font-sans text-[10px] font-semibold text-[#96dfbd]">
                          <Cloud className="h-2.5 w-2.5" />
                          云端
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 flex items-center gap-2 text-[11px] text-[#bca586]">
                      <span>{BREED_MAP[user.catConfig.breed]?.name ?? '橘猫'}</span>
                      <span>·</span>
                      <span className="font-num">
                        <Trophy className="mr-0.5 inline h-3 w-3 text-[#dfc070]" />
                        {user.stats.wins}胜/{user.stats.gamesPlayed}局
                      </span>
                      <span className="font-num text-[#dfc070]">{user.stats.totalScore}分</span>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setPaipuLaunchOpts({});
                        setShowPaipuModal(true);
                      }}
                      className="th-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold whitespace-nowrap"
                    >
                      <ScrollText className="h-3.5 w-3.5 text-[#dfc070]" />
                      我的牌谱
                    </button>
                    <button
                      type="button"
                      onClick={() => setHeqieLaunch({ tab: 'daily' })}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#48a87e]/80 bg-[#143a29] px-2.5 py-1.5 text-xs font-bold text-[#9cf5cb] whitespace-nowrap hover:bg-[#1a4d37]"
                    >
                      <Flame className="h-3.5 w-3.5 text-[#8ef5c6]" />
                      何切训练
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowWorkshop(true)}
                      className="th-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold whitespace-nowrap"
                    >
                      <Palette className="h-3.5 w-3.5 text-[#dfc070]" />
                      猫咪工坊
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* 右上极简图标栏（次要功能收纳于设置与图标） */}
            <div className="pointer-events-auto flex shrink-0 items-center gap-1.5 max-sm:grid max-sm:grid-cols-2">
              <PWAInstallButton compact />
              {isTouchMobile && (
                <button
                  type="button"
                  onClick={toggleFullscreen}
                  aria-label={isFullscreen ? '退出全屏' : '全屏隐藏地址栏'}
                  title={isFullscreen ? '退出全屏' : '全屏隐藏地址栏'}
                  className="th-pill rounded-lg p-2 text-[#e8d4b4] hover:border-[#dfc070]"
                >
                  {isFullscreen ? (
                    <Minimize2 className="h-4 w-4 text-[#ffe39a]" />
                  ) : (
                    <Maximize2 className="h-4 w-4 text-[#dfc070]" />
                  )}
                </button>
              )}
              <button
                type="button"
                onClick={() => setShowSettingsModal(true)}
                aria-label="游戏设置"
                title="游戏设置"
                className="th-pill rounded-lg p-2 text-[#e8d4b4] hover:border-[#dfc070]"
              >
                <Sliders className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => updateSettings({ muted: !settings.muted })}
                aria-label={settings.muted ? '开启声音' : '静音'}
                title={settings.muted ? '开启声音' : '静音'}
                className="th-pill rounded-lg p-2 text-[#e8d4b4] hover:border-[#dfc070]"
              >
                {settings.muted ? (
                  <VolumeX className="h-4 w-4 text-[#eb786e]" />
                ) : (
                  <Volume2 className="h-4 w-4" />
                )}
              </button>
              {user && (
                <>
                  {user.isAdmin && (
                    <button
                      type="button"
                      onClick={() => setInviteModalTab('users')}
                      aria-label="账号管理与重置密码"
                      title="账号管理与重置密码"
                      className="th-pill rounded-lg p-2 text-[#e8d4b4] hover:border-[#dfc070]"
                    >
                      <Shield className="h-4 w-4 text-[#79c496]" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setInviteModalTab('codes')}
                    aria-label="注册码管理"
                    title="注册码管理"
                    className="th-pill rounded-lg p-2 text-[#e8d4b4] hover:border-[#dfc070]"
                  >
                    <KeyRound className="h-4 w-4 text-[#dfc070]" />
                  </button>
                  <button
                    type="button"
                    onClick={handleLogout}
                    aria-label="退出账号"
                    title="退出账号"
                    className="th-pill rounded-lg p-2 text-[#cbb38e] hover:border-[#dfc070]"
                  >
                    <LogOut className="h-4 w-4" />
                  </button>
                </>
              )}
            </div>
          </div>

          {/* 右下 / 右中主操作区：让茶馆牌桌居中通透呈现 */}
          <div className="flex min-h-0 flex-1 items-center justify-end">
            <div className="th-title-actions pointer-events-auto max-h-full w-full max-w-[390px] overflow-y-auto overscroll-contain rounded-xl teahouse-scroll">
              <TitlePanel
                loggedIn={!!user}
                onCollapse={(collapsed) => {
                  titleOverviewRef.current = collapsed;
                  sceneRef.current?.setTitleOverview(collapsed);
                }}
              >
              {!authChecked ? (
                <div className="p-6 text-center text-sm text-[#cbb38e]">
                  正在推开岳麓茶馆木门...
                </div>
              ) : !user ? (
                <AuthGatePanel
                  pendingRoomCode={pendingRoomCode}
                  onAuthenticated={(u, t, fbUser) => {
                    setAuthToken(t);
                    if (fbUser !== undefined) setFirebaseUser(fbUser);
                    setUser(u);
                  }}
                />
              ) : (
                <div className="p-4 sm:p-5">
                  {/* 快速开始单人局（最高优先级 CTA） */}
                  <button
                    type="button"
                    data-start="true"
                    disabled={!!joining}
                    onClick={handleStartSinglePlayer}
                    className="th-btn-primary mb-3 flex w-full items-center justify-center gap-2 rounded-lg py-3 font-display text-base font-bold"
                  >
                    <Play className="h-5 w-5" />
                    {joining === 'solo' ? '正在开局…' : '快速开局（单人战三猫）'}
                  </button>

                  {/* 联机开房 & 侧后围观 */}
                  <div className="mb-3.5 grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      disabled={!!joining}
                      onClick={handleCreateMultiplayerRoom}
                      className="th-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-bold"
                    >
                      <Users className="h-4 w-4 text-[#dfc070]" />
                      {joining === 'friends' ? '正在开房…' : '创建好友包厢'}
                    </button>
                    <button
                      type="button"
                      disabled={!!joining}
                      onClick={handleStartWatchAIMatch}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#6cb294]/45 bg-[#172c23] py-2 text-xs font-bold text-[#c6f2de] transition-colors hover:bg-[#213e31]"
                    >
                      <Eye className="h-4 w-4" />
                      {joining === 'watch' ? '正在开局…' : '围观猫局'}
                    </button>
                  </div>

                  {/* 紧凑规则参数区 */}
                  <div className="mb-3.5 space-y-2 rounded-lg border border-[#442e1e] bg-[#130b07] p-3 text-xs">
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <div className="mb-1 text-[11px] text-[#b49c7c]">胡牌规则</div>
                        <button
                          type="button"
                          onClick={() => setQuickKamoMode((v) => !v)}
                          className={`w-full rounded py-1.5 text-xs font-bold transition-colors ${
                            quickKamoMode
                              ? 'bg-[#9d2922] text-[#fff5e2]'
                              : 'bg-[#281910] text-[#cbb38e] hover:bg-[#382316]'
                          }`}
                        >
                          {quickKamoMode ? '卡摸 · 小胡自摸' : '常规 · 可抓炮'}
                        </button>
                      </div>
                      <div>
                        <div className="mb-1 text-[11px] text-[#b49c7c]">抓鸟规则</div>
                        <div className="font-num flex items-center justify-center rounded border border-[#4a3320] bg-[#1e130c] py-1.5 text-xs font-bold text-[#e6c37a]">
                          固定扎 2 鸟
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2 pt-0.5">
                      <span className="text-[11px] text-[#b49c7c]">开局局数</span>
                      <div className="grid flex-1 max-w-[220px] grid-cols-4 gap-1">
                        {VALID_TOTAL_ROUNDS.map((rounds) => (
                          <button
                            key={rounds}
                            type="button"
                            onClick={() => setQuickTotalRounds(rounds)}
                            className={`font-num rounded py-1 text-xs font-bold transition-colors ${
                              quickTotalRounds === rounds
                                ? 'bg-[#c99b44] text-[#1a1008]'
                                : 'bg-[#261810] text-[#baa282] hover:bg-[#362216]'
                            }`}
                          >
                            {rounds}局
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5 border-t border-[#2f1e13] pt-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="shrink-0 text-[11px] text-[#b49c7c]">AI 难度</span>
                        <span className="truncate text-[10px] text-[#8f785d]">
                          {!isUniformSeatAIProfiles(quickSeatAIProfiles)
                            ? '各座位已单独配置强度'
                            : (
                                aiProfiles.find((p) => p.id === quickAIProfile) ??
                                aiProfiles.find((p) => p.isDefault && p.available) ??
                                aiProfiles.find((p) => p.available)
                              )?.description ?? ''}
                        </span>
                      </div>
                      <div className="grid grid-cols-5 gap-1">
                        {aiProfiles
                          .filter((p) => p.available)
                          .map((profile) => {
                            const active =
                              isUniformSeatAIProfiles(quickSeatAIProfiles) &&
                              quickSeatAIProfiles[0] === profile.id;
                            const isSaobi = profile.id === 'saobi';
                            return (
                              <button
                                key={profile.id}
                                type="button"
                                onClick={() => {
                                  const id = normalizeAIProfile(profile.id);
                                  setQuickAIProfile(id);
                                  setQuickSeatAIProfiles([id, id, id, id]);
                                }}
                                title={profile.description}
                                className={`flex flex-col items-center justify-center rounded px-1 py-1.5 text-center transition-colors ${
                                  active
                                    ? isSaobi
                                      ? 'border border-[#f287c5]/85 bg-[#461b39] text-[#ffd4ef]'
                                      : 'border border-[#e6c37a]/80 bg-[#3a2613] text-[#ffe8ad]'
                                    : isSaobi
                                      ? 'border border-[#6a2c53]/60 bg-[#2c1524] text-[#e6a6cd] hover:bg-[#3f1c33]'
                                      : 'border border-transparent bg-[#261810] text-[#baa282] hover:bg-[#362216]'
                                }`}
                              >
                                <span className="text-[11px] font-bold leading-tight">
                                  {profile.label}
                                </span>
                                <span
                                  className={`mt-0.5 text-[9px] leading-none ${
                                    active
                                      ? isSaobi
                                        ? 'text-[#ff9ed8]'
                                        : 'text-[#7ce6b3]'
                                      : isSaobi
                                        ? 'text-[#d882b8]'
                                        : 'text-[#8c7559]'
                                  }`}
                                >
                                  {profile.badge}
                                </span>
                              </button>
                            );
                          })}
                      </div>
                      <div className="pt-1">
                        <div className="mb-1 flex items-center justify-between text-[10px] text-[#9b8366]">
                          <span>各座位 AI 强度（可混搭）</span>
                          {!isUniformSeatAIProfiles(quickSeatAIProfiles) && (
                            <span className="text-[#dfc070]">混搭</span>
                          )}
                        </div>
                        <div className="grid grid-cols-4 gap-1">
                          {(['东位', '南位', '西位', '北位'] as const).map((wind, seatIdx) => (
                            <label key={wind} className="flex flex-col gap-0.5">
                              <span className="text-center text-[10px] text-[#8f785d]">{wind}</span>
                              <select
                                aria-label={`${wind} AI 强度`}
                                value={quickSeatAIProfiles[seatIdx]}
                                onChange={(e) => {
                                  const nextId = normalizeAIProfile(e.target.value);
                                  const nextSeats: SeatAIDifficulties = [...quickSeatAIProfiles] as SeatAIDifficulties;
                                  nextSeats[seatIdx] = nextId;
                                  setQuickSeatAIProfiles(nextSeats);
                                  if (isUniformSeatAIProfiles(nextSeats)) {
                                    setQuickAIProfile(nextId);
                                  }
                                }}
                                className="rounded border border-[#4a3320] bg-[#1d120b] px-1 py-1 text-center text-[11px] font-semibold text-[#f3dfb8] focus:border-[#dfc070] focus:outline-none"
                              >
                                {aiProfiles
                                  .filter((p) => p.available)
                                  .map((profile) => (
                                    <option key={profile.id} value={profile.id}>
                                      {profile.label}
                                    </option>
                                  ))}
                              </select>
                            </label>
                          ))}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2 pt-0.5">
                      <span className="text-[11px] text-[#b49c7c]">单人练习</span>
                      <div className="flex flex-wrap items-center justify-end gap-1.5">
                        <button
                          type="button"
                          onClick={() => updateSettings({ trainingMode: !settings.trainingMode })}
                          className={`rounded px-2.5 py-1 text-xs font-bold transition-colors ${
                            settings.trainingMode
                              ? 'border border-[#62c298]/70 bg-[#1a4a36] text-[#c7f9e3]'
                              : 'bg-[#261810] text-[#baa282] hover:bg-[#362216]'
                          }`}
                        >
                          {settings.trainingMode ? 'AI 训练 · 开' : 'AI 训练 · 关'}
                        </button>
                        <button
                          type="button"
                          data-testid="lobby-reveal-opponents-toggle"
                          onClick={() =>
                            updateSettings({ revealOpponentHands: !settings.revealOpponentHands })
                          }
                          className={`rounded px-2.5 py-1 text-xs font-bold transition-colors ${
                            settings.revealOpponentHands
                              ? 'border border-[#e6c46d]/80 bg-[#3d2810] text-[#ffe8ab]'
                              : 'bg-[#261810] text-[#baa282] hover:bg-[#362216]'
                          }`}
                        >
                          {settings.revealOpponentHands ? '显示对手手牌 · 开' : '显示对手手牌 · 关'}
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* 加入好友房间 */}
                  <div className="border-t border-[#3f2a1b] pt-3">
                    <label
                      htmlFor="join-room-code"
                      className="mb-1.5 block text-[11px] font-medium text-[#cbb38e]"
                    >
                      输入房间号加入包厢
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        id="join-room-code"
                        type="text"
                        maxLength={6}
                        value={joinCodeInput}
                        onChange={(e) => setJoinCodeInput(e.target.value.toUpperCase())}
                        placeholder="如 YL8826"
                        className="font-num min-w-0 flex-1 rounded-lg border border-[#5e422a] bg-[#130b07] px-3 py-1.5 text-sm uppercase tracking-widest text-[#ffe29e] placeholder-[#735c45] focus:border-[#e0b85e] focus:outline-none"
                      />
                      <button
                        type="button"
                        disabled={!!joining}
                        onClick={() => handleJoinByCode(false)}
                        className="th-btn-secondary rounded-lg px-3 py-1.5 text-xs font-bold whitespace-nowrap"
                      >
                        {joining === 'sit' ? '入座中…' : '入座'}
                      </button>
                      <button
                        type="button"
                        disabled={!!joining}
                        onClick={() => handleJoinByCode(true)}
                        className="rounded-lg border border-[#5b9b81]/45 bg-[#193026] px-3 py-1.5 text-xs font-bold text-[#bfeeda] hover:bg-[#244436] whitespace-nowrap"
                      >
                        {joining === 'peek' ? '连接中…' : '围观'}
                      </button>
                    </div>
                  </div>

                  {lobbyError && (
                    <div
                      role="alert"
                      className="mt-2.5 rounded-lg bg-[#3a1615] px-3 py-1.5 text-xs text-[#ffb8b4]"
                    >
                      {lobbyError}
                    </div>
                  )}
                </div>
              )}
              </TitlePanel>
            </div>
          </div>

          {/* 底部极简提示（仅登录后显示，登录前保持画面纯粹） */}
          <div className="hidden shrink-0 justify-center sm:flex [@media(max-height:560px)]:hidden">
            {user && (
              <div className="th-pill rounded-md px-3.5 py-1 text-[11px] text-[#cbb697]">
                轻点手牌选牌 · 再点或上滑顺畅出牌 · 悬停牌河看大图 · 点击对手猫咪可发起茶馆互动
              </div>
            )}
          </div>
        </div>
      )}

      {/* ==================== 好友包厢等待大厅 ==================== */}
      {roomState && roomState.phase === 'lobby' && user && (
        <RoomLobbyModal
          room={roomState}
          myUserId={user.id}
          aiProfiles={aiProfiles}
          collapsed={lobbyCollapsed}
          onCollapsedChange={setLobbyCollapsed}
          onSelectSeat={(seat) => Boolean(sendWs({ type: 'room:seat', seat }))}
          onUpdateSettings={handleUpdateRoomSettings}
          onStartMatch={() => Boolean(sendWs({ type: 'room:start' }))}
          onLeave={handleLeaveRoom}
          onThrowPaper={(seat) =>
            sendWs({ type: 'fight:trigger', move: 'paper_ball', targetType: 'seat', targetId: String(seat) })
          }
        />
      )}

      {/* ==================== 牌桌主界面 HUD ==================== */}
      {roomState && roomState.phase !== 'lobby' && user && (
        <GameHud
          room={roomState}
          gangAction={roomState.phase === 'playing' ? gangAction : null}
          labels={labels}
          handActionBottomPx={handActionBottomPx}
          handTileAnchors={handTileAnchors}
          centerDialAnchor={centerDialAnchor}
          selectedHandKey={selectedHandKey}
          onTingMarkersChange={handleTingMarkersChange}
          cameraPreset={settings.cameraPreset}
          camera25dHeight={settings.camera25dHeight}
          tileBackStyle={settings.tileBackStyle}
          focusMode={focusMode}
          muted={settings.muted}
          dialectBubblesEnabled={settings.dialect === 'changsha'}
          showDiscardPreview={settings.showDiscardPreview}
          showTingHelper={settings.showTingHelper}
          trainingMode={settings.trainingMode}
          serverClockOffsetMs={serverClockOffsetMs}
          incomingFight={incomingFight}
          fightTarget={fightTarget}
          onSetCameraPreset={handleSetCameraPreset}
          onSetCamera25dHeight={handleSetCamera25dHeight}
          onToggleTrainingMode={handleToggleTrainingMode}
          onToggleRevealOpponentHands={handleToggleRevealOpponentHands}
          onToggleFocusMode={handleToggleFocusMode}
          onToggleMute={handleToggleMute}
          onOpenSettings={handleOpenSettings}
          onOpenPause={handleOpenPause}
          onLeaveRoom={handleLeaveRoom}
          onSelectHandKey={setSelectedHandKey}
          onDiscardTile={handleDiscardTile}
          onSelfAction={handleSelfAction}
          onReact={handleReactAction}
          onOpenFightTarget={setFightTarget}
          onTriggerFight={handleTriggerFight}
          onParryFight={handleParryFight}
          onTriggerTaunt={handleTriggerTaunt}
          onSelectSpectatorSeat={handleSelectSpectatorSeat}
          dismissPopoversSeq={dismissPopoversSeq}
          skipChiPeng={skipChiPeng}
          managedMode={managedMode}
          onToggleSkipChiPeng={handleToggleSkipChiPeng}
          onToggleManagedMode={handleToggleManagedMode}
          isFullscreen={isFullscreen}
          onToggleFullscreen={toggleFullscreen}
          connectionStatus={connectionStatus}
          onManualReconnect={handleManualReconnect}
          onShowNameplatesChange={handleShowNameplatesChange}
        />
      )}

      {/* ==================== 胡牌/流局短暂亮牌庆祝横幅（可点按立即进结算） ==================== */}
      {showRoundEndBeat && roomState?.settlement && (
        <button
          type="button"
          onClick={() => settlementId && setSettlementReadyId(settlementId)}
          className="fixed inset-0 z-40 flex items-center justify-center bg-transparent"
          aria-label="查看本局结算"
        >
          <div className="th-animate-callout rounded-2xl border-2 border-[#f3cf76]/90 bg-gradient-to-r from-[#5a1711]/95 via-[#842318]/95 to-[#5a1711]/95 px-8 py-3.5 text-center shadow-[0_12px_40px_rgba(0,0,0,0.65)]">
            <div className="font-display text-3xl font-black tracking-widest text-[#fff3d2] drop-shadow">
              {roomState.settlement.wins.length > 0
                ? roomState.settlement.isSelfDraw
                  ? '自摸胡牌！'
                  : '胡 牌！'
                : '荒庄流局'}
            </div>
            {roomState.settlement.wins.length > 0 && (
              <div className="mt-1 text-xs font-bold tracking-wider text-[#f7db94]">
                {roomState.settlement.wins
                  .map((w) => roomState.players[w.winnerSeat]?.catConfig.name)
                  .filter(Boolean)
                  .join('、')}{' '}
                · {roomState.settlement.fanNames.join(' · ')}
              </div>
            )}
          </div>
        </button>
      )}

      {/* ==================== 真实麻将牌型结算弹窗（静态导入，零 Suspense 闪屏） ==================== */}
      {showSettlementModal && roomState && user && (
        <SettlementModal
          room={roomState}
          myUserId={user.id}
          backStyle={settings.tileBackStyle}
          peekingBoard={peekingSettlementBoard}
          onTogglePeekBoard={() => setPeekingSettlementBoard((v) => !v)}
          onOpenAIReview={() => {
            const stId = roomState.settlement?.settlementId;
            setPaipuLaunchOpts({
              recordId: stId ? `${stId}_s${roomState.viewerSeat}` : null,
              tab: 'ai',
            });
            setShowPaipuModal(true);
          }}
          onNextRound={() => {
            voiceManager.stop();
            sendWs({ type: 'room:start' });
          }}
          onReturnLobby={handleLeaveRoom}
        />
      )}

      {/* ==================== 牌局菜单与规则速览 ==================== */}
      {showPauseModal && roomState && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="th-panel th-animate-modal w-full max-w-md rounded-xl p-5">
            <div className="mb-3 flex items-center justify-between border-b border-[#4a3221] pb-2.5">
              <div>
                <h2 className="font-display text-lg font-bold text-[#f9ebd4]">茶馆牌局菜单</h2>
                <p className="text-[11px] text-[#b49c7c]">
                  房间 {roomState.roomCode} · {roomState.settings.kamoMode ? '卡摸模式' : '常规模式'} · 对局计时进行中
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowPauseModal(false)}
                aria-label="关闭菜单"
                className="rounded p-1 text-[#bfa786] hover:bg-[#322014] hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mb-4 space-y-1.5 rounded-lg border border-[#452e1e] bg-[#140c08] p-3 text-left text-[11px] leading-relaxed text-[#d7c3a3]">
              <div className="font-display text-xs font-bold text-[#ecc977]">长沙麻将规则速览</div>
              <div>
                <strong className="text-[#ffe8b3]">平胡（小胡）</strong>：基础 1 分，须以 2/5/8 作将；卡摸模式下平胡仅允许自摸。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">大胡</strong>：每项基础 4 分，将将胡（全 2/5/8 无需成顺刻）、七小对、清一色、碰碰胡、全求人、杠上开花、杠上炮、抢杠胡、海底捞月均无需 2/5/8 作将。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">起手胡与四喜</strong>：所有起手胡（大四喜、板板胡、缺一色、六六顺）与中途四喜均可自由选择胡或不胡；点击胡才摇两粒骰子按抓鸟规则（每项基础 1 分）即时算分，不点不计分。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">补张与开骰</strong>：补张从尾墩摸一张可换打；开杠后听牌即可开骰亮 0–4 张，过胡后锁听。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">海底与抓鸟</strong>：仅听牌者可摸海底，海底胡 4 分并以海底牌计双鸟；1/5/9 命中赢家，2/6 下家，3/7 对家，4/8 上家。
              </div>
            </div>

            <div className="space-y-2">
              <button
                type="button"
                onClick={() => setShowPauseModal(false)}
                className="th-btn-primary w-full rounded-lg py-2.5 text-sm font-bold"
              >
                继续牌局
              </button>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setShowPauseModal(false);
                    setPaipuLaunchOpts({});
                    setShowPaipuModal(true);
                  }}
                  className="th-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold"
                >
                  <ScrollText className="h-3.5 w-3.5 text-[#dfc070]" />
                  我的牌谱
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShowPauseModal(false);
                    setHeqieLaunch({ tab: 'daily' });
                  }}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#48a87e]/80 bg-[#143a29] py-2 text-xs font-bold text-[#9cf5cb] hover:bg-[#1a4c36]"
                >
                  <Flame className="h-3.5 w-3.5 text-[#8ef5c6]" />
                  何切训练
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShowPauseModal(false);
                    setShowSettingsModal(true);
                  }}
                  className="th-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold"
                >
                  <Sliders className="h-3.5 w-3.5 text-[#dfc070]" />
                  游戏设置
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShowPauseModal(false);
                    setShowWorkshop(true);
                  }}
                  className="th-btn-secondary inline-flex items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold"
                >
                  <Palette className="h-3.5 w-3.5 text-[#dfc070]" />
                  猫咪工坊
                </button>
              </div>
              <button
                type="button"
                onClick={handleLeaveRoom}
                className="w-full rounded-lg border border-[#5a3d28] bg-[#160d08] py-2 text-xs font-medium text-[#cbb38e] hover:bg-[#2a1a10]"
              >
                离开房间返回大厅
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ==================== 统一游戏设置弹窗 ==================== */}
      {showSettingsModal && (
        <Suspense fallback={<ModalLoading />}>
          <SettingsModal
            settings={settings}
            isSpectator={roomState?.viewerRole === 'spectator'}
            onChange={(patch) => {
              updateSettings(patch);
              if (
                typeof patch.revealOpponentHands === 'boolean' &&
                roomRef.current?.isSinglePlayer
              ) {
                handleUpdateRoomSettings({ revealOpponentHands: patch.revealOpponentHands });
              }
            }}
            onClose={() => setShowSettingsModal(false)}
          />
        </Suspense>
      )}

      {/* ==================== 3D 猫咪白模与涂装工坊 ==================== */}
      {showWorkshop && user && (
        <Suspense fallback={<ModalLoading />}>
          <CatWorkshopModal
            initialConfig={user.catConfig}
            onSave={handleSaveCat}
            onClose={() => setShowWorkshop(false)}
          />
        </Suspense>
      )}

      {/* ==================== 我的牌谱历史复盘弹窗 ==================== */}
      {showPaipuModal && user && (
        <Suspense fallback={<ModalLoading />}>
          <PaipuModal
            backStyle={settings.tileBackStyle}
            initialRecordId={paipuLaunchOpts.recordId ?? null}
            initialTab={paipuLaunchOpts.tab ?? 'final'}
            onOpenHeqie={(payload) => {
              setShowPaipuModal(false);
              if (payload?.tab === 'practice_one' && payload.record && payload.decision) {
                const q = buildHeqieFromPaipuDecision(payload.record, payload.decision);
                setHeqieLaunch({ tab: 'mistakes', initialQuestion: q });
              } else {
                setHeqieLaunch({ tab: 'mistakes', initialQuestion: null });
              }
            }}
            onClose={() => setShowPaipuModal(false)}
          />
        </Suspense>
      )}

      {/* ==================== 长沙麻将「何切训练营」弹窗 ==================== */}
      {heqieLaunch && user && (
        <Suspense fallback={<ModalLoading />}>
          <HeqieModal
            backStyle={settings.tileBackStyle}
            initialTab={heqieLaunch.tab}
            initialQuestion={heqieLaunch.initialQuestion ?? null}
            onClose={() => setHeqieLaunch(null)}
          />
        </Suspense>
      )}

      {/* ==================== 注册码与账号管理 ==================== */}
      {inviteModalTab && user && (
        <Suspense fallback={<ModalLoading />}>
          <InviteCodeModal
            isAdmin={Boolean(user.isAdmin)}
            initialTab={inviteModalTab}
            onClose={() => setInviteModalTab(null)}
          />
        </Suspense>
      )}
    </div>
  );
}
