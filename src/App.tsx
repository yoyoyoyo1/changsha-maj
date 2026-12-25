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
import {
  MahjongSceneController,
  type ProjectedHandTileAnchor,
  type ProjectedLabel,
} from './engine/mahjongSceneController';
import { voiceManager } from './engine/VoiceManager';
import { teahouseAudio } from './engine/audio';
import { TitlePanel } from './components/TitlePanel';
import { AuthGatePanel } from './components/AuthGatePanel';
import { CatAvatar } from './components/CatAvatar';
import { RoomLobbyModal } from './components/RoomLobbyModal';
import { GameHud } from './components/GameHud';
import { PerfOverlay } from './components/PerfOverlay';

const CatWorkshopModal = React.lazy(() =>
  import('./components/CatWorkshopModal').then((m) => ({ default: m.CatWorkshopModal })),
);
const InviteCodeModal = React.lazy(() =>
  import('./components/InviteCodeModal').then((m) => ({ default: m.InviteCodeModal })),
);
const SettlementModal = React.lazy(() =>
  import('./components/SettlementModal').then((m) => ({ default: m.SettlementModal })),
);
const SettingsModal = React.lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal })),
);
const PaipuModal = React.lazy(() =>
  import('./components/PaipuModal').then((m) => ({ default: m.PaipuModal })),
);
import { BREED_MAP } from './shared/catBreeds';
import {
  AI_PROFILE_CATALOG,
  DEFAULT_AI_PROFILE,
  DEFAULT_TOTAL_ROUNDS,
  isUniformSeatAIProfiles,
  normalizeAIProfile,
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
  MatchRoundLimit,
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
  Shield,
  X,
} from './components/icons';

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
    const timer = window.setTimeout(() => setGangAction(null), 3500);
    return () => window.clearTimeout(timer);
  }, [gangAction]);
  useEffect(() => {
    setGangAction(null);
  }, [roomState?.roomCode, roomState?.roundNumber, roomState?.phase, roomState?.viewerSeat]);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [handActionBottomPx, setHandActionBottomPx] = useState<number | null>(null);
  const [handTileAnchors, setHandTileAnchors] = useState<ProjectedHandTileAnchor[]>([]);
  const [selectedHandKey, setSelectedHandKey] = useState<string | null>(null);
  const [hoveredHandKey, setHoveredHandKey] = useState<string | null>(null);
  const [focusMode, setFocusMode] = useState(false);
  const [serverClockOffsetMs, setServerClockOffsetMs] = useState(0);

  // 弹窗状态
  const [showWorkshop, setShowWorkshop] = useState(false);
  const [inviteModalTab, setInviteModalTab] = useState<'codes' | 'users' | null>(null);
  const [showPaipuModal, setShowPaipuModal] = useState(false);
  const [showSettingsModal, setShowSettingsModal] = useState(false);
  const [showPauseModal, setShowPauseModal] = useState(false);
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

  userRef.current = user;
  roomRef.current = roomState;
  selectedKeyRef.current = selectedHandKey;

  useEffect(() => {
    sceneRef.current?.setSelectedHandKey(selectedHandKey);
  }, [selectedHandKey]);

  const handleTingMarkersChange = useCallback((active: boolean) => {
    sceneRef.current?.setTingMarkersVisible(active);
  }, []);

  const mySeatHandCount =
    roomState?.phase === 'playing' && roomState.viewerRole === 'player'
      ? roomState.players[roomState.viewerSeat]?.handCount ?? 0
      : 0;
  const mySeatCanHu = Boolean(roomState?.mySelfActions?.canHu);
  const mySeatMustDiscardDrawn = Boolean(
    roomState?.viewerRole === 'player' && roomState.players[roomState.viewerSeat]?.mustDiscardDrawnTile,
  );

  useEffect(() => {
    setSelectedHandKey(null);
  }, [roomState?.phase, mySeatHandCount, mySeatCanHu, mySeatMustDiscardDrawn]);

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

  const sendWs = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const type = String(payload.type ?? '');
    const curTurnId = roomRef.current?.turnId ?? 0;
    const isGame = type.startsWith('game:');
    const needsRequestId =
      isGame ||
      type === 'room:start' ||
      type === 'room:seat' ||
      type === 'room:settings' ||
      type.startsWith('fight:');

    if (type === 'game:discard' || type === 'game:self_action' || type === 'game:react') {
      const now = Date.now();
      if (inFlightRef.current && inFlightRef.current.turnId === curTurnId && inFlightRef.current.expiresAt > now) {
        return;
      }
      inFlightRef.current = { turnId: curTurnId, expiresAt: now + 2500 };
    }

    const out: Record<string, unknown> = { ...payload };
    if (isGame || type === 'room:start') {
      out.turnId = roomRef.current?.turnId;
    }
    if (needsRequestId) {
      out.requestId = `r_${Date.now().toString(36)}_${++reqSeqRef.current}`;
    }
    ws.send(JSON.stringify(out));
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
    const ctrl = sceneRef.current;
    if (ctrl) {
      ctrl.setCameraPreset(settings.cameraPreset);
      ctrl.setTileBackStyle(settings.tileBackStyle);
      ctrl.setHandScale(settings.handScale);
      ctrl.setQuality(settings.quality);
      ctrl.setSameTileHighlight(settings.sameTileHighlight);
      ctrl.setAnimationsEnabled(settings.animationsEnabled);
    }
  }, [settings]);

  // 仅初始化一次 3D WebGL 茶馆画布
  useEffect(() => {
    if (!canvasMountRef.current) return;
    const ctrl = new MahjongSceneController(canvasMountRef.current, {
      onSelectHandTile: (index, _code, isDrawn) => {
        const key = isDrawn ? 'drawn' : `h:${index}`;
        setSelectedHandKey(key);
      },
      onCancelSelection: () => {
        setSelectedHandKey(null);
      },
      onDiscardHandTile: (code) => {
        setSelectedHandKey(null);
        sendWs({ type: 'game:discard', tile: code });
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
      onSpectatorMoveEmit: (x, z, rotY, jumping) => {
        sendWs({ type: 'spectator:move', x, z, rotY, jumping });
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
      onHoverHandTile: (handKey) => {
        setHoveredHandKey(handKey);
      },
    });
    // 挂载后立刻同步一次初始本地设置
    ctrl.setCameraPreset(settings.cameraPreset);
    ctrl.setTileBackStyle(settings.tileBackStyle);
    ctrl.setHandScale(settings.handScale);
    ctrl.setQuality(settings.quality);
    ctrl.setSameTileHighlight(settings.sameTileHighlight);
    ctrl.setAnimationsEnabled(settings.animationsEnabled);
    sceneRef.current = ctrl;

    // 仅在开发模式下暴露只读渲染统计和视觉回归挂载口（生产构建自动裁剪）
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
        getRenderStats: () => ctrl.getRenderStats(),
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
          if (state) ctrl.syncRoomState(state, mockUser?.id ?? userRef.current?.id ?? null);
          else ctrl.setMode('title');
        },
        setCamera: (preset) => updateSettings({ cameraPreset: preset }),
        openSettings: (open) => setShowSettingsModal(open),
      };
    }

    return () => {
      voiceManager.stop();
      ctrl.dispose();
      sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sendWs]);

  const backgroundCovered = showWorkshop || showSettingsModal || showPaipuModal ||
    !!inviteModalTab || showPauseModal || roomState?.phase === 'round_end';
  useEffect(() => {
    sceneRef.current?.setBackgroundCovered(backgroundCovered);
  }, [backgroundCovered]);

  useEffect(() => {
    sceneRef.current?.setTitleCat(user?.catConfig);
  }, [user?.catConfig]);

  const wsPingRef = useRef<number | null>(null);
  const wsReconnectRef = useRef<number | null>(null);
  const activeSessionRef = useRef<{ roomCode: string; asSpectator: boolean } | null>(null);

  const connectAndJoinRoom = useCallback(
    (roomCode: string, asSpectator = false) => {
      setLobbyError(null);
      activeSessionRef.current = { roomCode, asSpectator };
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

      const ws = createGameWebSocket();
      wsRef.current = ws;
      inFlightRef.current = null;

      ws.onopen = () => {
        if (wsRef.current !== ws) return;
        const token = getAuthToken();
        if (token) ws.send(JSON.stringify({ type: 'auth', token }));
        ws.send(
          JSON.stringify({
            type: 'room:join',
            roomCode,
            asSpectator,
            watchedSeat: roomRef.current?.viewerSeat ?? 0,
          }),
        );

        if (wsPingRef.current) clearInterval(wsPingRef.current);
        wsPingRef.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'ping' }));
        }, 15_000);
      };

      ws.onclose = (ev) => {
        if (wsRef.current !== ws) return;
        setJoining(null);
        if (wsPingRef.current) {
          clearInterval(wsPingRef.current);
          wsPingRef.current = null;
        }
        wsRef.current = null;
        if (ev.code === 4001) {
          activeSessionRef.current = null;
          setLobbyError('账号已在其他窗口接管，当前连接已断开');
          return;
        }
        const sess = activeSessionRef.current;
        if (sess) {
          wsReconnectRef.current = window.setTimeout(() => {
            if (activeSessionRef.current?.roomCode === sess.roomCode) {
              connectAndJoinRoom(sess.roomCode, sess.asSpectator);
            }
          }, 1200);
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
            setServerClockOffsetMs(msg.serverTime - Date.now());
          }
          const nextState = msg.state as RoomStateSnapshot;
          if (
            roomRef.current?.turnId !== nextState.turnId ||
            roomRef.current?.phase !== nextState.phase
          ) {
            inFlightRef.current = null;
          }
          if (roomRef.current?.turnId !== nextState.turnId) setSelectedHandKey(null);
          setRoomState(nextState);
          sceneRef.current?.syncRoomState(nextState, userRef.current?.id ?? null, {
            silent: Boolean(msg.silent),
          });
          if (nextState.viewerRole === 'spectator') {
            setSettings((prev) =>
              prev.cameraPreset.startsWith('spectator_') || prev.cameraPreset === 'topdown'
                ? prev
                : { ...prev, cameraPreset: 'spectator_follow' },
            );
          } else {
            setSettings((prev) =>
              prev.cameraPreset.startsWith('spectator_')
                ? { ...prev, cameraPreset: 'classic' }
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
          setLobbyError(String(msg.message ?? '房间连接错误'));
        }
      };
    },
    [],
  );

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState === 'visible' && activeSessionRef.current) {
        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'room:sync' }));
        }
      }
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => document.removeEventListener('visibilitychange', onVisibilityChange);
  }, []);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const autostart = params.get('autostart') === '1';
    let cancelled = false;
    let initialResolved = false;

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
          const synced = await api.syncFirebaseSession({ ...cloudProfile, idToken });
          if (cancelled) return;
          setAuthToken(synced.token);
          setUser(synced.user);
        } catch (err) {
          console.error('Failed to restore cloud profile, falling back to local session:', err);
          try {
            const res = await api.getMe();
            if (!cancelled && res.user && res.token) {
              setAuthToken(res.token);
              setUser(res.user);
            }
          } catch {
            // 忽略本地会话兜底失败
          }
        } finally {
          if (!cancelled) {
            initialResolved = true;
            setAuthChecked(true);
          }
        }
        return;
      }

      if (initialResolved) return;
      initialResolved = true;

      try {
        const res = await api.getMe();
        if (cancelled) return;
        if (res.user && res.token) {
          setAuthToken(res.token);
          setUser(res.user);
          if (autostart) {
            const created = await api.createRoom({
              isSinglePlayer: true,
              settings: { birdCount: 4, kamoMode: true },
            });
            connectAndJoinRoom(created.roomCode, false);
          }
        } else if (autostart) {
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
        if (!cancelled) setAuthChecked(true);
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
        else if (showPaipuModal) setShowPaipuModal(false);
        else if (showWorkshop) setShowWorkshop(false);
        else if (inviteModalTab) setInviteModalTab(null);
        else if (fightTarget) setFightTarget(null);
        else if (roomRef.current && roomRef.current.phase === 'playing') {
          setShowPauseModal((v) => !v);
        }
        return;
      }

      if (showPauseModal || showSettingsModal || showPaipuModal || showWorkshop || inviteModalTab || fightTarget || incomingFight) {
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
            setSelectedHandKey(null);
            sendWs({ type: 'game:discard', tile: myP.drawnTile });
            return;
          }
          if (!selectedKeyRef.current) return;
          let code: TileCode | null = null;
          if (selectedKeyRef.current === 'drawn') code = myP.drawnTile;
          else if (selectedKeyRef.current.startsWith('h:')) {
            code = myP.hand[Number(selectedKeyRef.current.slice(2))] ?? null;
          }
          if (code !== null) {
            setSelectedHandKey(null);
            sendWs({ type: 'game:discard', tile: code });
          }
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showPauseModal, showWorkshop, showPaipuModal, inviteModalTab, showSettingsModal, fightTarget, incomingFight,
    sendWs, joining, quickKamoMode, quickTotalRounds, quickAIProfile, quickSeatAIProfiles]);

  const handleStartSinglePlayer = async () => {
    if (joining) return;
    setJoining('solo');
    setLobbyError(null);
    teahouseAudio.playDiceShuffle();
    try {
      const res = await api.createRoom({
        isSinglePlayer: true,
        settings: {
          birdCount: 2,
          kamoMode: quickKamoMode,
          totalRounds: quickTotalRounds,
          aiProfile: quickAIProfile,
          seatAIProfiles: quickSeatAIProfiles,
        },
      });
      connectAndJoinRoom(res.roomCode, false);
    } catch (err) {
      setJoining(null);
      setLobbyError(err instanceof Error ? err.message : '开启单人牌局失败');
    }
  };

  const handleStartWatchAIMatch = async () => {
    if (joining) return;
    setJoining('watch');
    setLobbyError(null);
    updateSettings({ cameraPreset: 'spectator_follow' });
    teahouseAudio.playDiceShuffle();
    try {
      const res = await api.createRoom({
        isWatchAIOnly: true,
        settings: {
          birdCount: 2,
          kamoMode: quickKamoMode,
          spectatorCanPeek: true,
          totalRounds: quickTotalRounds,
          aiProfile: quickAIProfile,
          seatAIProfiles: quickSeatAIProfiles,
        },
      });
      connectAndJoinRoom(res.roomCode, true);
    } catch (err) {
      setJoining(null);
      setLobbyError(err instanceof Error ? err.message : '开启围观局失败');
    }
  };

  const handleCreateMultiplayerRoom = async () => {
    if (joining) return;
    setJoining('friends');
    setLobbyError(null);
    try {
      const res = await api.createRoom({
        isSinglePlayer: false,
        settings: {
          birdCount: 2,
          kamoMode: quickKamoMode,
          spectatorCanPeek: false,
          totalRounds: quickTotalRounds,
          aiProfile: quickAIProfile,
          seatAIProfiles: quickSeatAIProfiles,
        },
      });
      connectAndJoinRoom(res.roomCode, false);
    } catch (err) {
      setJoining(null);
      setLobbyError(err instanceof Error ? err.message : '创建联机房间失败');
    }
  };

  const handleJoinByCode = async (asSpectator: boolean) => {
    if (joining) return;
    const code = joinCodeInput.trim().toUpperCase();
    if (code.length < 4) {
      setLobbyError('请输入 6 位房间号');
      return;
    }
    setLobbyError(null);
    try {
      setJoining(asSpectator ? 'peek' : 'sit');
      await api.getRoomSummary(code);
      connectAndJoinRoom(code, asSpectator);
    } catch (err) {
      setJoining(null);
      setLobbyError(err instanceof Error ? err.message : '房间不存在或已解散');
    }
  };

  const handleLeaveRoom = () => {
    setJoining(null);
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
      const oldWs = wsRef.current;
      wsRef.current = null;
      oldWs.onclose = null;
      if (oldWs.readyState === WebSocket.OPEN) {
        try {
          oldWs.send(JSON.stringify({ type: 'room:leave' }));
        } catch {
          // 忽略关闭前发送异常
        }
      }
      oldWs.close();
    }
    inFlightRef.current = null;
    voiceManager.stop();
    setRoomState(null);
    setShowPauseModal(false);
    setFightTarget(null);
    setIncomingFight(null);
    setSelectedHandKey(null);
    sceneRef.current?.setMode('title');
    api
      .getMe()
      .then((res) => {
        if (res.user) setUser(res.user);
      })
      .catch(() => {});
  };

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
    <div className="relative h-dvh w-screen overflow-hidden bg-[#140d09] text-[#f6efe2]">
      {/* 全屏 3D 岳麓茶馆实时场景 */}
      <div ref={canvasMountRef} data-testid="teahouse-canvas" className="fixed inset-0 z-0 h-full w-full" />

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
                  <button type="button" title="更换头像" aria-label="更换头像" className="cursor-pointer rounded-full" onClick={() => setShowWorkshop(true)}>
                    <CatAvatar cat={user.catConfig} size={38} highlight />
                  </button>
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
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setShowPaipuModal(true)}
                      className="th-btn-secondary inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold whitespace-nowrap"
                    >
                      <ScrollText className="h-3.5 w-3.5 text-[#dfc070]" />
                      我的牌谱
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
              <TitlePanel loggedIn={!!user} onCollapse={(collapsed) => sceneRef.current?.setTitleOverview(collapsed)}>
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
                      <span className="text-[11px] text-[#b49c7c]">出牌训练</span>
                      <button
                        type="button"
                        onClick={() => updateSettings({ trainingMode: !settings.trainingMode })}
                        className={`rounded px-2.5 py-1 text-xs font-bold transition-colors ${
                          settings.trainingMode
                            ? 'border border-[#62c298]/70 bg-[#1a4a36] text-[#c7f9e3]'
                            : 'bg-[#261810] text-[#baa282] hover:bg-[#362216]'
                        }`}
                      >
                        {settings.trainingMode ? 'AI 训练模式 · 已开启' : 'AI 训练模式 · 关闭'}
                      </button>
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
                轻点手牌选牌 · 再点出牌 · 悬停牌河查看高清牌面 · 点击对手猫咪可发起茶馆互动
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
          onSelectSeat={(seat) => sendWs({ type: 'room:seat', seat })}
          onUpdateSettings={(patch) => sendWs({ type: 'room:settings', settings: patch })}
          onStartMatch={() => sendWs({ type: 'room:start' })}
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
          myUserId={user.id}
          gangAction={roomState.phase === 'playing' ? gangAction : null}
          labels={labels}
          handActionBottomPx={handActionBottomPx}
          handTileAnchors={handTileAnchors}
          selectedHandKey={selectedHandKey}
          hoveredHandKey={hoveredHandKey}
          onTingMarkersChange={handleTingMarkersChange}
          cameraPreset={settings.cameraPreset}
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
          onSetCameraPreset={(p) => updateSettings({ cameraPreset: p })}
          onToggleTrainingMode={() => updateSettings({ trainingMode: !settings.trainingMode })}
          onToggleFocusMode={() => setFocusMode((v) => !v)}
          onToggleMute={() => updateSettings({ muted: !settings.muted })}
          onOpenSettings={() => setShowSettingsModal(true)}
          onOpenPause={() => setShowPauseModal(true)}
          onLeaveRoom={handleLeaveRoom}
          onSelectHandKey={setSelectedHandKey}
          onDiscardTile={(tile) => sendWs({ type: 'game:discard', tile })}
          onSelfAction={(action, tile) => sendWs({ type: 'game:self_action', action, tile })}
          onReact={(action, chiPair) => sendWs({ type: 'game:react', action, chiPair })}
          onOpenFightTarget={setFightTarget}
          onTriggerFight={(move: FightMoveId, targetType, targetId) =>
            sendWs({ type: 'fight:trigger', move, targetType, targetId })
          }
          onParryFight={(fightId, counterBrawl) => {
            setIncomingFight(null);
            sendWs({ type: 'fight:parry', fightId, counterBrawl });
          }}
          onTriggerTaunt={(tauntId: TauntId, bubbleText) =>
            sendWs({ type: 'taunt:trigger', tauntId, bubbleText })
          }
          onSelectSpectatorSeat={(seat) => sendWs({ type: 'spectator:seat', seat })}
        />
      )}

      {/* ==================== 真实麻将牌型结算弹窗 ==================== */}
      {roomState && roomState.phase === 'round_end' && user && (
        <Suspense fallback={<ModalLoading />}>
          <SettlementModal
            room={roomState}
            myUserId={user.id}
            backStyle={settings.tileBackStyle}
            onNextRound={() => sendWs({ type: 'room:start' })}
            onReturnLobby={handleLeaveRoom}
          />
        </Suspense>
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
              <div className="grid grid-cols-3 gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setShowPauseModal(false);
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
            onChange={updateSettings}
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
            onClose={() => setShowPaipuModal(false)}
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
