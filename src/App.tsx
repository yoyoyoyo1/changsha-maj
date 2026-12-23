import React, { useCallback, useEffect, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import { auth } from './firebase';
import {
  loadOrCreateCloudProfile,
  recordCloudRoundResult,
  saveCloudCatConfig,
  signOutFirebase,
} from './services/firebaseProfile';
import { api, createGameWebSocket, getAuthToken, setAuthToken } from './services/api';
import { MahjongSceneController, type ProjectedLabel } from './engine/mahjongSceneController';
import { voiceManager } from './engine/VoiceManager';
import { teahouseAudio } from './engine/audio';
import { AuthGatePanel } from './components/AuthGatePanel';
import { CatWorkshopModal } from './components/CatWorkshopModal';
import { InviteCodeModal } from './components/InviteCodeModal';
import { RoomLobbyModal } from './components/RoomLobbyModal';
import { GameHud } from './components/GameHud';
import { SettlementModal } from './components/SettlementModal';
import { BREED_MAP } from './shared/catBreeds';
import { DEFAULT_TOTAL_ROUNDS, VALID_TOTAL_ROUNDS } from './shared/matchConfig';
import type {
  CameraPreset,
  CatConfig,
  FightEvent,
  FightMoveId,
  MatchRoundLimit,
  RoomStateSnapshot,
  TauntEvent,
  TauntId,
  TileBackStyle,
  TileCode,
  LastActionAnim,
  UserProfile,
} from './shared/types';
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
} from 'lucide-react';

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

  // Lobby quick-start preferences
  const [quickBirdCount, setQuickBirdCount] = useState<0 | 2 | 4 | 6>(4);
  const [quickKamoMode, setQuickKamoMode] = useState<boolean>(true);
  const [quickTotalRounds, setQuickTotalRounds] = useState<MatchRoundLimit>(DEFAULT_TOTAL_ROUNDS);
  const [joinCodeInput, setJoinCodeInput] = useState('');
  const [lobbyError, setLobbyError] = useState<string | null>(null);

  // Active room & gameplay states
  const [roomState, setRoomState] = useState<RoomStateSnapshot | null>(null);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [selectedHandKey, setSelectedHandKey] = useState<string | null>(null);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('classic');
  const [tileBackStyle, setTileBackStyle] = useState<TileBackStyle>('jade');
  const [focusMode, setFocusMode] = useState(false);
  const [muted, setMuted] = useState(false);
  const [dialectBubblesEnabled, setDialectBubblesEnabled] = useState(true);

  // Modals & Popups
  const [showWorkshop, setShowWorkshop] = useState(false);
  const [showInviteCodes, setShowInviteCodes] = useState(false);
  const [showPauseModal, setShowPauseModal] = useState(false);
  const [fightTarget, setFightTarget] = useState<{
    type: 'seat' | 'spectator';
    id: string;
    name: string;
  } | null>(null);
  const [incomingFight, setIncomingFight] = useState<FightEvent | null>(null);

  // Refs for persistent WebGL canvas & WebSocket
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<MahjongSceneController | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const userRef = useRef<UserProfile | null>(null);
  const roomRef = useRef<RoomStateSnapshot | null>(null);
  const selectedKeyRef = useRef<string | null>(null);

  userRef.current = user;
  roomRef.current = roomState;
  selectedKeyRef.current = selectedHandKey;

  // Sync game state to document.body.dataset.state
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
    if (ws && ws.readyState === WebSocket.OPEN) {
      const isGame = String(payload.type).startsWith('game:');
      ws.send(JSON.stringify(isGame ? { ...payload, turnId: roomRef.current?.turnId } : payload));
    }
  }, []);

  // Mount isolated 3D Teahouse WebGL canvas once!
  useEffect(() => {
    if (!canvasMountRef.current) return;
    const ctrl = new MahjongSceneController(canvasMountRef.current, {
      onSelectHandTile: (index, _code, isDrawn) => {
        const key = isDrawn ? 'drawn' : `h:${index}`;
        setSelectedHandKey(key);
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
    });
    sceneRef.current = ctrl;
    return () => {
      voiceManager.stop();
      ctrl.dispose();
      sceneRef.current = null;
    };
  }, [sendWs]);

  useEffect(() => {
    sceneRef.current?.setCameraPreset(cameraPreset);
  }, [cameraPreset]);

  useEffect(() => {
    sceneRef.current?.setTileBackStyle(tileBackStyle);
  }, [tileBackStyle]);

  useEffect(() => {
    sceneRef.current?.setSelectedHandKey(selectedHandKey);
  }, [selectedHandKey]);

  const wsPingRef = useRef<number | null>(null);
  const wsReconnectRef = useRef<number | null>(null);
  const activeSessionRef = useRef<{ roomCode: string; asSpectator: boolean } | null>(null);

  // Connect WebSocket and join room helper (with keepalive ping + seamless auto-reconnect)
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

      ws.onopen = () => {
        if (wsRef.current !== ws) return;
        const token = getAuthToken();
        if (token) {
          ws.send(JSON.stringify({ type: 'auth', token }));
        }
        ws.send(JSON.stringify({ type: 'room:join', roomCode, asSpectator }));

        if (wsPingRef.current) clearInterval(wsPingRef.current);
        wsPingRef.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'ping' }));
          }
        }, 15_000);
      };

      ws.onclose = () => {
        if (wsPingRef.current) {
          clearInterval(wsPingRef.current);
          wsPingRef.current = null;
        }
        if (wsRef.current !== ws) return;
        wsRef.current = null;
        const sess = activeSessionRef.current;
        if (sess) {
          // Silently reconnect within 1.2s so active turn never freezes on transient WS drop!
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
          voiceManager.play(action);
          if (action.type === 'gang' && action.dice) sceneRef.current?.rollGangDice(action.dice);
        } else if (type === 'room:state') {
          const nextState = msg.state as RoomStateSnapshot;
          if (roomRef.current?.turnId !== nextState.turnId) setSelectedHandKey(null);
          setRoomState(nextState);
          sceneRef.current?.syncRoomState(nextState, userRef.current?.id ?? null);
          if (nextState.viewerRole === 'spectator') {
            setCameraPreset((prev) =>
              prev.startsWith('spectator_') || prev === 'topdown' ? prev : 'spectator_follow',
            );
          } else {
            setCameraPreset((prev) => (prev.startsWith('spectator_') ? 'classic' : prev));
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
          if (isMeTarget && fight.outcome === 'pending') {
            setIncomingFight(fight);
          }
        } else if (type === 'fight:resolve') {
          const fight = msg.fight as FightEvent;
          sceneRef.current?.handleFightEvent(fight, 'resolve');
          setIncomingFight((cur) => (cur?.id === fight.id ? null : cur));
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
          setLobbyError(String(msg.message ?? '房间连接错误'));
        }
      };
    },
    [],
  );

  // Restore Firebase cloud session (primary) or local session on boot + handle ?autostart=1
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
          const cloudProfile = await loadOrCreateCloudProfile(fbUser);
          if (cancelled) return;
          const synced = await api.syncFirebaseSession(cloudProfile);
          if (cancelled) return;
          setAuthToken(synced.token);
          setUser(synced.user);
        } catch (err) {
          console.error('Failed to restore cloud profile:', err);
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
        // Not logged in yet
      } finally {
        if (!cancelled) setAuthChecked(true);
      }
    });

    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [connectAndJoinRoom]);

  // Persist completed round stats & match history to Firestore for Firebase-authenticated players (deduplicated)
  useEffect(() => {
    if (!firebaseUser || !roomState || roomState.phase !== 'round_end' || !roomState.settlement) return;
    if (roomState.viewerRole !== 'player') return;

    const settlement = roomState.settlement;
    const roundKey = `${roomState.roomCode}_r${roomState.roundNumber}_t${roomState.turnId}`;
    if (savedRoundKeysRef.current.has(roundKey)) return;
    savedRoundKeysRef.current.add(roundKey);

    const mySeat = roomState.viewerSeat;
    const win = settlement.wins.find(w => w.winnerSeat === mySeat);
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

    const matchId = `${roomState.roomCode}_r${roomState.roundNumber}_${Date.now()}`;
    recordCloudRoundResult(firebaseUser.uid, nextStats, {
      matchId,
      roomCode: roomState.roomCode,
      roundNumber: roomState.roundNumber,
      won,
      daHu,
      scoreDelta,
      fanSummary,
    })
      .then(() => {
        setUser((prev) => (prev ? { ...prev, stats: nextStats } : prev));
      })
      .catch((err) => {
        console.error('Cloud round history sync failed:', err);
      });
  }, [firebaseUser, roomState]);

  // Auto-enter invited room as soon as user authenticates!
  useEffect(() => {
    if (user && pendingRoomCode && !roomState) {
      const code = pendingRoomCode;
      setPendingRoomCode(null);
      window.history.replaceState({}, '', window.location.pathname);
      connectAndJoinRoom(code, false);
    }
  }, [user, pendingRoomCode, roomState, connectAndJoinRoom]);

  // Keyboard shortcuts for Mahjong hand selection (Left/Right + Enter) & Pause (Escape)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (document.activeElement as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'Escape') {
        if (showWorkshop) setShowWorkshop(false);
        else if (showInviteCodes) setShowInviteCodes(false);
        else if (fightTarget) setFightTarget(null);
        else if (roomRef.current && roomRef.current.phase === 'playing') {
          setShowPauseModal((v) => !v);
        }
        return;
      }

      const rm = roomRef.current;
      // Title screen Enter/Space start handshake
      if (!rm && userRef.current && !showWorkshop && !showInviteCodes) {
        if (e.code === 'Enter' || e.code === 'Space') {
          e.preventDefault();
          handleStartSinglePlayer();
        }
        return;
      }

      if (!rm || rm.phase !== 'playing' || rm.viewerRole !== 'player') return;
      const myP = rm.players[rm.viewerSeat];
      if (!myP?.hand) return;

      // 必须明确选择胡或过，避免按回车时意外放弃。
      if (rm.mySelfActions?.canHu || myP.gangRevealTiles?.length || myP.isKaiShaiLocked || rm.turnPhase === 'haidi') return;

      const keys: string[] =
        myP.mustDiscardDrawnTile && myP.drawnTile !== null
          ? ['drawn']
          : [...myP.hand.map((_, i) => `h:${i}`), ...(myP.drawnTile !== null ? ['drawn'] : [])];
      if (keys.length === 0) return;

      if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
        e.preventDefault();
        const curIdx = selectedKeyRef.current ? keys.indexOf(selectedKeyRef.current) : -1;
        const delta = e.code === 'ArrowLeft' ? -1 : 1;
        const nextIdx = curIdx === -1 ? keys.length - 1 : (curIdx + delta + keys.length) % keys.length;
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
  }, [showWorkshop, showInviteCodes, fightTarget, sendWs]);

  // ==================== ACTIONS ====================

  const handleStartSinglePlayer = async () => {
    setLobbyError(null);
    teahouseAudio.playDiceShuffle();
    try {
      const res = await api.createRoom({
        isSinglePlayer: true,
        settings: {
          birdCount: quickBirdCount,
          kamoMode: quickKamoMode,
          totalRounds: quickTotalRounds,
        },
      });
      connectAndJoinRoom(res.roomCode, false);
    } catch (err) {
      setLobbyError(err instanceof Error ? err.message : '开启单人牌局失败');
    }
  };

  const handleStartWatchAIMatch = async () => {
    setLobbyError(null);
    setCameraPreset('spectator_follow');
    teahouseAudio.playDiceShuffle();
    try {
      const res = await api.createRoom({
        isWatchAIOnly: true,
        settings: {
          birdCount: quickBirdCount,
          kamoMode: quickKamoMode,
          spectatorCanPeek: true,
          totalRounds: quickTotalRounds,
        },
      });
      connectAndJoinRoom(res.roomCode, true);
    } catch (err) {
      setLobbyError(err instanceof Error ? err.message : '开启围观局失败');
    }
  };

  const handleCreateMultiplayerRoom = async () => {
    setLobbyError(null);
    try {
      const res = await api.createRoom({
        isSinglePlayer: false,
        settings: {
          birdCount: quickBirdCount,
          kamoMode: quickKamoMode,
          spectatorCanPeek: false,
          totalRounds: quickTotalRounds,
        },
      });
      connectAndJoinRoom(res.roomCode, false);
    } catch (err) {
      setLobbyError(err instanceof Error ? err.message : '创建联机房间失败');
    }
  };

  const handleJoinByCode = async (asSpectator: boolean) => {
    const code = joinCodeInput.trim().toUpperCase();
    if (code.length < 4) {
      setLobbyError('请输入 6 位房间号');
      return;
    }
    setLobbyError(null);
    try {
      await api.getRoomSummary(code);
      connectAndJoinRoom(code, asSpectator);
    } catch (err) {
      setLobbyError(err instanceof Error ? err.message : '房间不存在或已解散');
    }
  };

  const handleLeaveRoom = () => {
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
      oldWs.close();
    }
    voiceManager.stop();
    setRoomState(null);
    setShowPauseModal(false);
    setFightTarget(null);
    setIncomingFight(null);
    setSelectedHandKey(null);
    sceneRef.current?.setMode('title');
    // Refresh latest user stats from server
    api
      .getMe()
      .then((res) => {
        if (res.user) setUser(res.user);
      })
      .catch(() => {});
  };

  const handleSaveCat = async (catConfig: CatConfig) => {
    let toSave = catConfig;
    if (firebaseUser) {
      toSave = await saveCloudCatConfig(firebaseUser.uid, catConfig);
    }
    const res = await api.saveCatConfig(toSave);
    setUser(res.user);
  };

  const handleLogout = async () => {
    await Promise.allSettled([api.logout(), signOutFirebase()]);
    setAuthToken(null);
    handleLeaveRoom();
    setFirebaseUser(null);
    setUser(null);
  };

  const handleToggleMute = () => {
    const next = !muted;
    setMuted(next);
    teahouseAudio.setMuted(next);
  };

  const isInTitle = !roomState;

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#1a110b] text-[#f5ead6]">
      {/* ISOLATED FULL-BLEED 3D WEBGL TEAHOUSE CANVAS */}
      <div ref={canvasMountRef} data-testid="teahouse-canvas" className="fixed inset-0 z-0 h-full w-full" />

      {/* ==================== TITLE SCREEN & LOBBY OVERLAY ==================== */}
      {isInTitle && (
        <div className="pointer-events-none fixed inset-0 z-10 flex flex-col justify-between p-5 md:p-8">
          {/* Top-Right Quiet Audio & User Utility */}
          <div className="pointer-events-auto flex items-center justify-between">
            <div />
            <div className="flex items-center gap-2">
              {user && (
                <>
                  <button
                    type="button"
                    onClick={() => setShowInviteCodes(true)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#c9a25c]/40 bg-[#1c120b]/90 px-3 py-1.5 text-xs font-medium text-[#f2d89f] hover:bg-[#2f1e12] whitespace-nowrap"
                  >
                    <KeyRound className="h-3.5 w-3.5" />
                    注册码管理
                  </button>
                  <button
                    type="button"
                    onClick={handleLogout}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#5a3d28] bg-[#1c120b]/90 px-3 py-1.5 text-xs text-[#cbb38e] hover:bg-[#2f1e12] whitespace-nowrap"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    退出
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={handleToggleMute}
                aria-label={muted ? '开启声音' : '静音'}
                className="rounded-lg border border-[#5a3d28] bg-[#1c120b]/90 p-2 text-[#e8d4b4] hover:bg-[#2f1e12]"
              >
                {muted ? <VolumeX className="h-4 w-4 text-[#e0746c]" /> : <Volume2 className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {/* Center-Left Negative-Space Stage Lockup + Auth or Entry Console */}
          <div className="flex flex-1 flex-col items-start justify-center gap-6 lg:flex-row lg:items-center lg:justify-between">
            {/* Bespoke Inline SVG Title Plaque Lockup */}
            <div className="pointer-events-auto max-w-xl">
              <svg
                viewBox="0 0 460 156"
                className="w-[330px] sm:w-[420px] drop-shadow-[0_10px_28px_rgba(0,0,0,0.85)]"
                role="img"
                aria-label="岳麓茶馆 · 3D 长沙麻将"
              >
                <rect
                  x="6"
                  y="6"
                  width="448"
                  height="144"
                  rx="12"
                  fill="rgba(26, 15, 9, 0.88)"
                  stroke="#d4aa55"
                  strokeWidth="2.5"
                />
                <rect
                  x="14"
                  y="14"
                  width="432"
                  height="128"
                  rx="8"
                  fill="none"
                  stroke="rgba(212, 170, 85, 0.35)"
                  strokeWidth="1"
                />
                {/* Traditional Vermilion Stamp Seal */}
                <rect x="28" y="34" width="38" height="86" rx="4" fill="#a62921" />
                <text
                  x="47"
                  y="68"
                  textAnchor="middle"
                  fill="#fae8c8"
                  fontSize="20"
                  fontWeight="900"
                  fontFamily="Noto Serif SC, serif"
                >
                  湘
                </text>
                <text
                  x="47"
                  y="102"
                  textAnchor="middle"
                  fill="#fae8c8"
                  fontSize="20"
                  fontWeight="900"
                  fontFamily="Noto Serif SC, serif"
                >
                  牌
                </text>
                <text
                  x="86"
                  y="78"
                  fill="#f8e5be"
                  fontSize="46"
                  fontWeight="900"
                  letterSpacing="6"
                  fontFamily="Noto Serif SC, Songti SC, serif"
                >
                  岳麓茶馆
                </text>
                <text
                  x="88"
                  y="118"
                  fill="#d8b46c"
                  fontSize="18"
                  fontWeight="600"
                  letterSpacing="4"
                  fontFamily="Noto Sans SC, sans-serif"
                >
                  3D 长沙麻将 · 卡摸 · 猫猫乱斗
                </text>
              </svg>

              {user && (
                <div className="mt-4 flex flex-wrap items-center gap-4 rounded-xl border border-[#c9a25c]/35 bg-[#1a100a]/90 px-4 py-3 text-xs">
                  <div>
                    <div className="flex items-center gap-1.5 font-display text-base font-bold text-[#fff1d6]">
                      <span>{user.catConfig.name}</span>
                      {firebaseUser && (
                        <span className="inline-flex items-center gap-1 rounded border border-[#6cb894]/50 bg-[#183327] px-1.5 py-0.5 font-sans text-[10px] font-semibold text-[#9be8c2]">
                          <Cloud className="h-3 w-3" />
                          云端存档
                        </span>
                      )}
                    </div>
                    <div className="text-[#bda584]">
                      {user.username} · {BREED_MAP[user.catConfig.breed]?.name ?? '橘猫'}
                    </div>
                  </div>
                  <div className="h-7 w-px bg-[#4a3221]" />
                  <div className="flex items-center gap-3 tabular-nums text-[#dfd0b8]">
                    <span>
                      <Trophy className="mr-1 inline h-3.5 w-3.5 text-[#e4be70]" />
                      {user.stats.wins} 胜 / {user.stats.gamesPlayed} 局
                    </span>
                    <span>总分 {user.stats.totalScore}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowWorkshop(true)}
                    className="ml-auto inline-flex items-center gap-1.5 rounded-lg border border-[#d6ad58]/60 bg-[#362113] px-3 py-1.5 font-semibold text-[#ffe3a3] hover:bg-[#4d2f1b] whitespace-nowrap"
                  >
                    <Palette className="h-3.5 w-3.5" />
                    猫咪涂装工坊
                  </button>
                </div>
              )}
            </div>

            {/* Right Interactive Gate / Entry Console */}
            <div className="pointer-events-auto w-full max-w-md">
              {!authChecked ? (
                <div className="rounded-xl border border-[#c9a25c]/35 bg-[#1e130c]/92 p-6 text-center text-sm text-[#cbb38e]">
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
                <div className="rounded-xl border border-[#c9a25c]/45 bg-[#1c120b]/94 p-5 shadow-2xl">
                  {/* Rule Quick Switcher (KaMo + Bird Count + Match Rounds) */}
                  <div className="mb-4 space-y-2.5 rounded-lg border border-[#442e1e] bg-[#130b07] p-3 text-xs">
                    <div className="grid grid-cols-2 gap-2.5">
                      <div>
                        <div className="mb-1 text-[#bda584]">玩法模式</div>
                        <button
                          type="button"
                          onClick={() => setQuickKamoMode((v) => !v)}
                          className={`w-full rounded py-1.5 font-bold transition-colors ${
                            quickKamoMode
                              ? 'bg-[#a12a22] text-[#fff4df]'
                              : 'bg-[#2a1a10] text-[#cbb38e]'
                          }`}
                        >
                          {quickKamoMode ? '卡摸（小胡仅自摸）' : '常规（可抓炮）'}
                        </button>
                      </div>
                      <div>
                        <div className="mb-1 text-[#bda584]">扎鸟设置</div>
                        <div className="grid grid-cols-4 gap-1">
                          {([0, 2, 4, 6] as const).map((cnt) => (
                            <button
                              key={cnt}
                              type="button"
                              onClick={() => setQuickBirdCount(cnt)}
                              className={`rounded py-1.5 font-bold tabular-nums ${
                                quickBirdCount === cnt
                                  ? 'bg-[#c99b44] text-[#1a1008]'
                                  : 'bg-[#261810] text-[#baa282]'
                              }`}
                            >
                              {cnt}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Match Round Limit Selector (开几局) */}
                    <div>
                      <div className="mb-1 flex items-center justify-between text-[#bda584]">
                        <span>开局局数（本场共打几局）</span>
                        <span className="font-mono text-[11px] text-[#e6c37a] tabular-nums">
                          已选 {quickTotalRounds} 局
                        </span>
                      </div>
                      <div className="grid grid-cols-4 gap-1.5">
                        {VALID_TOTAL_ROUNDS.map((rounds) => (
                          <button
                            key={rounds}
                            type="button"
                            onClick={() => setQuickTotalRounds(rounds)}
                            className={`rounded py-1.5 font-bold tabular-nums transition-colors ${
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
                  </div>

                  {/* Primary Action CTA */}
                  <button
                    type="button"
                    data-start="true"
                    onClick={handleStartSinglePlayer}
                    className="mb-3 flex w-full items-center justify-center gap-2 rounded-lg bg-[#a82c24] py-3 font-display text-base font-bold text-[#fff6e6] shadow-lg transition-colors hover:bg-[#c2362d]"
                  >
                    <Play className="h-5 w-5" />
                    开始单人打 AI
                  </button>

                  {/* Secondary Modes: Create Multiplayer Room & Watch 4-AI Spectator Mode */}
                  <div className="mb-4 grid grid-cols-2 gap-2.5">
                    <button
                      type="button"
                      onClick={handleCreateMultiplayerRoom}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#c9a25c]/50 bg-[#2e1c11] py-2.5 text-xs font-bold text-[#fbe09e] hover:bg-[#422818]"
                    >
                      <Users className="h-4 w-4" />
                      开房联机打牌
                    </button>
                    <button
                      type="button"
                      onClick={handleStartWatchAIMatch}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#6ca88f]/50 bg-[#192b23] py-2.5 text-xs font-bold text-[#c9f5e1] hover:bg-[#233d31]"
                    >
                      <Eye className="h-4 w-4" />
                      围观局（侧后观战）
                    </button>
                  </div>

                  {/* Join Friend's Room by 6-digit Code */}
                  <div className="border-t border-[#442e1e] pt-3.5">
                    <label
                      htmlFor="join-room-code"
                      className="mb-1.5 block text-xs font-medium text-[#cbb38e]"
                    >
                      输入 6 位房间号加入好友包厢
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        id="join-room-code"
                        type="text"
                        maxLength={6}
                        value={joinCodeInput}
                        onChange={(e) => setJoinCodeInput(e.target.value.toUpperCase())}
                        placeholder="如：YL8826"
                        className="flex-1 rounded-lg border border-[#5e422a] bg-[#130b07] px-3 py-1.5 font-mono text-sm uppercase tracking-widest text-[#ffe29e] placeholder-[#735c45] focus:border-[#e0b85e] focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => handleJoinByCode(false)}
                        className="rounded-lg bg-[#3c2516] px-3 py-1.5 text-xs font-bold text-[#f7e1b2] hover:bg-[#523320] whitespace-nowrap"
                      >
                        入座
                      </button>
                      <button
                        type="button"
                        onClick={() => handleJoinByCode(true)}
                        className="rounded-lg bg-[#1d3329] px-3 py-1.5 text-xs font-bold text-[#bfeeda] hover:bg-[#29473a] whitespace-nowrap"
                      >
                        观众围观
                      </button>
                    </div>
                  </div>

                  {lobbyError && (
                    <div role="alert" className="mt-3 rounded bg-[#3a1615] px-3 py-1.5 text-xs text-[#ffb8b4]">
                      {lobbyError}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* High-contrast Bottom Control Hint Line */}
          <div className="pointer-events-none flex justify-center">
            <div className="rounded-md bg-[#160d08]/85 px-4 py-1 text-center text-xs text-[#e5cfa9]">
              直接点击 3D 手牌选牌/再点出牌 · ←/→ + Enter 快捷出牌 · 点击 3D 猫咪发起打架 · 观众坐牌手侧后仅见此家手牌并可下桌打猫 · Esc 菜单
            </div>
          </div>
        </div>
      )}

      {/* ==================== MULTIPLAYER ROOM WAITING LOBBY ==================== */}
      {roomState && roomState.phase === 'lobby' && user && (
        <RoomLobbyModal
          room={roomState}
          myUserId={user.id}
          onSelectSeat={(seat) => sendWs({ type: 'room:seat', seat })}
          onUpdateSettings={(patch) => sendWs({ type: 'room:settings', settings: patch })}
          onStartMatch={() => sendWs({ type: 'room:start' })}
          onLeave={handleLeaveRoom}
        />
      )}

      {/* ==================== ACTIVE GAMEPLAY HUD ==================== */}
      {roomState && roomState.phase !== 'lobby' && user && (
        <GameHud
          room={roomState}
          myUserId={user.id}
          labels={labels}
          selectedHandKey={selectedHandKey}
          cameraPreset={cameraPreset}
          tileBackStyle={tileBackStyle}
          focusMode={focusMode}
          muted={muted}
          dialectBubblesEnabled={dialectBubblesEnabled}
          incomingFight={incomingFight}
          fightTarget={fightTarget}
          onSetCameraPreset={setCameraPreset}
          onSetTileBackStyle={setTileBackStyle}
          onToggleFocusMode={() => setFocusMode((v) => !v)}
          onToggleMute={handleToggleMute}
          onToggleDialectBubbles={() => {
            voiceManager.setDialect(!dialectBubblesEnabled);
            setDialectBubblesEnabled(!dialectBubblesEnabled);
          }}
          onOpenPause={() => setShowPauseModal(true)}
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

      {/* ==================== ROUND SETTLEMENT MODAL ==================== */}
      {roomState && roomState.phase === 'round_end' && user && (
        <SettlementModal
          room={roomState}
          myUserId={user.id}
          onNextRound={() => sendWs({ type: 'room:start' })}
          onReturnLobby={handleLeaveRoom}
        />
      )}

      {/* ==================== PAUSE / MENU MODAL ==================== */}
      {showPauseModal && roomState && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-sm rounded-xl border border-[#c9a25c]/50 bg-[#1e130c] p-5 text-center shadow-2xl">
            <h2 className="mb-1 font-display text-xl font-bold text-[#f9ebd4]">茶馆牌局菜单</h2>
            <p className="mb-4 text-xs text-[#b89f7d]">
              房间 {roomState.roomCode} · {roomState.settings.kamoMode ? '卡摸模式' : '常规模式'}
            </p>
            <div className="mb-4 rounded-lg border border-[#4a3321] bg-[#140c08] p-3 text-left text-[11px] leading-relaxed text-[#d7c3a3]">
              <div className="mb-1 font-bold text-[#f0ca75]">长沙麻将胡牌速览</div>
              <div>
                <strong className="text-[#ffe8b3]">将将胡（大胡）</strong>：手牌与碰杠全部为 2/5/8 即可胡，无需组成顺子、刻子或对子。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">其余大胡（均无需 2/5/8 作将）</strong>：七小对、豪华七小对、清一色、碰碰胡、全球人、杠上开花、杠上炮、抢杠胡、海底捞月。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">平胡与杠牌</strong>　平胡需 2、5、8 作将。补张从尾墩摸一张，可换打。杠前后均听牌可开骰，最多亮四张，过胡后整局摸切。
              </div>
              <div>
                <strong className="text-[#ffe8b3]">海底和抓鸟</strong>　仅听牌者可摸海底，海底胡四分，海底牌算两鸟。以赢家为准，159 全家、26 下家、37 对家、48 上家，每中一次翻倍。
              </div>
            </div>
            <div className="space-y-2.5">
              <button
                type="button"
                onClick={() => setShowPauseModal(false)}
                className="w-full rounded-lg bg-[#a82c24] py-2.5 text-sm font-bold text-[#fff5e4] hover:bg-[#c2362d]"
              >
                继续牌局
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowPauseModal(false);
                  setShowWorkshop(true);
                }}
                className="w-full rounded-lg border border-[#c9a25c]/45 bg-[#2d1c11] py-2 text-sm font-semibold text-[#f8e0a8] hover:bg-[#402819]"
              >
                更换猫咪外观与涂装
              </button>
              <button
                type="button"
                onClick={handleLeaveRoom}
                className="w-full rounded-lg border border-[#5a3d28] bg-[#160d08] py-2 text-sm text-[#cbb38e] hover:bg-[#2a1a10]"
              >
                离开房间返回大厅
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ==================== 3D CAT WORKSHOP MODAL ==================== */}
      {showWorkshop && user && (
        <CatWorkshopModal
          initialConfig={user.catConfig}
          onSave={handleSaveCat}
          onClose={() => setShowWorkshop(false)}
        />
      )}

      {/* ==================== INVITE CODE MANAGEMENT MODAL ==================== */}
      {showInviteCodes && user && <InviteCodeModal onClose={() => setShowInviteCodes(false)} />}
    </div>
  );
}
