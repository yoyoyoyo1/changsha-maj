import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildCatRig, disposeCatRig, updateCatIdleAnimation, type CatRig } from './catModel';
import { buildTeahouseScene, type TeahouseRefs } from './teahouseScene';
import { TileResourcePool } from './tileTextures';
import { FightChoreographer, SEAT_FACING_Y, SEAT_POSITIONS } from './fightChoreography';
import { teahouseAudio } from './audio';
import { createDefaultCatConfig } from '../shared/catBreeds';
import { getSpectatorSeatPose } from '../shared/matchConfig';
import type {
  CameraPreset,
  CatConfig,
  FightEvent,
  RoomStateSnapshot,
  SpectatorEntity,
  TauntEvent,
  TileBackStyle,
  TileCode,
} from '../shared/types';

export interface ProjectedLabel {
  key: string;
  name: string;
  isSpectator: boolean;
  seatIndex?: number;
  x: number;
  y: number;
  visible: boolean;
  bubbleText?: string | null;
  isTurn?: boolean;
}

export interface SceneCallbacks {
  onSelectHandTile: (tileIndex: number, tileCode: TileCode, isDrawnSlot: boolean) => void;
  onDiscardHandTile: (tileCode: TileCode) => void;
  onClickOpponentCat: (serverSeatIndex: number, screenX: number, screenY: number) => void;
  onClickSpectatorCat: (spectatorId: string, screenX: number, screenY: number) => void;
  onSpectatorMoveEmit: (x: number, z: number, rotY: number, jumping: boolean) => void;
  onLabelsProjected: (labels: ProjectedLabel[]) => void;
}

interface FlyingTileAnim {
  mesh: THREE.Group;
  start: THREE.Vector3;
  end: THREE.Vector3;
  startScale: number;
  endScale: number;
  startRotX: number;
  endRotX: number;
  startRotY: number;
  endRotY: number;
  arcHeight: number;
  elapsed: number;
  delay: number;
  duration: number;
  spin: boolean;
  hiddenTargetMesh?: THREE.Object3D | null;
  revealDiscardRing?: boolean;
}

interface WallSlotTransform {
  worldPos: THREE.Vector3;
  rotY: number;
  matrix: THREE.Matrix4;
}

interface SpeechBubbleState {
  text: string;
  until: number;
}

const ROOM_HALF_LIMIT = 7.1;
const TABLE_KEEP_OUT = 2.92;

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

export class MahjongSceneController {
  private container: HTMLElement;
  private callbacks: SceneCallbacks;
  private isSoftwareGl: boolean;

  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private teahouse: TeahouseRefs;
  private tilePool: TileResourcePool;
  private choreographer: FightChoreographer;

  private seatRigs: (CatRig | null)[] = [null, null, null, null];
  private seatRigFingerprints: string[] = ['', '', '', ''];
  private spectatorRigs = new Map<string, { rig: CatRig; fingerprint: string; entity: SpectatorEntity; jumpY: number; jumpVy: number; punchTimer: number }>();

  private tilesRoot = new THREE.Group();
  private wallBodyInst: THREE.InstancedMesh;
  private wallBackInst: THREE.InstancedMesh;
  private wallSlots: WallSlotTransform[] = [];
  private handTileMeshes: { mesh: THREE.Group; code: TileCode; index: number; isDrawn: boolean; baseY: number }[] = [];
  private latestDrawnMeshBySeat: (THREE.Group | null)[] = [null, null, null, null];
  private latestDrawnWorldBySeat: (THREE.Vector3 | null)[] = [null, null, null, null];
  private latestDiscardMesh: THREE.Group | null = null;
  private latestDiscardWorld: THREE.Vector3 | null = null;
  private gangRevealMeshes: { mesh: THREE.Group; worldPos: THREE.Vector3; code: TileCode }[] = [];
  private drawnSlotBar: THREE.Mesh;
  private lastDiscardRing: THREE.Mesh;
  private flyingTiles: FlyingTileAnim[] = [];

  private mode: 'title' | 'game' = 'title';
  private cameraPreset: CameraPreset = 'classic';
  private tileBackStyle: TileBackStyle = 'jade';
  private roomState: RoomStateSnapshot | null = null;
  private myUserId: string | null = null;
  private selectedHandKey: string | null = null;
  private lastAnimIdSeen = -1;
  private bubbles = new Map<string, SpeechBubbleState>();
  private drawAnimTimers: [number, number, number, number] = [0, 0, 0, 0];
  private discardAnimTimers: [number, number, number, number] = [0, 0, 0, 0];

  // Local spectator movement state
  private keysHeld = new Set<string>();
  private virtualStick = { x: 0, y: 0 };
  private walkTarget: THREE.Vector3 | null = null;
  private localSpecPos = new THREE.Vector3(2.95, 0, 2.85);
  private localSpecRotY = -Math.PI * 0.75;
  private localSpecJumpY = 0;
  private localSpecJumpVy = 0;
  private localSpecPunchTimer = 0;
  private lastSpecEmitAt = 0;

  // Reusable scratch objects (zero GC in loop)
  private _camPosTarget = new THREE.Vector3(0, 3.85, 3.95);
  private _camLookTarget = new THREE.Vector3(0, 1.05, 0.05);
  private _currentLook = new THREE.Vector3(0, 1.05, 0.05);
  private _raycaster = new THREE.Raycaster();
  private _ndc = new THREE.Vector2();
  private _proj = new THREE.Vector3();
  private _vScratch = new THREE.Vector3();

  private frameId = 0;
  private disposed = false;
  private lastFrameTime = performance.now();
  private elapsed = 0;
  private lastLabelEmit = 0;
  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.isSoftwareGl = detectSoftwareGl();

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.88;
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.renderer.setSize(width, height);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1b120c);
    this.scene.fog = new THREE.FogExp2(0x1b120c, 0.032);

    // Subtle warm-controlled IBL so brass gleams gently without washing out tiles or cats in white light
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.06).texture;
    this.scene.environmentIntensity = 0.22;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 60);
    this.camera.position.set(0, 4.0, 4.3);
    this.camera.lookAt(0, 1.0, 0);

    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.teahouse = buildTeahouseScene(this.scene, maxAniso);
    this.tilePool = new TileResourcePool(maxAniso);
    this.choreographer = new FightChoreographer(this.scene);

    this.scene.add(this.tilesRoot);

    // 3D 4-sided 2-tier stacked Mahjong Wall (56 slots = 4 sides × 7 stacks × 2 layers, 2 draw calls via InstancedMesh!)
    const WALL_SLOTS = 56;
    this.wallBodyInst = new THREE.InstancedMesh(
      this.tilePool.bodyGeometry,
      this.tilePool.bodyMaterial,
      WALL_SLOTS,
    );
    this.wallBackInst = new THREE.InstancedMesh(
      this.tilePool.backCapGeometry,
      this.tilePool.backMaterials[this.tileBackStyle],
      WALL_SLOTS,
    );
    this.wallBodyInst.frustumCulled = false;
    this.wallBackInst.frustumCulled = false;
    this.wallBodyInst.castShadow = !this.isSoftwareGl;
    this.wallBodyInst.receiveShadow = true;
    this.wallBackInst.receiveShadow = true;
    this.scene.add(this.wallBodyInst, this.wallBackInst);
    this.initWallSlotTransforms();
    this.updateWallInstances(WALL_SLOTS);

    // Subtle positioning guide bar directly underneath bottom player's right-hand drawn tile slot!
    const slotBarGeo = new THREE.PlaneGeometry(0.175, 0.032);
    const slotBarMat = new THREE.MeshBasicMaterial({
      color: 0xe8c468,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
    });
    this.drawnSlotBar = new THREE.Mesh(slotBarGeo, slotBarMat);
    this.drawnSlotBar.rotation.x = -Math.PI / 2;
    this.drawnSlotBar.position.set(0.95, this.teahouse.tableTopY + 0.004, 1.055);
    this.drawnSlotBar.visible = false;
    this.scene.add(this.drawnSlotBar);

    // Glowing highlight ring around most recently discarded tile
    const ringGeo = new THREE.RingGeometry(0.072, 0.095, 24);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xf4c552,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
    });
    this.lastDiscardRing = new THREE.Mesh(ringGeo, ringMat);
    this.lastDiscardRing.rotation.x = -Math.PI / 2;
    this.lastDiscardRing.visible = false;
    this.scene.add(this.lastDiscardRing);

    // Populate 4 ambient display cats for the Title Screen live teahouse view
    this.setupTitleDisplayCats();

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    // Bind events
    this.renderer.domElement.addEventListener('pointerdown', this.handlePointerDown);
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
    document.addEventListener('visibilitychange', this.handleBlur);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.container);

    this.startLoop();
  }

  private setupTitleDisplayCats(): void {
    const demoBreeds: CatConfig[] = [
      createDefaultCatConfig('orange', '岳麓橘座'),
      createDefaultCatConfig('ragdoll', '云朵茶客'),
      createDefaultCatConfig('siamese', '暹罗墨墨'),
      createDefaultCatConfig('american_shorthair', '潇湘虎将'),
    ];
    for (let i = 0; i < 4; i++) {
      this.ensureSeatRig(i, demoBreeds[i]);
    }
  }

  private configFingerprint(c: CatConfig): string {
    return `${c.breed}|${c.pattern}|${c.blush}|${c.isWhiteMold}|${JSON.stringify(c.colors)}|${c.paintStrokes.length}`;
  }

  private ensureSeatRig(localSeat: number, config: CatConfig): CatRig {
    const fp = this.configFingerprint(config);
    if (this.seatRigs[localSeat] && this.seatRigFingerprints[localSeat] === fp) {
      this.seatRigs[localSeat]!.config = config;
      return this.seatRigs[localSeat]!;
    }
    if (this.seatRigs[localSeat]) {
      this.scene.remove(this.seatRigs[localSeat]!.root);
      disposeCatRig(this.seatRigs[localSeat]!);
    }
    const rig = buildCatRig(config);
    rig.root.position.set(...SEAT_POSITIONS[localSeat]);
    rig.root.rotation.y = SEAT_FACING_Y[localSeat];
    rig.hitProxy.userData.localSeat = localSeat;
    this.scene.add(rig.root);
    this.seatRigs[localSeat] = rig;
    this.seatRigFingerprints[localSeat] = fp;
    return rig;
  }

  private initWallSlotTransforms(): void {
    this.wallSlots = [];
    const yBase = this.teahouse.tableTopY;
    const wallScale = 0.66;
    const wallColStep = 0.10;
    const wallZ = 0.708;
    const tier0Y = yBase + (this.tilePool.tileD * wallScale) / 2 + 0.003;
    const tierStepY = this.tilePool.tileD * wallScale + 0.006;

    // Clockwise perimeter order: top(2) -> right(1) -> bottom(0) -> left(3), 7 stacks × 2 layers = 56 tiles
    const sideOrder = [2, 1, 0, 3];
    const dummy = new THREE.Object3D();
    const scaleVec = new THREE.Vector3(wallScale, wallScale, wallScale);
    const rotEuler = new THREE.Euler();
    const quat = new THREE.Quaternion();

    for (const localSide of sideOrder) {
      const sideRotY = localSide * (Math.PI / 2);
      for (let col = 0; col < 7; col++) {
        // Draw top tile of each stack first, then bottom tile (authentic Mahjong wall peeling!)
        for (const tier of [1, 0]) {
          const localX = (col - 3) * wallColStep;
          const worldPos = new THREE.Vector3(localX, tier0Y + tier * tierStepY, wallZ);
          worldPos.applyAxisAngle(THREE.Object3D.DEFAULT_UP, sideRotY);

          rotEuler.set(Math.PI / 2, sideRotY, 0, 'YXZ');
          quat.setFromEuler(rotEuler);
          dummy.position.copy(worldPos);
          dummy.quaternion.copy(quat);
          dummy.scale.copy(scaleVec);
          dummy.updateMatrix();

          this.wallSlots.push({
            worldPos,
            rotY: sideRotY,
            matrix: dummy.matrix.clone(),
          });
        }
      }
    }
  }

  private updateWallInstances(wallRemaining: number): void {
    const total = this.wallSlots.length;
    const visibleCount = Math.max(0, Math.min(total, wallRemaining));
    const headIdx = total - visibleCount;

    let instanceIdx = 0;
    for (let i = headIdx; i < total; i++) {
      const m = this.wallSlots[i].matrix;
      this.wallBodyInst.setMatrixAt(instanceIdx, m);
      this.wallBackInst.setMatrixAt(instanceIdx, m);
      instanceIdx++;
    }
    this.wallBodyInst.count = visibleCount;
    this.wallBackInst.count = visibleCount;
    this.wallBodyInst.visible = visibleCount > 0;
    this.wallBackInst.visible = visibleCount > 0;
    this.wallBodyInst.instanceMatrix.needsUpdate = true;
    this.wallBackInst.instanceMatrix.needsUpdate = true;
  }

  private getWallHeadSlotPos(wallRemaining: number): THREE.Vector3 {
    const total = this.wallSlots.length;
    // The tile that was JUST drawn came from index `total - wallRemaining - 1`
    const idx = Math.max(0, Math.min(total - 1, total - Math.max(0, wallRemaining) - 1));
    return this.wallSlots[idx].worldPos.clone();
  }

  private getWallTailSlotPos(offsetFromTail: number): THREE.Vector3 {
    const total = this.wallSlots.length;
    // Tail gang draws preserve final HaiDi tile (slot total - 1), peeling from total - 2 downward
    const idx = Math.max(0, Math.min(total - 1, total - 2 - offsetFromTail));
    return this.wallSlots[idx].worldPos.clone();
  }

  setMode(mode: 'title' | 'game'): void {
    this.mode = mode;
    if (mode === 'title') {
      this.roomState = null;
      this.clearBoardTiles();
      this.updateWallInstances(this.wallSlots.length);
      this.drawnSlotBar.visible = false;
      this.lastDiscardRing.visible = false;
      this.setupTitleDisplayCats();
    }
  }

  setCameraPreset(preset: CameraPreset): void {
    this.cameraPreset = preset;
  }

  setTileBackStyle(style: TileBackStyle): void {
    if (this.tileBackStyle === style) return;
    this.tileBackStyle = style;
    this.wallBackInst.material = this.tilePool.backMaterials[style];
    if (this.roomState) {
      this.rebuildBoardTiles();
    }
  }

  setSelectedHandKey(key: string | null): void {
    this.selectedHandKey = key;
  }

  setVirtualStick(x: number, y: number): void {
    this.virtualStick.x = x;
    this.virtualStick.y = y;
  }

  triggerLocalSpectatorJump(): void {
    if (this.localSpecJumpY <= 0.01) {
      this.localSpecJumpVy = 4.5;
      teahouseAudio.playPawStep();
    }
  }

  triggerLocalSpectatorPunch(flurry: boolean): void {
    this.localSpecPunchTimer = flurry ? 0.95 : 0.45;
    if (flurry) teahouseAudio.playFlurrySlaps();
    else teahouseAudio.playSlap(0.75);
  }

  syncRoomState(state: RoomStateSnapshot, myUserId: string | null): void {
    this.roomState = state;
    this.myUserId = myUserId;
    this.mode = 'game';

    const baseSeat = state.viewerSeat;
    const toLocal = (serverSeat: number) => (serverSeat - baseSeat + 4) % 4;

    // Update 4 seated cats according to rotated perspective
    for (let s = 0; s < 4; s++) {
      const p = state.players[s];
      const localSeat = toLocal(s);
      const rig = this.ensureSeatRig(localSeat, p.catConfig);
      rig.hitProxy.userData.serverSeat = s;
      rig.hitProxy.userData.localSeat = localSeat;
    }

    // Update center electric dial & dice
    this.teahouse.updateCenterDial(
      state.roundNumber,
      state.wallRemaining,
      toLocal(state.currentTurnSeat),
      state.settings.kamoMode,
    );
    this.teahouse.setDiceValues(state.dice[0], state.dice[1]);

    // Sync spectator cats on teahouse floor
    const activeIds = new Set<string>();
    for (const sp of state.spectators) {
      activeIds.add(sp.id);
      this.syncSingleSpectator(sp);
    }
    for (const [id, entry] of this.spectatorRigs.entries()) {
      if (!activeIds.has(id)) {
        this.scene.remove(entry.rig.root);
        disposeCatRig(entry.rig);
        this.spectatorRigs.delete(id);
      }
    }

    // Rebuild 3D Mahjong tiles & live shrinking 3D wall stack
    this.updateWallInstances(state.phase === 'lobby' ? this.wallSlots.length : state.wallRemaining);
    this.rebuildBoardTiles();

    // Trigger tactile 3D draw / discard / gang-dice animations & audio when a new action arrives
    if (state.lastAnim && state.lastAnim.id !== this.lastAnimIdSeen) {
      this.lastAnimIdSeen = state.lastAnim.id;
      const localSeat = toLocal(state.lastAnim.seat);
      if (state.lastAnim.type === 'draw') {
        teahouseAudio.playTileSlide();
        this.drawAnimTimers[localSeat] = 0.56;
        this.spawnParabolicDraw(localSeat, state.lastAnim.tile ?? null, state.wallRemaining);
      } else if (state.lastAnim.type === 'discard') {
        teahouseAudio.playTileClack();
        this.discardAnimTimers[localSeat] = 0.38;
        this.spawnParabolicDiscard(localSeat, state.lastAnim.tile ?? 0);
      } else if (state.lastAnim.type === 'chi') {
        teahouseAudio.playActionCall('chi');
      } else if (state.lastAnim.type === 'peng') {
        teahouseAudio.playActionCall('peng');
      } else if (state.lastAnim.type === 'gang') {
        teahouseAudio.playActionCall('gang');
        this.drawAnimTimers[localSeat] = 0.62;
        if (state.lastAnim.dice) {
          teahouseAudio.playDiceShuffle();
          this.teahouse.triggerDiceRoll(state.lastAnim.dice[0], state.lastAnim.dice[1]);
        }
        if (state.lastAnim.gangTiles && state.lastAnim.gangTiles.length > 0) {
          this.spawnGangTailDraws(localSeat, state.lastAnim.gangTiles, Boolean(state.lastAnim.dice));
        }
      } else if (state.lastAnim.type === 'hu' || state.lastAnim.type === 'qishou') {
        teahouseAudio.playActionCall(state.lastAnim.type);
        const rig = this.seatRigs[localSeat];
        if (rig) {
          this.choreographer.startTaunt(`seat:${localSeat}`, 'win_spin', rig.root.position);
        }
      }
    }
  }

  syncSingleSpectator(sp: SpectatorEntity): void {
    const fp = this.configFingerprint(sp.catConfig);
    const existing = this.spectatorRigs.get(sp.id);
    if (existing) {
      existing.entity = sp;
      if (existing.fingerprint !== fp) {
        this.scene.remove(existing.rig.root);
        disposeCatRig(existing.rig);
        const rig = buildCatRig(sp.catConfig);
        rig.hitProxy.userData.spectatorId = sp.id;
        rig.root.position.set(sp.x, 0, sp.z);
        rig.root.rotation.y = sp.rotY;
        this.scene.add(rig.root);
        existing.rig = rig;
        existing.fingerprint = fp;
      }
      if (sp.jumping && existing.jumpY <= 0.01 && sp.id !== this.myUserId) {
        existing.jumpVy = 4.2;
      }
    } else {
      const baseSeat = this.roomState?.viewerSeat ?? 0;
      const watchedServer = Number.isFinite(sp.watchedSeat) ? sp.watchedSeat : 0;
      const localWatched = (watchedServer - baseSeat + 4) % 4;
      const initialPose = getSpectatorSeatPose(localWatched, 0);

      const rig = buildCatRig(sp.catConfig);
      rig.hitProxy.userData.spectatorId = sp.id;
      rig.root.position.set(initialPose.x, initialPose.y, initialPose.z);
      rig.root.rotation.y = initialPose.rotY;
      this.scene.add(rig.root);
      this.spectatorRigs.set(sp.id, {
        rig,
        fingerprint: fp,
        entity: sp,
        jumpY: 0,
        jumpVy: 0,
        punchTimer: 0,
      });
      if (sp.id === this.myUserId) {
        this.localSpecPos.set(initialPose.x, initialPose.y, initialPose.z);
        this.localSpecRotY = initialPose.rotY;
      }
    }
  }

  handleFightEvent(event: FightEvent, phase: 'start' | 'resolve'): void {
    if (!this.roomState) return;
    const baseSeat = this.roomState.viewerSeat;
    const toLocal = (s: number) => (s - baseSeat + 4) % 4;

    if (phase === 'start') {
      const attLocal = event.attackerType === 'seat' ? toLocal(Number(event.attackerId)) : null;
      const tgtLocal = event.targetType === 'seat' ? toLocal(Number(event.targetId)) : null;
      this.choreographer.startFight(
        event,
        attLocal,
        tgtLocal,
        event.attackerType === 'spectator' ? event.attackerId : undefined,
        event.targetType === 'spectator' ? event.targetId : undefined,
      );
    } else {
      this.choreographer.resolveFight(event);
    }
  }

  handleTauntEvent(event: TauntEvent): void {
    if (!this.roomState) return;
    const baseSeat = this.roomState.viewerSeat;
    const toLocal = (s: number) => (s - baseSeat + 4) % 4;
    const actorKey =
      event.actorType === 'seat'
        ? `seat:${toLocal(Number(event.actorId))}`
        : `spec:${event.actorId}`;

    let pos: THREE.Vector3 | undefined;
    if (event.actorType === 'seat') {
      pos = this.seatRigs[toLocal(Number(event.actorId))]?.root.position;
    } else {
      pos = this.spectatorRigs.get(event.actorId)?.rig.root.position;
    }
    this.choreographer.startTaunt(actorKey, event.tauntId, pos);

    if (event.bubbleText) {
      this.bubbles.set(actorKey, { text: event.bubbleText, until: Date.now() + 3600 });
    }
  }

  handleSpectatorActionEvent(
    spectatorId: string,
    action: string,
    teasedSeat: number | null,
  ): void {
    const entry = this.spectatorRigs.get(spectatorId);
    if (entry) {
      if (action === 'punch' || action === 'flurry') {
        entry.punchTimer = action === 'flurry' ? 0.95 : 0.45;
        if (spectatorId !== this.myUserId) {
          if (action === 'flurry') teahouseAudio.playFlurrySlaps();
          else teahouseAudio.playSlap(0.7);
        }
      } else if (action === 'cheer') {
        this.choreographer.startTaunt(`spec:${spectatorId}`, 'cheer_confetti', entry.rig.root.position);
      } else if (action === 'whistle') {
        this.choreographer.startTaunt(`spec:${spectatorId}`, 'whistle_hype', entry.rig.root.position);
      } else if (action === 'tease') {
        this.choreographer.startTaunt(`spec:${spectatorId}`, 'wiggle_butt', entry.rig.root.position);
      }
    }
    if (teasedSeat !== null && this.roomState) {
      const localSeat = (teasedSeat - this.roomState.viewerSeat + 4) % 4;
      this.bubbles.set(`seat:${localSeat}`, { text: '莫搞咯，我在听牌！', until: Date.now() + 2600 });
      this.choreographer.startTaunt(`seat:${localSeat}`, 'scorn_paws');
    }
  }

  // ==================== 3D TILE LAYOUT (STRICT NO-OVERLAP GEOMETRY) ====================

  private clearFlyingTiles(): void {
    for (const ft of this.flyingTiles) {
      if (ft.hiddenTargetMesh) ft.hiddenTargetMesh.visible = true;
      this.scene.remove(ft.mesh);
    }
    this.flyingTiles = [];
  }

  private clearBoardTiles(): void {
    this.clearFlyingTiles();
    while (this.tilesRoot.children.length > 0) {
      this.tilesRoot.remove(this.tilesRoot.children[0]);
    }
    this.handTileMeshes = [];
    this.latestDrawnMeshBySeat = [null, null, null, null];
    this.latestDrawnWorldBySeat = [null, null, null, null];
    this.latestDiscardMesh = null;
    this.latestDiscardWorld = null;
    this.gangRevealMeshes = [];
  }

  private rebuildBoardTiles(): void {
    this.clearBoardTiles();
    const state = this.roomState;
    if (!state || state.phase === 'lobby') {
      this.drawnSlotBar.visible = false;
      this.lastDiscardRing.visible = false;
      return;
    }

    const yBase = this.teahouse.tableTopY;
    const baseSeat = state.viewerSeat;

    this.lastDiscardRing.visible = false;

    for (let s = 0; s < 4; s++) {
      const p = state.players[s];
      const localSeat = (s - baseSeat + 4) % 4;

      // Seat local transform frame so seat 0=bottom, 1=right, 2=top, 3=left
      const seatFrame = new THREE.Group();
      seatFrame.rotation.y = localSeat * (Math.PI / 2);
      this.tilesRoot.add(seatFrame);

      // 1. CONCEALED HAND TILES (strictly outside melds z=0.848 and inside rosewood rim z=1.135)
      const isRevealed = p.hand !== null;
      const regularCount = isRevealed ? p.hand!.length : Math.max(0, p.handCount - (p.hasDrawnTile ? 1 : 0));
      const isFrontRevealed = localSeat === 0 && isRevealed;
      const isSelfFront = isFrontRevealed && state.viewerRole === 'player';

      const oppScale = 0.85;
      const frontScale = 1.08;
      const stepX = isFrontRevealed ? 0.136 : 0.112;
      const drawnGap = isFrontRevealed ? 0.086 : 0.056;
      const handZ = isFrontRevealed ? 1.005 : 0.995;
      const standY = isFrontRevealed
        ? yBase + this.tilePool.tileH * 0.54
        : yBase + (this.tilePool.tileH * oppScale) / 2 + 0.002;

      const startX = isFrontRevealed
        ? -0.93
        : p.melds.length > 0
          ? -0.78
          : -((Math.max(1, regularCount) - 1) * stepX + (p.hasDrawnTile ? drawnGap + stepX : 0)) / 2;

      if (localSeat === 0) {
        this.drawnSlotBar.visible = state.viewerRole === 'player' && state.phase === 'playing';
        const drawnSlotX = startX + regularCount * stepX + drawnGap;
        this.drawnSlotBar.position.set(drawnSlotX, yBase + 0.005, 1.078);
      }

      for (let i = 0; i < regularCount; i++) {
        const code = isRevealed ? p.hand![i] : null;
        const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
        const tx = startX + i * stepX;
        mesh.position.set(tx, standY, handZ);

        if (isFrontRevealed) {
          mesh.scale.setScalar(frontScale);
          mesh.rotation.x = -0.44;
          if (isSelfFront) {
            mesh.userData = { handKey: `h:${i}`, tileCode: code, isDrawn: false, index: i };
            this.handTileMeshes.push({ mesh, code: code!, index: i, isDrawn: false, baseY: standY });
          }
        } else if (isRevealed) {
          mesh.scale.setScalar(oppScale);
          mesh.position.y = yBase + (this.tilePool.tileD * oppScale) / 2 + 0.002;
          mesh.rotation.x = -Math.PI / 2;
        } else {
          mesh.scale.setScalar(oppScale);
          mesh.rotation.y = 0;
        }
        seatFrame.add(mesh);
      }

      // 2. SEPARATED RIGHT-HAND DRAWN TILE ("摸牌摆在旁边一粒")
      if (p.hasDrawnTile) {
        const code = isRevealed ? p.drawnTile : null;
        const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
        const dx = startX + regularCount * stepX + drawnGap;
        mesh.position.set(dx, standY, handZ);

        if (isFrontRevealed && code !== null) {
          mesh.scale.setScalar(frontScale);
          mesh.rotation.x = -0.44;
          if (isSelfFront) {
            mesh.userData = { handKey: 'drawn', tileCode: code, isDrawn: true, index: regularCount };
            this.handTileMeshes.push({ mesh, code, index: regularCount, isDrawn: true, baseY: standY });
          }
        } else if (isRevealed && code !== null) {
          mesh.scale.setScalar(oppScale);
          mesh.position.y = yBase + (this.tilePool.tileD * oppScale) / 2 + 0.002;
          mesh.rotation.x = -Math.PI / 2;
        } else {
          mesh.scale.setScalar(oppScale);
          mesh.rotation.y = 0;
        }
        seatFrame.add(mesh);

        // Save reference & exact world coordinates so flying draw tile hides this destination until landing (zero duplicate!)
        seatFrame.updateMatrixWorld(true);
        this.latestDrawnMeshBySeat[localSeat] = mesh;
        this.latestDrawnWorldBySeat[localSeat] = mesh.position.clone().applyMatrix4(seatFrame.matrixWorld);
      }

      // 3. EXPOSED MELDS (吃/碰/杠) — strictly inside z = 0.848 (clear of 3D wall outer edge 0.771 & hand 0.957!)
      const meldScale = 0.65;
      const meldStep = 0.086;
      const meldZ = 0.848;
      const meldFlatY = yBase + (this.tilePool.tileD * meldScale) / 2 + 0.002;
      let meldCursorX = 0.80;
      for (const meld of p.melds) {
        const isAnGang = meld.type === 'an_gang';
        const baseCount = Math.min(3, meld.tiles.length);
        for (let mi = 0; mi < baseCount; mi++) {
          const faceUp = !isAnGang;
          const tMesh = this.tilePool.createTileMesh(faceUp ? meld.tiles[mi] : null, this.tileBackStyle);
          tMesh.scale.setScalar(meldScale);
          tMesh.position.set(meldCursorX - mi * meldStep, meldFlatY, meldZ);
          tMesh.rotation.x = faceUp ? -Math.PI / 2 : Math.PI / 2;
          seatFrame.add(tMesh);
        }
        if (meld.tiles.length >= 4) {
          const topMesh = this.tilePool.createTileMesh(meld.tiles[3], this.tileBackStyle);
          topMesh.scale.setScalar(meldScale);
          topMesh.position.set(
            meldCursorX - meldStep,
            meldFlatY + this.tilePool.tileD * meldScale + 0.002,
            meldZ,
          );
          topMesh.rotation.x = -Math.PI / 2;
          seatFrame.add(topMesh);
        }
        meldCursorX -= baseCount * meldStep + 0.032;
      }

      // 4. DISCARD RIVER (牌河) — strictly disjoint inside 3D wall inner edge (0.645) and outside center dial (0.220)
      const riverScale = 0.61;
      const riverColStep = 0.089;
      const riverFlatY = yBase + (this.tilePool.tileD * riverScale) / 2 + 0.002;
      const rowCapacities = [6, 7, 8];
      const rowZs = [0.328, 0.448, 0.568];

      for (let di = 0; di < p.discards.length; di++) {
        let row = 0;
        let col = 0;
        let layer = 0;
        let colsInRow = 6;
        if (di < 6) {
          row = 0;
          col = di;
          colsInRow = rowCapacities[0];
        } else if (di < 13) {
          row = 1;
          col = di - 6;
          colsInRow = rowCapacities[1];
        } else if (di < 21) {
          row = 2;
          col = di - 13;
          colsInRow = rowCapacities[2];
        } else {
          row = 2;
          col = (di - 21) % 8;
          colsInRow = 8;
          layer = 1 + Math.floor((di - 21) / 8);
        }

        const tMesh = this.tilePool.createTileMesh(p.discards[di], this.tileBackStyle);
        tMesh.scale.setScalar(riverScale);
        const rx = (col - (colsInRow - 1) / 2) * riverColStep;
        const rz = rowZs[row];
        const ry = riverFlatY + layer * (this.tilePool.tileD * riverScale + 0.002);
        tMesh.position.set(rx, ry, rz);
        tMesh.rotation.x = -Math.PI / 2;
        seatFrame.add(tMesh);

        if (
          state.lastDiscard &&
          state.lastDiscard.seat === s &&
          di === p.discards.length - 1
        ) {
          seatFrame.updateMatrixWorld(true);
          this._vScratch.set(rx, ry + 0.004, rz).applyMatrix4(seatFrame.matrixWorld);
          this.lastDiscardRing.position.copy(this._vScratch);
          this.lastDiscardRing.visible = true;
          this.latestDiscardMesh = tMesh;
          this.latestDiscardWorld = new THREE.Vector3(rx, ry, rz).applyMatrix4(seatFrame.matrixWorld);
        }
      }

      // 5. ACTIVE GANG-DICE REVEALED TILES (开杠掷骰摸出的 4 张补张牌 — 3D 翻牌展示)
      if (p.gangRevealTiles && p.gangRevealTiles.length > 0) {
        const count = p.gangRevealTiles.length;
        const gScale = 0.88;
        const gStep = 0.138;
        for (let gi = 0; gi < count; gi++) {
          const code = p.gangRevealTiles[gi];
          const gx = (gi - (count - 1) / 2) * gStep;
          const gy = yBase + 0.115;
          const gz = 0.255;
          const gMesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
          gMesh.scale.setScalar(gScale);
          gMesh.position.set(gx, gy, gz);
          gMesh.rotation.x = -0.68;
          this.tilesRoot.add(gMesh);
          this.gangRevealMeshes.push({
            mesh: gMesh,
            worldPos: new THREE.Vector3(gx, gy, gz),
            code,
          });
        }
      }
    }
  }

  private spawnParabolicDraw(localSeat: number, code: TileCode | null, wallRemaining: number): void {
    const start = this.getWallHeadSlotPos(wallRemaining);
    const targetMesh = this.latestDrawnMeshBySeat[localSeat];
    const targetWorld = this.latestDrawnWorldBySeat[localSeat];
    const end = targetWorld
      ? targetWorld.clone()
      : new THREE.Vector3(0.82, this.teahouse.tableTopY + 0.12, 0.99).applyAxisAngle(
          THREE.Object3D.DEFAULT_UP,
          localSeat * (Math.PI / 2),
        );

    // Hide the destination mesh in hand until the flying tile lands — ZERO duplicate tile visually!
    if (targetMesh) {
      targetMesh.visible = false;
    }

    const isFrontRevealed = localSeat === 0 && code !== null;
    const mesh = this.tilePool.createTileMesh(isFrontRevealed ? code : null, this.tileBackStyle);
    mesh.position.copy(start);
    mesh.scale.setScalar(0.66);
    mesh.rotation.set(Math.PI / 2, localSeat * (Math.PI / 2), 0);
    this.scene.add(mesh);

    this.flyingTiles.push({
      mesh,
      start,
      end,
      startScale: 0.66,
      endScale: isFrontRevealed ? 1.08 : 0.85,
      startRotX: Math.PI / 2,
      endRotX: isFrontRevealed ? -0.44 : 0,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: 0.34,
      elapsed: 0,
      delay: 0.08, // brief pause while cat paw reaches out toward the 3D wall!
      duration: 0.34,
      spin: false,
      hiddenTargetMesh: targetMesh,
    });
  }

  private spawnGangTailDraws(localSeat: number, gangTiles: TileCode[], isDiceReveal: boolean): void {
    if (isDiceReveal && this.gangRevealMeshes.length > 0) {
      for (let i = 0; i < this.gangRevealMeshes.length; i++) {
        const target = this.gangRevealMeshes[i];
        target.mesh.visible = false;
        const start = this.getWallTailSlotPos(i);
        const mesh = this.tilePool.createTileMesh(target.code, this.tileBackStyle);
        mesh.position.copy(start);
        mesh.scale.setScalar(0.66);
        mesh.rotation.set(Math.PI / 2, 0, 0);
        this.scene.add(mesh);

        this.flyingTiles.push({
          mesh,
          start,
          end: target.worldPos.clone(),
          startScale: 0.66,
          endScale: 0.88,
          startRotX: Math.PI / 2,
          endRotX: -0.68,
          startRotY: 0,
          endRotY: 0,
          arcHeight: 0.42,
          elapsed: 0,
          delay: 0.16 + i * 0.09,
          duration: 0.36,
          spin: false,
          hiddenTargetMesh: target.mesh,
        });
      }
      return;
    }

    // Non-Ting 1-tile tail draw straight into drawn slot
    const targetMesh = this.latestDrawnMeshBySeat[localSeat];
    const targetWorld = this.latestDrawnWorldBySeat[localSeat];
    const code = gangTiles[0] ?? null;
    if (!targetWorld) return;
    if (targetMesh) targetMesh.visible = false;

    const start = this.getWallTailSlotPos(0);
    const isFrontRevealed = localSeat === 0 && code !== null;
    const mesh = this.tilePool.createTileMesh(isFrontRevealed ? code : null, this.tileBackStyle);
    mesh.position.copy(start);
    mesh.scale.setScalar(0.66);
    mesh.rotation.set(Math.PI / 2, localSeat * (Math.PI / 2), 0);
    this.scene.add(mesh);

    this.flyingTiles.push({
      mesh,
      start,
      end: targetWorld.clone(),
      startScale: 0.66,
      endScale: isFrontRevealed ? 1.08 : 0.85,
      startRotX: Math.PI / 2,
      endRotX: isFrontRevealed ? -0.44 : 0,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: 0.38,
      elapsed: 0,
      delay: 0.08,
      duration: 0.34,
      spin: false,
      hiddenTargetMesh: targetMesh,
    });
  }

  private spawnParabolicDiscard(localSeat: number, code: TileCode): void {
    const start = new THREE.Vector3(0.25, this.teahouse.tableTopY + 0.24, 1.02);
    start.applyAxisAngle(THREE.Object3D.DEFAULT_UP, localSeat * (Math.PI / 2));
    const targetMesh = this.latestDiscardMesh;
    const end = this.latestDiscardWorld
      ? this.latestDiscardWorld.clone()
      : new THREE.Vector3(0, this.teahouse.tableTopY + 0.04, 0.45).applyAxisAngle(
          THREE.Object3D.DEFAULT_UP,
          localSeat * (Math.PI / 2),
        );

    // Hide the landed discard tile & gold ring until the thrown tile finishes its arc — ZERO visual duplicate!
    if (targetMesh) {
      targetMesh.visible = false;
      this.lastDiscardRing.visible = false;
    }

    const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
    mesh.scale.setScalar(0.84);
    mesh.position.copy(start);
    this.scene.add(mesh);
    this.flyingTiles.push({
      mesh,
      start,
      end,
      startScale: 0.84,
      endScale: 0.61,
      startRotX: -0.4,
      endRotX: -Math.PI / 2,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: 0.44,
      elapsed: 0,
      delay: 0,
      duration: 0.3,
      spin: true,
      hiddenTargetMesh: targetMesh,
      revealDiscardRing: Boolean(targetMesh),
    });
  }

  // ==================== INPUT & RAYCASTING ====================

  private isTypingInInput(): boolean {
    const el = document.activeElement;
    if (!el) return false;
    const tag = el.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
  }

  private handleKeyDown = (e: KeyboardEvent) => {
    if (this.isTypingInInput()) return;
    if (this.mode !== 'game' || !this.roomState) return;
    if (this.roomState.viewerRole === 'spectator') {
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) {
        this.keysHeld.add(e.code);
        this.walkTarget = null;
      } else if (e.code === 'Space') {
        e.preventDefault();
        this.triggerLocalSpectatorJump();
      }
    }
  };

  private handleKeyUp = (e: KeyboardEvent) => {
    this.keysHeld.delete(e.code);
  };

  private handleBlur = () => {
    this.keysHeld.clear();
    this.virtualStick.x = 0;
    this.virtualStick.y = 0;
  };

  private handlePointerDown = (e: PointerEvent) => {
    if (this.mode !== 'game' || !this.roomState) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this._ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this._ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this._raycaster.setFromCamera(this._ndc, this.camera);

    // 1. Check player's own 3D hand tiles first (click to select, click again to discard!)
    if (this.roomState.viewerRole === 'player' && this.handTileMeshes.length > 0) {
      const tileGroups = this.handTileMeshes.map((h) => h.mesh);
      const hits = this._raycaster.intersectObjects(tileGroups, true);
      if (hits.length > 0) {
        let obj: THREE.Object3D | null = hits[0].object;
        while (obj && !obj.userData.handKey) obj = obj.parent;
        if (obj && obj.userData.handKey) {
          const mySeatPlayer = this.roomState.players[this.roomState.viewerSeat];
          // 开杠掷骰摸出 4 张补张牌期间，严格禁止换牌或点选手牌！
          if (mySeatPlayer?.gangRevealTiles && mySeatPlayer.gangRevealTiles.length > 0) {
            return;
          }
          if (mySeatPlayer?.mustDiscardDrawnTile && mySeatPlayer.drawnTile !== null) {
            const drawnEntry = this.handTileMeshes.find((h) => h.isDrawn);
            if (drawnEntry) {
              if (this.selectedHandKey === 'drawn' && Boolean(obj.userData.isDrawn)) {
                this.selectedHandKey = null;
                this.callbacks.onDiscardHandTile(mySeatPlayer.drawnTile);
              } else {
                this.selectedHandKey = 'drawn';
                this.callbacks.onSelectHandTile(drawnEntry.index, mySeatPlayer.drawnTile, true);
              }
              return;
            }
          }
          const key = obj.userData.handKey as string;
          const code = obj.userData.tileCode as TileCode;
          const isDrawn = Boolean(obj.userData.isDrawn);
          const idx = Number(obj.userData.index);
          if (this.selectedHandKey === key) {
            this.selectedHandKey = null;
            this.callbacks.onDiscardHandTile(code);
          } else {
            this.selectedHandKey = key;
            this.callbacks.onSelectHandTile(idx, code, isDrawn);
          }
          return;
        }
      }
    }

    // 2. Check clicking 3D opponent cats (or any seated cat) to open Fight/Taunt wheel!
    const catProxies: THREE.Object3D[] = [];
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (rig) catProxies.push(rig.hitProxy);
    }
    for (const sp of this.spectatorRigs.values()) {
      catProxies.push(sp.rig.hitProxy);
    }
    const catHits = this._raycaster.intersectObjects(catProxies, false);
    if (catHits.length > 0) {
      const ud = catHits[0].object.userData;
      if (ud.serverSeat !== undefined) {
        this.callbacks.onClickOpponentCat(Number(ud.serverSeat), e.clientX, e.clientY);
        return;
      }
      if (ud.spectatorId && ud.spectatorId !== this.myUserId) {
        this.callbacks.onClickSpectatorCat(String(ud.spectatorId), e.clientX, e.clientY);
        return;
      }
    }

    // 3. Spectator click-to-walk on teahouse wooden floor!
    if (this.roomState.viewerRole === 'spectator') {
      const floorHits = this._raycaster.intersectObject(this.teahouse.floorMesh, false);
      if (floorHits.length > 0) {
        const pt = floorHits[0].point;
        const clamped = this.clampSpectatorPos(pt.x, pt.z);
        this.walkTarget = new THREE.Vector3(clamped.x, 0, clamped.z);
      }
    }
  };

  private clampSpectatorPos(x: number, z: number): { x: number; z: number } {
    let cx = Math.max(-ROOM_HALF_LIMIT, Math.min(ROOM_HALF_LIMIT, x));
    let cz = Math.max(-ROOM_HALF_LIMIT, Math.min(ROOM_HALF_LIMIT, z));
    if (Math.abs(cx) < TABLE_KEEP_OUT && Math.abs(cz) < TABLE_KEEP_OUT) {
      const dx = TABLE_KEEP_OUT - Math.abs(cx);
      const dz = TABLE_KEEP_OUT - Math.abs(cz);
      if (dx < dz) cx = cx >= 0 ? TABLE_KEEP_OUT : -TABLE_KEEP_OUT;
      else cz = cz >= 0 ? TABLE_KEEP_OUT : -TABLE_KEEP_OUT;
    }
    return { x: cx, z: cz };
  }

  // ==================== MAIN ANIMATION LOOP ====================

  private handleResize(): void {
    if (this.disposed) return;
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (!gl || typeof gl.fenceSync !== 'function') {
      this.frameId = window.setTimeout(cb, 85);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) {
        if (sync) gl.deleteSync(sync);
        return;
      }
      const status = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
      if (status === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 8);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 85);
      }
    };
    this.frameId = window.setTimeout(poll, 8);
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      const now = performance.now();
      const rawDt = (now - this.lastFrameTime) / 1000;
      this.lastFrameTime = now;
      const dt = Math.min(Math.max(rawDt, 0.001), 0.1);
      this.elapsed += dt;

      this.updateScene(dt, now);
      this.renderer.render(this.scene, this.camera);

      if (this.isSoftwareGl) {
        this.afterDraw(tick);
      } else {
        this.frameId = requestAnimationFrame(tick);
      }
    };

    if (this.isSoftwareGl) {
      this.frameId = window.setTimeout(tick, 16);
    } else {
      this.frameId = requestAnimationFrame(tick);
    }
  }

  private updateScene(dt: number, nowMs: number): void {
    // 1. Gently sway teahouse hanging lanterns
    this.teahouse.lanterns.forEach((l, i) => {
      l.rotation.z = Math.sin(this.elapsed * 0.9 + i * 1.4) * 0.035;
      l.rotation.x = Math.cos(this.elapsed * 0.7 + i) * 0.02;
    });

    // 2. Idle breathing/blinking/tail sway on seated cats
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (rig) {
        updateCatIdleAnimation(rig, this.elapsed, i * 1.37, true);
      }
    }

    // 2.5. Position seated spectator cats on their fixed side-rear viewing stools BEFORE fight choreography!
    const spectatorHomes = this.updateSpectators(dt, nowMs);

    // 3. Layer fights, taunts, dizzy stars, teacup splashes, and dust cloud brawl!
    const specRigMap = new Map<string, CatRig>();
    for (const [id, entry] of this.spectatorRigs.entries()) {
      specRigMap.set(id, entry.rig);
    }
    this.choreographer.update(
      dt,
      this.elapsed,
      this.seatRigs,
      specRigMap,
      this.teahouse.teacups,
      this.camera,
      spectatorHomes,
    );

    // 1.5. Advance 3D dice tumble animation on gang rolls
    this.teahouse.updateDiceRoll(dt);

    // 4. Tactile 3-phase cat paw-to-wall draw motion & crisp discard slap + classic Seat 0 unobstructed visibility
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (this.drawAnimTimers[i] > 0) {
        this.drawAnimTimers[i] = Math.max(0, this.drawAnimTimers[i] - dt);
        if (rig && !this.choreographer.isSeatBusy(i)) {
          const progress = 1 - this.drawAnimTimers[i] / 0.56;
          if (progress < 0.35) {
            // Phase 1: Reach forward & lean gently toward the 3D Mahjong wall stack
            const t = Math.sin((progress / 0.35) * (Math.PI / 2));
            rig.torsoGroup.rotation.x = 0.24 * t;
            rig.headGroup.rotation.x = 0.14 * t;
            rig.rightArm.rotation.x = -1.58 * t;
            rig.rightArm.rotation.z = 0.26 * t;
          } else if (progress < 0.8) {
            // Phase 2: Sweep paw smoothly back & right to place tile into rightmost drawn slot
            const t = (progress - 0.35) / 0.45;
            const s = 0.5 - 0.5 * Math.cos(t * Math.PI);
            rig.torsoGroup.rotation.x = 0.24 * (1 - s);
            rig.headGroup.rotation.x = 0.14 * (1 - s);
            rig.rightArm.rotation.x = -1.58 * (1 - s) - 0.42 * s;
            rig.rightArm.rotation.z = 0.26 * (1 - s) - 0.22 * s;
          } else {
            // Phase 3: Crisp settle back to resting posture
            const t = (progress - 0.8) / 0.2;
            const remain = 1 - t;
            rig.rightArm.rotation.x = -0.42 * remain;
            rig.rightArm.rotation.z = -0.22 * remain;
          }
        }
      } else if (this.discardAnimTimers[i] > 0) {
        this.discardAnimTimers[i] = Math.max(0, this.discardAnimTimers[i] - dt);
        if (rig && !this.choreographer.isSeatBusy(i)) {
          const p = Math.sin((this.discardAnimTimers[i] / 0.38) * Math.PI);
          rig.rightArm.rotation.x = -1.32 * p;
          rig.torsoGroup.rotation.x = 0.16 * p;
        }
      }
    }
    if (this.seatRigs[0]) {
      const hideSelfInClassic =
        this.mode === 'game' &&
        this.cameraPreset === 'classic' &&
        this.roomState?.viewerRole === 'player' &&
        !this.choreographer.isSeatBusy(0);
      this.seatRigs[0].root.visible = !hideSelfInClassic;
    }

    // 5. Smoothly elevate selected hand tile + pulse discard ring
    const dampK = 1 - Math.exp(-14 * dt);
    for (const h of this.handTileMeshes) {
      const key = h.mesh.userData.handKey as string;
      const targetY = h.baseY + (this.selectedHandKey === key ? 0.068 : 0);
      h.mesh.position.y += (targetY - h.mesh.position.y) * dampK;
    }
    if (this.lastDiscardRing.visible) {
      const s = 1 + Math.sin(this.elapsed * 5.5) * 0.08;
      this.lastDiscardRing.scale.set(s, s, 1);
    }

    // 6. Advance parabolic flying tile animations (with delay, smooth rotation/scale & landing reveal!)
    for (let i = this.flyingTiles.length - 1; i >= 0; i--) {
      const ft = this.flyingTiles[i];
      if (ft.delay > 0) {
        ft.delay -= dt;
        ft.mesh.visible = false;
        continue;
      }
      ft.mesh.visible = true;
      ft.elapsed += dt;
      const rawP = Math.min(1, ft.elapsed / ft.duration);
      // Smooth ease-out-cubic for tactile snap into hand / river
      const p = 1 - (1 - rawP) * (1 - rawP) * (1 - rawP);
      ft.mesh.position.lerpVectors(ft.start, ft.end, p);
      ft.mesh.position.y += Math.sin(rawP * Math.PI) * ft.arcHeight;
      const sc = ft.startScale + (ft.endScale - ft.startScale) * p;
      ft.mesh.scale.setScalar(sc);
      if (ft.spin) {
        ft.mesh.rotation.x = ft.startRotX + (ft.endRotX - ft.startRotX) * p + (1 - rawP) * 1.9;
      } else {
        ft.mesh.rotation.x = ft.startRotX + (ft.endRotX - ft.startRotX) * p;
      }
      ft.mesh.rotation.y = ft.startRotY + (ft.endRotY - ft.startRotY) * p;

      if (rawP >= 1) {
        if (ft.hiddenTargetMesh) {
          ft.hiddenTargetMesh.visible = true;
        }
        if (ft.revealDiscardRing) {
          this.lastDiscardRing.visible = true;
        }
        this.scene.remove(ft.mesh);
        this.flyingTiles.splice(i, 1);
      }
    }

    // 7. Smoothly damp camera to active preset (or orbital tour on Title Screen)
    this.updateCamera(dt);

    // 8. Project 3D cat name tags & speech bubbles (throttled to ~12Hz to keep React ultra light)
    if (nowMs - this.lastLabelEmit > 85) {
      this.lastLabelEmit = nowMs;
      this.emitProjectedLabels(nowMs);
    }
  }

  private updateSpectators(dt: number, _nowMs: number): Map<string, THREE.Vector3> {
    const homes = new Map<string, THREE.Vector3>();
    const baseSeat = this.roomState?.viewerSeat ?? 0;
    const slotCounters = new Map<number, number>();
    const damp = 1 - Math.exp(-9 * dt);

    for (const [id, entry] of this.spectatorRigs.entries()) {
      const watchedServer = Number.isFinite(entry.entity.watchedSeat) ? entry.entity.watchedSeat : 0;
      const localWatched = (watchedServer - baseSeat + 4) % 4;
      const slot = slotCounters.get(localWatched) ?? 0;
      slotCounters.set(localWatched, slot + 1);

      const pose = getSpectatorSeatPose(localWatched, slot);
      const homeVec = new THREE.Vector3(pose.x, pose.y, pose.z);
      homes.set(id, homeVec);

      if (id === this.myUserId) {
        this.localSpecPos.copy(homeVec);
        this.localSpecRotY = pose.rotY;
      }

      // Never overwrite spectator cat's position while actively running out to slap/hit/taunt!
      if (this.choreographer.isSpectatorBusy(id)) {
        updateCatIdleAnimation(entry.rig, this.elapsed, id.length * 0.7, false);
        continue;
      }

      entry.rig.root.visible = true;
      entry.rig.bodyPivot.position.set(0, 0, 0);
      entry.rig.bodyPivot.rotation.set(0, 0, 0);
      entry.rig.torsoGroup.rotation.set(0, 0, 0);
      entry.rig.headGroup.rotation.set(0, 0, 0);
      entry.rig.leftArm.rotation.set(0.15, 0, 0.12);
      entry.rig.rightArm.rotation.set(0.15, 0, -0.12);
      entry.rig.angerMark.visible = false;
      entry.rig.heartMark.visible = false;

      if (entry.jumpY > 0 || entry.jumpVy > 0) {
        entry.jumpY += entry.jumpVy * dt;
        entry.jumpVy -= 14.5 * dt;
        if (entry.jumpY <= 0) {
          entry.jumpY = 0;
          entry.jumpVy = 0;
        }
      }

      if (id === this.myUserId && (this.localSpecJumpY > 0 || this.localSpecJumpVy > 0)) {
        this.localSpecJumpY += this.localSpecJumpVy * dt;
        this.localSpecJumpVy -= 14.5 * dt;
        if (this.localSpecJumpY <= 0) {
          this.localSpecJumpY = 0;
          this.localSpecJumpVy = 0;
        }
      }
      const extraJump = id === this.myUserId ? this.localSpecJumpY : entry.jumpY;

      entry.rig.root.position.x += (pose.x - entry.rig.root.position.x) * damp;
      entry.rig.root.position.z += (pose.z - entry.rig.root.position.z) * damp;
      entry.rig.root.position.y = pose.y + extraJump;
      entry.rig.root.rotation.set(0, pose.rotY, 0);

      updateCatIdleAnimation(entry.rig, this.elapsed, id.length * 0.7, true);
      if (entry.punchTimer > 0) {
        entry.punchTimer = Math.max(0, entry.punchTimer - dt);
        entry.rig.leftArm.rotation.x = -1.55 + Math.sin(this.elapsed * 26) * 0.8;
        entry.rig.rightArm.rotation.x = -1.55 - Math.sin(this.elapsed * 26) * 0.8;
      }
    }
    return homes;
  }

  private updateCamera(dt: number): void {
    if (this.mode === 'title') {
      // Smooth cinematic orbital tour over the YueLu Teahouse!
      const angle = this.elapsed * 0.16;
      this._camPosTarget.set(Math.sin(angle) * 5.2, 3.65, Math.cos(angle) * 5.2);
      this._camLookTarget.set(0, 1.15, 0);
    } else {
      switch (this.cameraPreset) {
        case 'classic':
          // First-person player perspective matching the reference screenshot: full table, all 3 opponents uncropped + north shoji window + crisp foreground hand!
          this._camPosTarget.set(0, 2.92, 3.74);
          this._camLookTarget.set(0, 1.12, -0.38);
          break;
        case 'panoramic':
          this._camPosTarget.set(0, 4.35, 4.85);
          this._camLookTarget.set(0, 1.05, 0);
          break;
        case 'topdown':
          this._camPosTarget.set(0, 5.2, 0.95);
          this._camLookTarget.set(0, 1.05, 0.08);
          break;
        case 'closeup':
          this._camPosTarget.set(0, 2.38, 2.18);
          this._camLookTarget.set(0, 1.02, 0.45);
          break;
        case 'spectator_follow': {
          // Elevated side-rear over-the-shoulder spectator camera: ray to z=0.99 hand passes at y=2.49 over z=2.02,
          // clearing even Sphynx's tall ears (~2.04) so ALL 13+1 watched hand tiles are 100% unobstructed!
          this._camPosTarget.set(1.15, 4.05, 3.15);
          this._camLookTarget.set(0.0, 1.05, 0.25);
          break;
        }
        case 'spectator_overview':
          this._camPosTarget.set(4.5, 4.6, 4.5);
          this._camLookTarget.set(0, 1.0, 0);
          break;
      }
    }

    const alpha = 1 - Math.exp(-5.5 * dt);
    this.camera.position.lerp(this._camPosTarget, alpha);
    this._currentLook.lerp(this._camLookTarget, alpha);

    // Subtle decaying impact camera shake when slaps or dust-brawl hit!
    const shake = this.choreographer.cameraTrauma * this.choreographer.cameraTrauma * 0.14;
    if (shake > 0.002) {
      this.camera.lookAt(
        this._currentLook.x + (Math.random() - 0.5) * shake,
        this._currentLook.y + (Math.random() - 0.5) * shake,
        this._currentLook.z,
      );
    } else {
      this.camera.lookAt(this._currentLook);
    }
  }

  private emitProjectedLabels(nowMs: number): void {
    if (this.mode !== 'game' || !this.roomState) {
      this.callbacks.onLabelsProjected([]);
      return;
    }

    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    const labels: ProjectedLabel[] = [];
    const baseSeat = this.roomState.viewerSeat;

    const projectWorld = (worldPos: THREE.Vector3) => {
      this._proj.copy(worldPos).project(this.camera);
      const visible = this._proj.z >= -1 && this._proj.z <= 1;
      const rawX = ((this._proj.x + 1) / 2) * w;
      const rawY = (-(this._proj.y - 1) / 2) * h;
      return {
        x: Math.max(96, Math.min(w - 96, rawX)),
        y: Math.max(92, Math.min(h - 126, rawY)),
        visible,
      };
    };

    for (let s = 0; s < 4; s++) {
      const localSeat = (s - baseSeat + 4) % 4;
      const rig = this.seatRigs[localSeat];
      if (!rig || !rig.root.visible) continue;
      const p = this.roomState.players[s];
      this._vScratch.copy(rig.root.position);
      this._vScratch.y += localSeat === 0 && this.roomState.viewerRole === 'spectator' ? 1.82 : 1.64;
      const pt = projectWorld(this._vScratch);
      const bKey = `seat:${localSeat}`;
      const bubble = this.bubbles.get(bKey);
      const bubbleText = bubble && bubble.until > nowMs ? bubble.text : null;
      const overlapsTopLeftStrip = pt.x < 245 && pt.y < 165;
      const overlapsTopRightCard = pt.x > w - 235 && pt.y < 146;
      const hideWatchedSeatTag =
        this.roomState.viewerRole === 'spectator' && localSeat === 0 && !bubbleText;
      labels.push({
        key: bKey,
        name: p.catConfig.name,
        isSpectator: false,
        seatIndex: s,
        x: pt.x,
        y: overlapsTopLeftStrip ? 172 : overlapsTopRightCard ? 156 : pt.y,
        visible:
          pt.visible &&
          !hideWatchedSeatTag &&
          (this.roomState.viewerRole === 'spectator' || localSeat !== 0),
        bubbleText,
        isTurn: this.roomState.currentTurnSeat === s && this.roomState.phase === 'playing',
      });
    }

    for (const [id, entry] of this.spectatorRigs.entries()) {
      if (!entry.rig.root.visible) continue;
      this._vScratch.copy(entry.rig.root.position);
      this._vScratch.y += 1.48;
      const pt = projectWorld(this._vScratch);
      const bKey = `spec:${id}`;
      const bubble = this.bubbles.get(bKey);
      const bubbleText =
        bubble && bubble.until > nowMs
          ? bubble.text
          : entry.entity.bubbleUntil && entry.entity.bubbleUntil > nowMs
            ? entry.entity.bubbleText
            : null;
      labels.push({
        key: bKey,
        name: `[观] ${entry.entity.catConfig.name}`,
        isSpectator: true,
        x: pt.x,
        y: pt.y,
        visible: pt.visible,
        bubbleText,
      });
    }

    this.callbacks.onLabelsProjected(labels);
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointerdown', this.handlePointerDown);
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
    document.removeEventListener('visibilitychange', this.handleBlur);

    this.seatRigs.forEach((r) => r && disposeCatRig(r));
    this.spectatorRigs.forEach((e) => disposeCatRig(e.rig));
    this.clearFlyingTiles();
    this.wallBodyInst.dispose();
    this.wallBackInst.dispose();
    this.tilePool.dispose();
    this.teahouse.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
