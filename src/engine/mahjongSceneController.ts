import * as THREE from 'three/webgpu';
import { TileContactShadows } from './contactShadows';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildCatRig, disposeCatRig, updateCatIdleAnimation, type CatEmotionState, type CatRig } from './catModel';
import type { SeatEmotion } from '../shared/catEmotion';
import { buildTeahouseScene, type TeahouseRefs } from './teahouseScene';
import { tileLabel } from '../shared/mahjongRules';
import { WALL_SIDES, STACK_COUNTS } from '../shared/wall';
import { renderTileFaceCanvas, TileResourcePool } from './tileTextures';
import { FightChoreographer, SEAT_FACING_Y, SEAT_POSITIONS } from './fightChoreography';
import { inspectRendererBackend, type ActiveRenderBackend } from './rendererBackend';
import { teahouseAudio } from './audio';
import { createDefaultCatConfig } from '../shared/catBreeds';
import { getSpectatorSeatPose } from '../shared/matchConfig';
import type { GraphicsQuality, HandScalePreset } from '../shared/gameSettings';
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

export interface ProjectedHandTileAnchor {
  key: string;
  code: TileCode;
  x: number;
  y: number;
  playable?: boolean;
  qishouRevealed?: boolean;
}

export interface SceneCallbacks {
  onSelectHandTile: (tileIndex: number, tileCode: TileCode, isDrawnSlot: boolean) => void;
  onCancelSelection?: () => void;
  onDiscardHandTile: (tileCode: TileCode) => void;
  onClickOpponentCat: (serverSeatIndex: number, screenX: number, screenY: number) => void;
  onClickSpectatorCat: (spectatorId: string, screenX: number, screenY: number) => void;
  onSpectatorMoveEmit: (x: number, z: number, rotY: number, jumping: boolean) => void;
  onLabelsProjected: (labels: ProjectedLabel[]) => void;
  onHandTopProjected?: (bottomPx: number | null) => void;
  onHandTilesProjected?: (anchors: ProjectedHandTileAnchor[]) => void;
  onHoverHandTile?: (handKey: string | null) => void;
}

export interface SceneRenderStats {
  backend: ActiveRenderBackend;
  fps: number;
  maxFrameMs: number;
  calls: number;
  triangles: number;
  geometries: number;
  textures: number;
  texturesSizeBytes: number;
  totalMemoryBytes: number;
  tileBounds?: { w: number; h: number; d: number };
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
  audioPan?: number;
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

const ROOM_HALF_LIMIT = 4.4;
const TABLE_KEEP_OUT = 2.92;

const HAND_SCALE_MAP: Record<HandScalePreset, number> = {
  compact: 0.96,
  standard: 1.05,
  large: 1.13,
};

export class MahjongSceneController {
  private container: HTMLElement;
  private callbacks: SceneCallbacks;
  private isSoftwareRenderer = false;
  private activeBackend: ActiveRenderBackend = 'initializing';
  private rendererReady = false;

  private renderer: THREE.WebGPURenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private teahouse: TeahouseRefs;
  private tilePool: TileResourcePool;
  private tileShadows: TileContactShadows;
  private choreographer: FightChoreographer;

  private seatRigs: (CatRig | null)[] = [null, null, null, null];
  private seatRigFingerprints: string[] = ['', '', '', ''];
  /** 服务器座位号 → 模型换算的情绪目标值（0–100），null 表示还没算过 */
  private emotionTargets: (SeatEmotion | null)[] = [null, null, null, null];
  /** 本地座位当前显示的情绪（已平滑）：fear / hesitation 0..1，mood -1..1 */
  private emotionNow: CatEmotionState[] = [0, 1, 2, 3].map(() => ({ fear: 0, hesitation: 0, mood: 0 }));
  private seatMoods: { mood: 'neutral' | 'happy' | 'sad' | 'alert'; until: number }[] = [
    { mood: 'neutral', until: 0 },
    { mood: 'neutral', until: 0 },
    { mood: 'neutral', until: 0 },
    { mood: 'neutral', until: 0 },
  ];
  private spectatorRigs = new Map<
    string,
    {
      rig: CatRig;
      fingerprint: string;
      entity: SpectatorEntity;
      homePos: THREE.Vector3;
      jumpY: number;
      jumpVy: number;
      punchTimer: number;
    }
  >();

  private tilesRoot = new THREE.Group();
  private wallBodyInst: THREE.InstancedMesh;
  private wallBackInst: THREE.InstancedMesh;
  private staticFaceInst: THREE.InstancedMesh;
  private staticFaceMat: THREE.MeshStandardNodeMaterial;
  private staticFaceUvAttr: THREE.InstancedBufferAttribute;
  private staticFaceHighlightAttr: THREE.InstancedBufferAttribute;
  private staticFaceCodes: TileCode[] = [];
  private staticFaceCount = 0;
  private highlightedStaticIndices: number[] = [];
  private wallSlots: WallSlotTransform[] = [];
  private handTileMeshes: {
    mesh: THREE.Group;
    code: TileCode;
    index: number;
    isDrawn: boolean;
    baseY: number;
    playable: boolean;
    qishouRevealed: boolean;
  }[] = [];
  private latestDrawnMeshBySeat: (THREE.Group | null)[] = [null, null, null, null];
  private latestDrawnWorldBySeat: (THREE.Vector3 | null)[] = [null, null, null, null];
  private latestDiscardMesh: THREE.Group | null = null;
  private latestDiscardWorld: THREE.Vector3 | null = null;
  private gangRevealMeshes: { mesh: THREE.Group; worldPos: THREE.Vector3; code: TileCode }[] = [];
  private drawnSlotBar: THREE.Mesh;
  private selectedTileBar: THREE.Mesh;
  private lastDiscardRing: THREE.Mesh;
  private lastDiscardArrow: THREE.Mesh;
  private flyingTiles: FlyingTileAnim[] = [];

  private titleOverview = false;
  private titleCat?: CatConfig;
  private backgroundCovered = false;
  private mode: 'title' | 'game' = 'title';
  private cameraPreset: CameraPreset = 'classic';
  private tileBackStyle: TileBackStyle = 'jade';
  private handScalePreset: HandScalePreset = 'standard';
  private qualityPreset: GraphicsQuality = 'high';
  private sameTileHighlightEnabled = true;
  private animationsEnabled = true;

  private roomState: RoomStateSnapshot | null = null;
  private myUserId: string | null = null;
  private selectedHandKey: string | null = null;
  private hoveredHandKey: string | null = null;
  private lastNotifiedHoverKey: string | null = null;
  private lastAnimIdSeen = -1;
  private lastDiceAnimId = -1;
  private lastDiscardId = -1;
  private lastDiscardAt = 0;
  private boardKey = '';
  private hoverTargets: THREE.Object3D[] = [];
  private publicFaces: THREE.Mesh[] = [];
  private highlightedFaces: THREE.Mesh[] = [];
  private hoverTip: HTMLDivElement;
  private hoverCanvas: HTMLCanvasElement;
  private hoverCaption: HTMLDivElement;
  private hoverFrame = 0;
  private highlighted: TileCode | null = null;
  private bubbles = new Map<string, SpeechBubbleState>();
  private drawAnimTimers: [number, number, number, number] = [0, 0, 0, 0];
  private discardAnimTimers: [number, number, number, number] = [0, 0, 0, 0];
  private meldAnimTimers: [number, number, number, number] = [0, 0, 0, 0];
  private diceRitualTimers: [number, number, number, number] = [0, 0, 0, 0];
  private isPortrait = false;
  private lastHandActionBottom: number | null = null;
  private lastHandAnchorsKey = '';
  private tingMarkerActive = false;
  private activePointers = new Set<number>();
  private pointerDownInfo: { id: number; x: number; y: number } | null = null;

  // Spectator & per-frame scratch caches (zero per-frame Map/Vector3 allocations)
  private _specHomes = new Map<string, THREE.Vector3>();
  private _specSlotCounters = new Map<number, number>();
  private _specRigMap = new Map<string, CatRig>();

  // Spectator state
  private keysHeld = new Set<string>();
  private virtualStick = { x: 0, y: 0 };
  private localSpecPos = new THREE.Vector3(2.95, 0, 2.85);
  private localSpecRotY = -Math.PI * 0.75;
  private localSpecJumpY = 0;
  private localSpecJumpVy = 0;
  private localSpecPunchTimer = 0;

  // Reusable scratch objects
  private _camPosTarget = new THREE.Vector3(0, 3.85, 3.95);
  private _camLookTarget = new THREE.Vector3(0, 1.05, 0.05);
  private _currentLook = new THREE.Vector3(0, 1.05, 0.05);
  private _raycaster = new THREE.Raycaster();
  private _ndc = new THREE.Vector2();
  private _proj = new THREE.Vector3();
  private _vScratch = new THREE.Vector3();

  private disposed = false;
  private lastFrameTime = performance.now();
  private lastRenderTime = 0;
  private elapsed = 0;
  private perfWindowStart = performance.now();
  private perfFrameCount = 0;
  private perfWindowMaxMs = 0;
  private currentFps = 0;
  private currentMaxFrameMs = 0;
  private lastDrawCalls = 0;
  private lastTriangles = 0;
  private lastLabelEmit = 0;
  private labelKey = '';
  private environmentTarget: THREE.CubeRenderTarget | null = null;
  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, callbacks: SceneCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.renderer = new THREE.WebGPURenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.94;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    // Three.js r186+ 已移除 PCFSoftShadowMap，统一使用 PCFShadowMap 消除控制台告警
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.onDeviceLost = (info) => {
      if (!this.disposed) {
        console.warn('[MahjongSceneController] GPU device lost:', info);
      }
    };

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.renderer.setSize(width, height);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    // 悬停牌河/副露小牌时的高清真实麻将牌悬浮预览（复用同一 1024×1344 源图）
    this.hoverTip = document.createElement('div');
    this.hoverTip.className =
      'pointer-events-none fixed z-40 hidden flex-col items-center gap-1 rounded-lg border border-[#d6b267]/70 bg-[#1a1009]/95 p-2 shadow-2xl';
    this.hoverCanvas = document.createElement('canvas');
    this.hoverCanvas.width = 160;
    this.hoverCanvas.height = 210;
    this.hoverCanvas.className = 'w-[68px] h-[89px] rounded shadow-md border border-[#cfc1a4]/60';
    this.hoverCaption = document.createElement('div');
    this.hoverCaption.className = 'text-xs font-bold tracking-wider text-[#f7e7c5]';
    this.hoverTip.appendChild(this.hoverCanvas);
    this.hoverTip.appendChild(this.hoverCaption);
    container.appendChild(this.hoverTip);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1a120c);
    this.scene.fog = new THREE.FogExp2(0x68432c, 0.033);

    this.camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 60);
    this.handleResize();
    this.camera.position.set(0, 4.0, 4.3);
    this.camera.lookAt(0, 1.0, 0);

    // 初始化阶段先使用保守各向异性过滤，待 WebGPURenderer.init() 完成后更新为硬件真实上限
    const initialAniso = 4;
    this.teahouse = buildTeahouseScene(this.scene, initialAniso);
    this.tilePool = new TileResourcePool(initialAniso);

    this.choreographer = new FightChoreographer(this.scene);

    this.scene.add(this.tilesRoot);

    const MAX_STATIC_TILES = 144;
    this.wallBodyInst = new THREE.InstancedMesh(
      this.tilePool.bodyGeometry,
      this.tilePool.bodyMaterial,
      MAX_STATIC_TILES,
    );
    this.wallBackInst = new THREE.InstancedMesh(
      this.tilePool.backCapGeometry,
      this.tilePool.backMaterials[this.tileBackStyle],
      MAX_STATIC_TILES,
    );
    this.wallBodyInst.frustumCulled = false;
    this.wallBackInst.frustumCulled = false;
    this.wallBodyInst.castShadow = true;
    this.wallBodyInst.receiveShadow = true;
    this.wallBackInst.receiveShadow = true;
    this.wallBodyInst.updateMatrix();
    this.wallBodyInst.matrixAutoUpdate = false;
    this.wallBackInst.updateMatrix();
    this.wallBackInst.matrixAutoUpdate = false;

    // 静态桌面牌面（牌河 + 副露 + 对家亮牌）通过 TSL 节点材质合并为 1 个 InstancedMesh（1 Draw Call）
    this.staticFaceUvAttr = new THREE.InstancedBufferAttribute(
      new Float32Array(MAX_STATIC_TILES * 4),
      4,
    );
    this.staticFaceUvAttr.setUsage(THREE.DynamicDrawUsage);
    this.staticFaceHighlightAttr = new THREE.InstancedBufferAttribute(
      new Float32Array(MAX_STATIC_TILES),
      1,
    );
    this.staticFaceHighlightAttr.setUsage(THREE.DynamicDrawUsage);
    this.staticFaceMat = this.tilePool.createInstancedFaceMaterial(
      this.staticFaceUvAttr,
      this.staticFaceHighlightAttr,
    );
    this.staticFaceInst = new THREE.InstancedMesh(
      this.tilePool.facePlateGeometry,
      this.staticFaceMat,
      MAX_STATIC_TILES,
    );
    this.staticFaceInst.frustumCulled = false;
    this.staticFaceInst.count = 0;
    this.staticFaceInst.visible = false;
    this.staticFaceInst.updateMatrix();
    this.staticFaceInst.matrixAutoUpdate = false;

    this.scene.add(this.wallBodyInst, this.wallBackInst, this.staticFaceInst);
    this.tileShadows = new TileContactShadows(this.tilePool, this.teahouse.tableTopY, MAX_STATIC_TILES);
    this.scene.add(this.tileShadows.mesh);
    this.initWallSlotTransforms();
    this.updateWallInstances();

    // 摸牌位轻柔底线指示
    const slotBarGeo = new THREE.PlaneGeometry(0.165, 0.026);
    const slotBarMat = new THREE.MeshBasicMaterial({
      color: 0xe6c36c,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
    });
    this.drawnSlotBar = new THREE.Mesh(slotBarGeo, slotBarMat);
    this.drawnSlotBar.rotation.x = -Math.PI / 2;
    this.drawnSlotBar.position.set(0.95, this.teahouse.tableTopY + 0.004, 1.072);
    this.drawnSlotBar.visible = false;
    this.scene.add(this.drawnSlotBar);

    // 选中手牌柔和高亮底辉
    const selBarGeo = new THREE.PlaneGeometry(0.168, 0.115);
    const selBarMat = new THREE.MeshBasicMaterial({
      color: 0xf0c966,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    this.selectedTileBar = new THREE.Mesh(selBarGeo, selBarMat);
    this.selectedTileBar.rotation.x = -Math.PI / 2;
    this.selectedTileBar.visible = false;
    this.scene.add(this.selectedTileBar);

    // 最新打出牌的克制外圈光环 + 悬空小巧动态金箭头（不遮挡核心牌面图案）
    const ringGeo = new THREE.RingGeometry(0.068, 0.088, 28);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xf2c656,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    this.lastDiscardRing = new THREE.Mesh(ringGeo, ringMat);
    this.lastDiscardRing.rotation.x = -Math.PI / 2;
    this.lastDiscardRing.visible = false;
    this.scene.add(this.lastDiscardRing);

    const arrowGeo = new THREE.ConeGeometry(0.028, 0.064, 4);
    arrowGeo.rotateX(Math.PI);
    const arrowMat = new THREE.MeshStandardMaterial({
      color: 0xf6cf6a,
      emissive: 0xd99b2a,
      emissiveIntensity: 0.55,
      roughness: 0.3,
      metalness: 0.4,
    });
    this.lastDiscardArrow = new THREE.Mesh(arrowGeo, arrowMat);
    this.lastDiscardArrow.visible = false;
    this.scene.add(this.lastDiscardArrow);

    this.setupTitleDisplayCats();

    this.renderer.domElement.addEventListener('pointermove', this.handleHover);
    this.renderer.domElement.addEventListener('pointerleave', this.clearHover);
    this.renderer.domElement.addEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.addEventListener('pointerup', this.handlePointerUp);
    this.renderer.domElement.addEventListener('pointercancel', this.handlePointerCancel);
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
    window.addEventListener('resize', this.onWindowResize);
    document.addEventListener('fullscreenchange', this.onWindowResize);
    document.addEventListener('visibilitychange', this.handleBlur);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.container);

    void this.initRendererAsync();
  }

  private async initRendererAsync(): Promise<void> {
    try {
      await this.renderer.init();
      if (this.disposed) return;

      const backendInfo = inspectRendererBackend(this.renderer);
      this.activeBackend = backendInfo.backend;
      this.isSoftwareRenderer = backendInfo.isSoftware;

      const maxAniso = this.renderer.getMaxAnisotropy();
      this.teahouse.setMaxAnisotropy(maxAniso);
      this.tilePool.setMaxAnisotropy(maxAniso);

      const pmrem = new THREE.PMREMGenerator(this.renderer);
      const environment = new RoomEnvironment();
      this.environmentTarget = pmrem.fromScene(environment, 0.06);
      this.scene.environment = this.environmentTarget.texture;
      this.scene.environmentIntensity = 0.205;
      environment.dispose();
      pmrem.dispose();
      this.teahouse.markBundleNeedsUpdate();

      this.applyQualitySettings();

      // 首帧前异步预编译当前场景、标准牌面及 TSL 实例化牌面管线，消除开局首次亮牌卡顿
      await this.renderer.compileAsync(this.scene, this.camera);
      if (this.disposed) return;

      const warmupTile = this.tilePool.createTileMesh(0, this.tileBackStyle);
      warmupTile.updateMatrixWorld(true);
      await this.renderer.compileAsync(warmupTile, this.camera, this.scene);
      if (this.disposed) return;

      const prevFaceVisible = this.staticFaceInst.visible;
      const prevFaceCount = this.staticFaceInst.count;
      if (prevFaceCount === 0) {
        const uv0 = this.tilePool.getAtlasUvRect(0);
        this.staticFaceUvAttr.setXYZW(0, uv0[0], uv0[1], uv0[2], uv0[3]);
        this.staticFaceHighlightAttr.setX(0, 0);
        this.staticFaceUvAttr.needsUpdate = true;
        this.staticFaceHighlightAttr.needsUpdate = true;
        this.staticFaceInst.count = 1;
        this.staticFaceInst.visible = true;
      }
      await this.renderer.compileAsync(this.staticFaceInst, this.camera, this.scene);
      if (prevFaceCount === 0) {
        this.staticFaceInst.count = this.staticFaceCount;
        this.staticFaceInst.visible = prevFaceVisible || this.staticFaceCount > 0;
      }
      if (this.disposed) return;

      this.rendererReady = true;
      this.lastFrameTime = performance.now();
      await this.renderer.setAnimationLoop(this.onAnimationFrame);
    } catch (err) {
      if (!this.disposed) {
        console.error('[MahjongSceneController] WebGPURenderer init failed:', err);
      }
    }
  }

  /** 大厅展示四位招牌猫咪：缅因、狸花加白、暹罗金丝镜、黑礼服米白装 */
  private setupTitleDisplayCats(): void {
    const demoBreeds: CatConfig[] = [
      createDefaultCatConfig('maine_coon', '缅因大掌柜'),
      createDefaultCatConfig('ragdoll', '花花掌柜'),
      this.titleCat ?? createDefaultCatConfig('siamese', '暹罗墨墨'),
      createDefaultCatConfig('american_shorthair', '黑猫警长'),
    ];
    for (let i = 0; i < 4; i++) {
      this.ensureSeatRig(i, demoBreeds[i]);
    }
  }

  private configFingerprint(c: CatConfig): string {
    const last = c.paintStrokes.length > 0 ? c.paintStrokes[c.paintStrokes.length - 1] : null;
    const strokeSig = last ? `${c.paintStrokes.length}:${last.part}:${last.x}:${last.y}:${last.color}:${last.radius}` : '0';
    return `${c.breed}|${c.pattern}|${c.blush}|${c.isWhiteMold}|${JSON.stringify(c.colors)}|${strokeSig}`;
  }

  private ensureSeatRig(localSeat: number, config: CatConfig): CatRig {
    const fp = this.configFingerprint(config);
    if (this.seatRigs[localSeat] && this.seatRigFingerprints[localSeat] === fp) {
      this.seatRigs[localSeat]!.setAvatar(config.avatar);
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

  private initWallSlotTransforms(viewerSeat = 0): void {
    this.wallSlots = [];
    const yBase = this.teahouse.tableTopY;
    const wallScale = 0.64;
    const wallColStep = 0.0895;
    const wallZ = 0.72;
    const tier0Y = yBase + (this.tilePool.tileD * wallScale) / 2 + 0.002;
    const tierStepY = this.tilePool.tileD * wallScale + 0.004;

    const dummy = new THREE.Object3D();
    const scaleVec = new THREE.Vector3(wallScale, wallScale, wallScale);
    const rotEuler = new THREE.Euler();
    const quat = new THREE.Quaternion();

    for (const side of WALL_SIDES) {
      const sideRotY = (side - viewerSeat) * (Math.PI / 2);
      const cols = STACK_COUNTS[side];
      for (let col = 0; col < cols; col++) {
        for (const tier of [1, 0]) {
          const localX = ((cols - 1) / 2 - col) * wallColStep;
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

  private updateWallInstances(slots?: number[]): void {
    const visibleCount = slots?.length ?? this.wallSlots.length;
    for (let instanceIdx = 0; instanceIdx < visibleCount; instanceIdx++) {
      const m = this.wallSlots[slots?.[instanceIdx] ?? instanceIdx].matrix;
      this.wallBodyInst.setMatrixAt(instanceIdx, m);
      this.wallBackInst.setMatrixAt(instanceIdx, m);
    }
    this.wallBodyInst.count = visibleCount;
    this.wallBackInst.count = visibleCount;
    this.wallBodyInst.visible = visibleCount > 0;
    this.wallBackInst.visible = visibleCount > 0;
    this.wallBodyInst.instanceMatrix.needsUpdate = true;
    this.wallBackInst.instanceMatrix.needsUpdate = true;
    this.tileShadows.setWall(this.wallBodyInst);
  }

  rollGangDice(
    dice: [number, number],
    serverSeat?: number,
    celebratory = false,
    animId?: number,
  ): void {
    if (animId !== undefined) {
      if (this.lastDiceAnimId === animId) return;
      this.lastDiceAnimId = animId;
    }
    const viewerSeat = this.roomState?.viewerSeat ?? 0;
    const localSeat =
      serverSeat !== undefined ? (serverSeat - viewerSeat + 4) % 4 : 0;
    const pan = localSeat === 1 ? 0.55 : localSeat === 3 ? -0.55 : 0;
    teahouseAudio.playDiceRitual(pan);
    this.diceRitualTimers[localSeat] = 1.85;
    this.seatMoods[localSeat] = { mood: 'happy', until: performance.now() + 3200 };
    this.teahouse.triggerDiceRoll(dice[0], dice[1], 0.52);
    if (celebratory && this.animationsEnabled) {
      const rig = this.seatRigs[localSeat];
      if (rig) {
        this.choreographer.startTaunt(`seat:${localSeat}`, 'cheer_confetti', rig.root.position);
      }
    }
  }

  setTitleCat(config?: CatConfig): void {
    // 保留无贴纸时的原大厅阵容，上传后在远端正面座位展示自己的猫。
    this.titleCat = config?.avatar ? config : undefined;
    if (this.mode === 'title') this.setupTitleDisplayCats();
  }

  setBackgroundCovered(covered: boolean): void {
    this.backgroundCovered = covered;
  }

  setTitleOverview(collapsed: boolean): void {
    this.titleOverview = collapsed;
  }

  setMode(mode: 'title' | 'game'): void {
    this.titleOverview = false;
    this.mode = mode;
    if (mode === 'title') {
      this.roomState = null;
      this.clearBoardTiles();
      this.updateWallInstances();
      this.boardKey = '';
      this.lastAnimIdSeen = this.lastDiscardId = this.lastDiceAnimId = -1;
      this.diceRitualTimers = [0, 0, 0, 0];
      this.drawnSlotBar.visible = false;
      this.selectedTileBar.visible = false;
      this.lastDiscardRing.visible = false;
      this.lastDiscardArrow.visible = false;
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
      this.updateWallInstances(this.roomState.phase === 'lobby' ? undefined : this.roomState.wallSlots);
      this.rebuildBoardTiles();
    }
  }

  setHandScale(preset: HandScalePreset): void {
    if (this.handScalePreset === preset) return;
    this.handScalePreset = preset;
    if (this.roomState && this.roomState.phase !== 'lobby') {
      this.updateWallInstances(this.roomState.wallSlots);
      this.rebuildBoardTiles();
    }
  }

  setQuality(quality: GraphicsQuality): void {
    if (this.qualityPreset === quality) return;
    this.qualityPreset = quality;
    this.applyQualitySettings();
  }

  private applyQualitySettings(): void {
    const quality = this.qualityPreset;
    const maxDpr = this.isSoftwareRenderer ? 1 : quality === 'low' ? 1 : quality === 'medium' ? 1.5 : 2;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
    const shadows = !this.isSoftwareRenderer && quality !== 'low';
    this.renderer.shadowMap.enabled = shadows;
    this.wallBodyInst.castShadow = shadows;
    this.teahouse.setShadowsEnabled(shadows);
  }

  setSameTileHighlight(enabled: boolean): void {
    this.sameTileHighlightEnabled = enabled;
    if (!enabled) this.clearHover();
  }

  setAnimationsEnabled(enabled: boolean): void {
    this.animationsEnabled = enabled;
    if (!enabled) this.clearFlyingTiles();
  }

  setSelectedHandKey(key: string | null): void {
    if (this.selectedHandKey === key) return;
    this.selectedHandKey = key;
    this.lastLabelEmit = 0;
  }

  setTingMarkersVisible(active: boolean): void {
    if (this.tingMarkerActive === active) return;
    this.tingMarkerActive = active;
    this.lastLabelEmit = 0;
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

  getRenderStats(): SceneRenderStats {
    const mem = this.renderer.info.memory;
    return {
      backend: this.activeBackend,
      fps: this.currentFps,
      maxFrameMs: Number(this.currentMaxFrameMs.toFixed(1)),
      calls: this.lastDrawCalls,
      triangles: this.lastTriangles,
      geometries: mem.geometries,
      textures: mem.textures,
      texturesSizeBytes: mem.texturesSize ?? 0,
      totalMemoryBytes: mem.total ?? 0,
      tileBounds: this.tilePool.actualBounds,
    };
  }

  syncRoomState(
    state: RoomStateSnapshot,
    myUserId: string | null,
    options?: { silent?: boolean },
  ): void {
    const isSilent = Boolean(options?.silent);
    if (this.roomState?.viewerSeat !== state.viewerSeat) this.initWallSlotTransforms(state.viewerSeat);
    this.roomState = state;
    this.myUserId = myUserId;
    this.mode = 'game';
    this.emotionTargets = [0, 1, 2, 3].map((s) => state.players[s]?.emotion ?? null);

    const baseSeat = state.viewerSeat;
    const toLocal = (serverSeat: number) => (serverSeat - baseSeat + 4) % 4;

    for (let s = 0; s < 4; s++) {
      const p = state.players[s];
      const localSeat = toLocal(s);
      const rig = this.ensureSeatRig(localSeat, p.catConfig);
      rig.hitProxy.userData.serverSeat = s;
      rig.hitProxy.userData.localSeat = localSeat;
    }

    this.teahouse.updateCenterDial(
      state.roundNumber,
      state.wallRemaining,
      toLocal(state.currentTurnSeat),
      state.settings.kamoMode,
      baseSeat,
    );
    this.teahouse.setDiceValues(state.dice[0], state.dice[1]);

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

    const myLockKey =
      state.viewerRole === 'player'
        ? `${state.players[baseSeat]?.isKaiShaiLocked ? 1 : 0}_${state.players[baseSeat]?.mustDiscardDrawnTile ? 1 : 0}`
        : '0_0';
    const revealKey = state.players
      .map((p) => `${(p.gangRevealTiles ?? []).join(',')}~${(p.qishouRevealTiles ?? []).join(',')}`)
      .join('|');
    const handKey = state.players.map((p) => `${p.handCount}:${p.melds.length}:${p.discards.length}`).join(';');
    const boardKey = [
      state.roomCode,
      state.phase,
      state.viewerRole,
      baseSeat,
      state.lastDiscard?.id ?? 0,
      state.lastAnim?.id ?? 0,
      myLockKey,
      revealKey,
      handKey,
    ].join('/');
    if (boardKey !== this.boardKey) {
      this.boardKey = boardKey;
      this.updateWallInstances(state.phase === 'lobby' ? undefined : state.wallSlots);
      this.rebuildBoardTiles();
    }

    if (state.phase !== 'playing' || !state.lastDiscard) {
      this.lastDiscardRing.visible = false;
      this.lastDiscardArrow.visible = false;
      this.latestDiscardMesh = null;
      if (!state.lastDiscard) this.latestDiscardWorld = null;
    }

    const seatPan = (localSeat: number) => (localSeat === 1 ? 0.58 : localSeat === 3 ? -0.58 : 0);

    if (isSilent) {
      // 重连或切回前台校时快照：同步序号并清飞牌，绝不重播历史出牌/摸牌/骰子/胡牌动画
      this.clearFlyingTiles();
      this.lastDiscardId = state.lastDiscard?.id ?? -1;
      this.lastAnimIdSeen = state.lastAnim?.id ?? -1;
      return;
    }

    if (state.lastDiscard && state.lastDiscard.id !== this.lastDiscardId) {
      this.lastDiscardId = state.lastDiscard.id;
      this.lastDiscardAt = performance.now();
      const local = toLocal(state.lastDiscard.seat);
      const pan = seatPan(local);
      this.discardAnimTimers[local] = 0.76;
      if (this.animationsEnabled) {
        this.spawnParabolicDiscard(local, state.lastDiscard.tile, pan);
      } else {
        teahouseAudio.playTileClack(pan);
      }
    }

    const now = performance.now();
    if (state.lastAnim && state.lastAnim.id !== this.lastAnimIdSeen) {
      this.lastAnimIdSeen = state.lastAnim.id;
      const localSeat = toLocal(state.lastAnim.seat);
      const pan = seatPan(localSeat);
      if (state.lastAnim.type === 'draw') {
        teahouseAudio.playTileSlide(pan);
        this.drawAnimTimers[localSeat] = 0.72;
        const slot = state.lastAnim.wallSlots?.[0];
        if (slot !== undefined && this.animationsEnabled) {
          this.spawnParabolicDraw(localSeat, state.lastAnim.tile ?? null, slot);
        }
      } else if (state.lastAnim.type === 'chi') {
        teahouseAudio.playActionCall('chi', pan);
        this.meldAnimTimers[localSeat] = 0.92;
        this.seatMoods[localSeat] = { mood: 'happy', until: now + 2200 };
      } else if (state.lastAnim.type === 'peng') {
        teahouseAudio.playActionCall('peng', pan);
        this.meldAnimTimers[localSeat] = 0.92;
        this.seatMoods[localSeat] = { mood: 'happy', until: now + 2200 };
        if (state.lastAnim.fromSeat !== undefined) {
          const victim = toLocal(state.lastAnim.fromSeat);
          this.seatMoods[victim] = { mood: 'alert', until: now + 2200 };
        }
      } else if (state.lastAnim.type === 'gang') {
        teahouseAudio.playActionCall('gang', pan);
        if (state.lastAnim.dice) {
          this.rollGangDice(state.lastAnim.dice, state.lastAnim.seat, false, state.lastAnim.id);
        } else {
          this.drawAnimTimers[localSeat] = 0.82;
        }
        this.seatMoods[localSeat] = { mood: 'happy', until: now + 2600 };
        const slots = state.lastAnim.wallSlots ?? [];
        if (this.animationsEnabled) {
          if (state.lastAnim.dice) this.spawnGangTailDraws(slots);
          else if (slots.length) {
            this.spawnParabolicDraw(localSeat, state.players[state.lastAnim.seat].drawnTile, slots[0]);
          }
        }
      } else if (state.lastAnim.type === 'qishou') {
        teahouseAudio.playActionCall('qishou', pan);
        if (state.lastAnim.dice) {
          this.rollGangDice(state.lastAnim.dice, state.lastAnim.seat, true, state.lastAnim.id);
        } else {
          this.seatMoods[localSeat] = { mood: 'happy', until: now + 3600 };
          const rig = this.seatRigs[localSeat];
          if (rig && this.animationsEnabled) {
            this.choreographer.startTaunt(`seat:${localSeat}`, 'win_spin', rig.root.position);
          }
        }
      } else if (state.lastAnim.type === 'hu') {
        teahouseAudio.playActionCall('hu', pan);
        this.seatMoods[localSeat] = { mood: 'happy', until: now + 4500 };
        if (state.lastAnim.fromSeat !== undefined) {
          const loserLocal = toLocal(state.lastAnim.fromSeat);
          this.seatMoods[loserLocal] = { mood: 'sad', until: now + 4500 };
        }
        const rig = this.seatRigs[localSeat];
        if (rig && this.animationsEnabled) {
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
      } else {
        existing.rig.setAvatar(sp.catConfig.avatar);
        existing.rig.config = sp.catConfig;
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
        homePos: new THREE.Vector3(initialPose.x, initialPose.y, initialPose.z),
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
        event.blameSeat !== undefined ? toLocal(event.blameSeat) : null,
      );
    } else {
      this.choreographer.resolveFight(event);
    }
  }

  /** 服务器每巡推送的四个座位情绪（下标为服务器座位号） */
  setSeatEmotions(emotions: (SeatEmotion | null)[]): void {
    for (let s = 0; s < 4; s++) this.emotionTargets[s] = emotions[s] ?? null;
  }

  /** 情绪向目标值平滑过渡（约 0.6 秒），只在对局中生效，其余时候回到平静 */
  private updateSeatEmotions(dt: number): void {
    const state = this.roomState;
    const active = this.mode === 'game' && state?.phase === 'playing';
    const k = 1 - Math.exp(-dt * 5);
    for (let i = 0; i < 4; i++) {
      const target = active ? this.emotionTargets[(i + state!.viewerSeat) % 4] : null;
      const now = this.emotionNow[i];
      now.fear += ((target ? target.fear / 100 : 0) - now.fear) * k;
      now.hesitation += ((target ? target.hesitation / 100 : 0) - now.hesitation) * k;
      now.mood += ((target ? (target.mood - 50) / 50 : 0) - now.mood) * k;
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
      this.bubbles.set(actorKey, { text: event.bubbleText, until: performance.now() + 3600 });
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
      this.bubbles.set(`seat:${localSeat}`, { text: '莫搞咯，我在听牌！', until: performance.now() + 2600 });
      this.choreographer.startTaunt(`seat:${localSeat}`, 'scorn_paws');
    }
  }

  // ==================== 3D 麻将手牌、副露与牌河排版 ====================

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
    this.tileShadows.setTiles(this.tilesRoot);
    this.clearHover();
    this.hoverTargets = [];
    this.publicFaces = [];
    this.handTileMeshes = [];
    this.staticFaceCodes.length = 0;
    this.staticFaceCount = 0;
    this.highlightedStaticIndices.length = 0;
    this.staticFaceInst.count = 0;
    this.staticFaceInst.visible = false;
    this.latestDrawnMeshBySeat = [null, null, null, null];
    this.latestDrawnWorldBySeat = [null, null, null, null];
    this.latestDiscardMesh = null;
    this.latestDiscardWorld = null;
    this.gangRevealMeshes = [];
  }

  private getTargetHandTiltX(): number {
    switch (this.cameraPreset) {
      case 'topdown':
        return -1.16;
      case 'panoramic':
        return -0.56;
      case 'closeup':
        return -0.5;
      default:
        return -0.54;
    }
  }

  private rebuildBoardTiles(): void {
    this.clearBoardTiles();
    const state = this.roomState;
    if (!state || state.phase === 'lobby') {
      this.drawnSlotBar.visible = false;
      this.selectedTileBar.visible = false;
      this.lastDiscardRing.visible = false;
      this.lastDiscardArrow.visible = false;
      return;
    }

    const yBase = this.teahouse.tableTopY;
    const baseSeat = state.viewerSeat;

    this.lastDiscardRing.visible = false;
    this.lastDiscardArrow.visible = false;

    const frontScale = HAND_SCALE_MAP[this.handScalePreset] ?? 1.15;
    const targetTilt = this.getTargetHandTiltX();

    for (let s = 0; s < 4; s++) {
      const p = state.players[s];
      const localSeat = (s - baseSeat + 4) % 4;

      const seatFrame = new THREE.Group();
      seatFrame.rotation.y = localSeat * (Math.PI / 2);
      this.tilesRoot.add(seatFrame);

      const isRevealed = p.hand !== null;
      const regularCount = isRevealed
        ? p.hand!.length
        : Math.max(0, p.handCount - (p.hasDrawnTile ? 1 : 0));
      const isFrontRevealed = localSeat === 0 && isRevealed;
      const isSelfFront = isFrontRevealed && state.viewerRole === 'player';

      const oppScale = 0.84;
      const totalFrontCount = regularCount + (p.hasDrawnTile ? 1 : 0);
      const useTwoTierPortrait = isFrontRevealed && this.isPortrait && totalFrontCount > 8;
      const activeFrontScale = useTwoTierPortrait ? Math.min(frontScale, 0.92) : frontScale;
      const stepX = isFrontRevealed ? this.tilePool.tileW * activeFrontScale * 1.015 : 0.112;
      const drawnGap = isFrontRevealed ? stepX * 0.42 : 0.056;
      const handZ = isFrontRevealed ? 0.996 : 0.995;
      const standY = isFrontRevealed
        ? yBase + this.tilePool.tileH * activeFrontScale * 0.58
        : yBase + (this.tilePool.tileH * oppScale) / 2 + 0.002;

      // 窄竖屏（如 390×844）当手牌超过 8 张时自动采用双排错层排版，14 张牌放大清晰且 100% 不裁切；桌面横屏严格保持单排构图
      const backRowCount = useTwoTierPortrait ? Math.min(7, regularCount) : 0;
      const frontRegCount = regularCount - backRowCount;
      const frontRowTotalWidth =
        Math.max(0, frontRegCount - 1) * stepX +
        (p.hasDrawnTile ? (frontRegCount > 0 ? drawnGap + stepX : 0) : 0);
      const frontStartX = isFrontRevealed
        ? !useTwoTierPortrait && p.melds.length > 0
          ? Math.max(-0.99, -frontRowTotalWidth / 2 - p.melds.length * 0.065)
          : -frontRowTotalWidth / 2
        : p.melds.length > 0
          ? -0.78
          : -frontRowTotalWidth / 2;
      const backRowSpan = Math.max(0, backRowCount - 1) * stepX;
      const backStartX = -backRowSpan / 2;
      const backRowY = yBase + this.tilePool.tileH * activeFrontScale * 1.32;
      const backRowZ = 0.89;
      const frontRowZ = useTwoTierPortrait ? 1.06 : handZ;

      if (localSeat === 0) {
        this.drawnSlotBar.visible = isSelfFront && p.hasDrawnTile && state.phase === 'playing';
        const drawnSlotX = frontStartX + frontRegCount * stepX + (frontRegCount > 0 ? drawnGap : 0);
        this.drawnSlotBar.position.set(drawnSlotX, yBase + 0.005, useTwoTierPortrait ? 1.125 : 1.072);
      }

      const oldHandLocked = isSelfFront && (p.isKaiShaiLocked || p.mustDiscardDrawnTile);
      const qishouRevealList = p.qishouRevealTiles ?? [];
      const qishouRevealCounts = new Array<number>(27).fill(0);
      for (const rc of qishouRevealList) {
        if (rc >= 0 && rc < 27) qishouRevealCounts[rc] += 1;
      }
      const oppRevealCount = !isRevealed
        ? Math.min(qishouRevealList.length, regularCount + (p.hasDrawnTile ? 1 : 0))
        : 0;
      const oppRevealRegularCount = Math.min(oppRevealCount, regularCount);
      const oppFlatY = yBase + (this.tilePool.tileD * oppScale) / 2 + 0.002;
      const revealForwardShift = 0.055;

      for (let i = 0; i < regularCount; i++) {
        const isOppQishouSlot = !isRevealed && i < oppRevealRegularCount;
        const code = isRevealed ? p.hand![i] : isOppQishouSlot ? qishouRevealList[i] : null;
        let isQishouMarked = isOppQishouSlot;
        if (isRevealed && code !== null && qishouRevealCounts[code] > 0) {
          qishouRevealCounts[code] -= 1;
          isQishouMarked = true;
        }
        const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
        const inBackRow = useTwoTierPortrait && i < backRowCount;
        const tx = inBackRow ? backStartX + i * stepX : frontStartX + (i - backRowCount) * stepX;
        const ty = inBackRow ? backRowY : standY;
        const baseTz = inBackRow ? backRowZ : frontRowZ;
        const tz =
          isSelfFront && isQishouMarked
            ? baseTz - 0.018
            : !isFrontRevealed && isQishouMarked
              ? baseTz - revealForwardShift
              : baseTz;
        mesh.position.set(tx, ty, tz);

        if (isFrontRevealed) {
          mesh.scale.setScalar(activeFrontScale);
          mesh.rotation.x = targetTilt;
          if (isSelfFront && code !== null) {
            if (oldHandLocked) {
              const face = mesh.getObjectByName('tile_face') as THREE.Mesh | undefined;
              if (face) face.material = this.tilePool.getDisabledFaceMaterial(code);
            }
            mesh.userData = { handKey: `h:${i}`, tileCode: code, isDrawn: false, index: i };
            this.trackFace(mesh, code, true);
            this.handTileMeshes.push({
              mesh,
              code,
              index: i,
              isDrawn: false,
              baseY: ty,
              playable: !oldHandLocked,
              qishouRevealed: isQishouMarked,
            });
          }
        } else if (isRevealed || isOppQishouSlot) {
          mesh.scale.setScalar(oppScale);
          mesh.position.y = oppFlatY;
          mesh.rotation.x = -Math.PI / 2;
          if (code !== null) this.trackFace(mesh, code, false);
        } else {
          mesh.scale.setScalar(oppScale);
          mesh.rotation.y = 0;
        }
        seatFrame.add(mesh);
      }

      // 新摸到的牌独立摆放在最右侧并保留清晰自然间隔
      if (p.hasDrawnTile) {
        const isOppQishouDrawn = !isRevealed && oppRevealCount > regularCount;
        const code = isRevealed
          ? p.drawnTile
          : isOppQishouDrawn
            ? qishouRevealList[regularCount]
            : null;
        let isDrawnQishouMarked = isOppQishouDrawn;
        if (isRevealed && code !== null && qishouRevealCounts[code] > 0) {
          qishouRevealCounts[code] -= 1;
          isDrawnQishouMarked = true;
        }
        const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
        const dx = frontStartX + frontRegCount * stepX + (frontRegCount > 0 ? drawnGap : 0);
        const dz =
          isSelfFront && isDrawnQishouMarked
            ? frontRowZ - 0.018
            : !isFrontRevealed && isDrawnQishouMarked
              ? frontRowZ - revealForwardShift
              : frontRowZ;
        mesh.position.set(dx, standY, dz);

        if (isFrontRevealed && code !== null) {
          mesh.scale.setScalar(activeFrontScale);
          mesh.rotation.x = targetTilt;
          if (isSelfFront) {
            mesh.userData = { handKey: 'drawn', tileCode: code, isDrawn: true, index: regularCount };
            this.trackFace(mesh, code, true);
            this.handTileMeshes.push({
              mesh,
              code,
              index: regularCount,
              isDrawn: true,
              baseY: standY,
              playable: true,
              qishouRevealed: isDrawnQishouMarked,
            });
          }
        } else if ((isRevealed || isOppQishouDrawn) && code !== null) {
          mesh.scale.setScalar(oppScale);
          mesh.position.y = oppFlatY;
          mesh.rotation.x = -Math.PI / 2;
          this.trackFace(mesh, code, false);
        } else {
          mesh.scale.setScalar(oppScale);
          mesh.rotation.y = 0;
        }
        seatFrame.add(mesh);

        seatFrame.updateMatrixWorld(true);
        this.latestDrawnMeshBySeat[localSeat] = mesh;
        this.latestDrawnWorldBySeat[localSeat] = mesh.position.clone().applyMatrix4(seatFrame.matrixWorld);
      }

      // 3. 真实副露摆放（吃/碰/明杠含来源横放牌，隐藏暗杠同样正确呈现 4 张背面叠放实体牌，绝不隐身！）
      const meldScale = 0.62;
      const tileWScaled = this.tilePool.tileW * meldScale;
      const tileHScaled = this.tilePool.tileH * meldScale;
      const meldZ = 0.855;
      const meldFlatY = yBase + (this.tilePool.tileD * meldScale) / 2 + 0.002;
      let meldCursorX = 0.92;

      for (const meld of p.melds) {
        const isAnGang = meld.type === 'an_gang';
        const hasCodes = meld.tiles.length > 0;
        const baseCount = isAnGang ? 3 : Math.min(3, meld.tiles.length);

        // 根据来源座位计算横放牌位置（上家放左/最远，对家放中，下家放右/最近）
        let sidewaysIdx = -1;
        if (!isAnGang && meld.fromSeat !== undefined && meld.fromSeat !== s) {
          const relFrom = (meld.fromSeat - s + 4) % 4; // 1=下家, 2=对家, 3=上家
          sidewaysIdx = relFrom === 1 ? 0 : relFrom === 2 ? 1 : 2;
        }

        let groupCenterX = meldCursorX - tileWScaled;
        const placedXs: number[] = [];
        let cursor = meldCursorX;

        for (let mi = 0; mi < baseCount; mi++) {
          const isSideways = mi === sidewaysIdx;
          const span = isSideways ? tileHScaled : tileWScaled;
          const tileX = cursor - span / 2;
          placedXs.push(tileX);

          const showFace = !isAnGang;
          const tMesh = this.tilePool.createTileMesh(showFace ? meld.tiles[mi] : null, this.tileBackStyle);
          tMesh.scale.setScalar(meldScale);
          tMesh.position.set(tileX, meldFlatY, isSideways ? meldZ + (tileHScaled - tileWScaled) * 0.12 : meldZ);
          if (showFace) {
            tMesh.rotation.order = 'YXZ';
            tMesh.rotation.x = -Math.PI / 2;
            if (isSideways) tMesh.rotation.y = Math.PI / 2;
            this.trackFace(tMesh, meld.tiles[mi]);
          } else {
            tMesh.rotation.x = Math.PI / 2;
          }
          seatFrame.add(tMesh);
          cursor -= span + 0.004;
        }

        if (placedXs.length >= 2) groupCenterX = placedXs[1];

        // 杠牌第四张正确居中叠放于上方（对方隐藏暗杠第 4 张同样背面朝上，己方与结算可亮面）
        if (isAnGang || meld.tiles.length >= 4) {
          const topCode = isAnGang && (!hasCodes || !isRevealed) ? null : meld.tiles[3] ?? null;
          const showTopFace = topCode !== null;
          const topMesh = this.tilePool.createTileMesh(showTopFace ? topCode : null, this.tileBackStyle);
          topMesh.scale.setScalar(meldScale);
          topMesh.position.set(
            groupCenterX,
            meldFlatY + this.tilePool.tileD * meldScale + 0.002,
            meldZ,
          );
          topMesh.rotation.x = showTopFace ? -Math.PI / 2 : Math.PI / 2;
          if (showTopFace) this.trackFace(topMesh, topCode);
          seatFrame.add(topMesh);
        }
        meldCursorX = cursor - 0.036;
      }

      // 4. 牌河（适当放大至 0.65，6 张一排整齐排布，与中央转盘及牌墙严密分离）
      const riverScale = 0.65;
      const riverColStep = 0.094;
      const riverFlatY = yBase + (this.tilePool.tileD * riverScale) / 2 + 0.002;
      const rowCapacities = [6, 6, 7];
      const rowZs = [0.326, 0.452, 0.578];

      for (let di = 0; di < p.discards.length; di++) {
        let row = 0;
        let col = 0;
        let layer = 0;
        let colsInRow = 6;
        if (di < 6) {
          row = 0;
          col = di;
          colsInRow = rowCapacities[0];
        } else if (di < 12) {
          row = 1;
          col = di - 6;
          colsInRow = rowCapacities[1];
        } else if (di < 19) {
          row = 2;
          col = di - 12;
          colsInRow = rowCapacities[2];
        } else {
          row = 2;
          col = (di - 19) % 7;
          colsInRow = 7;
          layer = 1 + Math.floor((di - 19) / 7);
        }

        const tMesh = this.tilePool.createTileMesh(p.discards[di], this.tileBackStyle);
        tMesh.scale.setScalar(riverScale);
        const rx = (col - (colsInRow - 1) / 2) * riverColStep;
        const rz = rowZs[row];
        const ry = riverFlatY + layer * (this.tilePool.tileD * riverScale + 0.002);
        tMesh.position.set(rx, ry, rz);
        tMesh.rotation.x = -Math.PI / 2;
        this.trackFace(tMesh, p.discards[di]);
        seatFrame.add(tMesh);

        if (state.lastDiscard && state.lastDiscard.seat === s && di === p.discards.length - 1) {
          seatFrame.updateMatrixWorld(true);
          this._vScratch.set(rx, ry + 0.004, rz).applyMatrix4(seatFrame.matrixWorld);
          this.lastDiscardRing.position.set(this._vScratch.x, yBase + 0.005, this._vScratch.z);
          this.lastDiscardRing.visible = true;

          // 动态金箭头悬浮于牌上缘偏后处，完全不遮挡牌面核心图案
          this.lastDiscardArrow.position.set(this._vScratch.x, ry + 0.135, this._vScratch.z);
          this.lastDiscardArrow.visible = true;
          this.latestDiscardMesh = tMesh;
          this.latestDiscardWorld = new THREE.Vector3(rx, ry, rz).applyMatrix4(seatFrame.matrixWorld);
        }
      }

      // 5. 开骰亮出的 0~4 张实体 3D 牌
      if (p.gangRevealTiles && p.gangRevealTiles.length > 0) {
        const count = p.gangRevealTiles.length;
        const gScale = 0.92;
        const gStep = 0.145;
        for (let gi = 0; gi < count; gi++) {
          const code = p.gangRevealTiles[gi];
          const gx = (gi - (count - 1) / 2) * gStep;
          const gy = yBase + 0.12;
          const gz = 0.25;
          const gMesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
          gMesh.scale.setScalar(gScale);
          gMesh.position.set(gx, gy, gz);
          gMesh.rotation.x = -0.66;
          this.tilesRoot.add(gMesh);
          this.gangRevealMeshes.push({
            mesh: gMesh,
            worldPos: new THREE.Vector3(gx, gy, gz),
            code,
          });
        }
      }
    }
    this.batchStaticTiles();
  }

  private batchStaticTiles(): void {
    let count = this.wallBodyInst.count;
    let faceCount = 0;
    const maxSlots = this.wallBodyInst.instanceMatrix.count;
    this.staticFaceCodes.length = 0;
    this.highlightedStaticIndices.length = 0;

    this.tilesRoot.updateMatrixWorld(true);
    for (const frame of this.tilesRoot.children) {
      for (const group of frame.children) {
        if (
          group.userData.handKey ||
          group === this.latestDiscardMesh ||
          this.latestDrawnMeshBySeat.includes(group as THREE.Group)
        ) {
          continue;
        }
        const body = group.children[0] as THREE.Mesh | undefined;
        const back = group.children[1] as THREE.Mesh | undefined;
        if (body?.geometry !== this.tilePool.bodyGeometry || !back || count >= maxSlots) continue;

        this.wallBodyInst.setMatrixAt(count, group.matrixWorld);
        this.wallBackInst.setMatrixAt(count, group.matrixWorld);
        body.visible = back.visible = false;
        count++;

        const face = group.children[2] as THREE.Mesh | undefined;
        if (face?.name === 'tile_face' && faceCount < maxSlots) {
          const code = Number(face.userData.code);
          if (Number.isFinite(code) && code >= 0 && code < 27) {
            const uvRect = this.tilePool.getAtlasUvRect(code);
            this.staticFaceInst.setMatrixAt(faceCount, face.matrixWorld);
            this.staticFaceUvAttr.setXYZW(faceCount, uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
            this.staticFaceHighlightAttr.setX(faceCount, 0);
            this.staticFaceCodes.push(code);
            face.visible = false;
            faceCount++;
          }
        }
      }
    }

    this.wallBodyInst.count = this.wallBackInst.count = count;
    this.wallBodyInst.visible = this.wallBackInst.visible = count > 0;
    this.wallBodyInst.instanceMatrix.needsUpdate = this.wallBackInst.instanceMatrix.needsUpdate = true;

    this.staticFaceCount = faceCount;
    this.staticFaceInst.count = faceCount;
    this.staticFaceInst.visible = faceCount > 0;
    if (faceCount > 0) {
      this.staticFaceInst.instanceMatrix.needsUpdate = true;
      this.staticFaceUvAttr.needsUpdate = true;
      this.staticFaceHighlightAttr.needsUpdate = true;
      this.staticFaceInst.computeBoundingSphere();
    }

    // 剔除已合并入 staticFaceInst 的零散牌面，射线检测列表仅保留少量手牌 + 最新弃牌 + 1 个 InstancedMesh
    this.publicFaces = this.publicFaces.filter((f) => f.visible);
    this.hoverTargets = this.hoverTargets.filter((t) => t.visible);
    if (faceCount > 0) {
      this.hoverTargets.push(this.staticFaceInst);
    }
    this.tileShadows.setTiles(this.tilesRoot);
  }

  private spawnParabolicDraw(localSeat: number, code: TileCode | null, slot: number): void {
    if (!this.wallSlots[slot]) return;
    const start = this.wallSlots[slot].worldPos.clone();
    const targetMesh = this.latestDrawnMeshBySeat[localSeat];
    const targetWorld = this.latestDrawnWorldBySeat[localSeat];
    const end = targetWorld
      ? targetWorld.clone()
      : new THREE.Vector3(0.82, this.teahouse.tableTopY + 0.12, 0.99).applyAxisAngle(
          THREE.Object3D.DEFAULT_UP,
          localSeat * (Math.PI / 2),
        );

    if (targetMesh) targetMesh.visible = false;

    const frontScale = HAND_SCALE_MAP[this.handScalePreset] ?? 1.05;
    const totalSelf =
      localSeat === 0 && this.roomState?.players[this.roomState.viewerSeat]
        ? this.roomState.players[this.roomState.viewerSeat].handCount
        : 14;
    const activeFrontScale =
      localSeat === 0 && this.isPortrait && totalSelf > 8
        ? Math.min(frontScale, 0.92)
        : frontScale;
    const isFrontRevealed = localSeat === 0 && code !== null;
    const mesh = this.tilePool.createTileMesh(isFrontRevealed ? code : null, this.tileBackStyle);
    mesh.position.copy(start);
    mesh.scale.setScalar(0.64);
    mesh.rotation.set(Math.PI / 2, localSeat * (Math.PI / 2), 0);
    this.scene.add(mesh);

    this.flyingTiles.push({
      mesh,
      start,
      end,
      startScale: 0.64,
      endScale: isFrontRevealed ? activeFrontScale : 0.84,
      startRotX: Math.PI / 2,
      endRotX: isFrontRevealed ? this.getTargetHandTiltX() : 0,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: 0.32,
      elapsed: 0,
      delay: 0.08,
      duration: 0.42,
      spin: false,
      hiddenTargetMesh: targetMesh,
    });
  }

  private spawnGangTailDraws(slots: number[]): void {
    if (slots.length !== this.gangRevealMeshes.length) return;
    for (let i = 0; i < this.gangRevealMeshes.length; i++) {
      const target = this.gangRevealMeshes[i];
      if (!this.wallSlots[slots[i]]) continue;
      target.mesh.visible = false;
      const start = this.wallSlots[slots[i]].worldPos.clone();
      const mesh = this.tilePool.createTileMesh(target.code, this.tileBackStyle);
      mesh.position.copy(start);
      mesh.scale.setScalar(0.64);
      mesh.rotation.set(Math.PI / 2, 0, 0);
      this.scene.add(mesh);

      this.flyingTiles.push({
        mesh,
        start,
        end: target.worldPos.clone(),
        startScale: 0.64,
        endScale: 0.92,
        startRotX: Math.PI / 2,
        endRotX: -0.66,
        startRotY: 0,
        endRotY: 0,
        arcHeight: 0.38,
        elapsed: 0,
        delay: 0.58 + i * 0.12,
        duration: 0.44,
        spin: false,
        hiddenTargetMesh: target.mesh,
      });
    }
  }

  private spawnParabolicDiscard(localSeat: number, code: TileCode, pan = 0): void {
    const start = new THREE.Vector3(0.22, this.teahouse.tableTopY + 0.22, 1.01);
    start.applyAxisAngle(THREE.Object3D.DEFAULT_UP, localSeat * (Math.PI / 2));
    const targetMesh = this.latestDiscardMesh;
    const end = this.latestDiscardWorld
      ? this.latestDiscardWorld.clone()
      : new THREE.Vector3(0, this.teahouse.tableTopY + 0.04, 0.45).applyAxisAngle(
          THREE.Object3D.DEFAULT_UP,
          localSeat * (Math.PI / 2),
        );

    if (targetMesh) {
      targetMesh.visible = false;
      this.lastDiscardRing.visible = false;
      this.lastDiscardArrow.visible = false;
    }

    const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
    mesh.scale.setScalar(0.86);
    mesh.position.copy(start);
    this.scene.add(mesh);
    this.flyingTiles.push({
      mesh,
      start,
      end,
      startScale: 0.86,
      endScale: 0.65,
      startRotX: -0.45,
      endRotX: -Math.PI / 2,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: 0.36,
      elapsed: 0,
      delay: 0,
      duration: 0.46,
      spin: true,
      hiddenTargetMesh: targetMesh,
      revealDiscardRing: Boolean(targetMesh),
      audioPan: pan,
    });
  }

  // ==================== 交互、悬停预览与同牌高亮 ====================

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
      if (
        ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(
          e.code,
        )
      ) {
        this.keysHeld.add(e.code);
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

  private trackFace(group: THREE.Group, code: number, hand = false): void {
    const face = group.getObjectByName('tile_face') as THREE.Mesh;
    face.userData = { code, hand, handKey: group.userData.handKey };
    if (!hand) this.publicFaces.push(face);
    this.hoverTargets.push(face);
  }

  private clearSameTileHighlights(): void {
    if (this.highlightedFaces.length > 0) {
      for (const face of this.highlightedFaces) {
        face.material = this.tilePool.getFaceMaterial(face.userData.code);
      }
      this.highlightedFaces = [];
    }
    if (this.highlightedStaticIndices.length > 0) {
      for (const idx of this.highlightedStaticIndices) {
        this.staticFaceHighlightAttr.setX(idx, 0);
      }
      this.highlightedStaticIndices.length = 0;
      this.staticFaceHighlightAttr.needsUpdate = true;
    }
    this.highlighted = null;
  }

  private setHoveredHandKey(key: string | null): void {
    this.hoveredHandKey = key;
    if (this.lastNotifiedHoverKey !== key) {
      this.lastNotifiedHoverKey = key;
      this.callbacks.onHoverHandTile?.(key);
    }
  }

  private clearHover = () => {
    cancelAnimationFrame(this.hoverFrame);
    this.hoverFrame = 0;
    this.setHoveredHandKey(null);
    this.hoverTip.style.display = 'none';
    this.renderer.domElement.style.cursor = 'default';
    this.clearSameTileHighlights();
  };

  private isNodeTrulyVisible(obj: THREE.Object3D | null): boolean {
    let cur = obj;
    while (cur) {
      if (!cur.visible) return false;
      cur = cur.parent;
    }
    return true;
  }

  private handleHover = (e: PointerEvent) => {
    if (e.pointerType === 'touch' || this.hoverFrame || !this.hoverTargets.length) return;
    this.hoverFrame = requestAnimationFrame(() => {
      this.hoverFrame = 0;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this._ndc.set(
        (2 * (e.clientX - rect.left)) / rect.width - 1,
        1 - (2 * (e.clientY - rect.top)) / rect.height,
      );
      this._raycaster.setFromCamera(this._ndc, this.camera);
      const hit = this._raycaster
        .intersectObjects(this.hoverTargets, false)
        .find((h) => this.isNodeTrulyVisible(h.object));
      if (!hit) return this.clearHover();

      let code: number;
      let hand: boolean;
      let handKey: string | undefined;

      if (hit.object === this.staticFaceInst) {
        const instId = hit.instanceId;
        if (instId === undefined || instId < 0 || instId >= this.staticFaceCount) {
          return this.clearHover();
        }
        code = this.staticFaceCodes[instId];
        hand = false;
      } else {
        const ud = hit.object.userData as {
          code: number;
          hand: boolean;
          handKey?: string;
        };
        code = ud.code;
        hand = ud.hand;
        handKey = ud.handKey;
      }

      if (hand) {
        this.hoverTip.style.display = 'none';
        const matchEntry = this.handTileMeshes.find((h) => h.mesh.userData.handKey === handKey);
        this.setHoveredHandKey(matchEntry?.playable ? (handKey ?? null) : null);
        this.renderer.domElement.style.cursor = matchEntry?.playable ? 'pointer' : 'not-allowed';

        if (this.sameTileHighlightEnabled) {
          if (this.highlighted !== code) {
            this.clearSameTileHighlights();
            this.highlighted = code;
            const hiMat = this.tilePool.getHighlightFaceMaterial(code);
            for (const face of this.publicFaces) {
              if (face.userData.code === code) {
                face.material = hiMat;
                this.highlightedFaces.push(face);
              }
            }
            for (let i = 0; i < this.staticFaceCount; i++) {
              if (this.staticFaceCodes[i] === code) {
                this.staticFaceHighlightAttr.setX(i, 1);
                this.highlightedStaticIndices.push(i);
              }
            }
            if (this.highlightedStaticIndices.length > 0) {
              this.staticFaceHighlightAttr.needsUpdate = true;
            }
          }
        }
      } else {
        this.setHoveredHandKey(null);
        this.renderer.domElement.style.cursor = 'default';
        this.clearSameTileHighlights();
        // 显示高清真实 2D 麻将牌预览（自动避开边缘与底部操作区）
        const ctx = this.hoverCanvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, this.hoverCanvas.width, this.hoverCanvas.height);
          ctx.drawImage(renderTileFaceCanvas(code), 0, 0, this.hoverCanvas.width, this.hoverCanvas.height);
        }
        this.hoverCaption.textContent = tileLabel(code);
        this.hoverTip.style.display = 'flex';
        const tipW = 92;
        const tipH = 128;
        const left = Math.max(12, Math.min(window.innerWidth - tipW - 12, e.clientX + 16));
        const top = Math.max(54, Math.min(window.innerHeight - tipH - 96, e.clientY - tipH - 10));
        this.hoverTip.style.left = `${left}px`;
        this.hoverTip.style.top = `${top}px`;
      }
    });
  };

  private handlePointerDown = (e: PointerEvent) => {
    this.activePointers.add(e.pointerId);
    if (
      (e.pointerType === 'mouse' && e.button !== 0) ||
      this.activePointers.size > 1
    ) {
      this.pointerDownInfo = null;
      return;
    }
    this.pointerDownInfo = { id: e.pointerId, x: e.clientX, y: e.clientY };
  };

  private handlePointerCancel = (e: PointerEvent) => {
    this.activePointers.delete(e.pointerId);
    if (this.pointerDownInfo?.id === e.pointerId) {
      this.pointerDownInfo = null;
    }
  };

  private handlePointerUp = (e: PointerEvent) => {
    this.activePointers.delete(e.pointerId);
    const down = this.pointerDownInfo;
    if (down?.id === e.pointerId) this.pointerDownInfo = null;
    if (!down || down.id !== e.pointerId || this.activePointers.size > 0) return;

    const moveDist = Math.hypot(e.clientX - down.x, e.clientY - down.y);
    const maxDragPx = e.pointerType === 'touch' ? 14 : 10;
    if (moveDist > maxDragPx) return;
    if (this.mode !== 'game' || !this.roomState) return;

    const rect = this.renderer.domElement.getBoundingClientRect();
    this._ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this._ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this._raycaster.setFromCamera(this._ndc, this.camera);

    if (this.roomState.viewerRole === 'player' && this.handTileMeshes.length > 0) {
      const visibleHandGroups = this.handTileMeshes
        .filter((h) => h.mesh.visible)
        .map((h) => h.mesh);
      const hits = this._raycaster
        .intersectObjects(visibleHandGroups, true)
        .filter((h) => this.isNodeTrulyVisible(h.object));
      if (hits.length > 0) {
        // tile_face 自身带有用于悬停高亮的 handKey，必须沿父链上溯到携带完整 tileCode/index/isDrawn 的手牌 Group
        let obj: THREE.Object3D | null = hits[0].object;
        while (obj && obj.userData.tileCode === undefined) obj = obj.parent;
        if (
          obj &&
          typeof obj.userData.handKey === 'string' &&
          Number.isInteger(obj.userData.tileCode) &&
          Number.isInteger(obj.userData.index)
        ) {
          const mySeatPlayer = this.roomState.players[this.roomState.viewerSeat];
          if (
            this.roomState.turnPhase === 'haidi' ||
            this.roomState.mySelfActions?.canHu ||
            mySeatPlayer.gangRevealTiles?.length
          ) {
            return;
          }
          if (mySeatPlayer.isKaiShaiLocked || mySeatPlayer.mustDiscardDrawnTile) return;
          const key = obj.userData.handKey as string;
          const code = obj.userData.tileCode as TileCode;
          const isDrawn = Boolean(obj.userData.isDrawn);
          const idx = Number(obj.userData.index);
          if (
            this.selectedHandKey === key &&
            this.roomState.turnPhase === 'discard' &&
            this.roomState.currentTurnSeat === this.roomState.viewerSeat
          ) {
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

    // 检查是否点击了 3D 猫咪发起互动
    const catProxies: THREE.Object3D[] = [];
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (rig && rig.root.visible) catProxies.push(rig.hitProxy);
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

    // 点击桌面空处自动取消已选中的手牌
    if (this.selectedHandKey) {
      this.selectedHandKey = null;
      this.callbacks.onCancelSelection?.();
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

  private onWindowResize = () => {
    this.handleResize();
  };

  private handleResize(): void {
    if (this.disposed) return;
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    const wasPortrait = this.isPortrait;
    this.isPortrait = this.camera.aspect < 0.82;

    if (this.isPortrait) {
      // 竖屏适当展宽纵向视角，配合双排立体手牌让 14 张手牌在 390×844 下完整清晰且不裁边
      this.camera.fov = Math.max(54, Math.min(62, THREE.MathUtils.radToDeg(2 * Math.atan(0.55 / Math.max(0.42, this.camera.aspect * 1.45)))));
    } else {
      // 桌面与宽屏横屏（1280×720, 1920×1080, 1024×768, 844×390, 21:9）保持原有舒适视野
      this.camera.fov = Math.max(36, Math.min(54, THREE.MathUtils.radToDeg(2 * Math.atan(0.49 / this.camera.aspect))));
    }
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);

    if (wasPortrait !== this.isPortrait && this.roomState && this.roomState.phase !== 'lobby') {
      this.updateWallInstances(this.roomState.wallSlots);
      this.rebuildBoardTiles();
    }
  }

  private onAnimationFrame = () => {
    if (this.disposed || !this.rendererReady) return;
    const now = performance.now();
    if (document.hidden) {
      this.lastFrameTime = now;
      this.perfWindowStart = now;
      this.perfFrameCount = 0;
      this.perfWindowMaxMs = 0;
      return;
    }
    // 大厅限制到约 30 FPS，弹窗下只保留低频背景动画，给交互和工坊预览留出渲染时间。
    const minInterval = this.backgroundCovered ? 100 : this.isSoftwareRenderer ? 85 : this.mode === 'title' ? 32 : 0;
    if (now - this.lastRenderTime < minInterval) return;
    this.lastRenderTime = now;

    const rawDtMs = now - this.lastFrameTime;
    const rawDt = rawDtMs / 1000;
    this.lastFrameTime = now;
    const dt = Math.min(Math.max(rawDt, 0.001), this.isSoftwareRenderer ? 0.22 : 0.1);
    this.elapsed += dt;

    this.updateScene(dt, now);
    this.renderer.render(this.scene, this.camera);

    this.lastDrawCalls = this.renderer.info.render.drawCalls;
    this.lastTriangles = this.renderer.info.render.triangles;

    // 滚动窗口采样实时 FPS 与单帧最大耗时（过滤切屏回归异常长帧 > 500ms）
    this.perfFrameCount++;
    if (rawDtMs > 0 && rawDtMs <= 500 && rawDtMs > this.perfWindowMaxMs) {
      this.perfWindowMaxMs = rawDtMs;
    }
    const windowMs = now - this.perfWindowStart;
    if (windowMs >= 500) {
      this.currentFps = Math.round((this.perfFrameCount * 1000) / windowMs);
      this.currentMaxFrameMs = this.perfWindowMaxMs;
      this.perfWindowStart = now;
      this.perfFrameCount = 0;
      this.perfWindowMaxMs = 0;
    }
  };

  /** 计算每只猫咪看向最新弃牌或当前行动座位的自然视线偏转角（先看刚落桌的最新弃牌，随后回看行动位） */
  private computeGazeYaw(localSeat: number, nowMs: number): number {
    // 大厅里偶尔跟随环绕镜头，入局后继续盯牌。
    if (this.mode === 'title') {
      const side = Math.sin(this.elapsed * 0.14 - SEAT_FACING_Y[localSeat]);
      const interest = 0.5 + 0.5 * Math.cos(this.elapsed * 0.81 + localSeat * 1.3);
      return side * (0.12 + 0.24 * interest);
    }
    if (!this.roomState) return 0;
    if (this.latestDiscardWorld && nowMs - this.lastDiscardAt < 2400 && localSeat >= 0 && localSeat < 4) {
      const catPos = SEAT_POSITIONS[localSeat];
      const dx = this.latestDiscardWorld.x - catPos[0];
      const dz = this.latestDiscardWorld.z - catPos[2];
      if (dx * dx + dz * dz > 0.04) {
        const targetWorldYaw = Math.atan2(dx, dz);
        let rel = targetWorldYaw - SEAT_FACING_Y[localSeat];
        while (rel > Math.PI) rel -= Math.PI * 2;
        while (rel < -Math.PI) rel += Math.PI * 2;
        return Math.max(-0.32, Math.min(0.32, rel));
      }
    }

    const activeLocal = (this.roomState.currentTurnSeat - this.roomState.viewerSeat + 4) % 4;
    if (activeLocal === localSeat) return 0;
    const diff = (activeLocal - localSeat + 4) % 4;
    if (diff === 1) return -0.22; // 看向右手边
    if (diff === 3) return 0.22; // 看向左手边
    return 0; // 看向对家
  }

  private updateScene(dt: number, nowMs: number): void {
    // 1. 挂灯轻摆与热茶袅袅蒸汽
    if (this.animationsEnabled) {
      this.teahouse.lanterns.forEach((l, i) => {
        l.rotation.z = Math.sin(this.elapsed * 0.85 + i * 1.4) * 0.032;
        l.rotation.x = Math.cos(this.elapsed * 0.65 + i) * 0.018;
      });
    }
    this.teahouse.updateAtmosphere(this.elapsed, this.animationsEnabled && this.qualityPreset !== 'low');

    // 2. 先更新观众坐标与物理打架/嘲讽编排，再更新空闲猫咪的呼吸眨眼视线，确保待机动作不被上一帧重置覆盖！
    const spectatorHomes = this.updateSpectators(dt, nowMs);
    this._specRigMap.clear();
    for (const [id, entry] of this.spectatorRigs.entries()) {
      this._specRigMap.set(id, entry.rig);
    }
    this.choreographer.update(
      dt,
      this.elapsed,
      this.seatRigs,
      this._specRigMap,
      this.teahouse.teacups,
      this.camera,
      spectatorHomes,
    );

    // 3. 四只猫咪呼吸、眨眼、左右耳独立轻抖、视线跟随最新弃牌/行动座位与牌局情绪反馈
    this.updateSeatEmotions(dt);
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (!rig || this.choreographer.isSeatBusy(i)) continue;
      if (this.mode === 'title') {
        rig.root.rotation.y += 0.28 * Math.sin(this.elapsed * 0.14 - SEAT_FACING_Y[i]);
      }
      // 对峙中的猫一直处于戒备状态：不舔爪、不伸懒腰，待机小动作全部停掉
      const activeMood = this.choreographer.isSeatInStandoff(i) ? 'alert'
        : this.seatMoods[i].until > nowMs ? this.seatMoods[i].mood : 'neutral';
      updateCatIdleAnimation(
        rig,
        this.elapsed,
        i * 1.47,
        true,
        this.computeGazeYaw(i, nowMs),
        activeMood,
        Infinity,
        this.diceRitualTimers[i] > 0 ? 'dice' : this.drawAnimTimers[i] > 0 ? 'draw'
          : this.discardAnimTimers[i] > 0 ? 'discard' : this.meldAnimTimers[i] > 0 ? 'meld' : 'idle',
        this.emotionNow[i],
      );
    }

    // 4. 在待机之后叠加眩晕飞机耳与泼茶抖毛效果
    this.choreographer.applyPostIdleEffects(this.seatRigs, this.elapsed);

    this.teahouse.updateDiceRoll(dt);

    // 5. 猫猫摇骰仪式、摸牌、出牌、吃碰自然伸爪动作（相对坐姿 -0.26rad 平滑叠加，结束零跳变）
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (this.diceRitualTimers[i] > 0) {
        this.diceRitualTimers[i] = Math.max(0, this.diceRitualTimers[i] - dt);
        if (rig && !this.choreographer.isSeatBusy(i)) {
          const total = 1.85;
          const elapsed = total - this.diceRitualTimers[i];
          if (elapsed < 0.52) {
            // 阶段一：双爪捧骰胸前节奏摇晃蓄力
            const ramp = Math.min(1, elapsed / 0.14);
            const shake = Math.sin(elapsed * 34) * 0.28 * ramp;
            rig.torsoGroup.rotation.x = 0.15 * ramp;
            rig.headGroup.rotation.z = Math.sin(elapsed * 18) * 0.14 * ramp;
            rig.headGroup.rotation.x = -0.06 * ramp;
            rig.leftArm.rotation.x = -0.26 - 0.94 * ramp + shake;
            rig.rightArm.rotation.x = -0.26 - 0.94 * ramp - shake;
            rig.leftArm.rotation.z = 0.06 - 0.36 * ramp;
            rig.rightArm.rotation.z = -0.06 + 0.36 * ramp;
          } else if (elapsed < 1.15) {
            // 阶段二：双爪优雅前抛骰子入盘
            const p = (elapsed - 0.52) / 0.63;
            const fling = Math.sin(p * Math.PI);
            rig.torsoGroup.rotation.x = 0.15 + 0.16 * fling;
            rig.headGroup.rotation.x = 0.16 * fling;
            rig.headGroup.rotation.z = 0;
            rig.rightArm.rotation.x = -0.26 - 1.32 * fling - 0.35 * (1 - p);
            rig.leftArm.rotation.x = -0.26 - 0.85 * fling - 0.25 * (1 - p);
            rig.leftArm.rotation.z = 0.06 + 0.14 * fling;
            rig.rightArm.rotation.z = -0.06 - 0.14 * fling;
          } else {
            // 阶段三：双爪高举轻挥欢呼并柔滑回归待机
            const p = (elapsed - 1.15) / 0.7;
            const env = Math.sin(p * Math.PI);
            const wave = Math.sin(elapsed * 16) * 0.14 * env;
            rig.torsoGroup.rotation.x = -0.06 * env;
            rig.headGroup.rotation.x = -0.1 * env;
            rig.leftArm.rotation.x = -0.26 - 1.24 * env + wave;
            rig.rightArm.rotation.x = -0.26 - 1.24 * env - wave;
            rig.leftArm.rotation.z = 0.06 + 0.22 * env;
            rig.rightArm.rotation.z = -0.06 - 0.22 * env;
          }
        }
      } else if (this.drawAnimTimers[i] > 0) {
        this.drawAnimTimers[i] = Math.max(0, this.drawAnimTimers[i] - dt);
        if (rig && !this.choreographer.isSeatBusy(i)) {
          const progress = 1 - this.drawAnimTimers[i] / 0.72;
          if (progress < 0.35) {
            const t = Math.sin((progress / 0.35) * (Math.PI / 2));
            rig.torsoGroup.rotation.x = 0.2 * t;
            rig.headGroup.rotation.x = 0.12 * t;
            rig.rightArm.rotation.x = -0.26 - 1.22 * t;
            rig.rightArm.rotation.z = -0.06 + 0.28 * t;
          } else if (progress < 0.8) {
            const t = (progress - 0.35) / 0.45;
            const s = 0.5 - 0.5 * Math.cos(t * Math.PI);
            rig.torsoGroup.rotation.x = 0.2 * (1 - s);
            rig.headGroup.rotation.x = 0.12 * (1 - s);
            rig.rightArm.rotation.x = -0.26 - 1.22 * (1 - s) - 0.12 * s;
            rig.rightArm.rotation.z = -0.06 + 0.28 * (1 - s) - 0.12 * s;
          } else {
            const t = (progress - 0.8) / 0.2;
            const remain = 1 - t;
            rig.rightArm.rotation.x = -0.26 - 0.12 * remain;
            rig.rightArm.rotation.z = -0.06 - 0.12 * remain;
          }
        }
      } else if (this.discardAnimTimers[i] > 0) {
        this.discardAnimTimers[i] = Math.max(0, this.discardAnimTimers[i] - dt);
        if (rig && !this.choreographer.isSeatBusy(i)) {
          const p = Math.sin((this.discardAnimTimers[i] / 0.76) * Math.PI);
          rig.rightArm.rotation.x = -0.26 - 0.98 * p;
          rig.torsoGroup.rotation.x = 0.14 * p;
        }
      } else if (this.meldAnimTimers[i] > 0) {
        this.meldAnimTimers[i] = Math.max(0, this.meldAnimTimers[i] - dt);
        if (rig && !this.choreographer.isSeatBusy(i)) {
          const p = Math.sin((this.meldAnimTimers[i] / 0.92) * Math.PI);
          rig.torsoGroup.rotation.x = 0.15 * p;
          rig.leftArm.rotation.x = -0.26 - 0.86 * p;
          rig.rightArm.rotation.x = -0.26 - 0.86 * p;
          rig.leftArm.rotation.z = 0.06 - 0.28 * p;
          rig.rightArm.rotation.z = -0.06 + 0.28 * p;
        }
      }
    }

    // 经典视角与特写视角隐藏本地0号位猫咪，杜绝遮挡或误入底边；全景视角在斜侧角完整展示四猫且不挡手牌！
    if (this.seatRigs[0]) {
      const hideSelfCat =
        this.mode === 'game' &&
        (this.cameraPreset === 'classic' || this.cameraPreset === 'closeup' || this.cameraPreset === 'topdown') &&
        this.roomState?.viewerRole === 'player' &&
        !this.choreographer.isSeatBusy(0);
      this.seatRigs[0].root.visible = !hideSelfCat;
    }

    // 6. 手牌平滑悬停抬起、选中抬升、动态倾角跟随摄像机 + 最新出牌箭头轻跃
    const dampK = 1 - Math.exp(-15 * dt);
    const targetTilt = this.getTargetHandTiltX();
    let selectedPos: THREE.Vector3 | null = null;

    for (const h of this.handTileMeshes) {
      const key = h.mesh.userData.handKey as string;
      const isSelected = this.selectedHandKey === key;
      const isHovered = this.hoveredHandKey === key && !isSelected;
      const lift = isSelected ? 0.068 : isHovered ? 0.026 : 0;
      const targetY = h.baseY + lift;
      h.mesh.position.y += (targetY - h.mesh.position.y) * dampK;
      h.mesh.rotation.x += (targetTilt - h.mesh.rotation.x) * dampK;
      if (isSelected) selectedPos = h.mesh.position;
    }

    if (selectedPos) {
      this.selectedTileBar.visible = true;
      const barY =
        this.isPortrait && selectedPos.z < 0.98
          ? Math.max(this.teahouse.tableTopY + 0.006, selectedPos.y - 0.1)
          : this.teahouse.tableTopY + 0.006;
      this.selectedTileBar.position.set(selectedPos.x, barY, selectedPos.z + 0.02);
    } else {
      this.selectedTileBar.visible = false;
    }

    if (this.lastDiscardRing.visible) {
      const s = 1 + Math.sin(this.elapsed * 4.8) * 0.06;
      this.lastDiscardRing.scale.set(s, s, 1);
    }
    if (this.lastDiscardArrow.visible && this.latestDiscardWorld) {
      const bob = Math.sin(this.elapsed * 5.2) * 0.018;
      this.lastDiscardArrow.position.y = this.latestDiscardWorld.y + 0.132 + bob;
      this.lastDiscardArrow.rotation.y = this.elapsed * 2.2;
    }

    // 7. 抛物线抓牌/出牌/开骰飞牌动画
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
      const p = 1 - (1 - rawP) * (1 - rawP) * (1 - rawP);
      ft.mesh.position.lerpVectors(ft.start, ft.end, p);
      ft.mesh.position.y += Math.sin(rawP * Math.PI) * ft.arcHeight;
      const sc = ft.startScale + (ft.endScale - ft.startScale) * p;
      ft.mesh.scale.setScalar(sc);
      ft.mesh.rotation.x = ft.spin
        ? ft.startRotX + (ft.endRotX - ft.startRotX) * p + (1 - rawP) * 1.6
        : ft.startRotX + (ft.endRotX - ft.startRotX) * p;
      ft.mesh.rotation.y = ft.startRotY + (ft.endRotY - ft.startRotY) * p;

      if (rawP >= 1) {
        if (ft.hiddenTargetMesh) ft.hiddenTargetMesh.visible = true;
        if (ft.revealDiscardRing) {
          this.lastDiscardRing.visible = true;
          this.lastDiscardArrow.visible = true;
          teahouseAudio.playTileClack(ft.audioPan ?? 0);
        }
        this.scene.remove(ft.mesh);
        this.flyingTiles.splice(i, 1);
      }
    }

    this.tileShadows.update();
    this.updateCamera(dt);

    if (nowMs - this.lastLabelEmit > 85) {
      this.lastLabelEmit = nowMs;
      this.emitProjectedLabels(nowMs);
    }
  }

  private updateSpectators(dt: number, _nowMs: number): Map<string, THREE.Vector3> {
    this._specHomes.clear();
    this._specSlotCounters.clear();
    const baseSeat = this.roomState?.viewerSeat ?? 0;
    const damp = 1 - Math.exp(-9 * dt);

    for (const [id, entry] of this.spectatorRigs.entries()) {
      const watchedServer = Number.isFinite(entry.entity.watchedSeat) ? entry.entity.watchedSeat : 0;
      const localWatched = (watchedServer - baseSeat + 4) % 4;
      const slot = this._specSlotCounters.get(localWatched) ?? 0;
      this._specSlotCounters.set(localWatched, slot + 1);

      const phase = 0.85 + localWatched * 1.47 + slot * 2.41;
      const pose = getSpectatorSeatPose(localWatched, slot);
      entry.homePos.set(pose.x, pose.y, pose.z);
      this._specHomes.set(id, entry.homePos);

      if (id === this.myUserId) {
        this.localSpecPos.copy(entry.homePos);
        this.localSpecRotY = pose.rotY;
      }

      if (this.choreographer.isSpectatorBusy(id)) {
        updateCatIdleAnimation(entry.rig, this.elapsed, phase, true);
        continue;
      }

      entry.rig.root.visible = true;
      entry.rig.bodyPivot.position.set(0, 0, 0);
      entry.rig.bodyPivot.rotation.set(0, 0, 0);
      entry.rig.torsoGroup.rotation.set(0, 0, 0);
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

      updateCatIdleAnimation(entry.rig, this.elapsed, phase, true);
      if (entry.punchTimer > 0) {
        entry.punchTimer = Math.max(0, entry.punchTimer - dt);
        entry.rig.leftArm.rotation.x = -1.55 + Math.sin(this.elapsed * 26) * 0.8;
        entry.rig.rightArm.rotation.x = -1.55 - Math.sin(this.elapsed * 26) * 0.8;
      }
    }
    return this._specHomes;
  }

  private updateCamera(dt: number): void {
    const overview = this.mode === 'title' && this.titleOverview;
    const targetZoom = overview
      ? Math.min(1, Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) / Math.max(0.47, 0.57 / this.camera.aspect))
      : 1;
    if (this.camera.zoom !== targetZoom) {
      const zoom = THREE.MathUtils.damp(this.camera.zoom, targetZoom, 6, dt);
      this.camera.zoom = this.mode !== 'title' || Math.abs(zoom - targetZoom) < 0.001 ? targetZoom : zoom;
      this.camera.updateProjectionMatrix();
    }
    if (this.mode === 'title') {
      // 大厅镜头轻向右偏置焦点，让完整牌桌与四猫居中偏左通透展现，1280×720 下狸花加白亦清晰不被右侧面板遮挡
      const angle = this.elapsed * 0.14;
      const radius = 4.62;
      const offset = this.isPortrait || overview ? 0 : Math.min(0.64, 0.64 * this.camera.aspect - 0.42);
      this._camPosTarget.set(Math.sin(angle) * radius + offset * Math.cos(angle),
        this.isPortrait ? 4.8 : 3.68, Math.cos(angle) * radius - offset * Math.sin(angle));
      this._camLookTarget.set(offset * Math.cos(angle), overview ? 0.96 : 1.06, -offset * Math.sin(angle));
    } else {
      switch (this.cameraPreset) {
        case 'classic':
          if (this.isPortrait) {
            // 竖屏自适应经典视角：完整容纳双排 14 张手牌与对家猫咪，不暴露桌底多余空地
            this._camPosTarget.set(0, 3.06, 3.74);
            this._camLookTarget.set(0, 1.04, -0.02);
          } else {
            // 经典主视角：三只对手猫咪与北墙竹影窗自然入镜，14张手牌完整落在绿绒内且~84px宽、零桌沿遮挡
            this._camPosTarget.set(0, 2.86, 3.44);
            this._camLookTarget.set(0, 1.08, -0.22);
          }
          break;
        case 'panoramic':
          // 参考图同款正向斜侧四猫全景：大橘在左下、狸花加白在右下、暹罗在右上、黑猫在左上，零遮挡 14 张手牌！
          this._camPosTarget.set(1.68, 3.74, 3.92);
          this._camLookTarget.set(-0.06, 1.06, 0.04);
          break;
        case 'topdown':
          // 俯视全局：手牌自动后倾 -1.16rad 清晰可读，完整容纳四边木框与桌面
          this._camPosTarget.set(0, 5.45, 1.25);
          this._camLookTarget.set(0, 1.04, 0.04);
          break;
        case 'closeup':
          // 手牌特写：14张牌完整置于绿绒之内、留白充裕，隐藏本地猫头
          this._camPosTarget.set(0, 2.58, 2.94);
          this._camLookTarget.set(0, 1.06, 0.2);
          break;
        case 'spectator_follow':
          this._camPosTarget.set(1.22, 4.18, 3.38);
          this._camLookTarget.set(0.0, 1.14, 0.16);
          break;
        case 'spectator_overview':
          // 避开四角挂灯笼对角轴线，呈现通透无遮挡的茶馆全局观战视角
          this._camPosTarget.set(3.45, 4.1, 4.45);
          this._camLookTarget.set(0, 1.04, 0);
          break;
      }
    }

    const alpha = 1 - Math.exp(-5.8 * dt);
    this.camera.position.lerp(this._camPosTarget, alpha);
    this._currentLook.lerp(this._camLookTarget, alpha);

    const shake = this.choreographer.cameraTrauma * this.choreographer.cameraTrauma * 0.12;
    if (shake > 0.002 && this.animationsEnabled) {
      this.camera.lookAt(
        this._currentLook.x + (Math.random() - 0.5) * shake,
        this._currentLook.y + (Math.random() - 0.5) * shake,
        this._currentLook.z,
      );
    } else {
      this.camera.lookAt(this._currentLook);
    }
  }

  private clearHandProjections(): void {
    if (this.lastHandActionBottom !== null) {
      this.lastHandActionBottom = null;
      this.callbacks.onHandTopProjected?.(null);
    }
    if (this.lastHandAnchorsKey) {
      this.lastHandAnchorsKey = '';
      this.callbacks.onHandTilesProjected?.([]);
    }
  }

  private emitHandActionAnchor(w: number, h: number): void {
    const state = this.roomState;
    if (!state || state.phase !== 'playing' || state.viewerRole !== 'player') {
      this.clearHandProjections();
      return;
    }

    const tilt = this.getTargetHandTiltX();
    const cosT = Math.cos(tilt);
    const sinT = Math.sin(tilt);
    let minScreenY = h;
    const anchors: ProjectedHandTileAnchor[] = [];
    let anchorsKey = '';

    if (this.handTileMeshes.length > 0) {
      for (let i = 0; i < this.handTileMeshes.length; i++) {
        const entry = this.handTileMeshes[i];
        const scale = entry.mesh.scale.y || 1;
        const hh = (this.tilePool.tileH * scale) / 2;
        const hd = (this.tilePool.tileD * scale) / 2;
        const px = entry.mesh.position.x;
        const baseY = entry.baseY;
        const pz = entry.mesh.position.z;
        const key = (entry.mesh.userData.handKey as string) ?? `h:${i}`;
        const lift = key === this.selectedHandKey ? 0.068 : 0;

        let tileMinY = h;
        let tileCenterX = 0;
        let tileVisible = false;

        for (let k = 0; k < 2; k++) {
          const sz = k === 0 ? -hd : hd;
          const dy = hh * cosT - sz * sinT;
          const dz = hh * sinT + sz * cosT;

          // 基准静态高度用于操作栏，避免点选/悬停牌时操作栏上下抖动
          this._proj.set(px, baseY + dy, pz + dz);
          this._proj.project(this.camera);
          if (this._proj.z >= -1 && this._proj.z <= 1) {
            const syBase = (-(this._proj.y - 1) / 2) * h;
            if (syBase < minScreenY) minScreenY = syBase;
          }

          // 单张牌头顶标记跟随选中抬升
          this._proj.set(px, baseY + lift + dy, pz + dz);
          this._proj.project(this.camera);
          if (this._proj.z >= -1 && this._proj.z <= 1) {
            const sy = (-(this._proj.y - 1) / 2) * h;
            if (sy < tileMinY) {
              tileMinY = sy;
              tileCenterX = ((this._proj.x + 1) / 2) * w;
              tileVisible = true;
            }
          }
        }

        if (tileVisible && (entry.playable || entry.qishouRevealed)) {
          const qx = Math.round(tileCenterX / 2) * 2;
          const qy = Math.round(tileMinY / 2) * 2;
          anchors.push({
            key,
            code: entry.code,
            x: qx,
            y: qy,
            playable: entry.playable,
            qishouRevealed: entry.qishouRevealed,
          });
          anchorsKey += `${key}:${entry.code}:${qx},${qy}:${entry.qishouRevealed ? 1 : 0}|`;
        }
      }
    } else {
      const frontScale = HAND_SCALE_MAP[this.handScalePreset] ?? 1.05;
      const activeScale = this.isPortrait ? Math.min(frontScale, 0.92) : frontScale;
      const baseY = this.teahouse.tableTopY + this.tilePool.tileH * activeScale * 0.58;
      const hh = (this.tilePool.tileH * activeScale) / 2;
      const hd = (this.tilePool.tileD * activeScale) / 2;
      this._proj.set(0, baseY + hh * cosT - hd * sinT, 0.996 + hh * sinT + hd * cosT);
      this._proj.project(this.camera);
      if (this._proj.z >= -1 && this._proj.z <= 1) {
        minScreenY = (-(this._proj.y - 1) / 2) * h;
      }
    }

    if (this.lastHandAnchorsKey !== anchorsKey) {
      this.lastHandAnchorsKey = anchorsKey;
      this.callbacks.onHandTilesProjected?.(anchors);
    }

    if (minScreenY >= h) return;

    const baseGap = Math.round(Math.max(10, Math.min(18, h * 0.016)));
    const gapPx = baseGap + (this.tingMarkerActive ? 20 : 0);
    const rawBottom = Math.round(h - minScreenY + gapPx);
    const minBottom = Math.round(h * 0.16);
    const maxBottom = Math.round(Math.min(h * 0.58, Math.max(minBottom, h - 110)));
    const clamped = Math.max(minBottom, Math.min(maxBottom, rawBottom));
    const quantized = Math.round(clamped / 2) * 2;
    if (this.lastHandActionBottom !== quantized) {
      this.lastHandActionBottom = quantized;
      this.callbacks.onHandTopProjected?.(quantized);
    }
  }

  /**
   * 仅投影方言吐槽气泡与观战者头顶标；对局中四家玩家名牌改由 HUD 统一稳健锚定，
   * 彻底杜绝名牌重复、抖动及遮挡猫咪脸部/耳朵的问题！
   */
  private emitProjectedLabels(nowMs: number): void {
    if (this.mode !== 'game' || !this.roomState) {
      if (this.labelKey) this.callbacks.onLabelsProjected([]);
      this.labelKey = '';
      this.clearHandProjections();
      return;
    }

    this.camera.updateMatrixWorld();
    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    this.emitHandActionAnchor(w, h);
    const labels: ProjectedLabel[] = [];
    const baseSeat = this.roomState.viewerSeat;

    const projectWorld = (worldPos: THREE.Vector3) => {
      this._proj.copy(worldPos).project(this.camera);
      const inView =
        this._proj.z >= -1 &&
        this._proj.z <= 1 &&
        this._proj.x >= -0.98 &&
        this._proj.x <= 0.98 &&
        this._proj.y >= -0.98 &&
        this._proj.y <= 0.98;
      const rawX = ((this._proj.x + 1) / 2) * w;
      const rawY = (-(this._proj.y - 1) / 2) * h;
      return {
        x: Math.max(96, Math.min(w - 96, rawX)),
        y: Math.max(76, Math.min(h - 110, rawY)),
        visible: inView,
      };
    };

    for (const [bKey, bubble] of this.bubbles.entries()) {
      if (bubble.until <= nowMs) this.bubbles.delete(bKey);
    }

    for (let s = 0; s < 4; s++) {
      const localSeat = (s - baseSeat + 4) % 4;
      const rig = this.seatRigs[localSeat];
      if (!rig || !rig.root.visible) continue;
      const bKey = `seat:${localSeat}`;
      const bubble = this.bubbles.get(bKey);
      const bubbleText = bubble && bubble.until > nowMs ? bubble.text : null;
      if (!bubbleText) continue;

      const p = this.roomState.players[s];
      this._vScratch.copy(rig.root.position);
      this._vScratch.y += 1.62;
      const pt = projectWorld(this._vScratch);
      if (!pt.visible) continue;
      labels.push({
        key: bKey,
        name: p.catConfig.name,
        isSpectator: false,
        seatIndex: s,
        x: Math.round(pt.x),
        y: Math.round(pt.y),
        visible: true,
        bubbleText,
        isTurn: this.roomState.currentTurnSeat === s && this.roomState.phase === 'playing',
      });
    }

    const epochNow = Date.now();
    for (const [id, entry] of this.spectatorRigs.entries()) {
      if (!entry.rig.root.visible) continue;
      this._vScratch.copy(entry.rig.root.position);
      this._vScratch.y += 1.66;
      const pt = projectWorld(this._vScratch);
      if (!pt.visible) continue;
      const bKey = `spec:${id}`;
      const bubble = this.bubbles.get(bKey);
      const bubbleText =
        bubble && bubble.until > nowMs
          ? bubble.text
          : entry.entity.bubbleUntil && entry.entity.bubbleUntil > epochNow
            ? entry.entity.bubbleText
            : null;
      labels.push({
        key: bKey,
        name: `[观] ${entry.entity.catConfig.name}`,
        isSpectator: true,
        x: Math.round(pt.x),
        y: Math.round(pt.y),
        visible: true,
        bubbleText,
      });
    }

    let key = '';
    for (let i = 0; i < labels.length; i++) {
      const l = labels[i];
      key += `${l.key}:${l.x},${l.y}:${l.bubbleText ?? ''}:${l.isTurn ? 1 : 0}|`;
    }
    if (this.labelKey === key) return;
    this.labelKey = key;
    this.callbacks.onLabelsProjected(labels);
  }

  dispose(): void {
    this.disposed = true;
    const wasReady = this.rendererReady;
    this.rendererReady = false;
    if (wasReady) {
      void this.renderer.setAnimationLoop(null);
    }
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointermove', this.handleHover);
    this.renderer.domElement.removeEventListener('pointerleave', this.clearHover);
    this.clearHover();
    this.clearBoardTiles();
    this.hoverTip.remove();
    this.lastDiscardRing.geometry.dispose();
    (this.lastDiscardRing.material as THREE.Material).dispose();
    this.lastDiscardArrow.geometry.dispose();
    (this.lastDiscardArrow.material as THREE.Material).dispose();
    this.selectedTileBar.geometry.dispose();
    (this.selectedTileBar.material as THREE.Material).dispose();
    this.renderer.domElement.removeEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.removeEventListener('pointerup', this.handlePointerUp);
    this.renderer.domElement.removeEventListener('pointercancel', this.handlePointerCancel);
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
    window.removeEventListener('resize', this.onWindowResize);
    document.removeEventListener('fullscreenchange', this.onWindowResize);
    document.removeEventListener('visibilitychange', this.handleBlur);

    this.seatRigs.forEach((r) => r && disposeCatRig(r));
    this.spectatorRigs.forEach((e) => disposeCatRig(e.rig));
    this.choreographer.dispose();
    this.wallBodyInst.dispose();
    this.wallBackInst.dispose();
    this.staticFaceInst.dispose();
    this.staticFaceMat.dispose();
    this.tileShadows.dispose();
    this.tilePool.dispose();
    this.teahouse.dispose();
    this.environmentTarget?.dispose();
    this.drawnSlotBar.geometry.dispose();
    (this.drawnSlotBar.material as THREE.Material).dispose();
    void this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
