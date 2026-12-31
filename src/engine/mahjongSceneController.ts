import * as THREE from 'three/webgpu';
import { TileContactShadows } from './contactShadows';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildCatRig, disposeCatRig, updateCatIdleAnimation, type CatEmotionState, type CatRig } from './catModel';
import type { SeatEmotion } from '../shared/catEmotion';
import { buildTeahouseScene, type TeahouseRefs } from './teahouseScene';
import { tileLabel } from '../shared/mahjongRules';
import { WALL_SIDES, STACK_COUNTS } from '../shared/wall';
import { renderTileFacePreview } from './tileFace2d';
import { TileResourcePool } from './tileTextures';
import { FightChoreographer, SEAT_FACING_Y, SEAT_POSITIONS } from './fightChoreography';
import { inspectRendererBackend, type ActiveRenderBackend } from './rendererBackend';
import { teahouseAudio } from './audio';
import { createDefaultCatConfig } from '../shared/catBreeds';
import { getSpectatorSeatPose } from '../shared/matchConfig';
import {
  computeStageDragDelta,
  mapClientPointToNdc,
  mapClientPointToStage,
} from '../shared/mobileViewport';
import { triggerHaptic } from '../shared/playAssist';
import {
  DEFAULT_CAMERA_25D_HEIGHT,
  adjustCamera25dHeightByWheel,
  clampCamera25dHeight,
  computeTable25dCameraPose,
} from '../shared/camera25d';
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

export interface ProjectedCenterDialAnchor {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SceneCallbacks {
  onSelectHandTile: (tileIndex: number, tileCode: TileCode, isDrawnSlot: boolean) => void;
  onCancelSelection?: () => void;
  onEmptyTableClick?: () => void;
  onDiscardHandTile: (tileCode: TileCode) => boolean | void;
  onClickOpponentCat: (serverSeatIndex: number, screenX: number, screenY: number) => void;
  onClickSpectatorCat: (spectatorId: string, screenX: number, screenY: number) => void;
  onLabelsProjected: (labels: ProjectedLabel[]) => void;
  onHandTopProjected?: (bottomPx: number | null) => void;
  onHandTilesProjected?: (anchors: ProjectedHandTileAnchor[]) => void;
  onCenterDialProjected?: (anchor: ProjectedCenterDialAnchor | null) => void;
  onCamera25dHeightChange?: (height: number) => void;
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
  hiddenTargetMesh?: THREE.Object3D | null;
  revealDiscardRing?: boolean;
  audioPan?: number;
  slideAudioPan?: number;
  started?: boolean;
  isOptimisticLocal?: boolean;
  landedWaitingSync?: boolean;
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

const HAND_SCALE_MAP: Record<HandScalePreset, number> = {
  compact: 1.0,
  standard: 1.1,
  large: 1.18,
};

/** 牌河与副露进一步放大至 0.86（四方风车、牌墙与手牌严格零重叠，大幅提升对手牌河与副露辨识度） */
const RIVER_TILE_SCALE = 0.86;
const MELD_TILE_SCALE = 0.86;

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
  private staticFaceMat: THREE.MeshBasicNodeMaterial;
  private staticFaceUvAttr: THREE.InstancedBufferAttribute;
  private staticFaceHighlightAttr: THREE.InstancedBufferAttribute;
  private staticFaceCodes: TileCode[] = [];
  private staticFaceCount = 0;
  private wallInstanceCount = 0;
  private highlightedStaticIndices: number[] = [];
  private wallSlots: WallSlotTransform[] = [];
  private handTileMeshes: {
    mesh: THREE.Group;
    code: TileCode;
    index: number;
    isDrawn: boolean;
    baseX: number;
    baseY: number;
    baseZ: number;
    playable: boolean;
    qishouRevealed: boolean;
  }[] = [];
  private prevHandXByCode = new Map<TileCode, number[]>();
  private shouldSmoothReflowHand = false;
  private dealSettleActive = false;
  private pendingLocalDiscard: {
    code: TileCode;
    flight: FlyingTileAnim | null;
    createdAt: number;
  } | null = null;
  private dragTileState: {
    pointerId: number;
    key: string;
    code: TileCode;
    index: number;
    isDrawn: boolean;
    startX: number;
    startY: number;
    startedAt: number;
    liftPx: number;
    dragging: boolean;
    scrubbing: boolean;
    thresholdCrossed: boolean;
  } | null = null;
  private stageRotated90 = false;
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
  private titleHeroCat: CatConfig | null = null;
  private backgroundCovered = false;
  private backgroundPaused = false;
  private mode: 'title' | 'game' = 'title';
  private cameraPreset: CameraPreset = 'table25d';
  private camera25dHeight = DEFAULT_CAMERA_25D_HEIGHT;
  private tileBackStyle: TileBackStyle = 'jade';
  private handScalePreset: HandScalePreset = 'standard';
  private qualityPreset: GraphicsQuality = 'medium';
  private sameTileHighlightEnabled = true;
  private animationsEnabled = true;

  private roomState: RoomStateSnapshot | null = null;
  private myUserId: string | null = null;
  private selectedHandKey: string | null = null;
  private hoveredHandKey: string | null = null;
  private lastHoverTipCode: number | null = null;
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
  private lastCenterDialKey = '';
  private tingMarkerActive = false;
  private activePointers = new Set<number>();
  private pointerDownInfo: { id: number; x: number; y: number; at: number } | null = null;

  // Spectator & per-frame scratch caches (zero per-frame Map/Vector3 allocations)
  private _specHomes = new Map<string, THREE.Vector3>();
  private _handGroupsScratch: THREE.Object3D[] = [];
  private _specSlotCounters = new Map<number, number>();
  private _specRigMap = new Map<string, CatRig>();

  // Spectator state
  private localSpecJumpY = 0;
  private localSpecJumpVy = 0;

  // Reusable scratch objects
  private _camPosTarget = new THREE.Vector3(0, 3.85, 3.95);
  private _camLookTarget = new THREE.Vector3(0, 1.05, 0.05);
  private _currentLook = new THREE.Vector3(0, 1.05, 0.05);
  private _raycaster = new THREE.Raycaster();
  private _ndc = new THREE.Vector2();
  private _proj = new THREE.Vector3();
  private _vScratch = new THREE.Vector3();
  private _mSeat = new THREE.Matrix4();
  private _mLocal = new THREE.Matrix4();
  private _mWorld = new THREE.Matrix4();
  private _mFaceLocal = new THREE.Matrix4();
  private _mFaceWorld = new THREE.Matrix4();
  private _posScratch = new THREE.Vector3();
  private _scaleScratch = new THREE.Vector3();
  private _quatScratch = new THREE.Quaternion();
  private _eulerScratch = new THREE.Euler();
  private labelsEnabled = true;
  private lastProjStateKey = '';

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
    this.renderer.domElement.style.touchAction = 'none';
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
    // 轻雾烘托茶馆氛围，同时保持对家牌河与远端副露锐利通透
    this.scene.fog = new THREE.FogExp2(0x68432c, 0.01);

    this.camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 60);
    this.handleResize();
    this.camera.position.set(0, 4.0, 4.3);
    this.camera.lookAt(0, 1.0, 0);

    // 初始即使用 8x 各向异性过滤，待 WebGPURenderer.init() 完成后更新为硬件真实上限（最高 16x）
    const initialAniso = 8;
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
    // 桌面牌墙与牌河已有 TileContactShadows 软接触影，关闭双面实时阴影投射既大幅省 GPU 又避免压暗对手牌河
    this.wallBodyInst.castShadow = false;
    this.wallBodyInst.receiveShadow = false;
    this.wallBackInst.receiveShadow = false;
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
    this.renderer.domElement.addEventListener('wheel', this.handleWheel, { passive: false });
    window.addEventListener('keydown', this.handleKeyDown);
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

      const warmupFace = warmupTile.getObjectByName('tile_face') as THREE.Mesh | undefined;
      if (warmupFace) {
        warmupFace.material = this.tilePool.disabledFaceMaterial;
        await this.renderer.compileAsync(warmupFace, this.camera, this.scene);
        if (this.disposed) return;
        warmupFace.material = this.tilePool.highlightFaceMaterial;
        await this.renderer.compileAsync(warmupFace, this.camera, this.scene);
        if (this.disposed) return;
      }

      for (const indicator of [
        this.drawnSlotBar,
        this.selectedTileBar,
        this.lastDiscardRing,
        this.lastDiscardArrow,
      ]) {
        const wasVisible = indicator.visible;
        indicator.visible = true;
        await this.renderer.compileAsync(indicator, this.camera, this.scene);
        indicator.visible = wasVisible;
        if (this.disposed) return;
      }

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

  /** 大厅展示四位猫咪：已登录时 0 号位展示玩家猫咪，其余三座预热对局 AI 招牌猫，实现点开局 4/4 零重建秒切。 */
  private setupTitleDisplayCats(): void {
    const hero = this.titleHeroCat ?? createDefaultCatConfig('maine_coon', '缅因大掌柜');
    const featuredAiOrder: Array<{ id: CatConfig['breed']; name: string }> = [
      { id: 'ragdoll', name: '花花掌柜' },
      { id: 'siamese', name: '暹罗墨墨' },
      { id: 'american_shorthair', name: '黑猫警长' },
      { id: 'orange', name: '橘座阿胖' },
    ];
    const aiCats = featuredAiOrder
      .filter((item) => item.id !== hero.breed)
      .slice(0, 3)
      .map((item) => createDefaultCatConfig(item.id, item.name));
    this.syncSeatRigs([hero, ...aiCats]);
    for (let i = 0; i < 4; i++) {
      this.seatRigs[i]?.setPaperStrips(0);
    }
  }

  /** 登录或换装后在大厅态静默预热玩家猫咪与配套 AI 阵容，点击开局时直接复用模型免卡顿。 */
  setTitleHeroCat(config: CatConfig | null): void {
    this.titleHeroCat = config;
    if (this.mode === 'title') {
      this.setupTitleDisplayCats();
    }
  }

  private configFingerprint(c: CatConfig): string {
    const last = c.paintStrokes.length > 0 ? c.paintStrokes[c.paintStrokes.length - 1] : null;
    const strokeSig = last ? `${c.paintStrokes.length}:${last.part}:${last.x}:${last.y}:${last.color}:${last.radius}` : '0';
    return `${c.breed}|${c.pattern}|${c.blush}|${c.isWhiteMold}|${JSON.stringify(c.colors)}|${strokeSig}`;
  }

  /**
   * 按外观指纹在四座间池化复用 CatRig：换座/切换视角时仅瞬移已有猫咪，彻底避免销毁并重绘 16 张 512² 贴图。
   */
  private syncSeatRigs(configsByLocalSeat: CatConfig[]): void {
    const pool: Array<{ rig: CatRig; fp: string; prevSeat: number }> = [];
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (rig) {
        pool.push({ rig, fp: this.seatRigFingerprints[i], prevSeat: i });
        this.seatRigs[i] = null;
        this.seatRigFingerprints[i] = '';
      }
    }

    for (let localSeat = 0; localSeat < 4; localSeat++) {
      const config = configsByLocalSeat[localSeat];
      const fp = this.configFingerprint(config);
      let matchIdx = pool.findIndex((item) => item.fp === fp && item.prevSeat === localSeat);
      if (matchIdx < 0) matchIdx = pool.findIndex((item) => item.fp === fp);

      let rig: CatRig;
      if (matchIdx >= 0) {
        rig = pool.splice(matchIdx, 1)[0].rig;
        rig.config = config;
        rig.root.position.set(...SEAT_POSITIONS[localSeat]);
        rig.root.rotation.y = SEAT_FACING_Y[localSeat];
        rig.hitProxy.userData.localSeat = localSeat;
      } else {
        rig = buildCatRig(config);
        rig.root.position.set(...SEAT_POSITIONS[localSeat]);
        rig.root.rotation.y = SEAT_FACING_Y[localSeat];
        rig.hitProxy.userData.localSeat = localSeat;
        this.scene.add(rig.root);
      }
      this.seatRigs[localSeat] = rig;
      this.seatRigFingerprints[localSeat] = fp;
    }

    for (const unused of pool) {
      this.scene.remove(unused.rig.root);
      disposeCatRig(unused.rig);
    }
  }

  private initWallSlotTransforms(viewerSeat = 0): void {
    this.wallSlots = [];
    const yBase = this.teahouse.tableTopY;
    const wallScale = 0.54;
    const wallColStep = 0.078;
    const wallZ = 0.778;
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
    this.wallInstanceCount = visibleCount;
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
    this.diceRitualTimers[localSeat] = 1.24;
    this.seatMoods[localSeat] = { mood: 'happy', until: performance.now() + 3000 };
    this.teahouse.triggerDiceRoll(dice[0], dice[1], 0.28);
    if (this.animationsEnabled) {
      this.choreographer.cameraTrauma = Math.max(this.choreographer.cameraTrauma, 0.26);
    }
    if (celebratory && this.animationsEnabled) {
      const rig = this.seatRigs[localSeat];
      if (rig) {
        this.choreographer.startTaunt(`seat:${localSeat}`, 'cheer_confetti', rig.root.position);
      }
    }
  }

  setBackgroundCovered(covered: boolean): void {
    this.backgroundCovered = covered;
  }

  setBackgroundPaused(paused: boolean): void {
    this.backgroundPaused = paused;
  }

  setTitleOverview(collapsed: boolean): void {
    this.titleOverview = collapsed;
  }

  setMode(mode: 'title' | 'game'): void {
    this.titleOverview = false;
    this.mode = mode;
    if (mode === 'title') {
      this.roomState = null;
      this.pendingLocalDiscard = null;
      this.dragTileState = null;
      this.prevHandXByCode.clear();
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

  setCamera25dHeight(height: number): void {
    this.camera25dHeight = clampCamera25dHeight(height);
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
    // 均衡档直出 2x、高清档最高 2.5x Retina 像素比，彻底消除牌河与对手副露的缩放发糊；软渲染保持 1x 保证流畅
    const maxDpr = this.isSoftwareRenderer ? 1 : quality === 'low' ? 1.25 : quality === 'medium' ? 2 : 2.5;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
    // 低/中画质使用已烘焙的接触软阴影（0 额外阴影渲染通道），仅高画质开启实时方向光阴影
    const shadows = !this.isSoftwareRenderer && quality === 'high';
    this.renderer.shadowMap.enabled = shadows;
    this.wallBodyInst.castShadow = false;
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

  setStageRotated90(rotated: boolean): void {
    if (this.stageRotated90 === rotated) return;
    this.stageRotated90 = rotated;
    this.dragTileState = null;
    this.clearHover();
    requestAnimationFrame(() => this.handleResize());
  }

  setSelectedHandKey(key: string | null): void {
    if (this.selectedHandKey === key) return;
    this.selectedHandKey = key;
    this.lastLabelEmit = 0;
    if (key) {
      const entry = this.handTileMeshes.find((h) => h.mesh.userData.handKey === key);
      if (entry) this.applySameTileHighlight(entry.code);
    } else if (!this.hoveredHandKey) {
      this.clearSameTileHighlights();
    }
  }

  setTingMarkersVisible(active: boolean): void {
    if (this.tingMarkerActive === active) return;
    this.tingMarkerActive = active;
    this.lastLabelEmit = 0;
    this.lastProjStateKey = '';
  }

  /** 2.5D 专注视角隐藏名牌与气泡时关闭标签投影计算，零无效回调。 */
  setLabelsEnabled(enabled: boolean): void {
    if (this.labelsEnabled === enabled) return;
    this.labelsEnabled = enabled;
    this.lastLabelEmit = 0;
    this.lastProjStateKey = '';
    if (!enabled && this.labelKey) {
      this.labelKey = '';
      this.callbacks.onLabelsProjected([]);
    }
  }

  triggerLocalSpectatorJump(): void {
    if (this.localSpecJumpY <= 0.01) {
      this.localSpecJumpVy = 4.5;
      teahouseAudio.playPawStep();
    }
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
    const prevRoom = this.roomState;
    const isNewRound = Boolean(
      prevRoom &&
        state.phase === 'playing' &&
        (prevRoom.roomCode !== state.roomCode ||
          prevRoom.roundNumber !== state.roundNumber ||
          prevRoom.phase === 'round_end' ||
          prevRoom.phase === 'lobby'),
    );
    if (prevRoom?.viewerSeat !== state.viewerSeat) this.initWallSlotTransforms(state.viewerSeat);
    this.roomState = state;
    this.myUserId = myUserId;
    this.mode = 'game';
    this.emotionTargets = [0, 1, 2, 3].map((s) => state.players[s]?.emotion ?? null);

    if (isNewRound) {
      // 新一局开始：立刻清干净上一局的胡牌庆祝、变狗动画、残留飞牌与提示，保证连局丝滑无串场
      this.choreographer.resetRoundEffects(this.seatRigs);
      this.clearFlyingTiles();
      this.pendingLocalDiscard = null;
      this.dragTileState = null;
      this.prevHandXByCode.clear();
      this.shouldSmoothReflowHand = false;
      this.dealSettleActive = true;
      this.bubbles.clear();
      this.drawAnimTimers = [0, 0, 0, 0];
      this.discardAnimTimers = [0, 0, 0, 0];
      this.meldAnimTimers = [0, 0, 0, 0];
      this.diceRitualTimers = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) {
        this.seatMoods[i] = { mood: 'neutral', until: 0 };
      }
      this.lastDiscardId = -1;
      this.lastAnimIdSeen = -1;
      this.lastDiceAnimId = -1;
    }

    const baseSeat = state.viewerSeat;
    const toLocal = (serverSeat: number) => (serverSeat - baseSeat + 4) % 4;

    const configsByLocal: CatConfig[] = new Array(4);
    for (let s = 0; s < 4; s++) {
      configsByLocal[toLocal(s)] = state.players[s].catConfig;
    }
    this.syncSeatRigs(configsByLocal);
    for (let s = 0; s < 4; s++) {
      const p = state.players[s];
      const localSeat = toLocal(s);
      const rig = this.seatRigs[localSeat]!;
      rig.setPaperStrips(p.paperStripCount ?? 0);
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

    // 检查是否已有正在飞行的本地预判出牌动画可与本次服务器快照无缝衔接
    const now = performance.now();
    const matchedPendingLocal = Boolean(
      !isSilent &&
        this.pendingLocalDiscard &&
        now - this.pendingLocalDiscard.createdAt < 2200 &&
        state.lastDiscard &&
        state.lastDiscard.id !== this.lastDiscardId &&
        state.lastDiscard.seat === baseSeat &&
        state.lastDiscard.tile === this.pendingLocalDiscard.code,
    );
    const preservedFlight = matchedPendingLocal ? (this.pendingLocalDiscard?.flight ?? null) : null;

    const myLockKey =
      state.viewerRole === 'player'
        ? `${state.players[baseSeat]?.isKaiShaiLocked ? 1 : 0}_${state.players[baseSeat]?.mustDiscardDrawnTile ? 1 : 0}`
        : '0_0';
    const revealKey = state.players
      .map((p) => {
        const handSig = p.hand ? `1:${p.hand.join(',')}:${p.drawnTile ?? ''}` : '0';
        return `${handSig}~${(p.gangRevealTiles ?? []).join(',')}~${(p.qishouRevealTiles ?? []).join(',')}`;
      })
      .join('|');
    const handKey = state.players.map((p) => `${p.handCount}:${p.melds.length}:${p.discards.length}`).join(';');
    const boardKey = [
      state.roomCode,
      state.roundNumber,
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
      // 同局内记录旧手牌 X 坐标，重建后平滑滑移补位，告别生硬瞬移
      if (!isNewRound && !isSilent && state.phase === 'playing' && this.handTileMeshes.length > 0) {
        this.prevHandXByCode.clear();
        for (const h of this.handTileMeshes) {
          const list = this.prevHandXByCode.get(h.code);
          if (list) list.push(h.mesh.position.x);
          else this.prevHandXByCode.set(h.code, [h.mesh.position.x]);
        }
        this.shouldSmoothReflowHand = true;
      } else {
        this.shouldSmoothReflowHand = false;
      }
      this.boardKey = boardKey;
      this.updateWallInstances(state.phase === 'lobby' ? undefined : state.wallSlots);
      this.rebuildBoardTiles(preservedFlight);
      this.shouldSmoothReflowHand = false;
      this.dealSettleActive = false;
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
      this.pendingLocalDiscard = null;
      this.clearFlyingTiles();
      this.lastDiscardId = state.lastDiscard?.id ?? -1;
      this.lastAnimIdSeen = state.lastAnim?.id ?? -1;
      return;
    }

    let firedNewDiscard = false;
    if (state.lastDiscard && state.lastDiscard.id !== this.lastDiscardId) {
      this.lastDiscardId = state.lastDiscard.id;
      this.lastDiscardAt = now;
      firedNewDiscard = true;
      const local = toLocal(state.lastDiscard.seat);
      const pan = seatPan(local);
      this.discardAnimTimers[local] = local === 0 ? 0.48 : 0.74;

      if (matchedPendingLocal && this.pendingLocalDiscard) {
        const pending = this.pendingLocalDiscard;
        this.pendingLocalDiscard = null;
        if (pending.flight && this.flyingTiles.includes(pending.flight) && !pending.flight.landedWaitingSync) {
          // 乐观出牌仍在空中：无缝绑定目标网格和落点，零跳变、不重播
          pending.flight.hiddenTargetMesh = this.latestDiscardMesh;
          if (this.latestDiscardWorld) pending.flight.end.copy(this.latestDiscardWorld);
          if (this.latestDiscardMesh) {
            this.latestDiscardMesh.visible = false;
            this.lastDiscardRing.visible = false;
            this.lastDiscardArrow.visible = false;
          }
          pending.flight.revealDiscardRing = Boolean(this.latestDiscardMesh);
        } else {
          // 乐观出牌已提前落稳在牌河槽：移出临时替身网格，无缝替换为正式桌面牌与光环
          if (pending.flight) {
            const fIdx = this.flyingTiles.indexOf(pending.flight);
            if (fIdx !== -1) this.flyingTiles.splice(fIdx, 1);
            this.scene.remove(pending.flight.mesh);
          }
          if (this.latestDiscardMesh) this.latestDiscardMesh.visible = true;
          this.lastDiscardRing.visible = Boolean(this.latestDiscardMesh);
          this.lastDiscardArrow.visible = Boolean(this.latestDiscardMesh);
        }
      } else {
        if (this.pendingLocalDiscard && now - this.pendingLocalDiscard.createdAt > 1800) {
          this.pendingLocalDiscard = null;
        }
        if (this.animationsEnabled) {
          this.spawnParabolicDiscard(local, state.lastDiscard.tile, pan);
        } else {
          teahouseAudio.playTileClack(pan);
        }
      }
    }

    if (state.lastAnim && state.lastAnim.id !== this.lastAnimIdSeen) {
      this.lastAnimIdSeen = state.lastAnim.id;
      const localSeat = toLocal(state.lastAnim.seat);
      const pan = seatPan(localSeat);
      if (state.lastAnim.type === 'draw') {
        this.drawAnimTimers[localSeat] = 0.54;
        const slot = state.lastAnim.wallSlots?.[0];
        if (slot !== undefined && this.animationsEnabled) {
          // 同帧紧跟出牌后的摸牌顺延 0.15s 衔接入场，避免出牌与下家摸牌同帧乱飞及音效错序
          const drawDelay = firedNewDiscard ? 0.15 : 0.02;
          this.spawnParabolicDraw(localSeat, state.lastAnim.tile ?? null, slot, drawDelay, pan);
        } else {
          teahouseAudio.playTileSlide(pan);
        }
      } else if (state.lastAnim.type === 'chi') {
        teahouseAudio.playActionCall('chi', pan);
        this.meldAnimTimers[localSeat] = 0.72;
        this.seatMoods[localSeat] = { mood: 'happy', until: now + 2200 };
      } else if (state.lastAnim.type === 'peng') {
        teahouseAudio.playActionCall('peng', pan);
        this.meldAnimTimers[localSeat] = 0.72;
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
          this.drawAnimTimers[localSeat] = 0.56;
          if (this.animationsEnabled) {
            this.choreographer.cameraTrauma = Math.max(this.choreographer.cameraTrauma, 0.18);
          }
        }
        this.seatMoods[localSeat] = { mood: 'happy', until: now + 2600 };
        const slots = state.lastAnim.wallSlots ?? [];
        if (this.animationsEnabled) {
          if (state.lastAnim.dice) {
            this.spawnGangTailDraws(slots, state.lastAnim.gangTiles ?? [], localSeat, pan);
          } else if (slots.length) {
            this.spawnParabolicDraw(localSeat, state.players[state.lastAnim.seat].drawnTile, slots[0], 0.04, pan);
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
        if (this.animationsEnabled) {
          const isGangWin =
            Boolean(state.lastAnim.label?.includes('杠上炮')) ||
            Boolean(state.lastAnim.label?.includes('杠上开花')) ||
            Boolean(state.lastAnim.label?.includes('抢杠胡'));
          this.choreographer.cameraTrauma = Math.max(
            this.choreographer.cameraTrauma,
            isGangWin ? 0.42 : 0.32,
          );
        }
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

  /** 玩家确认出牌瞬间立刻发起零延迟乐观出牌飞行，等服务器快照返回时无缝衔接落桌。 */
  startLocalDiscard(code: TileCode, handKey?: string | null): void {
    const state = this.roomState;
    if (!state || state.phase !== 'playing' || state.viewerRole !== 'player') return;
    if (state.turnPhase !== 'discard' || state.currentTurnSeat !== state.viewerSeat) return;
    const now = performance.now();
    if (this.pendingLocalDiscard) {
      return;
    }

    const entry =
      (handKey ? this.handTileMeshes.find((h) => h.mesh.userData.handKey === handKey && h.code === code) : undefined) ??
      this.handTileMeshes.find((h) => h.code === code && h.playable) ??
      this.handTileMeshes.find((h) => h.code === code);

    this.selectedHandKey = null;
    this.clearHover();
    this.discardAnimTimers[0] = 0.42;

    if (!this.animationsEnabled) {
      if (entry) entry.mesh.visible = false;
      this.pendingLocalDiscard = { code, flight: null, createdAt: now };
      teahouseAudio.playTileClack(0);
      return;
    }

    const start = new THREE.Vector3(0.18, this.teahouse.tableTopY + 0.16, 0.99);
    let startRotX = this.getTargetHandTiltX();
    let startScale = HAND_SCALE_MAP[this.handScalePreset] ?? 1.05;
    if (entry) {
      entry.mesh.updateMatrixWorld(true);
      entry.mesh.getWorldPosition(start);
      startRotX = entry.mesh.rotation.x;
      startScale = entry.mesh.scale.x || startScale;
      entry.mesh.visible = false;
      // 若此时刚摸起的牌还在进手动画中，直接清掉旧摸牌飞行避免叠影
      for (let i = this.flyingTiles.length - 1; i >= 0; i--) {
        if (this.flyingTiles[i].hiddenTargetMesh === entry.mesh) {
          this.scene.remove(this.flyingTiles[i].mesh);
          this.flyingTiles.splice(i, 1);
        }
      }
    }

    const myDiscardsLen = state.players[state.viewerSeat]?.discards.length ?? 0;
    const slot = this.getRiverSlotLocal(myDiscardsLen, this.teahouse.tableTopY);
    const end = new THREE.Vector3(slot.x, slot.y, slot.z);

    const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
    mesh.scale.setScalar(startScale);
    mesh.position.copy(start);
    mesh.rotation.set(startRotX, 0, 0);
    this.scene.add(mesh);

    const flight: FlyingTileAnim = {
      mesh,
      start,
      end,
      startScale,
      endScale: RIVER_TILE_SCALE,
      startRotX,
      endRotX: -Math.PI / 2,
      startRotY: 0,
      endRotY: 0,
      arcHeight: 0.19,
      elapsed: 0,
      delay: 0,
      duration: 0.18,
      hiddenTargetMesh: null,
      revealDiscardRing: true,
      audioPan: 0,
      isOptimisticLocal: true,
    };
    this.pendingLocalDiscard = { code, flight, createdAt: now };
    this.flyingTiles.push(flight);
  }

  /** 计算牌河第 discardIndex 张牌在座位局部坐标系下的精准坐标（四方风车对称，零重叠）。 */
  private getRiverSlotLocal(discardIndex: number, yBase: number): { x: number; y: number; z: number } {
    const riverScale = RIVER_TILE_SCALE;
    const riverColStep = 0.1202;
    const riverFlatY = yBase + (this.tilePool.tileD * riverScale) / 2 + 0.002;
    const col0X = -0.17;
    const rowZs = [0.312, 0.476, 0.64];

    let row = 0;
    let col = 0;
    let layer = 0;
    if (discardIndex < 6) {
      row = 0;
      col = discardIndex;
    } else if (discardIndex < 12) {
      row = 1;
      col = discardIndex - 6;
    } else if (discardIndex < 19) {
      row = 2;
      col = discardIndex - 12;
    } else {
      row = 2;
      col = (discardIndex - 19) % 7;
      layer = 1 + Math.floor((discardIndex - 19) / 7);
    }

    return {
      x: col0X + col * riverColStep,
      y: riverFlatY + layer * (this.tilePool.tileD * riverScale + 0.002),
      z: rowZs[row],
    };
  }

  // ==================== 3D 麻将手牌、副露与牌河排版 ====================

  private clearFlyingTiles(preserveFlight?: FlyingTileAnim | null): void {
    const kept: FlyingTileAnim[] = [];
    for (const ft of this.flyingTiles) {
      if (preserveFlight && ft === preserveFlight) {
        kept.push(ft);
        continue;
      }
      if (ft.hiddenTargetMesh) ft.hiddenTargetMesh.visible = true;
      this.scene.remove(ft.mesh);
    }
    this.flyingTiles = kept;
  }

  private clearBoardTiles(preserveFlight?: FlyingTileAnim | null, skipShadowSync = false): void {
    this.clearFlyingTiles(preserveFlight);
    while (this.tilesRoot.children.length > 0) {
      this.tilesRoot.remove(this.tilesRoot.children[0]);
    }
    this.wallBodyInst.count = this.wallBackInst.count = this.wallInstanceCount;
    this.wallBodyInst.visible = this.wallBackInst.visible = this.wallInstanceCount > 0;
    if (!skipShadowSync) {
      this.tileShadows.setTiles(this.tilesRoot);
    }
    this.clearSameTileHighlights();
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
    if (this.cameraPreset === 'table25d') {
      return computeTable25dCameraPose(this.camera25dHeight, this.isPortrait, this.camera.aspect).handTiltX;
    }
    return -0.54;
  }

  private rebuildBoardTiles(preserveFlight?: FlyingTileAnim | null): void {
    this.lastProjStateKey = '';
    const state = this.roomState;
    if (!state || state.phase === 'lobby') {
      this.clearBoardTiles(preserveFlight);
      this.drawnSlotBar.visible = false;
      this.selectedTileBar.visible = false;
      this.lastDiscardRing.visible = false;
      this.lastDiscardArrow.visible = false;
      return;
    }
    this.clearBoardTiles(preserveFlight, true);

    const yBase = this.teahouse.tableTopY;
    const baseSeat = state.viewerSeat;

    this.lastDiscardRing.visible = false;
    this.lastDiscardArrow.visible = false;

    const frontScale = HAND_SCALE_MAP[this.handScalePreset] ?? 1.15;
    const targetTilt = this.getTargetHandTiltX();

    // 静态牌（对手暗/明手牌、全桌副露、非最新牌河）直接写入 InstancedMesh，零临时 THREE.Group/Mesh 分配
    let staticInstCount = this.wallInstanceCount;
    let faceCount = 0;
    const maxSlots = this.wallBodyInst.instanceMatrix.count;
    this._mFaceLocal.makeTranslation(0, 0, this.tilePool.faceOffsetZ);

    const pushStaticTile = (
      px: number,
      py: number,
      pz: number,
      rotX: number,
      rotY: number,
      rotOrder: THREE.EulerOrder,
      scale: number,
      code: TileCode | null,
    ) => {
      if (staticInstCount >= maxSlots) return;
      this._eulerScratch.set(rotX, rotY, 0, rotOrder);
      this._quatScratch.setFromEuler(this._eulerScratch);
      this._posScratch.set(px, py, pz);
      this._scaleScratch.setScalar(scale);
      this._mLocal.compose(this._posScratch, this._quatScratch, this._scaleScratch);
      this._mWorld.multiplyMatrices(this._mSeat, this._mLocal);

      this.wallBodyInst.setMatrixAt(staticInstCount, this._mWorld);
      this.wallBackInst.setMatrixAt(staticInstCount, this._mWorld);
      staticInstCount++;

      if (code !== null && code >= 0 && code < 27 && faceCount < maxSlots) {
        const uvRect = this.tilePool.getAtlasUvRect(code);
        this._mFaceWorld.multiplyMatrices(this._mWorld, this._mFaceLocal);
        this.staticFaceInst.setMatrixAt(faceCount, this._mFaceWorld);
        this.staticFaceUvAttr.setXYZW(faceCount, uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
        this.staticFaceHighlightAttr.setX(faceCount, 0);
        this.staticFaceCodes.push(code);
        faceCount++;
      }
    };

    for (let s = 0; s < 4; s++) {
      const p = state.players[s];
      const localSeat = (s - baseSeat + 4) % 4;
      const seatRotY = localSeat * (Math.PI / 2);
      this._mSeat.makeRotationY(seatRotY);

      let seatFrame: THREE.Group | null = null;
      const ensureSeatFrame = (): THREE.Group => {
        if (!seatFrame) {
          seatFrame = new THREE.Group();
          seatFrame.rotation.y = seatRotY;
          this.tilesRoot.add(seatFrame);
        }
        return seatFrame;
      };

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
      const meldTileW = this.tilePool.tileW * MELD_TILE_SCALE;
      const meldTileH = this.tilePool.tileH * MELD_TILE_SCALE;
      const estimatedMeldsWidth = p.melds.reduce((acc, m) => {
        const hasSideways = m.type !== 'an_gang' && m.fromSeat !== undefined && m.fromSeat !== s;
        return acc + (hasSideways ? 2 * meldTileW + meldTileH : 3 * meldTileW) + 0.038;
      }, 0);
      const selfMeldRightEdge = 1.08;
      const frontRowTotalWidth =
        Math.max(0, frontRegCount - 1) * stepX +
        (p.hasDrawnTile ? (frontRegCount > 0 ? drawnGap + stepX : 0) : 0);
      const frontStartX = isFrontRevealed
        ? !useTwoTierPortrait && p.melds.length > 0
          ? Math.max(
              -1.05,
              Math.min(
                -frontRowTotalWidth / 2,
                selfMeldRightEdge - estimatedMeldsWidth - frontRowTotalWidth - 0.16,
              ),
            )
          : -frontRowTotalWidth / 2
        : p.melds.length > 0
          ? -0.82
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

      const allHandDecisionLocked =
        isSelfFront &&
        state.phase === 'playing' &&
        (state.turnPhase === 'haidi' ||
          Boolean(state.mySelfActions?.canHu) ||
          Boolean(p.gangRevealTiles?.length));
      const oldHandLocked =
        isSelfFront && (p.isKaiShaiLocked || p.mustDiscardDrawnTile || allHandDecisionLocked);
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

        if (!isSelfFront) {
          if (isFrontRevealed) {
            pushStaticTile(tx, ty, tz, targetTilt, 0, 'XYZ', activeFrontScale, code);
          } else if (isRevealed || isOppQishouSlot) {
            pushStaticTile(tx, oppFlatY, tz, -Math.PI / 2, 0, 'XYZ', oppScale, code);
          } else {
            pushStaticTile(tx, ty, tz, 0, 0, 'XYZ', oppScale, null);
          }
          continue;
        }

        const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
        mesh.position.set(tx, ty, tz);
        mesh.scale.setScalar(activeFrontScale);
        mesh.rotation.x = targetTilt;
        if (code !== null) {
          if (oldHandLocked) {
            const face = mesh.getObjectByName('tile_face') as THREE.Mesh | undefined;
            if (face) face.material = this.tilePool.disabledFaceMaterial;
          }
          if (this.shouldSmoothReflowHand && this.animationsEnabled) {
            const prevList = this.prevHandXByCode.get(code);
            if (prevList && prevList.length > 0) {
              let bestIdx = 0;
              let bestDist = Math.abs(prevList[0] - tx);
              for (let k = 1; k < prevList.length; k++) {
                const d = Math.abs(prevList[k] - tx);
                if (d < bestDist) {
                  bestDist = d;
                  bestIdx = k;
                }
              }
              const oldX = prevList.splice(bestIdx, 1)[0];
              if (Math.abs(oldX - tx) > 0.004 && Math.abs(oldX - tx) < 1.2) {
                mesh.position.x = oldX;
              }
            }
          } else if (this.dealSettleActive && this.animationsEnabled) {
            mesh.position.y = ty + 0.042;
          }
          mesh.userData = { handKey: `h:${i}`, tileCode: code, isDrawn: false, index: i };
          this.trackFace(mesh, code, true);
          this.handTileMeshes.push({
            mesh,
            code,
            index: i,
            isDrawn: false,
            baseX: tx,
            baseY: ty,
            baseZ: tz,
            playable: !oldHandLocked,
            qishouRevealed: isQishouMarked,
          });
        }
        ensureSeatFrame().add(mesh);
      }

      // 新摸到的牌独立摆放在最右侧并保留清晰自然间隔（保留独立 Mesh 支持飞牌落位显隐）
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
          if (this.dealSettleActive && this.animationsEnabled) {
            mesh.position.y = standY + 0.052;
          }
          if (isSelfFront) {
            if (allHandDecisionLocked) {
              const face = mesh.getObjectByName('tile_face') as THREE.Mesh | undefined;
              if (face) face.material = this.tilePool.disabledFaceMaterial;
            }
            mesh.userData = { handKey: 'drawn', tileCode: code, isDrawn: true, index: regularCount };
            this.trackFace(mesh, code, true);
            this.handTileMeshes.push({
              mesh,
              code,
              index: regularCount,
              isDrawn: true,
              baseX: dx,
              baseY: standY,
              baseZ: dz,
              playable: !allHandDecisionLocked,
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
        const sf = ensureSeatFrame();
        sf.add(mesh);

        sf.updateMatrixWorld(true);
        this.latestDrawnMeshBySeat[localSeat] = mesh;
        this.latestDrawnWorldBySeat[localSeat] = mesh.position.clone().applyMatrix4(sf.matrixWorld);
      }

      // 3. 真实副露摆放（全静态直接写入 InstancedMesh）
      const meldScale = MELD_TILE_SCALE;
      const tileWScaled = this.tilePool.tileW * meldScale;
      const tileHScaled = this.tilePool.tileH * meldScale;
      const meldZ = localSeat === 0 ? 0.915 : 0.962;
      const meldFlatY = yBase + (this.tilePool.tileD * meldScale) / 2 + 0.002;
      let meldCursorX = localSeat === 0 ? selfMeldRightEdge : localSeat === 2 ? 0.92 : 0.84;

      for (const meld of p.melds) {
        const isAnGang = meld.type === 'an_gang';
        const hasCodes = meld.tiles.length > 0;
        const baseCount = isAnGang ? 3 : Math.min(3, meld.tiles.length);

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
          const pz = isSideways ? meldZ + (tileHScaled - tileWScaled) * 0.12 : meldZ;
          if (showFace) {
            pushStaticTile(
              tileX,
              meldFlatY,
              pz,
              -Math.PI / 2,
              isSideways ? Math.PI / 2 : 0,
              'YXZ',
              meldScale,
              meld.tiles[mi],
            );
          } else {
            pushStaticTile(tileX, meldFlatY, pz, Math.PI / 2, 0, 'XYZ', meldScale, null);
          }
          cursor -= span + 0.005;
        }

        if (placedXs.length >= 2) groupCenterX = placedXs[1];

        if (isAnGang || meld.tiles.length >= 4) {
          const topCode = isAnGang && (!hasCodes || !isRevealed) ? null : meld.tiles[3] ?? null;
          const showTopFace = topCode !== null;
          pushStaticTile(
            groupCenterX,
            meldFlatY + this.tilePool.tileD * meldScale + 0.002,
            meldZ,
            showTopFace ? -Math.PI / 2 : Math.PI / 2,
            0,
            'XYZ',
            meldScale,
            showTopFace ? topCode : null,
          );
        }
        meldCursorX = cursor - 0.03;
      }

      // 4. 牌河（非最新弃牌全静态直接实例化，仅最新 1 张弃牌保留独立 Mesh 支持飞牌显隐）
      const riverScale = RIVER_TILE_SCALE;

      for (let di = 0; di < p.discards.length; di++) {
        const slot = this.getRiverSlotLocal(di, yBase);
        const rx = slot.x;
        const ry = slot.y;
        const rz = slot.z;
        const isLatestDiscard = Boolean(
          state.lastDiscard && state.lastDiscard.seat === s && di === p.discards.length - 1,
        );

        if (!isLatestDiscard) {
          pushStaticTile(rx, ry, rz, -Math.PI / 2, 0, 'XYZ', riverScale, p.discards[di]);
          continue;
        }

        const tMesh = this.tilePool.createTileMesh(p.discards[di], this.tileBackStyle);
        tMesh.scale.setScalar(riverScale);
        tMesh.position.set(rx, ry, rz);
        tMesh.rotation.x = -Math.PI / 2;
        this.trackFace(tMesh, p.discards[di]);
        const sf = ensureSeatFrame();
        sf.add(tMesh);

        sf.updateMatrixWorld(true);
        this._vScratch.set(rx, ry + 0.004, rz).applyMatrix4(sf.matrixWorld);
        this.lastDiscardRing.position.set(this._vScratch.x, yBase + 0.005, this._vScratch.z);
        this.lastDiscardRing.visible = true;

        // 动态金箭头悬浮于牌上缘偏后处，完全不遮挡牌面核心图案
        this.lastDiscardArrow.position.set(this._vScratch.x, ry + 0.145, this._vScratch.z);
        this.lastDiscardArrow.visible = true;
        this.latestDiscardMesh = tMesh;
        this.latestDiscardWorld = new THREE.Vector3(rx, ry, rz).applyMatrix4(sf.matrixWorld);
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

    this.tilesRoot.updateMatrixWorld(true);
    this.wallBodyInst.count = this.wallBackInst.count = staticInstCount;
    this.wallBodyInst.visible = this.wallBackInst.visible = staticInstCount > 0;
    this.wallBodyInst.instanceMatrix.needsUpdate = this.wallBackInst.instanceMatrix.needsUpdate = true;

    this.staticFaceCount = faceCount;
    this.staticFaceInst.count = faceCount;
    this.staticFaceInst.visible = faceCount > 0;
    if (faceCount > 0) {
      this.staticFaceInst.instanceMatrix.needsUpdate = true;
      this.staticFaceUvAttr.needsUpdate = true;
      this.staticFaceHighlightAttr.needsUpdate = true;
      this.staticFaceInst.computeBoundingSphere();
      this.hoverTargets.push(this.staticFaceInst);
    }
    this.tileShadows.setTiles(this.tilesRoot, this.wallBodyInst, this.wallInstanceCount);
    if (this.selectedHandKey) {
      const selected = this.handTileMeshes.find(
        (h) => h.mesh.userData.handKey === this.selectedHandKey,
      );
      if (selected) this.applySameTileHighlight(selected.code);
    }
  }

  private spawnParabolicDraw(
    localSeat: number,
    code: TileCode | null,
    slot: number,
    delay = 0.02,
    pan = 0,
  ): void {
    if (!this.wallSlots[slot]) {
      teahouseAudio.playTileSlide(pan);
      return;
    }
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
    mesh.scale.setScalar(0.6);
    mesh.rotation.set(Math.PI / 2, localSeat * (Math.PI / 2), 0);
    this.scene.add(mesh);

    this.flyingTiles.push({
      mesh,
      start,
      end,
      startScale: 0.6,
      endScale: isFrontRevealed ? activeFrontScale : 0.84,
      startRotX: Math.PI / 2,
      endRotX: isFrontRevealed ? this.getTargetHandTiltX() : 0,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: 0.22,
      elapsed: 0,
      delay,
      duration: 0.18,
      hiddenTargetMesh: targetMesh,
      slideAudioPan: pan,
    });
  }

  private spawnGangTailDraws(
    slots: number[],
    fallbackTiles: TileCode[] = [],
    localSeat = 0,
    pan = 0,
  ): void {
    // 场景一：开骰亮牌仍在桌前（等待开骰者确认杠上开花）
    if (this.gangRevealMeshes.length > 0 && slots.length === this.gangRevealMeshes.length) {
      for (let i = 0; i < this.gangRevealMeshes.length; i++) {
        const target = this.gangRevealMeshes[i];
        if (!this.wallSlots[slots[i]]) continue;
        target.mesh.visible = false;
        const start = this.wallSlots[slots[i]].worldPos.clone();
        const mesh = this.tilePool.createTileMesh(target.code, this.tileBackStyle);
        mesh.position.copy(start);
        mesh.scale.setScalar(0.6);
        mesh.rotation.set(Math.PI / 2, 0, 0);
        this.scene.add(mesh);

        this.flyingTiles.push({
          mesh,
          start,
          end: target.worldPos.clone(),
          startScale: 0.6,
          endScale: 0.94,
          startRotX: Math.PI / 2,
          endRotX: -0.66,
          startRotY: 0,
          endRotY: 0,
          arcHeight: 0.32,
          elapsed: 0,
          delay: 0.34 + i * 0.08,
          duration: 0.24,
          hiddenTargetMesh: target.mesh,
          audioPan: pan,
        });
      }
      return;
    }

    // 场景二：开骰未自摸，服务端已直接落河（可能触发杠上炮），仍从尾墩飞向牌河落点以保留爽快开牌感
    if (fallbackTiles.length > 0 && slots.length === fallbackTiles.length) {
      const state = this.roomState;
      const serverSeat = state ? (state.viewerSeat + localSeat) % 4 : 0;
      const discardsLen = state?.players[serverSeat]?.discards.length ?? fallbackTiles.length;
      const startDiscardIdx = Math.max(0, discardsLen - fallbackTiles.length);
      for (let i = 0; i < fallbackTiles.length; i++) {
        if (!this.wallSlots[slots[i]]) continue;
        const start = this.wallSlots[slots[i]].worldPos.clone();
        const slotLocal = this.getRiverSlotLocal(startDiscardIdx + i, this.teahouse.tableTopY);
        const end = new THREE.Vector3(slotLocal.x, slotLocal.y + 0.008, slotLocal.z).applyAxisAngle(
          THREE.Object3D.DEFAULT_UP,
          localSeat * (Math.PI / 2),
        );
        const mesh = this.tilePool.createTileMesh(fallbackTiles[i], this.tileBackStyle);
        mesh.position.copy(start);
        mesh.scale.setScalar(0.62);
        mesh.rotation.set(Math.PI / 2, localSeat * (Math.PI / 2), 0);
        this.scene.add(mesh);
        this.flyingTiles.push({
          mesh,
          start,
          end,
          startScale: 0.62,
          endScale: RIVER_TILE_SCALE,
          startRotX: Math.PI / 2,
          endRotX: -Math.PI / 2,
          startRotY: localSeat * (Math.PI / 2),
          endRotY: localSeat * (Math.PI / 2),
          arcHeight: 0.32,
          elapsed: 0,
          delay: 0.32 + i * 0.08,
          duration: 0.23,
          hiddenTargetMesh: null,
          audioPan: pan,
        });
      }
    }
  }

  private spawnParabolicDiscard(localSeat: number, code: TileCode, pan = 0): void {
    const start = new THREE.Vector3(0.16, this.teahouse.tableTopY + 0.18, 0.98);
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

    const isOpponent = localSeat !== 0;
    const mesh = this.tilePool.createTileMesh(code, this.tileBackStyle);
    mesh.scale.setScalar(0.86);
    mesh.position.copy(start);
    this.scene.add(mesh);
    this.flyingTiles.push({
      mesh,
      start,
      end,
      startScale: 0.86,
      endScale: RIVER_TILE_SCALE,
      startRotX: isOpponent ? -0.18 : -0.35,
      endRotX: -Math.PI / 2,
      startRotY: localSeat * (Math.PI / 2),
      endRotY: localSeat * (Math.PI / 2),
      arcHeight: isOpponent ? 0.28 : 0.21,
      elapsed: 0,
      delay: 0,
      duration: isOpponent ? 0.36 : 0.19,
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
    if (this.roomState.viewerRole === 'spectator' && e.code === 'Space') {
      e.preventDefault();
      this.triggerLocalSpectatorJump();
    }
  };

  private handleBlur = () => {
    this.dragTileState = null;
    this.pointerDownInfo = null;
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
        face.material = this.tilePool.faceMaterial;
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
  }

  private applySameTileHighlight(code: TileCode): void {
    if (!this.sameTileHighlightEnabled) return;
    if (this.highlighted === code) return;
    this.clearSameTileHighlights();
    this.highlighted = code;
    const hiMat = this.tilePool.highlightFaceMaterial;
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

  private clearHover = () => {
    cancelAnimationFrame(this.hoverFrame);
    this.hoverFrame = 0;
    this.setHoveredHandKey(null);
    this.hoverTip.style.display = 'none';
    this.renderer.domElement.style.cursor = 'default';
    if (this.selectedHandKey) {
      const selected = this.handTileMeshes.find(
        (h) => h.mesh.userData.handKey === this.selectedHandKey,
      );
      if (selected) {
        this.applySameTileHighlight(selected.code);
        return;
      }
    }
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
    // 拖拽手牌：支持「横向划选切换手牌 + 上滑拉升出牌临界反馈」
    if (this.dragTileState && e.pointerId === this.dragTileState.pointerId) {
      const drag = this.dragTileState;
      const { dx, dyUp } = computeStageDragDelta(
        drag.startX,
        drag.startY,
        e.clientX,
        e.clientY,
        this.stageRotated90,
      );

      if (!drag.dragging && this.canDiscardHandTileNow() && dyUp > 18 && dyUp > Math.abs(dx) * 0.85) {
        drag.dragging = true;
        drag.scrubbing = false;
        drag.liftPx = Math.min(116, dyUp);
        this.selectedHandKey = drag.key;
        this.applySameTileHighlight(drag.code);
        this.renderer.domElement.style.cursor = 'grabbing';
        if (dyUp >= 40 && !drag.thresholdCrossed) {
          drag.thresholdCrossed = true;
          triggerHaptic('threshold');
        }
        return;
      }

      if (drag.dragging) {
        drag.liftPx = Math.max(0, Math.min(116, dyUp));
        if (dyUp >= 40 && !drag.thresholdCrossed) {
          drag.thresholdCrossed = true;
          triggerHaptic('threshold');
        } else if (dyUp < 32 && drag.thresholdCrossed) {
          drag.thresholdCrossed = false;
        }
        return;
      }

      // 横向划选：手指滑过其他可打手牌时立即切换选中与同张高亮，再顺势上滑即可直接打出
      if (Math.abs(dx) > 10 || drag.scrubbing) {
        drag.scrubbing = true;
        const hit = this.raycastHandTileAt(e.clientX, e.clientY);
        if (hit && hit.key !== drag.key) {
          const entry = this.handTileMeshes.find((h) => h.mesh.userData.handKey === hit.key);
          if (entry && entry.playable) {
            drag.key = hit.key;
            drag.code = hit.code;
            drag.index = hit.index;
            drag.isDrawn = hit.isDrawn;
            drag.startX = e.clientX;
            drag.startY = e.clientY;
            drag.startedAt = performance.now();
            this.selectedHandKey = hit.key;
            this.applySameTileHighlight(hit.code);
            this.callbacks.onSelectHandTile(hit.index, hit.code, hit.isDrawn);
            triggerHaptic('select');
          }
        }
      }
      return;
    }

    if (e.pointerType === 'touch' || this.hoverFrame || !this.hoverTargets.length) return;
    this.hoverFrame = requestAnimationFrame(() => {
      this.hoverFrame = 0;
      const rect = this.renderer.domElement.getBoundingClientRect();
      const ndc = mapClientPointToNdc(e.clientX, e.clientY, rect, this.stageRotated90);
      this._ndc.set(ndc.x, ndc.y);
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
        this.applySameTileHighlight(code);
      } else {
        this.setHoveredHandKey(null);
        this.renderer.domElement.style.cursor = 'default';
        this.clearSameTileHighlights();
        // 仅在切换牌码时重绘悬浮预览图，避免鼠标在同张牌河上移动时每帧缩放 1024×1344 画布
        if (this.lastHoverTipCode !== code) {
          this.lastHoverTipCode = code;
          const ctx = this.hoverCanvas.getContext('2d');
          if (ctx) {
            ctx.clearRect(0, 0, this.hoverCanvas.width, this.hoverCanvas.height);
            ctx.drawImage(renderTileFacePreview(code), 0, 0, this.hoverCanvas.width, this.hoverCanvas.height);
          }
          this.hoverCaption.textContent = tileLabel(code);
        }
        this.hoverTip.style.display = 'flex';
        const tipW = 92;
        const tipH = 128;
        const stagePt = mapClientPointToStage(e.clientX, e.clientY, rect, this.stageRotated90);
        const left = Math.max(12, Math.min(stagePt.width - tipW - 12, stagePt.x + 16));
        const top = Math.max(54, Math.min(stagePt.height - tipH - 96, stagePt.y - tipH - 10));
        this.hoverTip.style.left = `${left}px`;
        this.hoverTip.style.top = `${top}px`;
      }
    });
  };

  private canDiscardHandTileNow(): boolean {
    if (this.pendingLocalDiscard) return false;
    const rm = this.roomState;
    if (!rm || rm.phase !== 'playing' || rm.viewerRole !== 'player') return false;
    if (rm.turnPhase !== 'discard' || rm.currentTurnSeat !== rm.viewerSeat) return false;
    const mySeatPlayer = rm.players[rm.viewerSeat];
    if (
      rm.mySelfActions?.canHu ||
      mySeatPlayer.gangRevealTiles?.length ||
      mySeatPlayer.isKaiShaiLocked ||
      mySeatPlayer.mustDiscardDrawnTile
    ) {
      return false;
    }
    return true;
  }

  private raycastHandTileAt(clientX: number, clientY: number): {
    key: string;
    code: TileCode;
    index: number;
    isDrawn: boolean;
  } | null {
    if (this.handTileMeshes.length === 0) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = mapClientPointToNdc(clientX, clientY, rect, this.stageRotated90);
    this._ndc.set(ndc.x, ndc.y);
    this._raycaster.setFromCamera(this._ndc, this.camera);

    // 包含刚摸入正在落位的新牌，彻底消除摸牌后 0.5 秒点击失灵的盲区（复用数组避免高频 GC）
    this._handGroupsScratch.length = 0;
    for (let i = 0; i < this.handTileMeshes.length; i++) {
      this._handGroupsScratch.push(this.handTileMeshes[i].mesh);
    }
    const hits = this._raycaster.intersectObjects(this._handGroupsScratch, true);
    if (hits.length === 0) return null;

    let obj: THREE.Object3D | null = hits[0].object;
    while (obj && obj.userData.tileCode === undefined) obj = obj.parent;
    if (
      obj &&
      typeof obj.userData.handKey === 'string' &&
      Number.isInteger(obj.userData.tileCode) &&
      Number.isInteger(obj.userData.index)
    ) {
      return {
        key: obj.userData.handKey as string,
        code: obj.userData.tileCode as TileCode,
        index: Number(obj.userData.index),
        isDrawn: Boolean(obj.userData.isDrawn),
      };
    }
    return null;
  }

  private handlePointerDown = (e: PointerEvent) => {
    this.activePointers.add(e.pointerId);
    if (
      (e.pointerType === 'mouse' && e.button !== 0) ||
      this.activePointers.size > 1
    ) {
      this.pointerDownInfo = null;
      this.dragTileState = null;
      return;
    }
    const now = performance.now();
    this.pointerDownInfo = { id: e.pointerId, x: e.clientX, y: e.clientY, at: now };

    if (
      this.mode === 'game' &&
      this.roomState?.phase === 'playing' &&
      this.roomState.viewerRole === 'player' &&
      this.handTileMeshes.length > 0
    ) {
      const hitTile = this.raycastHandTileAt(e.clientX, e.clientY);
      if (hitTile) {
        const entry = this.handTileMeshes.find((h) => h.mesh.userData.handKey === hitTile.key);
        if (entry && entry.playable) {
          this.dragTileState = {
            pointerId: e.pointerId,
            key: hitTile.key,
            code: hitTile.code,
            index: hitTile.index,
            isDrawn: hitTile.isDrawn,
            startX: e.clientX,
            startY: e.clientY,
            startedAt: now,
            liftPx: 0,
            dragging: false,
            scrubbing: false,
            thresholdCrossed: false,
          };
        }
      }
    }
  };

  private handlePointerCancel = (e: PointerEvent) => {
    this.activePointers.delete(e.pointerId);
    if (this.pointerDownInfo?.id === e.pointerId) {
      this.pointerDownInfo = null;
    }
    if (this.dragTileState?.pointerId === e.pointerId) {
      this.dragTileState = null;
    }
  };

  private handlePointerUp = (e: PointerEvent) => {
    this.activePointers.delete(e.pointerId);
    const down = this.pointerDownInfo;
    if (down?.id === e.pointerId) this.pointerDownInfo = null;
    const drag = this.dragTileState?.pointerId === e.pointerId ? this.dragTileState : null;
    if (drag) this.dragTileState = null;
    if (!down || down.id !== e.pointerId || this.activePointers.size > 0) return;
    if (this.mode !== 'game' || !this.roomState) return;

    // 1. 支持上滑/轻甩出牌：拖拽向上超过阈值直接顺滑打出
    if (drag && drag.dragging) {
      const { dyUp } = computeStageDragDelta(
        drag.startX,
        drag.startY,
        e.clientX,
        e.clientY,
        this.stageRotated90,
      );
      const elapsedMs = performance.now() - drag.startedAt;
      if (this.canDiscardHandTileNow() && (dyUp >= 40 || (dyUp >= 24 && elapsedMs <= 240))) {
        if (this.callbacks.onDiscardHandTile(drag.code) !== false) {
          this.startLocalDiscard(drag.code, drag.key);
        }
      } else {
        this.selectedHandKey = drag.key;
        this.applySameTileHighlight(drag.code);
        this.callbacks.onSelectHandTile(drag.index, drag.code, drag.isDrawn);
      }
      this.renderer.domElement.style.cursor = 'default';
      return;
    }

    // 横向划选松手后保持当前选中的牌，避免误出或误取消
    if (drag && drag.scrubbing) {
      this.selectedHandKey = drag.key;
      this.applySameTileHighlight(drag.code);
      this.callbacks.onSelectHandTile(drag.index, drag.code, drag.isDrawn);
      return;
    }

    const moveDist = Math.hypot(e.clientX - down.x, e.clientY - down.y);
    const maxDragPx = e.pointerType === 'touch' ? 24 : 16;
    if (moveDist > maxDragPx) return;

    if (this.roomState.viewerRole === 'player' && this.handTileMeshes.length > 0) {
      const hitTile = this.raycastHandTileAt(e.clientX, e.clientY);
      if (hitTile) {
        const targetEntry = this.handTileMeshes.find((h) => h.mesh.userData.handKey === hitTile.key);
        if (!targetEntry || !targetEntry.playable) {
          return;
        }
        // 若点击了刚摸起还在飞行的牌，立刻补全可见态以顺滑衔接选中或直接摸切
        if (!targetEntry.mesh.visible) {
          for (let i = this.flyingTiles.length - 1; i >= 0; i--) {
            if (this.flyingTiles[i].hiddenTargetMesh === targetEntry.mesh) {
              this.scene.remove(this.flyingTiles[i].mesh);
              this.flyingTiles.splice(i, 1);
            }
          }
          targetEntry.mesh.visible = true;
        }

        if (
          this.selectedHandKey === hitTile.key &&
          this.canDiscardHandTileNow()
        ) {
          if (this.callbacks.onDiscardHandTile(hitTile.code) !== false) {
            this.startLocalDiscard(hitTile.code, hitTile.key);
          }
        } else {
          this.selectedHandKey = hitTile.key;
          this.applySameTileHighlight(hitTile.code);
          this.callbacks.onSelectHandTile(hitTile.index, hitTile.code, hitTile.isDrawn);
          triggerHaptic('select');
        }
        return;
      }
    }

    // 检查是否点击了 3D 猫咪发起互动
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = mapClientPointToNdc(e.clientX, e.clientY, rect, this.stageRotated90);
    this._ndc.set(ndc.x, ndc.y);
    this._raycaster.setFromCamera(this._ndc, this.camera);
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

    // 点击桌面空处：自动取消选牌并通知 HUD 收起已展开的浮层
    if (this.selectedHandKey) {
      this.selectedHandKey = null;
      this.clearSameTileHighlights();
      this.callbacks.onCancelSelection?.();
    }
    this.callbacks.onEmptyTableClick?.();
  };

  private handleWheel = (e: WheelEvent) => {
    if (this.mode !== 'game' || this.cameraPreset !== 'table25d' || this.backgroundCovered) return;
    if (Math.abs(e.deltaY) < 1) return;
    e.preventDefault();
    const next = adjustCamera25dHeightByWheel(this.camera25dHeight, e.deltaY);
    if (next === this.camera25dHeight) return;
    this.camera25dHeight = next;
    this.callbacks.onCamera25dHeightChange?.(next);
  };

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
    if (document.hidden || this.backgroundPaused) {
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

    // 优先判定本地 0 号位猫咪可见性，隐藏时完全跳过待机动画与五官曲面计算（省去 25% 猫咪 CPU 开销）
    if (this.seatRigs[0]) {
      const hideSelfCat =
        this.mode === 'game' &&
        (this.cameraPreset === 'table25d' || this.cameraPreset === 'classic') &&
        this.roomState?.viewerRole === 'player' &&
        !this.choreographer.isSeatBusy(0);
      this.seatRigs[0].root.visible = !hideSelfCat;
    }

    // 3. 四只猫咪呼吸、眨眼、左右耳独立轻抖、视线跟随最新弃牌/行动座位与牌局情绪反馈
    this.updateSeatEmotions(dt);
    for (let i = 0; i < 4; i++) {
      const rig = this.seatRigs[i];
      if (!rig || !rig.root.visible || this.choreographer.isSeatBusy(i)) continue;
      if (this.mode === 'title') {
        rig.root.rotation.y += 0.28 * Math.sin(this.elapsed * 0.14 - SEAT_FACING_Y[i]);
      }
      // 对峙中的猫一直处于戒备状态：不舔爪、不伸懒腰，待机小动作全部停掉
      const activeMood = this.choreographer.isSeatInStandoff(i) ? 'alert'
        : this.seatMoods[i].until > nowMs ? this.seatMoods[i].mood : 'neutral';
      const isThinkingTurn =
        (i !== 0 || this.roomState?.viewerRole === 'spectator') &&
        this.roomState?.phase === 'playing' &&
        (this.roomState.turnPhase === 'discard' ||
          this.roomState.turnPhase === 'haidi' ||
          this.roomState.turnPhase === 'qishou') &&
        (this.roomState.viewerSeat + i) % 4 === this.roomState.currentTurnSeat &&
        this.diceRitualTimers[i] <= 0 &&
        this.drawAnimTimers[i] <= 0 &&
        this.discardAnimTimers[i] <= 0 &&
        this.meldAnimTimers[i] <= 0;
      updateCatIdleAnimation(
        rig,
        this.elapsed,
        i * 1.47,
        true,
        isThinkingTurn ? 0 : this.computeGazeYaw(i, nowMs),
        activeMood,
        Infinity,
        this.diceRitualTimers[i] > 0 ? 'dice' : this.drawAnimTimers[i] > 0 ? 'draw'
          : this.discardAnimTimers[i] > 0 ? 'discard' : this.meldAnimTimers[i] > 0 ? 'meld'
            : isThinkingTurn ? 'think' : 'idle',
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
          const total = 1.24;
          const elapsed = total - this.diceRitualTimers[i];
          if (elapsed < 0.28) {
            // 阶段一：双爪捧骰胸前节奏摇晃蓄力
            const ramp = Math.min(1, elapsed / 0.1);
            const shake = Math.sin(elapsed * 44) * 0.3 * ramp;
            rig.torsoGroup.rotation.x = 0.16 * ramp;
            rig.headGroup.rotation.z = Math.sin(elapsed * 22) * 0.14 * ramp;
            rig.headGroup.rotation.x = -0.06 * ramp;
            rig.leftArm.rotation.x = -0.26 - 0.94 * ramp + shake;
            rig.rightArm.rotation.x = -0.26 - 0.94 * ramp - shake;
            rig.leftArm.rotation.z = 0.06 - 0.36 * ramp;
            rig.rightArm.rotation.z = -0.06 + 0.36 * ramp;
          } else if (elapsed < 0.78) {
            // 阶段二：双爪干脆前抛骰子入盘
            const p = (elapsed - 0.28) / 0.5;
            const fling = Math.sin(p * Math.PI);
            rig.torsoGroup.rotation.x = 0.16 + 0.18 * fling;
            rig.headGroup.rotation.x = 0.16 * fling;
            rig.headGroup.rotation.z = 0;
            rig.rightArm.rotation.x = -0.26 - 1.36 * fling - 0.32 * (1 - p);
            rig.leftArm.rotation.x = -0.26 - 0.88 * fling - 0.22 * (1 - p);
            rig.leftArm.rotation.z = 0.06 + 0.14 * fling;
            rig.rightArm.rotation.z = -0.06 - 0.14 * fling;
          } else {
            // 阶段三：双爪高举轻挥欢呼并柔滑回归待机
            const p = (elapsed - 0.78) / 0.46;
            const env = Math.sin(p * Math.PI);
            const wave = Math.sin(elapsed * 18) * 0.14 * env;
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
        if (rig && rig.root.visible && !this.choreographer.isSeatBusy(i)) {
          const progress = 1 - this.drawAnimTimers[i] / 0.54;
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
        if (rig && rig.root.visible && !this.choreographer.isSeatBusy(i)) {
          if (i !== 0) {
            // 对手拟人出牌两段动作：先抬爪选牌微倾，再利落甩出落河后收爪
            const progress = 1 - this.discardAnimTimers[i] / 0.74;
            if (progress < 0.34) {
              const t = Math.sin((progress / 0.34) * (Math.PI / 2));
              rig.torsoGroup.rotation.x = 0.08 * t;
              rig.headGroup.rotation.x = 0.1 * t;
              rig.rightArm.rotation.x = -0.26 - 0.52 * t;
              rig.rightArm.rotation.z = -0.06 - 0.18 * t;
            } else if (progress < 0.68) {
              const t = (progress - 0.34) / 0.34;
              const s = Math.sin(t * Math.PI);
              rig.torsoGroup.rotation.x = 0.08 + 0.13 * s;
              rig.headGroup.rotation.x = 0.1 + 0.06 * s;
              rig.rightArm.rotation.x = -0.78 - 0.62 * s;
              rig.rightArm.rotation.z = -0.24 + 0.34 * t;
            } else {
              const remain = 1 - (progress - 0.68) / 0.32;
              rig.torsoGroup.rotation.x = 0.08 * remain;
              rig.headGroup.rotation.x = 0.1 * remain;
              rig.rightArm.rotation.x = -0.26 - 0.52 * remain;
              rig.rightArm.rotation.z = -0.06 + 0.16 * remain;
            }
          } else {
            const p = Math.sin((this.discardAnimTimers[i] / 0.48) * Math.PI);
            rig.rightArm.rotation.x = -0.26 - 0.98 * p;
            rig.torsoGroup.rotation.x = 0.14 * p;
          }
        }
      } else if (this.meldAnimTimers[i] > 0) {
        this.meldAnimTimers[i] = Math.max(0, this.meldAnimTimers[i] - dt);
        if (rig && rig.root.visible && !this.choreographer.isSeatBusy(i)) {
          const p = Math.sin((this.meldAnimTimers[i] / 0.72) * Math.PI);
          rig.torsoGroup.rotation.x = 0.15 * p;
          rig.leftArm.rotation.x = -0.26 - 0.86 * p;
          rig.rightArm.rotation.x = -0.26 - 0.86 * p;
          rig.leftArm.rotation.z = 0.06 - 0.28 * p;
          rig.rightArm.rotation.z = -0.06 + 0.28 * p;
        }
      } else if (
        (i !== 0 || this.roomState?.viewerRole === 'spectator') &&
        rig &&
        rig.root.visible &&
        !this.choreographer.isSeatBusy(i) &&
        this.roomState?.phase === 'playing' &&
        (this.roomState.turnPhase === 'discard' ||
          this.roomState.turnPhase === 'haidi' ||
          this.roomState.turnPhase === 'qishou')
      ) {
        const serverSeat = (this.roomState.viewerSeat + i) % 4;
        if (serverSeat === this.roomState.currentTurnSeat) {
          // 对手轮次思考期：头部由 'think' 动作执行上下点头（不摇头），此处叠加前倾与右爪轻点细节
          const tap = Math.sin(this.elapsed * 5.2 + i);
          rig.torsoGroup.rotation.x += 0.06;
          rig.rightArm.rotation.x = -0.58 + tap * 0.1;
          rig.rightArm.rotation.z = -0.14 + Math.sin(this.elapsed * 2.5 + i) * 0.1;
        }
      }
    }

    // 6. 手牌平滑补位滑移、悬停/选中/上滑拖拽抬升、动态倾角跟随摄像机 + 最新出牌箭头轻跃
    const dampK = 1 - Math.exp(-22 * dt);
    const targetTilt = this.getTargetHandTiltX();
    let selectedPos: THREE.Vector3 | null = null;

    for (const h of this.handTileMeshes) {
      const key = h.mesh.userData.handKey as string;
      const isDragged = Boolean(this.dragTileState?.dragging && this.dragTileState.key === key);
      const isThresholdReady = Boolean(isDragged && this.dragTileState?.thresholdCrossed);
      const isSelected = this.selectedHandKey === key;
      const isHovered = this.hoveredHandKey === key && !isSelected;
      const dragLift = isDragged ? 0.068 + (this.dragTileState!.liftPx / 116) * 0.12 : 0;
      const lift = isDragged ? dragLift : isSelected ? 0.068 : isHovered ? 0.026 : 0;
      const dragForward = isDragged ? (this.dragTileState!.liftPx / 116) * 0.095 : 0;
      const targetY = h.baseY + lift;
      const targetZ = h.baseZ - dragForward;
      const tileTilt = isThresholdReady ? targetTilt - 0.14 : targetTilt;
      h.mesh.position.x += (h.baseX - h.mesh.position.x) * dampK;
      h.mesh.position.y += (targetY - h.mesh.position.y) * dampK;
      h.mesh.position.z += (targetZ - h.mesh.position.z) * dampK;
      h.mesh.rotation.x += (tileTilt - h.mesh.rotation.x) * dampK;
      if (isSelected || isDragged) selectedPos = h.mesh.position;
    }

    if (selectedPos) {
      this.selectedTileBar.visible = true;
      const barY =
        this.isPortrait && selectedPos.z < 0.98
          ? Math.max(this.teahouse.tableTopY + 0.006, selectedPos.y - 0.1)
          : this.teahouse.tableTopY + 0.006;
      const barScale = this.dragTileState?.thresholdCrossed ? 1.28 : 1.0;
      this.selectedTileBar.scale.set(barScale, 1, barScale);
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
      if (ft.landedWaitingSync) continue;
      if (ft.delay > 0) {
        ft.delay -= dt;
        ft.mesh.visible = false;
        continue;
      }
      if (!ft.started) {
        ft.started = true;
        if (ft.slideAudioPan !== undefined) {
          teahouseAudio.playTileSlide(ft.slideAudioPan);
        }
      }
      ft.mesh.visible = true;
      ft.elapsed += dt;
      const rawP = Math.min(1, ft.elapsed / ft.duration);
      const p = 1 - (1 - rawP) * (1 - rawP) * (1 - rawP);
      ft.mesh.position.lerpVectors(ft.start, ft.end, p);
      ft.mesh.position.y += Math.sin(rawP * Math.PI) * ft.arcHeight;
      const sc = ft.startScale + (ft.endScale - ft.startScale) * p;
      ft.mesh.scale.setScalar(sc);
      ft.mesh.rotation.x = ft.startRotX + (ft.endRotX - ft.startRotX) * p;
      ft.mesh.rotation.y = ft.startRotY + (ft.endRotY - ft.startRotY) * p;

      if (rawP >= 1) {
        if (ft.hiddenTargetMesh) ft.hiddenTargetMesh.visible = true;
        if (ft.revealDiscardRing) {
          if (ft.hiddenTargetMesh || !ft.isOptimisticLocal) {
            this.lastDiscardRing.visible = true;
            this.lastDiscardArrow.visible = true;
          }
          teahouseAudio.playTileClack(ft.audioPan ?? 0);
        }
        if (ft.isOptimisticLocal && !ft.hiddenTargetMesh) {
          // 服务端快照尚未抵达前，让牌稳稳停在预测牌河位，消除高延迟下短暂闪隐
          ft.mesh.position.copy(ft.end);
          ft.mesh.scale.setScalar(ft.endScale);
          ft.mesh.rotation.set(ft.endRotX, ft.endRotY, 0);
          ft.landedWaitingSync = true;
        } else {
          this.scene.remove(ft.mesh);
          this.flyingTiles.splice(i, 1);
        }
      }
    }

    // 兜底：若乐观本地出牌超过 2s 仍未收到服务器确认（如断网/被拒），自动恢复桌面状态
    if (this.pendingLocalDiscard && nowMs - this.pendingLocalDiscard.createdAt > 2000) {
      this.pendingLocalDiscard = null;
      if (this.roomState && this.roomState.phase === 'playing') {
        this.rebuildBoardTiles();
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
        case 'table25d': {
          const pose = computeTable25dCameraPose(
            this.camera25dHeight,
            this.isPortrait,
            this.camera.aspect,
          );
          this._camPosTarget.set(pose.pos[0], pose.pos[1], pose.pos[2]);
          this._camLookTarget.set(pose.lookAt[0], pose.lookAt[1], pose.lookAt[2]);
          break;
        }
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
        case 'spectator_follow':
          this._camPosTarget.set(1.22, 4.18, 3.38);
          this._camLookTarget.set(0.0, 1.14, 0.16);
          break;
      }
    }

    const alpha = 1 - Math.exp(-7.5 * dt);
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

    const needPerTileAnchors =
      this.tingMarkerActive || this.handTileMeshes.some((entry) => entry.qishouRevealed);

    if (this.handTileMeshes.length > 0) {
      for (let i = 0; i < this.handTileMeshes.length; i++) {
        const entry = this.handTileMeshes[i];
        const scale = entry.mesh.scale.y || 1;
        const hh = (this.tilePool.tileH * scale) / 2;
        const hd = (this.tilePool.tileD * scale) / 2;
        const px = entry.baseX;
        const baseY = entry.baseY;
        const pz = entry.baseZ;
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

          if (needPerTileAnchors) {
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
        }

        if (needPerTileAnchors && tileVisible && (entry.playable || entry.qishouRevealed)) {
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

  private clearCenterDialProjection(): void {
    if (this.lastCenterDialKey) {
      this.lastCenterDialKey = '';
      this.callbacks.onCenterDialProjected?.(null);
    }
  }

  /** 将 3D 牌桌中央骰子盘（[-0.225, +0.225]）实时投影到屏幕坐标，供吃碰打牌短促提示精准落位 */
  private emitCenterDialAnchor(w: number, h: number): void {
    if (!this.roomState || this.roomState.phase !== 'playing') {
      this.clearCenterDialProjection();
      return;
    }
    const dialY = this.teahouse.tableTopY + 0.02;
    this._proj.set(0, dialY, 0).project(this.camera);
    if (this._proj.z < -1 || this._proj.z > 1) {
      this.clearCenterDialProjection();
      return;
    }
    const cx = ((this._proj.x + 1) / 2) * w;
    const cy = (-(this._proj.y - 1) / 2) * h;

    this._proj.set(-0.225, dialY, 0).project(this.camera);
    const lx = ((this._proj.x + 1) / 2) * w;
    this._proj.set(0.225, dialY, 0).project(this.camera);
    const rx = ((this._proj.x + 1) / 2) * w;

    this._proj.set(0, dialY, -0.225).project(this.camera);
    const ty = (-(this._proj.y - 1) / 2) * h;
    this._proj.set(0, dialY, 0.225).project(this.camera);
    const by = (-(this._proj.y - 1) / 2) * h;

    const qx = Math.round(Math.max(84, Math.min(w - 84, cx)) / 2) * 2;
    const qy = Math.round(Math.max(84, Math.min(h - 96, cy)) / 2) * 2;
    const qw = Math.round(Math.max(48, Math.abs(rx - lx)) / 2) * 2;
    const qh = Math.round(Math.max(40, Math.abs(by - ty)) / 2) * 2;
    const key = `${qx},${qy},${qw},${qh}`;
    if (this.lastCenterDialKey !== key) {
      this.lastCenterDialKey = key;
      this.callbacks.onCenterDialProjected?.({ x: qx, y: qy, width: qw, height: qh });
    }
  }

  /**
   * 仅投影方言吐槽气泡与观战者头顶标；对局中四家玩家名牌改由 HUD 统一稳健锚定，
   * 彻底杜绝名牌重复、抖动及遮挡猫咪脸部/耳朵的问题！
   */
  private emitProjectedLabels(nowMs: number): void {
    if (this.mode !== 'game' || !this.roomState) {
      this.lastProjStateKey = '';
      if (this.labelKey) {
        this.callbacks.onLabelsProjected([]);
        this.labelKey = '';
      }
      if (this.lastHandActionBottom !== null || this.lastHandAnchorsKey !== '') {
        this.clearHandProjections();
      }
      if (this.lastCenterDialKey !== '') {
        this.clearCenterDialProjection();
      }
      return;
    }

    for (const [bKey, bubble] of this.bubbles.entries()) {
      if (bubble.until <= nowMs) this.bubbles.delete(bKey);
    }

    const w = this.container.clientWidth || window.innerWidth;
    const h = this.container.clientHeight || window.innerHeight;
    const camPos = this.camera.position;
    const camQuat = this.camera.quaternion;
    const projStateKey = `${Math.round(camPos.x * 1e4)},${Math.round(camPos.y * 1e4)},${Math.round(camPos.z * 1e4)}|${Math.round(camQuat.x * 1e4)},${Math.round(camQuat.y * 1e4)},${Math.round(camQuat.z * 1e4)},${Math.round(camQuat.w * 1e4)}|${Math.round(this.camera.zoom * 1e3)}|${w}x${h}|${this.boardKey}|${this.selectedHandKey ?? ''}|${this.tingMarkerActive ? 1 : 0}|${this.labelsEnabled ? 1 : 0}|${this.roomState.phase}|${this.roomState.currentTurnSeat}`;
    const needDynamicLabels =
      this.labelsEnabled && (this.bubbles.size > 0 || this.spectatorRigs.size > 0 || this.labelKey !== '');
    if (!needDynamicLabels && this.lastProjStateKey === projStateKey) {
      return;
    }
    this.lastProjStateKey = projStateKey;

    this.camera.updateMatrixWorld();
    this.emitHandActionAnchor(w, h);
    this.emitCenterDialAnchor(w, h);

    if (!this.labelsEnabled) {
      if (this.labelKey) {
        this.labelKey = '';
        this.callbacks.onLabelsProjected([]);
      }
      return;
    }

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
    this.renderer.domElement.removeEventListener('wheel', this.handleWheel);
    window.removeEventListener('keydown', this.handleKeyDown);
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
