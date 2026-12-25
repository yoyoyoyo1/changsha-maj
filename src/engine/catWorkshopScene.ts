import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  applyCatPaintStroke,
  buildCatRig,
  disposeCatRig,
  redrawCatCoatTextures,
  updateCatIdleAnimation,
  type CatRig,
} from './catModel';
import { inspectRendererBackend, type ActiveRenderBackend } from './rendererBackend';
import type { CatConfig, CatPaintStroke } from '../shared/types';

export class CatWorkshopScene {
  private container: HTMLElement;
  private isSoftwareRenderer = false;
  private activeBackend: ActiveRenderBackend = 'initializing';
  private rendererReady = false;
  private renderer: THREE.WebGPURenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private catRig: CatRig | null = null;
  private catBaseFingerprint = '';
  private appliedStrokeCount = 0;
  private appliedLastStroke: CatPaintStroke | null = null;
  private pedestal: THREE.Group;
  private environmentTarget: THREE.CubeRenderTarget | null = null;

  private toolMode: 'orbit' | 'paint' = 'orbit';
  private brushColor = '#d86528';
  private brushRadius = 0.055;
  private isPainting = false;
  private pendingPet: PointerEvent | null = null;
  private petStartedAt = -Infinity;
  private onPaintStroke: (stroke: CatPaintStroke) => void;

  private raycaster = new THREE.Raycaster();
  private ndc = new THREE.Vector2();
  private disposed = false;
  private elapsed = 0;
  private lastTime = performance.now();
  private lastRenderTime = 0;
  private resizeObserver: ResizeObserver;

  constructor(
    container: HTMLElement,
    initialConfig: CatConfig,
    onPaintStroke: (stroke: CatPaintStroke) => void,
  ) {
    this.container = container;
    this.onPaintStroke = onPaintStroke;

    this.renderer = new THREE.WebGPURenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.92;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const w = container.clientWidth || 640;
    const h = container.clientHeight || 540;
    this.renderer.setSize(w, h);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x21150e);

    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 30);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.resetCamera();
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 1.45;
    this.controls.maxDistance = 4.2;
    this.controls.maxPolarAngle = Math.PI * 0.56;
    this.controls.update();

    // Warm Chinese studio 3-point lighting (soft warm amber, zero white washout)
    const hemi = new THREE.HemisphereLight(0xf6d8ac, 0x2a1b13, 0.56);
    const key = new THREE.DirectionalLight(0xffe4bc, 1.05);
    key.position.set(2.8, 4.2, 3.2);
    const rim = new THREE.DirectionalLight(0xd9b896, 0.35);
    rim.position.set(-3.0, 2.5, -2.5);
    this.scene.add(hemi, key, rim);

    // Carved mahogany turntable pedestal
    this.pedestal = new THREE.Group();
    const woodMat = new THREE.MeshStandardMaterial({ color: 0x562315, roughness: 0.5, metalness: 0.08 });
    const brassMat = new THREE.MeshStandardMaterial({ color: 0xd8ae56, roughness: 0.3, metalness: 0.85 });
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.82, 0.14, 32), woodMat);
    disc.position.y = -0.07;
    disc.updateMatrix();
    disc.matrixAutoUpdate = false;
    const trim = new THREE.Mesh(new THREE.TorusGeometry(0.73, 0.018, 10, 36), brassMat);
    trim.rotation.x = Math.PI / 2;
    trim.position.y = -0.005;
    trim.updateMatrix();
    trim.matrixAutoUpdate = false;
    this.pedestal.add(disc, trim);
    this.pedestal.updateMatrix();
    this.pedestal.matrixAutoUpdate = false;
    this.scene.add(this.pedestal);

    this.setCatConfig(initialConfig);

    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    window.addEventListener('pointercancel', this.onPointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    void this.initRendererAsync();
  }

  getActiveBackend(): ActiveRenderBackend {
    return this.activeBackend;
  }

  private async initRendererAsync(): Promise<void> {
    try {
      await this.renderer.init();
      if (this.disposed) return;

      const backendInfo = inspectRendererBackend(this.renderer);
      this.activeBackend = backendInfo.backend;
      this.isSoftwareRenderer = backendInfo.isSoftware;
      this.controls.enableDamping = !this.isSoftwareRenderer;
      if (this.isSoftwareRenderer) {
        this.renderer.setPixelRatio(1);
      }

      const pmrem = new THREE.PMREMGenerator(this.renderer);
      const envScene = new RoomEnvironment();
      this.environmentTarget = pmrem.fromScene(envScene, 0.06);
      this.scene.environment = this.environmentTarget.texture;
      this.scene.environmentIntensity = 0.25;
      envScene.dispose();
      pmrem.dispose();

      await this.renderer.compileAsync(this.scene, this.camera);
      if (this.disposed) return;

      this.rendererReady = true;
      this.lastTime = performance.now();
      await this.renderer.setAnimationLoop(this.onAnimationFrame);
    } catch (err) {
      if (!this.disposed) {
        console.error('[CatWorkshopScene] Renderer initialization failed:', err);
      }
    }
  }

  private getBaseFingerprint(c: CatConfig): string {
    return `${c.breed}|${c.pattern}|${c.blush}|${c.isWhiteMold}|${JSON.stringify(c.colors)}`;
  }

  previewAvatar(canvas: HTMLCanvasElement | null): void {
    this.catRig?.setAvatar(canvas ?? this.catRig.config.avatar);
  }

  setCatConfig(config: CatConfig): void {
    const baseFp = this.getBaseFingerprint(config);
    if (this.catRig && this.catBaseFingerprint === baseFp) {
      this.catRig.setAvatar(config.avatar);
      const nextCount = config.paintStrokes.length;
      const nextLast = nextCount > 0 ? config.paintStrokes[nextCount - 1] : null;
      if (nextCount === this.appliedStrokeCount + 1 && nextLast) {
        // 画笔拖动增量更新：直接绘制新落笔并仅上传对应 512 贴图，0 几何/材质重建
        applyCatPaintStroke(this.catRig, nextLast);
        this.catRig.config = config;
        this.appliedStrokeCount = nextCount;
        this.appliedLastStroke = nextLast;
        return;
      }
      if (nextCount !== this.appliedStrokeCount || nextLast !== this.appliedLastStroke) {
        // 撤销、清空或超过 210 笔环形裁剪：原地重绘贴图，无需重建整只猫咪几何与材质
        redrawCatCoatTextures(this.catRig, config);
        this.appliedStrokeCount = nextCount;
        this.appliedLastStroke = nextLast;
        return;
      }
      this.catRig.config = config;
      return;
    }

    if (this.catRig) {
      this.scene.remove(this.catRig.root);
      disposeCatRig(this.catRig);
    }
    this.catRig = buildCatRig(config);
    this.catRig.root.position.set(0, 0, 0);
    this.scene.add(this.catRig.root);
    this.resetInteraction();
    this.catBaseFingerprint = baseFp;
    this.appliedStrokeCount = config.paintStrokes.length;
    this.appliedLastStroke =
      config.paintStrokes.length > 0 ? config.paintStrokes[config.paintStrokes.length - 1] : null;
  }

  setToolMode(mode: 'orbit' | 'paint'): void {
    this.toolMode = mode;
    this.isPainting = false;
    this.resetInteraction();
    this.controls.enabled = mode === 'orbit';
    this.renderer.domElement.style.cursor = mode === 'paint' ? 'crosshair' : 'grab';
  }

  setBrush(color: string, radius: number): void {
    this.brushColor = color;
    this.brushRadius = radius;
  }

  resetCamera(): void {
    // 坐姿重心更低，给绕到前爪的尾巴和底部画笔工具栏留出空间。
    this.camera.position.set(0, 1.06, 2.78);
    this.controls.target.set(0, 0.575, 0);
    this.controls.update();
  }

  private resetInteraction(): void {
    this.pendingPet = null;
    this.petStartedAt = -Infinity;
    if (this.toolMode === 'paint' && this.catRig) {
      // 只在切换工具或重建模型时复位，涂装过程中不让头部和尾巴跟着待机动画移动。
      this.catRig.headGroup.rotation.set(0, 0, 0);
      updateCatIdleAnimation(this.catRig, 0, 0, false, 0, 'neutral', Infinity);
      this.catRig.root.updateMatrixWorld(true);
    }
  }

  private setPointerRay(e: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.ndc, this.camera);
  }

  private tryPaintAt(e: PointerEvent): void {
    if (!this.catRig) return;
    this.setPointerRay(e);
    const targets = this.catRig.paintTargets.map((t) => t.mesh);
    const hits = this.raycaster.intersectObjects(targets, false);
    if (hits.length > 0 && hits[0].uv) {
      const hitMesh = hits[0].object as THREE.Mesh;
      const found = this.catRig.paintTargets.find((t) => t.mesh === hitMesh);
      if (found) {
        this.onPaintStroke({
          x: Number(hits[0].uv.x.toFixed(4)),
          y: Number(hits[0].uv.y.toFixed(4)),
          color: this.brushColor,
          radius: this.brushRadius,
          part: found.part,
        });
      }
    }
  }

  private onPointerDown = (e: PointerEvent) => {
    if (this.toolMode === 'paint') {
      this.isPainting = true;
      this.tryPaintAt(e);
    } else {
      // 第二根手指加入时撤销轻点候选，缩放手势交给 OrbitControls。
      this.pendingPet = e.isPrimary && e.button === 0 ? e : null;
    }
  };

  private isShortTap(e: PointerEvent): boolean {
    const start = this.pendingPet;
    return !!start && start.pointerId === e.pointerId && e.timeStamp - start.timeStamp <= 350
      && Math.hypot(e.clientX - start.clientX, e.clientY - start.clientY) <= 6;
  }

  private onPointerMove = (e: PointerEvent) => {
    if (this.pendingPet && !this.isShortTap(e)) this.pendingPet = null;
    if (this.toolMode === 'paint' && this.isPainting) {
      this.tryPaintAt(e);
    }
  };

  private onPointerUp = (e: PointerEvent) => {
    this.isPainting = false;
    const tap = e.type === 'pointerup' && this.isShortTap(e);
    this.pendingPet = null;
    if (!tap || this.toolMode !== 'orbit' || !this.catRig || !this.rendererReady) return;
    this.setPointerRay(e);
    if (this.raycaster.intersectObject(this.catRig.hitProxy, false).length) {
      this.petStartedAt = performance.now();
    }
  };

  private handleResize(): void {
    if (this.disposed) return;
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 540;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private onAnimationFrame = () => {
    if (this.disposed || !this.rendererReady || document.hidden) return;
    const now = performance.now();
    if (this.isSoftwareRenderer && now - this.lastRenderTime < 55) return;
    this.lastRenderTime = now;

    const dt = Math.min(0.22, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;
    this.elapsed += dt;

    if (this.catRig && this.toolMode === 'orbit') {
      const petTime = (now - this.petStartedAt) / 1000;
      updateCatIdleAnimation(this.catRig, this.elapsed, 0, false, 0, 'neutral', petTime);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    const wasReady = this.rendererReady;
    this.rendererReady = false;
    if (wasReady) {
      void this.renderer.setAnimationLoop(null);
    }
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    window.removeEventListener('pointercancel', this.onPointerUp);
    this.controls.dispose();
    if (this.catRig) disposeCatRig(this.catRig);
    this.pedestal.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.geometry.dispose();
        for (const m of [mesh.material].flat()) m.dispose();
      }
    });
    this.environmentTarget?.dispose();
    void this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
