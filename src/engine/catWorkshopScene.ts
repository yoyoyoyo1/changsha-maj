import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildCatRig, disposeCatRig, updateCatIdleAnimation, type CatRig } from './catModel';
import type { CatConfig, CatPaintStroke } from '../shared/types';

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

export class CatWorkshopScene {
  private container: HTMLElement;
  private isSoftwareGl: boolean;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private catRig: CatRig | null = null;
  private pedestal: THREE.Group;
  private environmentTarget: THREE.WebGLRenderTarget;

  private toolMode: 'orbit' | 'paint' = 'orbit';
  private brushColor = '#d86528';
  private brushRadius = 0.055;
  private isPainting = false;
  private onPaintStroke: (stroke: CatPaintStroke) => void;

  private raycaster = new THREE.Raycaster();
  private ndc = new THREE.Vector2();
  private frameId = 0;
  private disposed = false;
  private elapsed = 0;
  private lastTime = performance.now();
  private resizeObserver: ResizeObserver;

  constructor(
    container: HTMLElement,
    initialConfig: CatConfig,
    onPaintStroke: (stroke: CatPaintStroke) => void,
  ) {
    this.container = container;
    this.onPaintStroke = onPaintStroke;
    this.isSoftwareGl = detectSoftwareGl();

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.92;
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));

    const w = container.clientWidth || 640;
    const h = container.clientHeight || 540;
    this.renderer.setSize(w, h);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x21150e);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const envScene = new RoomEnvironment();
    this.environmentTarget = pmrem.fromScene(envScene, 0.06);
    this.scene.environment = this.environmentTarget.texture;
    this.scene.environmentIntensity = 0.25;
    envScene.dispose();
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 30);
    this.camera.position.set(0, 1.35, 2.55);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.78, 0);
    this.controls.enableDamping = !this.isSoftwareGl;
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
    const trim = new THREE.Mesh(new THREE.TorusGeometry(0.73, 0.018, 10, 36), brassMat);
    trim.rotation.x = Math.PI / 2;
    trim.position.y = -0.005;
    this.pedestal.add(disc, trim);
    this.scene.add(this.pedestal);

    this.setCatConfig(initialConfig);

    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.startLoop();
  }

  setCatConfig(config: CatConfig): void {
    if (this.catRig) {
      this.scene.remove(this.catRig.root);
      disposeCatRig(this.catRig);
    }
    this.catRig = buildCatRig(config);
    this.catRig.root.position.set(0, 0, 0);
    this.scene.add(this.catRig.root);
    this.renderer.render(this.scene, this.camera);
  }

  setToolMode(mode: 'orbit' | 'paint'): void {
    this.toolMode = mode;
    this.controls.enabled = mode === 'orbit';
    this.renderer.domElement.style.cursor = mode === 'paint' ? 'crosshair' : 'grab';
  }

  setBrush(color: string, radius: number): void {
    this.brushColor = color;
    this.brushRadius = radius;
  }

  resetCamera(): void {
    this.camera.position.set(0, 1.35, 2.55);
    this.controls.target.set(0, 0.78, 0);
    this.controls.update();
  }

  private tryPaintAt(e: PointerEvent): void {
    if (!this.catRig) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.ndc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.ndc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.ndc, this.camera);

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
    }
  };

  private onPointerMove = (e: PointerEvent) => {
    if (this.toolMode === 'paint' && this.isPainting) {
      this.tryPaintAt(e);
    }
  };

  private onPointerUp = () => {
    this.isPainting = false;
  };

  private handleResize(): void {
    if (this.disposed) return;
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 540;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private afterDraw(cb: () => void): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (!gl || typeof gl.fenceSync !== 'function') {
      this.frameId = window.setTimeout(cb, 90);
      return;
    }
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const poll = () => {
      if (this.disposed) {
        if (sync) gl.deleteSync(sync);
        return;
      }
      const st = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
      if (st === gl.UNSIGNALED) {
        this.frameId = window.setTimeout(poll, 8);
      } else {
        if (sync) gl.deleteSync(sync);
        this.frameId = window.setTimeout(cb, 24);
      }
    };
    this.frameId = window.setTimeout(poll, 8);
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
      this.lastTime = now;
      this.elapsed += dt;

      if (this.catRig) {
        updateCatIdleAnimation(this.catRig, this.elapsed, 0, false);
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);

      if (this.isSoftwareGl) this.afterDraw(tick);
      else this.frameId = requestAnimationFrame(tick);
    };
    if (this.isSoftwareGl) this.frameId = window.setTimeout(tick, 16);
    else this.frameId = requestAnimationFrame(tick);
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    this.controls.dispose();
    if (this.catRig) disposeCatRig(this.catRig);
    this.pedestal.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.geometry.dispose();
        for (const m of [mesh.material].flat()) m.dispose();
      }
    });
    this.environmentTarget.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
