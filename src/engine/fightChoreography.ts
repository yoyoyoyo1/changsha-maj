import * as THREE from 'three/webgpu';
import { setCatRestPose, type CatRig } from './catModel';
import { teahouseAudio } from './audio';
import { barkOpen, createDogRig, loadDogTemplate, type DogRig, type DogTemplate } from './dogModel';
import type { FightEvent, TauntId } from '../shared/types';
import {
  applyStandoffPose,
  standoffGulpStarts,
  standoffPlacement,
  standoffPose,
  standoffRoute,
  standoffYowlStarts,
  STANDOFF_TOTAL,
  type StandoffRole,
  type StandoffRoute,
} from './catStandoff';

export interface ActiveFightState {
  event: FightEvent;
  elapsed: number;
  attackerLocalSeat: number | null; // 0..3 or null if spectator
  targetLocalSeat: number | null;
  /** 丢纸团：被误会的邻座（本地座位号） */
  blameLocalSeat: number | null;
  /** 丢纸团：出手瞬间纸团的世界坐标 */
  paperFrom: THREE.Vector3 | null;
  /** 丢纸团：这一招用到的纸团 */
  paperBall: PaperBall | null;
  attackerSpecId?: string;
  targetSpecId?: string;
  impactFired: boolean;
  flurryCount: number;
  brawlStarted: boolean;
  lastStepTime: number;
}

export interface ActiveTauntState {
  actorKey: string; // 'seat:0'..'seat:3' or 'spec:<id>'
  tauntId: TauntId;
  elapsed: number;
  duration: number;
}

interface SplashParticle {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  colorHex: number;
  life: number;
  maxLife: number;
}

interface ComicBurst {
  group: THREE.Group;
  life: number;
  maxLife: number;
}

// Seat resting positions in local rotated coordinates (0=bottom, 1=right, 2=top, 3=left)
// 圆凳座垫中心 0.675，厚 0.055。猫的原点在前爪和后腿的支撑面。
const SEAT_Y = 0.675 + 0.055 / 2;
export const SEAT_POSITIONS: [number, number, number][] = [
  [0, SEAT_Y, 1.98],
  [1.98, SEAT_Y, 0],
  [0, SEAT_Y, -1.98],
  [-1.98, SEAT_Y, 0],
];

export const SEAT_FACING_Y: number[] = [
  Math.PI, // Bottom faces -Z
  -Math.PI / 2, // Right faces -X
  0, // Top faces +Z
  Math.PI / 2, // Left faces +X
];

// Rim waypoints strictly along the outer mahogany rail (radius 1.24, NEVER entering green felt < 1.12!)
const RIM_ANCHORS: THREE.Vector3[] = [
  new THREE.Vector3(0, 1.13, 1.24), // 0: South rim center
  new THREE.Vector3(1.24, 1.13, 1.24), // 1: SE corner
  new THREE.Vector3(1.24, 1.13, 0), // 2: East rim center
  new THREE.Vector3(1.24, 1.13, -1.24), // 3: NE corner
  new THREE.Vector3(0, 1.13, -1.24), // 4: North rim center
  new THREE.Vector3(-1.24, 1.13, -1.24), // 5: NW corner
  new THREE.Vector3(-1.24, 1.13, 0), // 6: West rim center
  new THREE.Vector3(-1.24, 1.13, 1.24), // 7: SW corner
];

function buildRimPath(fromSeat: number, toSeat: number, out: THREE.Vector3[] = []): THREE.Vector3[] {
  out.length = 0;
  const startIdx = fromSeat * 2;
  const endIdx = toSeat * 2;
  const cwDist = (endIdx - startIdx + 8) % 8;
  const ccwDist = (startIdx - endIdx + 8) % 8;
  const step = cwDist <= ccwDist ? 1 : -1;
  const count = Math.min(cwDist, ccwDist);
  for (let i = 0; i <= count; i++) {
    const idx = (startIdx + i * step + 8) % 8;
    out.push(RIM_ANCHORS[idx]);
  }
  return out;
}

function samplePolyline(pts: THREE.Vector3[], t: number, out: THREE.Vector3): THREE.Vector3 {
  if (pts.length === 0) return out.set(0, 1.13, 1.24);
  if (pts.length === 1) return out.copy(pts[0]);
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (pts.length - 1);
  const idx = Math.min(pts.length - 2, Math.floor(scaled));
  const localT = scaled - idx;
  return out.lerpVectors(pts[idx], pts[idx + 1], localT);
}

/** 从座位 from 正前方转向座位 to 所需的偏航角（-π..π） */
function seatRelYaw(from: number, to: number): number {
  const a = SEAT_POSITIONS[from];
  const b = SEAT_POSITIONS[to];
  let rel = Math.atan2(b[0] - a[0], b[2] - a[2]) - SEAT_FACING_Y[from];
  while (rel > Math.PI) rel -= Math.PI * 2;
  while (rel < -Math.PI) rel += Math.PI * 2;
  return rel;
}

/** 本地座位 1 在右、3 在左，用于声像 */
const SEAT_PAN = [0, 0.5, 0, -0.5];

/** 狗叫时间轴（秒）：变身烟雾 → 狗狗连叫 → 变回猫；总长与服务器 DOG_BARK_MS 一致 */
const DOG_POOF_IN = 0.3;
const DOG_POOF_OUT = 3.85;
const DOG_END = 4.2;
const DOG_BARKS = [0.62, 0.95, 1.5, 1.82, 2.4, 2.72, 3.25];

interface StandoffState {
  opponent: number;
  role: StandoffRole;
  elapsed: number;
  /** 自己和对手各自上桌贴脸的路线 */
  route: StandoffRoute;
  opponentRoute: StandoffRoute;
}

interface PaperBall {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  life: number;
}

/** 揉皱的纸团：二十面体顶点按方向做确定性起伏，平直着色显出折痕 */
function createPaperBallGeometry(): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(0.075, 1);
  const p = geo.attributes.position;
  const v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    const n = Math.sin(v.x * 91 + v.y * 37) * Math.cos(v.z * 73 - v.x * 19);
    v.multiplyScalar(1 + 0.22 * n);
    p.setXYZ(i, v.x, v.y, v.z);
  }
  geo.computeVertexNormals();
  return geo;
}

function createComicTextSprite(text: string, color: string): THREE.Sprite {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 96;
  const ctx = c.getContext('2d')!;
  ctx.font = '900 64px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineWidth = 10;
  ctx.strokeStyle = '#1b110c';
  ctx.strokeText(text, 128, 52);
  ctx.fillStyle = color;
  ctx.fillText(text, 128, 52);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  sprite.scale.set(0.62, 0.23, 1);
  return sprite;
}

function createComicSymbolSprite(symbol: string, color: string): THREE.Sprite {
  const c = document.createElement('canvas');
  c.width = 96;
  c.height = 96;
  const ctx = c.getContext('2d')!;
  ctx.font = '900 68px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineWidth = 10;
  ctx.strokeStyle = '#1b110c';
  ctx.strokeText(symbol, 48, 52);
  ctx.fillStyle = color;
  ctx.fillText(symbol, 48, 52);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(0.45, 0.45, 1);
  return sprite;
}

export class FightChoreographer {
  private scene: THREE.Scene;
  private activeFights: ActiveFightState[] = [];
  private activeTaunts = new Map<string, ActiveTauntState>();
  private dizzyTimers = new Map<string, number>(); // catKey -> remaining seconds
  private wetTimers = new Map<string, number>();
  private cupTipTimers: [number, number, number, number] = [0, 0, 0, 0];

  // Pooled 3D VFX meshes (InstancedMesh for splash/confetti + shared geometry/material for comic bursts)
  private splashInst: THREE.InstancedMesh;
  private splashPool: SplashParticle[] = [];
  private burstSpikeGeo: THREE.ConeGeometry;
  private burstInnerMat: THREE.MeshBasicMaterial;
  private burstOuterMats = new Map<number, THREE.MeshBasicMaterial>();
  private comicBursts: ComicBurst[] = [];
  private dustCloudGroup: THREE.Group;
  private dustPuffs: THREE.Mesh[] = [];
  private dustLimbs: THREE.Mesh[] = [];
  private dustSymbols: THREE.Sprite[] = [];
  private dustTimer = 0;

  // Reusable 3D cartoon mouse prop for "丢大老鼠" (throw_mouse)
  private mouseProp: THREE.Group;
  private mouseTailPivot: THREE.Group;

  // 丢纸团与两猫对峙
  private standoffs = new Map<number, StandoffState>();
  private paperBallGeo = createPaperBallGeometry();
  private paperBallMat = new THREE.MeshStandardMaterial({ color: 0xf2ede2, roughness: 0.92, flatShading: true });
  private paperBalls: PaperBall[] = [];
  private questionSprites: THREE.Sprite[] = [];
  private yowlSprites: THREE.Sprite[] = [];
  /** 每个座位本帧是否需要显示“?”（由打架脚本或对峙设置） */
  private questionShown = [0, 0, 0, 0];
  /** 每个本地座位一只狗狗，第一次变身时才创建；都复制自同一只原件（共用网格与材质） */
  private dogs: (DogRig | null)[] = [null, null, null, null];
  private dogTemplate: DogTemplate | null = null;
  private dogLoading = false;
  private disposed = false;

  // Per-frame scratch objects (zero update() heap allocations)
  private _v1 = new THREE.Vector3();
  private _v2 = new THREE.Vector3();
  private _v3 = new THREE.Vector3();
  private _v4 = new THREE.Vector3();
  private _v5 = new THREE.Vector3();
  private _rimPathBuf: THREE.Vector3[] = [];
  private _tmpPos = new THREE.Vector3();
  private _tmpQuat = new THREE.Quaternion();
  private _tmpScale = new THREE.Vector3();
  private _tmpMat = new THREE.Matrix4();
  private _tmpColor = new THREE.Color();
  public cameraTrauma = 0;

  constructor(scene: THREE.Scene) {
    this.scene = scene;

    // 42 颗泼茶水花/庆祝彩纸合批为 1 个 InstancedMesh（42 -> 0/1 Draw Call）
    const SPLASH_CAPACITY = 42;
    const dropGeo = new THREE.SphereGeometry(0.038, 6, 6);
    const dropMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.splashInst = new THREE.InstancedMesh(dropGeo, dropMat, SPLASH_CAPACITY);
    this.splashInst.frustumCulled = false;
    this.splashInst.count = 0;
    this.splashInst.visible = false;
    this.splashInst.updateMatrix();
    this.splashInst.matrixAutoUpdate = false;
    for (let i = 0; i < SPLASH_CAPACITY; i++) {
      this.splashInst.setColorAt(i, this._tmpColor.setHex(0xc27b26));
      this.splashPool.push({ x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, colorHex: 0xc27b26, life: 0, maxLife: 0.7 });
    }
    if (this.splashInst.instanceColor) this.splashInst.instanceColor.needsUpdate = true;
    this.scene.add(this.splashInst);

    // 共享撞击星芒几何与材质，避免每次打耳光动态创建/销毁管线资源
    this.burstSpikeGeo = new THREE.ConeGeometry(0.075, 0.34, 4);
    this.burstInnerMat = new THREE.MeshBasicMaterial({ color: 0xe63946 });

    // Build reusable Cartoon White Dust-Cloud Brawl Sphere (卡通烟尘球扭打!)
    this.dustCloudGroup = new THREE.Group();
    this.dustCloudGroup.visible = false;
    const puffMat = new THREE.MeshStandardMaterial({
      color: 0xf6f3ec,
      roughness: 0.92,
      metalness: 0,
    });
    const puffGeo = new THREE.SphereGeometry(0.46, 12, 10);
    for (let i = 0; i < 11; i++) {
      const p = new THREE.Mesh(puffGeo, puffMat);
      const a = (i / 11) * Math.PI * 2;
      p.position.set(Math.cos(a) * 0.42, (i % 3) * 0.24 - 0.12, Math.sin(a) * 0.42);
      p.scale.setScalar(0.75 + (i % 4) * 0.16);
      this.dustCloudGroup.add(p);
      this.dustPuffs.push(p);
    }
    // Jutting flailing cat paws & tails poking out of the dust cloud!
    const limbGeo = new THREE.CapsuleGeometry(0.08, 0.36, 6, 8);
    const limbColors = [0xe59442, 0xf6f2eb, 0x3b3532, 0x768290];
    for (let i = 0; i < 6; i++) {
      const lm = new THREE.Mesh(
        limbGeo,
        new THREE.MeshStandardMaterial({ color: limbColors[i % limbColors.length], roughness: 0.85 }),
      );
      this.dustCloudGroup.add(lm);
      this.dustLimbs.push(lm);
    }
    // Floating comic brawl symbols (# ! ? *)
    const symConfigs: [string, string][] = [
      ['#', '#ff4d4f'],
      ['!', '#ffd644'],
      ['?', '#4fc3f7'],
      ['*', '#ff8a3d'],
      ['啪', '#ff5c77'],
    ];
    for (const [sym, col] of symConfigs) {
      const sp = createComicSymbolSprite(sym, col);
      this.dustCloudGroup.add(sp);
      this.dustSymbols.push(sp);
    }
    this.scene.add(this.dustCloudGroup);

    // Build reusable 3D Cartoon Grey Mouse Prop (丢大老鼠!)
    this.mouseProp = new THREE.Group();
    this.mouseProp.visible = false;
    const mouseFurMat = new THREE.MeshStandardMaterial({ color: 0x868d98, roughness: 0.88, metalness: 0 });
    const mousePinkMat = new THREE.MeshStandardMaterial({ color: 0xf093a7, roughness: 0.78, metalness: 0 });
    const mouseEyeMat = new THREE.MeshStandardMaterial({ color: 0x161414, roughness: 0.35, metalness: 0 });

    const body = new THREE.Mesh(new THREE.SphereGeometry(0.115, 14, 12), mouseFurMat);
    body.scale.set(0.95, 0.78, 1.38);
    this.mouseProp.add(body);

    const snout = new THREE.Mesh(new THREE.ConeGeometry(0.068, 0.14, 12), mouseFurMat);
    snout.rotation.x = Math.PI / 2;
    snout.position.set(0, -0.01, 0.165);
    this.mouseProp.add(snout);

    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.024, 10, 8), mousePinkMat);
    nose.position.set(0, -0.01, 0.235);
    this.mouseProp.add(nose);

    const earGeo = new THREE.SphereGeometry(0.064, 12, 10);
    const innerEarGeo = new THREE.SphereGeometry(0.044, 10, 8);
    for (const side of [-1, 1]) {
      const ear = new THREE.Mesh(earGeo, mouseFurMat);
      ear.scale.set(1, 1, 0.38);
      ear.position.set(side * 0.088, 0.085, 0.055);
      ear.rotation.y = side * 0.28;
      this.mouseProp.add(ear);

      const inner = new THREE.Mesh(innerEarGeo, mousePinkMat);
      inner.scale.set(1, 1, 0.42);
      inner.position.set(side * 0.088, 0.085, 0.068);
      inner.rotation.y = side * 0.28;
      this.mouseProp.add(inner);

      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.018, 8, 8), mouseEyeMat);
      eye.position.set(side * 0.052, 0.025, 0.132);
      this.mouseProp.add(eye);
    }

    this.mouseTailPivot = new THREE.Group();
    this.mouseTailPivot.position.set(0, -0.015, -0.145);
    const tailSeg1 = new THREE.Mesh(new THREE.CapsuleGeometry(0.014, 0.15, 4, 8), mousePinkMat);
    tailSeg1.rotation.x = Math.PI / 2 + 0.25;
    tailSeg1.position.set(0, 0.02, -0.08);
    this.mouseTailPivot.add(tailSeg1);
    const tailSeg2 = new THREE.Mesh(new THREE.CapsuleGeometry(0.01, 0.14, 4, 8), mousePinkMat);
    tailSeg2.rotation.x = Math.PI / 2 - 0.35;
    tailSeg2.position.set(0.03, 0.05, -0.2);
    this.mouseTailPivot.add(tailSeg2);
    this.mouseProp.add(this.mouseTailPivot);
    this.mouseProp.scale.setScalar(1.22);
    this.scene.add(this.mouseProp);

    for (let i = 0; i < 4; i++) {
      const q = createComicSymbolSprite('?', '#4fc3f7');
      q.scale.set(0.32, 0.32, 1);
      q.visible = false;
      this.questionSprites.push(q);
      const y = createComicTextSprite('啊呜~', '#ff7a59');
      y.visible = false;
      this.yowlSprites.push(y);
      this.scene.add(q, y);
    }
  }

  /** 对峙中的座位（只叠加姿态，不算忙碌） */
  isSeatInStandoff(localSeat: number): boolean {
    return this.standoffs.has(localSeat);
  }

  private startStandoff(accuser: number, accused: number): void {
    const route = (seat: number, other: number) =>
      standoffRoute(SEAT_POSITIONS[seat], SEAT_FACING_Y[seat], SEAT_POSITIONS[other]);
    const accuserRoute = route(accuser, accused);
    const accusedRoute = route(accused, accuser);
    this.standoffs.set(accuser, {
      opponent: accused, role: 'accuser', elapsed: 0, route: accuserRoute, opponentRoute: accusedRoute,
    });
    this.standoffs.set(accused, {
      opponent: accuser, role: 'accused', elapsed: 0, route: accusedRoute, opponentRoute: accuserRoute,
    });
  }

  /** 推进对峙计时，在嚎叫和咽口水的时刻播放音效 */
  private updateStandoffTimers(dt: number): void {
    for (const [seat, s] of this.standoffs) {
      const prev = s.elapsed;
      s.elapsed += dt;
      const crossed = (at: number) => prev < at && s.elapsed >= at;
      const pan = SEAT_PAN[seat];
      for (const at of standoffYowlStarts(s.role)) {
        if (crossed(at)) teahouseAudio.playYowl(pan, s.role === 'accuser' ? 1 : 0.88);
      }
      for (const at of standoffGulpStarts(s.role)) {
        if (crossed(at)) teahouseAudio.playGulp(pan);
      }
      if (s.elapsed >= STANDOFF_TOTAL) this.standoffs.delete(seat);
    }
  }

  /**
   * 丢纸团：出手(0–0.3s) → 纸团飞过去砸头(0.3–0.85s) → 被砸的猫一缩，左右张望后瞪住邻座(至 2.5s)
   * → 两猫进入对峙。丢纸团的猫出手后假装若无其事看向别处。返回 true 表示脚本结束。
   */
  private updatePaperBallFight(f: ActiveFightState, attRig: CatRig, tgtRig: CatRig): boolean {
    const WIND = 0.3;
    const IMPACT = 0.85;
    const END = 2.5;
    const t = f.elapsed;
    const tgtSeat = f.targetLocalSeat!;
    const smooth = THREE.MathUtils.smootherstep;

    // 丢纸团的猫
    const attYaw = f.attackerLocalSeat !== null ? seatRelYaw(f.attackerLocalSeat, tgtSeat) : 0;
    if (t < WIND) {
      const p = smooth(t, 0, WIND);
      attRig.rightArm.rotation.set(-0.26 - 1.35 * p, 0, -0.06 - 0.2 * p);
      if (f.attackerLocalSeat !== null) attRig.headGroup.rotation.y = attYaw * 0.8;
      attRig.express(0.32, 0.45, 0);
    } else if (t < IMPACT) {
      const p = smooth(t, WIND, WIND + 0.25);
      attRig.rightArm.rotation.set(-1.61 + 1.05 * p, 0, -0.26 + 0.2 * p);
      if (f.attackerLocalSeat !== null) attRig.headGroup.rotation.y = attYaw * 0.8;
      attRig.express(0.32, 0.45, 0);
    } else {
      // 若无其事：扭头看别处、眯眼、嘟嘴吹口哨
      const p = smooth(t, IMPACT, IMPACT + 0.5);
      if (f.attackerLocalSeat !== null) attRig.headGroup.rotation.y = THREE.MathUtils.lerp(attYaw * 0.8, -attYaw * 0.5, p);
      attRig.headGroup.rotation.x = -0.12 * p;
      attRig.express(0.55 * p, 0.25, 0.18 * p);
    }

    // 纸团飞行：从出手点高抛到被砸猫的脸前（停在头表面外，不陷进脸里）
    const head = tgtRig.headGroup.getWorldPosition(this._v3);
    if (f.paperFrom) head.addScaledVector(this._v4.subVectors(f.paperFrom, head).setY(0).normalize(), 0.3);
    if (t >= WIND && t < IMPACT) {
      if (!f.paperFrom) f.paperFrom = attRig.rightWrist.getWorldPosition(new THREE.Vector3());
      if (!f.paperBall) f.paperBall = this.acquirePaperBall();
      const ball = f.paperBall;
      const p = (t - WIND) / (IMPACT - WIND);
      ball.mesh.visible = true;
      ball.mesh.scale.setScalar(1);
      ball.mesh.position.lerpVectors(f.paperFrom, head, p);
      ball.mesh.position.y += Math.sin(p * Math.PI) * 0.55;
      ball.mesh.rotation.set(p * 9, p * 6, 0);
    }
    if (t >= IMPACT && !f.impactFired) {
      f.impactFired = true;
      teahouseAudio.playPaperBonk(SEAT_PAN[tgtSeat]);
      this.spawnComicStarburst(this._v4.copy(head).setY(head.y + 0.18), 0xf6efe2);
      // 纸团从头上弹开，落向桌心一侧
      const ball = f.paperBall;
      if (ball) {
        ball.life = 0;
        ball.mesh.position.copy(head).setY(head.y + 0.16);
        const inward = this._v4.set(-head.x, 0, -head.z).normalize();
        ball.vel.set(inward.x * 0.9, 1.3, inward.z * 0.9);
      }
    }

    // 被砸的猫：一缩 → 左右张望 → 瞪住邻座
    if (t >= IMPACT) {
      const u = t - IMPACT;
      const blame = f.blameLocalSeat;
      const toBlame = blame !== null ? THREE.MathUtils.clamp(seatRelYaw(tgtSeat, blame) * 0.85, -1, 1) : 0;
      if (u < 0.35) {
        const q = Math.sin((u / 0.35) * Math.PI);
        tgtRig.headGroup.rotation.x = -0.26 * q;
        tgtRig.leftEar.rotation.x = -0.7 * q;
        tgtRig.rightEar.rotation.x = -0.7 * q;
        tgtRig.express(1, -0.4, 0.12);
      } else {
        const v = u - 0.35;
        const yaw = v < 0.45 ? THREE.MathUtils.lerp(0, -0.7 * toBlame, smooth(v, 0, 0.45))
          : THREE.MathUtils.lerp(-0.7 * toBlame, toBlame, smooth(v, 0.45, 0.95));
        tgtRig.headGroup.rotation.y = yaw;
        tgtRig.headGroup.rotation.z = 0.16 * Math.sin(v * 7) * (1 - smooth(v, 0.8, 1.1));
        const narrow = smooth(v, 0.95, 1.3);
        tgtRig.express(-0.05 + 0.4 * narrow, -0.6 * narrow, 0);
        if (v < 0.95) this.questionShown[tgtSeat] = 1;
        tgtRig.angerMark.visible = v > 1.0;
      }
    }

    if (t < END) return false;
    if (f.blameLocalSeat !== null && f.blameLocalSeat !== tgtSeat) this.startStandoff(tgtSeat, f.blameLocalSeat);
    return true;
  }

  /**
   * 狗叫：猫“噗”地冒一团白烟变成白狗，张大嘴连叫几声（耳朵乱甩、尾巴狂摇、头上蹦“汪!”），
   * 再冒一团烟变回猫。返回 true 表示脚本结束。
   */
  private updateDogBark(f: ActiveFightState, rig: CatRig, seat: number): boolean {
    const t = f.elapsed;
    const head = rig.headGroup.getWorldPosition(this._v3);
    if (!f.impactFired) {
      f.impactFired = true;
      this.spawnPoof(head);
    }
    if (t < DOG_POOF_IN) {
      // 变身前一缩、眯眼
      const p = t / DOG_POOF_IN;
      rig.bodyPivot.position.y = -0.04 * p;
      rig.express(0.8, -0.2, 0.2);
      return false;
    }
    if (t >= DOG_POOF_OUT) {
      if (!f.brawlStarted) {
        f.brawlStarted = true;
        this.spawnPoof(head);
      }
      return t >= DOG_END;
    }

    // 模型还没下载完就先不变（猫留在原地），下载好后的下一次狗叫再变
    const template = this.ensureDogTemplate();
    if (!template) return false;
    let dog = this.dogs[seat];
    if (!dog) {
      dog = createDogRig(template);
      this.scene.add(dog.root);
      this.dogs[seat] = dog;
    }
    rig.root.visible = false;
    dog.root.visible = true;
    dog.root.position.set(...SEAT_POSITIONS[seat]);
    dog.root.rotation.set(0, SEAT_FACING_Y[seat], 0);

    // 弹出带回弹，结束前缩回
    const u = Math.min(1, (t - DOG_POOF_IN) / 0.22);
    const pop = 1 + 2.2 * Math.pow(u - 1, 3) + 1.2 * Math.pow(u - 1, 2);
    const shrink = THREE.MathUtils.smoothstep(t, DOG_POOF_OUT - 0.15, DOG_POOF_OUT);
    dog.body.scale.setScalar(Math.max(0.01, pop * (1 - shrink)));

    // 到点就叫一声
    while (f.flurryCount < DOG_BARKS.length && t >= DOG_BARKS[f.flurryCount]) {
      f.flurryCount++;
      teahouseAudio.playBark(SEAT_PAN[seat], 0.92 + Math.random() * 0.16);
    }
    const since = f.flurryCount > 0 ? t - DOG_BARKS[f.flurryCount - 1] : -1;
    const open = barkOpen(since);
    const flop = since >= 0 ? 0.3 * Math.sin(since * 19) * Math.exp(-since * 5) : 0;

    // 每声叫时身子往前一冲
    dog.body.position.z = 0.05 * open;
    dog.update(Math.max(0, t - f.lastStepTime), open, flop, t);
    f.lastStepTime = t;

    // 头顶“汪!”：每声弹出、上飘、淡出
    const text = dog.barkText;
    text.visible = since >= 0 && since < 0.45;
    if (text.visible) {
      const s = 0.8 + 0.4 * Math.min(1, since / 0.08);
      text.scale.set(0.42 * s, 0.21 * s, 1);
      text.position.set((f.flurryCount % 2 ? 1 : -1) * 0.14, 1.38 + since * 0.3, 0.3);
      text.material.opacity = 1 - since / 0.45;
    }
    return false;
  }

  /** 狗狗模型只下载一次，不放进场景，各座位用复制品；还没下载完返回 null */
  private ensureDogTemplate(): DogTemplate | null {
    if (!this.dogTemplate && !this.dogLoading) {
      this.dogLoading = true;
      loadDogTemplate()
        .then((tpl) => {
          if (this.disposed) tpl.dispose();
          else this.dogTemplate = tpl;
        })
        .catch((err) => console.warn('[dog] 狗狗模型加载失败', err))
        .finally(() => {
          this.dogLoading = false;
        });
    }
    return this.dogTemplate;
  }

  /** 变身用的一团白烟：一圈慢速白色粒子 + 白色爆炸星 */
  private spawnPoof(pos: THREE.Vector3): void {
    this.spawnComicStarburst(this._v4.copy(pos), 0xffffff);
    let spawned = 0;
    for (const p of this.splashPool) {
      if (p.life > 0) continue;
      const a = (spawned / 16) * Math.PI * 2;
      p.colorHex = 0xf4f1ea;
      p.x = pos.x;
      p.y = pos.y - 0.1;
      p.z = pos.z;
      p.vx = Math.cos(a) * 1.1;
      p.vy = 1.4 + Math.random() * 0.6;
      p.vz = Math.sin(a) * 1.1;
      p.life = 0.001;
      p.maxLife = 0.45;
      if (++spawned >= 16) break;
    }
    teahouseAudio.playPaperBonk();
  }

  /** 取一个空闲纸团（飞行中 life = -2，落地后计时 life ≥ 0，空闲 life = -1） */
  private acquirePaperBall(): PaperBall {
    let ball = this.paperBalls.find((b) => b.life === -1);
    if (!ball) {
      const mesh = new THREE.Mesh(this.paperBallGeo, this.paperBallMat);
      mesh.castShadow = true;
      mesh.visible = false;
      this.scene.add(mesh);
      ball = { mesh, vel: new THREE.Vector3(), life: -1 };
      this.paperBalls.push(ball);
    }
    ball.life = -2;
    return ball;
  }

  /** 纸团落到桌面或地板上弹两下，停一会儿后缩小消失 */
  private updatePaperBalls(dt: number): void {
    for (const b of this.paperBalls) {
      if (b.life < 0) continue;
      b.life += dt;
      b.vel.y -= 6.5 * dt;
      b.mesh.position.addScaledVector(b.vel, dt);
      const p = b.mesh.position;
      const floor = Math.abs(p.x) < 1.3 && Math.abs(p.z) < 1.3 ? 1.1 : 0.05;
      if (p.y < floor) {
        p.y = floor;
        b.vel.y = Math.abs(b.vel.y) * 0.35;
        b.vel.x *= 0.6;
        b.vel.z *= 0.6;
      }
      b.mesh.rotation.x += b.vel.length() * dt * 8;
      if (b.life > 2.2) b.mesh.scale.setScalar(Math.max(0, 1 - (b.life - 2.2) / 0.4));
      if (b.life > 2.6) {
        b.life = -1;
        b.mesh.visible = false;
      }
    }
  }

  isSeatBusy(localSeat: number): boolean {
    const key = `seat:${localSeat}`;
    if (this.activeTaunts.has(key)) return true;
    for (const f of this.activeFights) {
      if (f.attackerLocalSeat === localSeat || f.targetLocalSeat === localSeat) return true;
    }
    return false;
  }

  isSpectatorBusy(specId: string): boolean {
    const key = `spec:${specId}`;
    if (this.activeTaunts.has(key)) return true;
    for (const f of this.activeFights) {
      if (f.attackerSpecId === specId || f.targetSpecId === specId) return true;
    }
    return false;
  }

  startFight(
    event: FightEvent,
    attackerLocalSeat: number | null,
    targetLocalSeat: number | null,
    attackerSpecId?: string,
    targetSpecId?: string,
    blameLocalSeat: number | null = null,
  ): void {
    // Avoid duplicates
    if (this.activeFights.some((f) => f.event.id === event.id)) return;
    const isDog = event.move === 'dog_bark';
    this.activeFights.push({
      event: { ...event },
      elapsed: 0,
      attackerLocalSeat: isDog ? null : attackerLocalSeat,
      targetLocalSeat,
      blameLocalSeat,
      paperFrom: null,
      paperBall: null,
      attackerSpecId: isDog ? undefined : attackerSpecId,
      targetSpecId,
      impactFired: false,
      flurryCount: 0,
      brawlStarted: false,
      lastStepTime: 0,
    });
    teahouseAudio.playPawStep();
  }

  resolveFight(event: FightEvent): void {
    const f = this.activeFights.find((x) => x.event.id === event.id);
    if (f) {
      f.event.outcome = event.outcome;
      f.event.resolvedAt = event.resolvedAt;
    }
  }

  startTaunt(actorKey: string, tauntId: TauntId, worldPos?: THREE.Vector3): void {
    this.activeTaunts.set(actorKey, {
      actorKey,
      tauntId,
      elapsed: 0,
      duration: 2.3,
    });
    teahouseAudio.playTauntSound(tauntId);
    if ((tauntId === 'cheer_confetti' || tauntId === 'win_spin') && worldPos) {
      this.spawnConfetti(worldPos);
    }
  }

  spawnComicStarburst(pos: THREE.Vector3, colorHex = 0xffd147): void {
    const g = new THREE.Group();
    g.position.copy(pos);
    let mat = this.burstOuterMats.get(colorHex);
    if (!mat) {
      mat = new THREE.MeshBasicMaterial({ color: colorHex });
      this.burstOuterMats.set(colorHex, mat);
    }
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      const spike = new THREE.Mesh(this.burstSpikeGeo, i % 2 === 0 ? mat : this.burstInnerMat);
      spike.position.set(Math.cos(a) * 0.12, Math.sin(a) * 0.12, 0);
      spike.rotation.z = a - Math.PI / 2;
      spike.updateMatrix();
      spike.matrixAutoUpdate = false;
      g.add(spike);
    }
    this.scene.add(g);
    this.comicBursts.push({ group: g, life: 0, maxLife: 0.42 });
  }

  spawnTeaSplash(origin: THREE.Vector3, targetPos: THREE.Vector3): void {
    const dir = this._v1.subVectors(targetPos, origin).normalize();
    let spawned = 0;
    for (const p of this.splashPool) {
      if (p.life > 0) continue;
      p.colorHex = 0xc47e28;
      p.x = origin.x;
      p.y = origin.y + 0.12;
      p.z = origin.z;
      p.vx = dir.x * (2.6 + Math.random() * 1.4) + (Math.random() - 0.5) * 0.7;
      p.vy = 1.6 + Math.random() * 1.1;
      p.vz = dir.z * (2.6 + Math.random() * 1.4) + (Math.random() - 0.5) * 0.7;
      p.life = 0.001;
      p.maxLife = 0.65;
      spawned++;
      if (spawned >= 18) break;
    }
  }

  spawnConfetti(origin: THREE.Vector3): void {
    const colors = [0xff4d6d, 0xffd166, 0x06d6a0, 0x4ea8de, 0xf77f00];
    let spawned = 0;
    for (const p of this.splashPool) {
      if (p.life > 0) continue;
      p.colorHex = colors[spawned % colors.length];
      p.x = origin.x;
      p.y = origin.y + 1.35;
      p.z = origin.z;
      const a = Math.random() * Math.PI * 2;
      const spd = 1.2 + Math.random() * 1.8;
      p.vx = Math.cos(a) * spd;
      p.vy = 2.4 + Math.random() * 1.8;
      p.vz = Math.sin(a) * spd;
      p.life = 0.001;
      p.maxLife = 1.1;
      spawned++;
      if (spawned >= 20) break;
    }
  }

  update(
    dt: number,
    elapsed: number,
    seatRigs: (CatRig | null)[],
    spectatorRigs: Map<string, CatRig>,
    teacups: THREE.Group[],
    camera: THREE.Camera,
    spectatorHomes?: Map<string, THREE.Vector3>,
  ): void {
    // Decay camera shake trauma & hide reusable mouse prop until an active throw_mouse positions it
    this.cameraTrauma = Math.max(0, this.cameraTrauma - dt * 1.8);
    this.mouseProp.visible = false;
    this.questionShown.fill(0);
    this.updateStandoffTimers(dt);
    this.updatePaperBalls(dt);
    // 狗狗只在变身脚本里逐帧显示，脚本被中途移除时不会残留
    for (const d of this.dogs) if (d) d.root.visible = false;

    // 重置坐姿基础骨骼，保留空闲态猫咪平滑视线与手臂待机（仅忙碌中的打架/嘲讽座位归零以便脚本精确摆姿）
    for (let i = 0; i < 4; i++) {
      const rig = seatRigs[i];
      if (!rig) continue;
      rig.root.visible = true;
      rig.root.position.set(...SEAT_POSITIONS[i]);
      rig.root.rotation.set(0, SEAT_FACING_Y[i], 0);
      rig.bodyPivot.position.set(0, 0, 0);
      rig.bodyPivot.rotation.set(0, 0, 0);
      rig.torsoGroup.rotation.set(0, 0, 0);
      rig.leftEar.rotation.x = 0;
      rig.rightEar.rotation.x = 0;
      rig.tailPivot.rotation.set(0, 0, 0);
      rig.tailTip.rotation.set(0, 0, 0);
      rig.angerMark.visible = false;
      rig.heartMark.visible = false;

      if (this.isSeatBusy(i)) {
        rig.headGroup.rotation.set(0, 0, 0);
        setCatRestPose(rig);
      }

      // 眩晕与甩水计时倒数（实际姿态在待机动画之后叠加，避免被待机覆写）
      const key = `seat:${i}`;
      const dizzy = this.dizzyTimers.get(key) ?? 0;
      if (dizzy > 0) {
        this.dizzyTimers.set(key, Math.max(0, dizzy - dt));
        rig.dizzyStars.visible = true;
        rig.dizzyStars.rotation.y = elapsed * 5.2;
        rig.cheekPawPrint.visible = true;
      } else {
        rig.dizzyStars.visible = false;
        rig.cheekPawPrint.visible = false;
      }

      const wet = this.wetTimers.get(key) ?? 0;
      if (wet > 0) {
        this.wetTimers.set(key, Math.max(0, wet - dt));
      }
    }

    // Update teacup tip/auto-recovery timers
    for (let i = 0; i < 4; i++) {
      const cup = teacups[i];
      if (!cup) continue;
      if (this.cupTipTimers[i] > 0) {
        this.cupTipTimers[i] = Math.max(0, this.cupTipTimers[i] - dt);
        const t = this.cupTipTimers[i];
        const targetTip = t > 0.5 ? 1.48 : (t / 0.5) * 1.48;
        cup.rotation.z = THREE.MathUtils.damp(cup.rotation.z, targetTip, 10, dt);
      } else {
        cup.rotation.z = THREE.MathUtils.damp(cup.rotation.z, 0, 8, dt);
      }
    }

    // ==================== ACTIVE TAUNTS ====================
    for (const [key, taunt] of this.activeTaunts.entries()) {
      taunt.elapsed += dt;
      if (taunt.elapsed >= taunt.duration) {
        this.activeTaunts.delete(key);
        continue;
      }
      const rig = key.startsWith('seat:')
        ? seatRigs[Number(key.slice(5))]
        : spectatorRigs.get(key.slice(5));
      if (!rig) continue;

      const t = taunt.elapsed;
      // 嘲讽、庆祝会暂时代替待机，表情和动作共用同一时间轴。
      const emphasis = Math.sin(Math.PI * t / taunt.duration);
      switch (taunt.tauntId) {
        case 'wiggle_butt':
          rig.express(0.35, 0.6);
          rig.root.rotation.y += Math.PI;
          rig.bodyPivot.position.y = Math.abs(Math.sin(t * 14)) * 0.14;
          rig.torsoGroup.rotation.z = Math.sin(t * 16) * 0.28;
          rig.tailPivot.rotation.y = Math.sin(t * 20) * 0.7;
          break;
        case 'hiss_arch':
          rig.express(0.18, -0.7, 0.85);
          rig.angerMark.visible = true;
          rig.bodyPivot.position.y = 0.12;
          rig.torsoGroup.rotation.x = 0.28;
          rig.leftEar.rotation.x = -0.8;
          rig.rightEar.rotation.x = -0.8;
          rig.leftArm.rotation.x = -1.2;
          rig.rightArm.rotation.x = -1.2;
          break;
        case 'laugh_cover':
          rig.express(1, 1, 0.65 + 0.27 * Math.sin(t * 16));
          rig.leftArm.rotation.set(-1.35, 0.35, -0.35);
          rig.rightArm.rotation.set(-1.35, -0.35, 0.35);
          rig.bodyPivot.position.y = Math.abs(Math.sin(t * 16)) * 0.08;
          rig.headGroup.rotation.x = -0.15 + Math.sin(t * 16) * 0.1;
          break;
        case 'tap_table':
          rig.express(0.2, -0.4);
          rig.rightArm.rotation.x = -0.75 + Math.sin(t * 18) * 0.45;
          rig.headGroup.rotation.x = 0.18;
          break;
        case 'yawn_eyeroll':
          rig.headGroup.rotation.x = -0.32;
          rig.express(emphasis, 0, emphasis);
          rig.leftArm.rotation.x = -1.1;
          break;
        case 'sip_tea':
          rig.express(0.72, 0.19, 0.22);
          rig.rightArm.rotation.set(-1.2, -0.25, 0.2);
          rig.headGroup.rotation.x = -0.18;
          break;
        case 'scorn_paws':
          rig.express(0.6, -0.32);
          rig.leftArm.rotation.set(-0.5, 0, 0.85);
          rig.rightArm.rotation.set(-0.5, 0, -0.85);
          rig.headGroup.rotation.y = Math.sin(t * 6) * 0.35;
          break;
        case 'cry_crouch':
          rig.express(0.76, -0.96, 0.68);
          rig.bodyPivot.position.y = -0.18;
          rig.torsoGroup.rotation.x = 0.42;
          rig.leftArm.rotation.set(-1.5, 0.25, -0.2);
          rig.rightArm.rotation.set(-1.5, -0.25, 0.2);
          break;
        case 'win_spin':
          rig.express(1, 1, 0.83);
          rig.root.rotation.y += t * 8.5;
          rig.bodyPivot.position.y = Math.abs(Math.sin(t * 10)) * 0.28;
          rig.leftArm.rotation.x = -2.1;
          rig.rightArm.rotation.x = -2.1;
          break;
        case 'lick_innocent':
          rig.express(0.46, 0.53, 0.6);
          rig.rightArm.rotation.set(-1.4, -0.3, 0.35);
          rig.headGroup.rotation.z = 0.22 + Math.sin(t * 10) * 0.12;
          break;
        case 'heart_pose':
          rig.express(1, 1, 0.42);
          rig.heartMark.visible = true;
          rig.heartMark.position.y = 0.48 + Math.sin(t * 6) * 0.06;
          rig.leftArm.rotation.set(-2.2, 0, -0.45);
          rig.rightArm.rotation.set(-2.2, 0, 0.45);
          break;
        case 'cheer_confetti':
        case 'whistle_hype':
          rig.express(0.9, 1, 0.75);
          rig.bodyPivot.position.y = Math.abs(Math.sin(t * 12)) * 0.24;
          rig.leftArm.rotation.x = -2.2 + Math.sin(t * 14) * 0.3;
          rig.rightArm.rotation.x = -2.2 - Math.sin(t * 14) * 0.3;
          break;
      }
    }

    // ==================== ACTIVE PHYSICAL CAT FIGHTS ====================
    for (let idx = this.activeFights.length - 1; idx >= 0; idx--) {
      const f = this.activeFights[idx];
      f.elapsed += dt;

      if (f.event.move === 'dog_bark') {
        const seat = f.targetLocalSeat;
        const rig = seat !== null ? seatRigs[seat] : null;
        if (seat === null || !rig || this.updateDogBark(f, rig, seat)) this.activeFights.splice(idx, 1);
        continue;
      }

      const attRig =
        f.attackerLocalSeat !== null
          ? seatRigs[f.attackerLocalSeat]
          : f.attackerSpecId
            ? spectatorRigs.get(f.attackerSpecId) ?? null
            : null;
      const tgtRig =
        f.targetLocalSeat !== null
          ? seatRigs[f.targetLocalSeat]
          : f.targetSpecId
            ? spectatorRigs.get(f.targetSpecId) ?? null
            : null;

      if (!attRig || !tgtRig) {
        if (f.paperBall?.life === -2) {
          f.paperBall.life = -1;
          f.paperBall.mesh.visible = false;
        }
        this.activeFights.splice(idx, 1);
        continue;
      }

      attRig.express(0.27, -0.32);
      tgtRig.express(-0.1, 0, 0.54);
      const move = f.event.move;
      const outcome = f.event.outcome;

      if (move === 'paper_ball') {
        if (f.targetLocalSeat === null || this.updatePaperBallFight(f, attRig, tgtRig)) this.activeFights.splice(idx, 1);
        continue;
      }

      // DUST CLOUD BRAWL (triggered directly OR when target counters into brawl!)
      if (move === 'dust_brawl' || (outcome === 'brawl' && f.elapsed >= 1.15)) {
        const brawlStart = move === 'dust_brawl' ? 0.35 : 1.15;
        const brawlDur = 2.1;
        const t = f.elapsed - brawlStart;

        // Open teahouse floor corner far from mahjong tiles (r = 3.15)
        const brawlCenter = this._v2.set(2.5, 0.58, 2.5);
        if (f.targetLocalSeat === 1) brawlCenter.set(2.5, 0.58, -2.5);
        else if (f.targetLocalSeat === 2) brawlCenter.set(-2.5, 0.58, -2.5);
        else if (f.targetLocalSeat === 3) brawlCenter.set(-2.5, 0.58, 2.5);
        else if (f.attackerSpecId && f.targetSpecId) {
          brawlCenter.lerpVectors(attRig.root.position, tgtRig.root.position, 0.5);
          brawlCenter.y = 0.58;
        }

        if (t < 0) {
          // Both leap toward corner
          const p = Math.max(0, f.elapsed / brawlStart);
          attRig.root.position.lerp(brawlCenter, p);
          attRig.root.position.y += Math.sin(p * Math.PI) * 0.9;
          tgtRig.root.position.lerp(brawlCenter, p);
          tgtRig.root.position.y += Math.sin(p * Math.PI) * 0.85;
        } else if (t < brawlDur) {
          if (!f.brawlStarted) {
            f.brawlStarted = true;
            teahouseAudio.playDustBrawl();
            this.cameraTrauma = 0.65;
          }
          attRig.root.visible = false;
          tgtRig.root.visible = false;
          this.dustCloudGroup.visible = true;
          this.dustCloudGroup.position.copy(brawlCenter);
          this.dustCloudGroup.position.x += Math.sin(elapsed * 18) * 0.22;
          this.dustCloudGroup.position.z += Math.cos(elapsed * 16) * 0.22;
          this.dustTimer = 0.2;
        } else if (t < brawlDur + 0.85) {
          // Pop out ruffled and bounce back to seats / spectator viewing stools!
          const p = (t - brawlDur) / 0.85;
          attRig.root.visible = true;
          tgtRig.root.visible = true;
          if (f.attackerLocalSeat !== null) {
            this._v1.set(...SEAT_POSITIONS[f.attackerLocalSeat]);
            attRig.root.position.lerpVectors(brawlCenter, this._v1, p);
            attRig.root.position.y += Math.sin(p * Math.PI) * 0.8;
          } else if (f.attackerSpecId && spectatorHomes?.has(f.attackerSpecId)) {
            this._v1.copy(spectatorHomes.get(f.attackerSpecId)!);
            attRig.root.position.lerpVectors(brawlCenter, this._v1, p);
            attRig.root.position.y += Math.sin(p * Math.PI) * 0.75;
          }
          if (f.targetLocalSeat !== null) {
            this._v1.set(...SEAT_POSITIONS[f.targetLocalSeat]);
            tgtRig.root.position.lerpVectors(brawlCenter, this._v1, p);
            tgtRig.root.position.y += Math.sin(p * Math.PI) * 0.8;
            this.dizzyTimers.set(`seat:${f.targetLocalSeat}`, 1.6);
          } else if (f.targetSpecId && spectatorHomes?.has(f.targetSpecId)) {
            this._v1.copy(spectatorHomes.get(f.targetSpecId)!);
            tgtRig.root.position.lerpVectors(brawlCenter, this._v1, p);
            tgtRig.root.position.y += Math.sin(p * Math.PI) * 0.75;
          }
        } else {
          attRig.root.visible = true;
          tgtRig.root.visible = true;
          this.activeFights.splice(idx, 1);
        }
        continue;
      }

      // ==================== RIM-CRAWL MOVES (table_punch, tea_splash) ====================
      if (
        (move === 'table_punch' || move === 'tea_splash') &&
        f.attackerLocalSeat !== null &&
        f.targetLocalSeat !== null
      ) {
        const rimPath = buildRimPath(f.attackerLocalSeat, f.targetLocalSeat, this._rimPathBuf);
        const crawlDur = 1.15;
        const strikeDur = 0.58;
        const returnDur = 0.95;
        const totalDur = 0.25 + crawlDur + strikeDur + returnDur;

        if (f.elapsed < 0.25) {
          const p = f.elapsed / 0.25;
          attRig.angerMark.visible = true;
          this._v1.set(...SEAT_POSITIONS[f.attackerLocalSeat]);
          attRig.root.position.lerpVectors(this._v1, rimPath[0], p);
          attRig.root.position.y += Math.sin(p * Math.PI) * 0.32;
        } else if (f.elapsed < 0.25 + crawlDur) {
          const p = (f.elapsed - 0.25) / crawlDur;
          samplePolyline(rimPath, p, this._v1);
          attRig.root.position.copy(this._v1);
          attRig.root.position.y += Math.abs(Math.sin(f.elapsed * 18)) * 0.08;
          attRig.torsoGroup.rotation.x = 0.48;
          attRig.leftArm.rotation.x = -0.8 + Math.sin(f.elapsed * 20) * 0.5;
          attRig.rightArm.rotation.x = -0.8 - Math.sin(f.elapsed * 20) * 0.5;
          attRig.root.lookAt(tgtRig.root.position.x, attRig.root.position.y, tgtRig.root.position.z);
          if (f.elapsed - f.lastStepTime > 0.16) {
            f.lastStepTime = f.elapsed;
            teahouseAudio.playPawStep();
          }
        } else if (f.elapsed < 0.25 + crawlDur + strikeDur) {
          const p = (f.elapsed - 0.25 - crawlDur) / strikeDur;
          const strikePos = rimPath[rimPath.length - 1];
          attRig.root.position.copy(strikePos);
          attRig.root.lookAt(tgtRig.root.position.x, strikePos.y, tgtRig.root.position.z);

          if (outcome === 'blocked') {
            if (!f.impactFired && p > 0.15) {
              f.impactFired = true;
              teahouseAudio.playBlockParry();
              this.spawnComicStarburst(
                this._v2.lerpVectors(strikePos, tgtRig.root.position, 0.5).setY(1.65),
                0x63d2ff,
              );
            }
            tgtRig.leftArm.rotation.set(-1.45, 0.45, -0.5);
            tgtRig.rightArm.rotation.set(-1.45, -0.45, 0.5);
            attRig.bodyPivot.position.z = -Math.sin(p * Math.PI) * 0.25;
          } else if (move === 'table_punch') {
            attRig.rightArm.rotation.set(-1.9 + Math.sin(p * Math.PI) * 1.4, 0, -0.35);
            if (!f.impactFired && p > 0.35) {
              f.impactFired = true;
              teahouseAudio.playSlap(1.1);
              this.cameraTrauma = 0.45;
              this.dizzyTimers.set(`seat:${f.targetLocalSeat}`, 2.4);
              this.spawnComicStarburst(
                this._v2.copy(tgtRig.root.position).setY(1.68),
                0xffd147,
              );
            }
            if (p > 0.35) {
              const recoil = Math.sin(((p - 0.35) / 0.65) * Math.PI);
              tgtRig.torsoGroup.rotation.x = -recoil * 0.45;
              tgtRig.headGroup.rotation.y = recoil * 0.55;
            }
          } else if (move === 'tea_splash') {
            attRig.rightArm.rotation.set(-1.1, 0, -0.5 + Math.sin(p * Math.PI) * 0.8);
            if (!f.impactFired && p > 0.22) {
              f.impactFired = true;
              teahouseAudio.playTeaSplash();
              this.cupTipTimers[f.targetLocalSeat] = 3.2;
              this.wetTimers.set(`seat:${f.targetLocalSeat}`, 2.5);
              const cup = teacups[f.targetLocalSeat];
              if (cup) {
                this.spawnTeaSplash(
                  cup.position,
                  this._v2.copy(tgtRig.root.position).setY(1.65),
                );
              }
            }
          }
        } else if (f.elapsed < totalDur) {
          const p = (f.elapsed - 0.25 - crawlDur - strikeDur) / returnDur;
          samplePolyline(rimPath, Math.max(0, 1 - Math.min(1, p * 1.15)), this._v1);
          if (p > 0.82) {
            const seatP = (p - 0.82) / 0.18;
            this._v2.set(...SEAT_POSITIONS[f.attackerLocalSeat]);
            attRig.root.position.lerpVectors(this._v1, this._v2, seatP);
          } else {
            attRig.root.position.copy(this._v1);
            attRig.root.position.y += Math.abs(Math.sin(f.elapsed * 18)) * 0.07;
          }
        } else {
          this.activeFights.splice(idx, 1);
        }
        continue;
      }

      // ==================== THROW BIG MOUSE (丢大老鼠 — 高抛越过牌桌砸脸吓炸毛！) ====================
      if (move === 'throw_mouse' && f.attackerLocalSeat !== null && f.targetLocalSeat !== null) {
        const attHome = this._v1.set(...SEAT_POSITIONS[f.attackerLocalSeat]);
        const tgtHome = this._v2.set(...SEAT_POSITIONS[f.targetLocalSeat]);
        const windupDur = 0.38;
        const flightDur = 0.56;
        const panicDur = 0.96;
        const total = windupDur + flightDur + panicDur;

        attRig.root.lookAt(tgtHome.x, attHome.y, tgtHome.z);
        this.mouseProp.visible = true;
        this.mouseProp.scale.setScalar(1.22);
        this.mouseTailPivot.rotation.y = Math.sin(elapsed * 32) * 0.65;

        if (f.elapsed < windupDur) {
          // Attacker hoists wiggly grey mouse overhead with both paws!
          const p = f.elapsed / windupDur;
          attRig.angerMark.visible = true;
          attRig.bodyPivot.position.y = p * 0.16;
          attRig.leftArm.rotation.set(-2.35, 0.25, -0.2);
          attRig.rightArm.rotation.set(-2.35, -0.25, 0.2);
          this.mouseProp.position.set(attHome.x, attHome.y + 1.12 + p * 0.18, attHome.z);
          this.mouseProp.rotation.set(0, elapsed * 8, Math.sin(elapsed * 24) * 0.25);
        } else if (f.elapsed < windupDur + flightDur) {
          // High parabolic arc toss strictly above mahjong tiles!
          const p = (f.elapsed - windupDur) / flightDur;
          attRig.leftArm.rotation.set(-0.95 + p * 0.5, 0, 0.2);
          attRig.rightArm.rotation.set(-0.95 + p * 0.5, 0, -0.2);
          attRig.torsoGroup.rotation.x = 0.28 * (1 - p);

          const mx = THREE.MathUtils.lerp(attHome.x, tgtHome.x, p);
          const mz = THREE.MathUtils.lerp(attHome.z, tgtHome.z, p);
          const my = THREE.MathUtils.lerp(attHome.y + 1.28, tgtHome.y + 0.92, p) + Math.sin(p * Math.PI) * 1.15;
          this.mouseProp.position.set(mx, my, mz);
          this.mouseProp.rotation.set(p * Math.PI * 3.5, Math.atan2(tgtHome.x - attHome.x, tgtHome.z - attHome.z), 0);
        } else if (f.elapsed < total) {
          const p = (f.elapsed - windupDur - flightDur) / panicDur;
          if (!f.impactFired) {
            f.impactFired = true;
            if (outcome === 'blocked') {
              teahouseAudio.playBlockParry();
              this.spawnComicStarburst(this._v3.set(tgtHome.x, tgtHome.y + 1.05, tgtHome.z), 0x63d2ff);
            } else {
              teahouseAudio.playStartleJump();
              this.cameraTrauma = 0.36;
              this.dizzyTimers.set(`seat:${f.targetLocalSeat}`, 2.0);
              this.spawnComicStarburst(this._v3.set(tgtHome.x, tgtHome.y + 1.12, tgtHome.z), 0xff8a3d);
            }
          }

          if (outcome === 'blocked') {
            tgtRig.leftArm.rotation.set(-1.45, 0.45, -0.5);
            tgtRig.rightArm.rotation.set(-1.45, -0.45, 0.5);
            const bounceOut = this._v3.set(tgtHome.x, 0, tgtHome.z).normalize();
            this.mouseProp.position.set(
              tgtHome.x + bounceOut.x * (0.3 + p * 1.1),
              Math.max(0.12, tgtHome.y + 0.85 * (1 - p) + Math.sin(p * Math.PI) * 0.4),
              tgtHome.z + bounceOut.z * (0.3 + p * 1.1),
            );
            this.mouseProp.scale.setScalar(1.22 * (1 - p * 0.8));
          } else {
            // Target cat jumps sky-high in hilarious startled panic while the mouse scurries off!
            tgtRig.bodyPivot.position.y = Math.sin(Math.min(1, p * 1.35) * Math.PI) * 0.9;
            tgtRig.torsoGroup.rotation.x = 0.36;
            tgtRig.leftEar.rotation.x = -0.8;
            tgtRig.rightEar.rotation.x = -0.8;
            tgtRig.leftArm.rotation.set(-1.95 + Math.sin(elapsed * 28) * 0.4, 0, 0.45);
            tgtRig.rightArm.rotation.set(-1.95 - Math.sin(elapsed * 28) * 0.4, 0, -0.45);
            tgtRig.tailPivot.rotation.x = -0.95;
            tgtRig.angerMark.visible = true;

            // Mouse bounces to outer floor beside target and zigzags away!
            const outDir = this._v3.set(tgtHome.x, 0, tgtHome.z).normalize();
            const sideDir = this._v4.set(-outDir.z, 0, outDir.x);
            const scurryDist = 0.25 + p * 1.35;
            const zig = Math.sin(p * Math.PI * 5) * 0.28;
            this.mouseProp.position.set(
              tgtHome.x + outDir.x * scurryDist + sideDir.x * zig,
              p < 0.25 ? THREE.MathUtils.lerp(tgtHome.y + 0.85, 0.11, p / 0.25) : 0.11 + Math.abs(Math.sin(elapsed * 24)) * 0.05,
              tgtHome.z + outDir.z * scurryDist + sideDir.z * zig,
            );
            this.mouseProp.rotation.set(0, Math.atan2(outDir.x, outDir.z) + Math.cos(p * Math.PI * 5) * 0.5, 0);
            this.mouseProp.scale.setScalar(p > 0.72 ? 1.22 * (1 - (p - 0.72) / 0.28) : 1.22);
          }
        } else {
          this.activeFights.splice(idx, 1);
        }
        continue;
      }

      // ==================== SPECTATOR RUN-OUT-AND-ATTACK (下凳绕桌打猫 / 丢大老鼠！) ====================
      if (f.attackerLocalSeat === null && f.attackerSpecId && f.targetLocalSeat !== null) {
        const home = spectatorHomes?.get(f.attackerSpecId) ?? this._v5.set(0.92, 0.56, 2.56);
        const startAngle = Math.atan2(home.x, home.z);
        const targetPos = SEAT_POSITIONS[f.targetLocalSeat];
        const endAngle = Math.atan2(targetPos[0], targetPos[2]);
        let deltaAngle = endAngle - startAngle;
        while (deltaAngle > Math.PI) deltaAngle -= Math.PI * 2;
        while (deltaAngle < -Math.PI) deltaAngle += Math.PI * 2;

        // Special spectator throw_mouse: hop off stool -> step out -> hurl 3D mouse -> target startled jump -> return!
        if (move === 'throw_mouse') {
          const hopDur = 0.24;
          const windupDur = 0.34;
          const flightDur = 0.52;
          const panicDur = 0.85;
          const returnDur = 0.42;
          const total = hopDur + windupDur + flightDur + panicDur + returnDur;
          const throwSpot = this._v1.set(home.x * 0.94, 0.04, home.z * 0.94);

          if (f.elapsed < hopDur) {
            const p = f.elapsed / hopDur;
            attRig.angerMark.visible = true;
            attRig.root.position.set(
              THREE.MathUtils.lerp(home.x, throwSpot.x, p),
              home.y * (1 - p) + Math.sin(p * Math.PI) * 0.24,
              THREE.MathUtils.lerp(home.z, throwSpot.z, p),
            );
            attRig.root.lookAt(targetPos[0], 0.6, targetPos[2]);
          } else if (f.elapsed < hopDur + windupDur) {
            const p = (f.elapsed - hopDur) / windupDur;
            attRig.root.position.copy(throwSpot);
            attRig.root.lookAt(targetPos[0], 0.6, targetPos[2]);
            attRig.angerMark.visible = true;
            attRig.leftArm.rotation.set(-2.35, 0.25, -0.2);
            attRig.rightArm.rotation.set(-2.35, -0.25, 0.2);
            this.mouseProp.visible = true;
            this.mouseProp.scale.setScalar(1.22);
            this.mouseProp.position.set(throwSpot.x, 1.18 + p * 0.16, throwSpot.z);
            this.mouseProp.rotation.set(0, elapsed * 9, Math.sin(elapsed * 24) * 0.25);
            this.mouseTailPivot.rotation.y = Math.sin(elapsed * 32) * 0.65;
          } else if (f.elapsed < hopDur + windupDur + flightDur) {
            const p = (f.elapsed - hopDur - windupDur) / flightDur;
            attRig.root.position.copy(throwSpot);
            attRig.root.lookAt(targetPos[0], 0.6, targetPos[2]);
            attRig.torsoGroup.rotation.x = 0.28 * (1 - p);
            attRig.leftArm.rotation.set(-0.9 + p * 0.5, 0, 0.2);
            attRig.rightArm.rotation.set(-0.9 + p * 0.5, 0, -0.2);

            this.mouseProp.visible = true;
            this.mouseProp.scale.setScalar(1.22);
            const mx = THREE.MathUtils.lerp(throwSpot.x, targetPos[0], p);
            const mz = THREE.MathUtils.lerp(throwSpot.z, targetPos[2], p);
            const my = THREE.MathUtils.lerp(1.3, targetPos[1] + 0.92, p) + Math.sin(p * Math.PI) * 1.1;
            this.mouseProp.position.set(mx, my, mz);
            this.mouseProp.rotation.set(p * Math.PI * 3.5, Math.atan2(targetPos[0] - throwSpot.x, targetPos[2] - throwSpot.z), 0);
            this.mouseTailPivot.rotation.y = Math.sin(elapsed * 32) * 0.65;
          } else if (f.elapsed < hopDur + windupDur + flightDur + panicDur) {
            const p = (f.elapsed - hopDur - windupDur - flightDur) / panicDur;
            attRig.root.position.copy(throwSpot);
            attRig.root.lookAt(targetPos[0], 0.6, targetPos[2]);
            attRig.bodyPivot.position.y = Math.abs(Math.sin(elapsed * 14)) * 0.1;

            if (!f.impactFired) {
              f.impactFired = true;
              teahouseAudio.playStartleJump();
              this.cameraTrauma = 0.34;
              this.dizzyTimers.set(`seat:${f.targetLocalSeat}`, 2.0);
              this.spawnComicStarburst(this._v3.set(targetPos[0], targetPos[1] + 1.1, targetPos[2]), 0xff8a3d);
            }
            tgtRig.bodyPivot.position.y = Math.sin(Math.min(1, p * 1.35) * Math.PI) * 0.88;
            tgtRig.torsoGroup.rotation.x = 0.35;
            tgtRig.leftEar.rotation.x = -0.8;
            tgtRig.rightEar.rotation.x = -0.8;
            tgtRig.leftArm.rotation.set(-1.95 + Math.sin(elapsed * 28) * 0.4, 0, 0.45);
            tgtRig.rightArm.rotation.set(-1.95 - Math.sin(elapsed * 28) * 0.4, 0, -0.45);
            tgtRig.tailPivot.rotation.x = -0.95;
            tgtRig.angerMark.visible = true;

            this.mouseProp.visible = true;
            const outDir = this._v3.set(targetPos[0], 0, targetPos[2]).normalize();
            const sideDir = this._v4.set(-outDir.z, 0, outDir.x);
            const scurryDist = 0.22 + p * 1.3;
            const zig = Math.sin(p * Math.PI * 5) * 0.26;
            this.mouseProp.position.set(
              targetPos[0] + outDir.x * scurryDist + sideDir.x * zig,
              p < 0.24 ? THREE.MathUtils.lerp(targetPos[1] + 0.85, 0.11, p / 0.24) : 0.11 + Math.abs(Math.sin(elapsed * 24)) * 0.05,
              targetPos[2] + outDir.z * scurryDist + sideDir.z * zig,
            );
            this.mouseProp.rotation.set(0, Math.atan2(outDir.x, outDir.z), 0);
            this.mouseProp.scale.setScalar(p > 0.72 ? 1.22 * (1 - (p - 0.72) / 0.28) : 1.22);
            this.mouseTailPivot.rotation.y = Math.sin(elapsed * 32) * 0.65;
          } else if (f.elapsed < total) {
            const p = (f.elapsed - hopDur - windupDur - flightDur - panicDur) / returnDur;
            attRig.root.position.set(
              THREE.MathUtils.lerp(throwSpot.x, home.x, p),
              home.y * p + Math.sin(p * Math.PI) * 0.26,
              THREE.MathUtils.lerp(throwSpot.z, home.z, p),
            );
            attRig.root.lookAt(home.x, home.y, home.z);
          } else {
            attRig.root.position.copy(home);
            this.activeFights.splice(idx, 1);
          }
          continue;
        }

        const homeR = Math.hypot(home.x, home.z);
        const strikeR = 2.52;
        const hopDur = 0.24;
        const dashDur = Math.max(0.55, Math.min(1.05, Math.abs(deltaAngle) * 0.45 + 0.42));
        const strikeDur = 0.62;
        const returnDur = Math.max(0.55, dashDur * 0.85);
        const total = hopDur + dashDur + strikeDur + returnDur;

        if (f.elapsed < hopDur) {
          const p = f.elapsed / hopDur;
          attRig.angerMark.visible = true;
          attRig.root.position.set(home.x, home.y * (1 - p) + Math.sin(p * Math.PI) * 0.25, home.z);
          attRig.root.lookAt(targetPos[0], attRig.root.position.y, targetPos[2]);
        } else if (f.elapsed < hopDur + dashDur) {
          const p = (f.elapsed - hopDur) / dashDur;
          const a = startAngle + deltaAngle * p;
          const r = THREE.MathUtils.lerp(homeR, strikeR, p) + Math.sin(p * Math.PI) * 0.26;
          attRig.root.position.set(Math.sin(a) * r, 0.02 + Math.abs(Math.sin(f.elapsed * 20)) * 0.06, Math.cos(a) * r);
          attRig.torsoGroup.rotation.x = 0.34;
          attRig.root.lookAt(targetPos[0], 0.3, targetPos[2]);
          attRig.leftLeg.rotation.x = Math.sin(f.elapsed * 18) * 0.65;
          attRig.rightLeg.rotation.x = -Math.sin(f.elapsed * 18) * 0.65;
          attRig.leftArm.rotation.x = -0.6 + Math.sin(f.elapsed * 18) * 0.45;
          attRig.rightArm.rotation.x = -0.6 - Math.sin(f.elapsed * 18) * 0.45;
          if (f.elapsed - f.lastStepTime > 0.16) {
            f.lastStepTime = f.elapsed;
            teahouseAudio.playPawStep();
          }
        } else if (f.elapsed < hopDur + dashDur + strikeDur) {
          const p = (f.elapsed - hopDur - dashDur) / strikeDur;
          const a = startAngle + deltaAngle;
          attRig.root.position.set(Math.sin(a) * strikeR, 0.06, Math.cos(a) * strikeR);
          attRig.root.lookAt(targetPos[0], 0.6, targetPos[2]);
          attRig.torsoGroup.rotation.x = 0.18;

          if (outcome === 'blocked') {
            if (!f.impactFired && p > 0.15) {
              f.impactFired = true;
              teahouseAudio.playBlockParry();
              this.spawnComicStarburst(
                this._v2.set(targetPos[0], 1.62, targetPos[2]),
                0x63d2ff,
              );
            }
            tgtRig.leftArm.rotation.set(-1.45, 0.45, -0.5);
            tgtRig.rightArm.rotation.set(-1.45, -0.45, 0.5);
            attRig.bodyPivot.position.z = -Math.sin(p * Math.PI) * 0.25;
          } else if (move === 'table_punch') {
            attRig.rightArm.rotation.set(-1.95 + Math.sin(p * Math.PI) * 1.45, 0, -0.35);
            if (!f.impactFired && p > 0.3) {
              f.impactFired = true;
              teahouseAudio.playSlap(1.1);
              this.cameraTrauma = 0.42;
              this.dizzyTimers.set(`seat:${f.targetLocalSeat}`, 2.4);
              this.spawnComicStarburst(this._v2.set(targetPos[0], 1.66, targetPos[2]), 0xffd147);
            }
            if (p > 0.3) {
              const recoil = Math.sin(((p - 0.3) / 0.7) * Math.PI);
              tgtRig.torsoGroup.rotation.x = -recoil * 0.45;
              tgtRig.headGroup.rotation.y = recoil * 0.55;
            }
          } else if (move === 'tea_splash') {
            attRig.rightArm.rotation.set(-1.15, 0, -0.5 + Math.sin(p * Math.PI) * 0.8);
            if (!f.impactFired && p > 0.22) {
              f.impactFired = true;
              teahouseAudio.playTeaSplash();
              this.cupTipTimers[f.targetLocalSeat] = 3.2;
              this.wetTimers.set(`seat:${f.targetLocalSeat}`, 2.5);
              const cup = teacups[f.targetLocalSeat];
              if (cup) {
                this.spawnTeaSplash(cup.position, this._v2.set(targetPos[0], 1.64, targetPos[2]));
              }
            }
          }
        } else if (f.elapsed < total) {
          const p = (f.elapsed - hopDur - dashDur - strikeDur) / returnDur;
          const a = startAngle + deltaAngle * (1 - p);
          const r = THREE.MathUtils.lerp(strikeR, homeR, p);
          const hopY = p > 0.75 ? home.y * ((p - 0.75) / 0.25) + Math.sin(((p - 0.75) / 0.25) * Math.PI) * 0.26 : 0.02;
          attRig.root.position.set(Math.sin(a) * r, hopY, Math.cos(a) * r);
          attRig.root.lookAt(home.x, hopY + 0.2, home.z);
          attRig.torsoGroup.rotation.x = 0.16;
          attRig.leftLeg.rotation.x = Math.sin(f.elapsed * 18) * 0.55;
          attRig.rightLeg.rotation.x = -Math.sin(f.elapsed * 18) * 0.55;
        } else {
          attRig.root.position.copy(home);
          this.activeFights.splice(idx, 1);
        }
        continue;
      }

      // Fallback cleanup
      if (f.elapsed > 2.2) {
        this.activeFights.splice(idx, 1);
      }
    }

    // ==================== UPDATE DUST CLOUD SPHERE ====================
    if (this.dustTimer > 0) {
      this.dustTimer = Math.max(0, this.dustTimer - dt);
      this.dustCloudGroup.visible = true;
      this.dustCloudGroup.rotation.y = elapsed * 4.5;
      this.dustPuffs.forEach((p, i) => {
        const s = 0.72 + Math.sin(elapsed * 14 + i * 1.1) * 0.24;
        p.scale.setScalar(s);
      });
      this.dustLimbs.forEach((lm, i) => {
        const a = elapsed * 6.5 + i * 1.05;
        const r = 0.62 + Math.sin(elapsed * 16 + i) * 0.24;
        lm.position.set(Math.cos(a) * r, Math.sin(elapsed * 12 + i) * 0.35, Math.sin(a) * r);
        lm.rotation.set(a, a * 0.7, elapsed * 8);
      });
      this.dustSymbols.forEach((sp, i) => {
        const a = elapsed * 4 + i * 1.3;
        sp.position.set(Math.cos(a) * 0.95, 0.55 + Math.sin(elapsed * 8 + i) * 0.35, Math.sin(a) * 0.95);
      });
    } else {
      this.dustCloudGroup.visible = false;
    }

    // ==================== UPDATE SPLASH / CONFETTI PARTICLES (INSTANCED) ====================
    let activeSplashes = 0;
    for (const p of this.splashPool) {
      if (p.life <= 0) continue;
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.life = 0;
        continue;
      }
      p.vy -= 6.8 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      const scale = Math.max(0.15, 1 - p.life / p.maxLife);
      this._tmpPos.set(p.x, p.y, p.z);
      this._tmpScale.setScalar(scale);
      this._tmpMat.compose(this._tmpPos, this._tmpQuat, this._tmpScale);
      this.splashInst.setMatrixAt(activeSplashes, this._tmpMat);
      this.splashInst.setColorAt(activeSplashes, this._tmpColor.setHex(p.colorHex));
      activeSplashes++;
    }
    this.splashInst.count = activeSplashes;
    this.splashInst.visible = activeSplashes > 0;
    if (activeSplashes > 0) {
      this.splashInst.instanceMatrix.needsUpdate = true;
      if (this.splashInst.instanceColor) this.splashInst.instanceColor.needsUpdate = true;
    }

    // ==================== UPDATE COMIC STARBURSTS ====================
    for (let i = this.comicBursts.length - 1; i >= 0; i--) {
      const b = this.comicBursts[i];
      b.life += dt;
      if (b.life >= b.maxLife) {
        this.scene.remove(b.group);
        this.comicBursts.splice(i, 1);
        continue;
      }
      const p = b.life / b.maxLife;
      const s = 0.4 + Math.sin(p * Math.PI) * 1.15;
      b.group.scale.setScalar(s);
      b.group.lookAt(camera.position);
    }
  }

  /** 在待机呼吸/眨眼更新之后叠加眩晕飞机耳与落水抖毛姿态，防止被待机逻辑覆盖。 */
  applyPostIdleEffects(seatRigs: (CatRig | null)[], elapsed: number): void {
    for (let i = 0; i < 4; i++) {
      const rig = seatRigs[i];
      if (!rig) continue;
      const key = `seat:${i}`;
      if ((this.dizzyTimers.get(key) ?? 0) > 0) {
        rig.leftEar.rotation.x = -0.65;
        rig.rightEar.rotation.x = -0.65;
      }
      if ((this.wetTimers.get(key) ?? 0) > 0) {
        rig.headGroup.rotation.z += Math.sin(elapsed * 38) * 0.25;
        rig.torsoGroup.rotation.z = Math.sin(elapsed * 34) * 0.14;
      } else if (!this.isSeatBusy(i)) {
        rig.torsoGroup.rotation.z = 0;
      }
    }
    this.applyStandoffs(seatRigs, elapsed);
  }

  /** 对峙姿态叠加在待机之后；忙于打架/嘲讽的座位本帧跳过，计时照走 */
  private applyStandoffs(seatRigs: (CatRig | null)[], elapsed: number): void {
    for (let i = 0; i < 4; i++) {
      const rig = seatRigs[i];
      const s = this.standoffs.get(i);
      const q = this.questionSprites[i];
      const y = this.yowlSprites[i];
      let question = this.questionShown[i];
      let yowl = 0;
      if (rig && s && seatRigs[s.opponent] && !this.isSeatBusy(i)) {
        const pose = standoffPose(s.elapsed, s.role);
        const place = standoffPlacement(s.elapsed, s.role, s.route);
        const other = standoffPlacement(s.elapsed, s.role === 'accuser' ? 'accused' : 'accuser', s.opponentRoute);
        applyStandoffPose(rig, pose, place, other, SEAT_FACING_Y[i], elapsed + i * 0.7);
        question = Math.max(question, pose.confused);
        if (pose.yowl !== null) yowl = Math.sin(Math.min(1, pose.yowl / 1.3) * Math.PI);
      }
      if (!rig || (question < 0.05 && yowl < 0.05)) {
        q.visible = false;
        y.visible = false;
        continue;
      }
      rig.headGroup.updateWorldMatrix(true, false);
      const head = rig.headGroup.getWorldPosition(this._v5);
      q.visible = question >= 0.05;
      q.position.set(head.x, head.y + 0.42 + 0.03 * Math.sin(elapsed * 6), head.z);
      q.material.opacity = Math.min(1, question);
      y.visible = yowl >= 0.05;
      y.position.set(head.x, head.y + 0.5 + 0.08 * yowl, head.z);
      y.material.opacity = Math.min(1, yowl * 1.4);
    }
  }

  /** 新一局开始时立即清理上一局遗留的胡牌庆祝、变狗、打架与粒子特效，避免穿帮到新局开牌。 */
  resetRoundEffects(seatRigs: (CatRig | null)[]): void {
    this.activeFights.length = 0;
    this.activeTaunts.clear();
    this.dizzyTimers.clear();
    this.wetTimers.clear();
    this.standoffs.clear();
    this.cupTipTimers = [0, 0, 0, 0];
    this.cameraTrauma = 0;
    this.dustTimer = 0;
    this.dustCloudGroup.visible = false;
    this.mouseProp.visible = false;
    this.questionShown = [0, 0, 0, 0];
    for (const p of this.splashPool) p.life = 0;
    this.splashInst.count = 0;
    this.splashInst.visible = false;
    for (const b of this.comicBursts) this.scene.remove(b.group);
    this.comicBursts.length = 0;
    for (const pb of this.paperBalls) this.scene.remove(pb.mesh);
    this.paperBalls.length = 0;
    for (const sp of this.questionSprites) sp.visible = false;
    for (const sp of this.yowlSprites) sp.visible = false;
    for (const dog of this.dogs) {
      if (dog) {
        dog.root.visible = false;
        dog.barkText.visible = false;
      }
    }
    for (let i = 0; i < 4; i++) {
      const rig = seatRigs[i];
      if (!rig) continue;
      rig.root.visible = true;
      rig.root.position.set(...SEAT_POSITIONS[i]);
      rig.root.rotation.set(0, SEAT_FACING_Y[i], 0);
      rig.bodyPivot.position.set(0, 0, 0);
      rig.bodyPivot.rotation.set(0, 0, 0);
      rig.torsoGroup.rotation.set(0, 0, 0);
      rig.cheekPawPrint.visible = false;
      rig.dizzyStars.visible = false;
      rig.angerMark.visible = false;
      rig.heartMark.visible = false;
      setCatRestPose(rig, 1);
    }
  }

  /** 释放粒子池、爆炸特效、卡通烟尘球与老鼠道具的全部 GPU 资源。 */
  dispose(): void {
    this.disposed = true;
    for (const d of this.dogs) d?.dispose();
    this.dogs.fill(null);
    this.dogTemplate?.dispose();
    this.dogTemplate = null;
    this.scene.remove(this.splashInst);
    this.splashInst.geometry.dispose();
    (this.splashInst.material as THREE.Material).dispose();
    this.splashInst.dispose();
    this.splashPool.length = 0;

    for (const b of this.comicBursts) {
      this.scene.remove(b.group);
    }
    this.comicBursts.length = 0;
    this.burstSpikeGeo.dispose();
    this.burstInnerMat.dispose();
    for (const m of this.burstOuterMats.values()) m.dispose();
    this.burstOuterMats.clear();

    this.scene.remove(this.dustCloudGroup);
    const disposedGeos = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();
    const disposeObject = (rootObj: THREE.Object3D) => {
      rootObj.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          if (!disposedGeos.has(m.geometry)) {
            m.geometry.dispose();
            disposedGeos.add(m.geometry);
          }
          for (const mat of [m.material].flat()) {
            if (!disposedMats.has(mat)) {
              mat.dispose();
              disposedMats.add(mat);
            }
          }
        } else if ((obj as THREE.Sprite).isSprite) {
          const sp = obj as THREE.Sprite;
          sp.material.map?.dispose();
          sp.material.dispose();
        }
      });
    };
    disposeObject(this.dustCloudGroup);
    this.scene.remove(this.mouseProp);
    disposeObject(this.mouseProp);

    for (const b of this.paperBalls) this.scene.remove(b.mesh);
    this.paperBalls.length = 0;
    this.paperBallGeo.dispose();
    this.paperBallMat.dispose();
    for (const sp of [...this.questionSprites, ...this.yowlSprites]) {
      this.scene.remove(sp);
      sp.material.map?.dispose();
      sp.material.dispose();
    }
    this.standoffs.clear();
  }
}
