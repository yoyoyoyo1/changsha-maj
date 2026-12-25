import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

/**
 * “狗叫”用的白狗：加载 Quaternius 的 Husky 模型（CC0，来源见 public/models/README.md），
 * 把毛色改成白色。模型自带骨骼与 Idle 动画；叫的时候在动画之上程序叠加：伸脖仰头、耳朵后压、尾巴狂摇。
 * 模型朝本地 +Z（与猫一致），原点在座位面。
 */

const DOG_URL = '/models/husky.glb';
/** 站在凳子上的高度（头顶），与坐姿猫相当 */
const DOG_HEIGHT = 1.15;

/** 原模型两种毛色材质改成白色（深色毛 → 暖白，浅色毛 → 更亮的白），其余（鼻子、眼睛）保持 */
const FUR_RECOLOR: Record<string, number> = {
  Material: 0xece6da,
  'Material.001': 0xfbf8f1,
};

/** 加载一次后各座位共用的原件 */
export interface DogTemplate {
  model: THREE.Object3D;
  idle: THREE.AnimationClip | null;
  dispose(): void;
}

export interface DogRig {
  root: THREE.Group;
  /** 整体弹出/缩回用的缩放层 */
  body: THREE.Group;
  /** “汪!”字样，每次叫时重新弹出 */
  barkText: THREE.Sprite;
  /**
   * 推进一帧：先播 Idle 动画，再叠加叫声姿态。
   * open 为本声叫的力度 0..1，flop 为耳朵余震，t 为表演已进行的秒数。
   */
  update(dt: number, open: number, flop: number, t: number): void;
  dispose(): void;
}

export async function loadDogTemplate(): Promise<DogTemplate> {
  const gltf = await new GLTFLoader().loadAsync(DOG_URL);
  const model = gltf.scene;
  const materials = new Set<THREE.Material>();
  const geometries = new Set<THREE.BufferGeometry>();
  model.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    mesh.castShadow = true;
    geometries.add(mesh.geometry);
    for (const mat of [mesh.material].flat()) {
      materials.add(mat);
      const color = FUR_RECOLOR[mat.name];
      const std = mat as THREE.MeshStandardMaterial;
      if (color !== undefined && std.color) {
        std.color.setHex(color);
        std.roughness = 0.9;
      }
    }
  });

  // 原模型嘴是封死的一整块，没有下巴骨骼：切出下颌挂到新骨骼上，并补上口腔
  const jawParts = addJaw(model);
  for (const g of jawParts.geometries) geometries.add(g);
  for (const m of jawParts.materials) materials.add(m);

  // 缩放到目标身高，脚底落在原点，前后居中
  const box = new THREE.Box3().setFromObject(model, true);
  const s = DOG_HEIGHT / (box.max.y - box.min.y);
  model.scale.setScalar(s);
  model.position.set(-((box.min.x + box.max.x) / 2) * s, -box.min.y * s, -((box.min.z + box.max.z) / 2) * s);

  return {
    model,
    idle: gltf.animations.find((a) => a.name === 'Idle') ?? gltf.animations[0] ?? null,
    dispose() {
      for (const g of geometries) g.dispose();
      for (const m of materials) m.dispose();
    },
  };
}

/*
 * —— 下巴 ——
 * 以下尺寸都在“加载时的世界坐标”里（网格 matrixWorld 换算后 +Y 上、+Z 前），以鼻尖为原点量取（原模型身高约 2.9）。
 * 注意加载器给蒙皮网格的 bindMatrix 是单位阵，绑定空间就是网格原始坐标（Z 朝上、尺寸只有百分之一），不能直接在里面量。
 */
/** 嘴缝高度：三个顶点都低于它的头部三角面归下颌 */
const MOUTH_Y = -0.08;
/** 下颌三角面的重心至少要在鼻尖后这么远以内（再往后是脸颊和喉咙） */
const JAW_BACK_Z = -0.253;
/** 下颌权重沿 Z 渐变：嘴角往后为 0（不撕开喉咙），嘴前段为 1 */
const JAW_RAMP_Z: [number, number] = [-0.27, -0.15];
/** 下巴转轴（嘴角处） */
const JAW_HINGE = new THREE.Vector3(0, -0.11, -0.233);
/** 张嘴最大角度（弧度） */
const JAW_OPEN = 0.85;

/** 口腔里的几块：[min, max]（相对鼻尖），挂在哪根骨骼上，颜色 */
const MOUTH_PARTS: { min: [number, number, number]; max: [number, number, number]; jaw: boolean; color: number }[] = [
  // 上腭
  { min: [-0.05, -0.11, -0.223], max: [0.05, -0.05, -0.083], jaw: false, color: 0x6a1f26 },
  // 喉咙后壁，挡住从张开的嘴里看穿到背后
  { min: [-0.07, -0.21, -0.238], max: [0.07, -0.02, -0.223], jaw: false, color: 0x3a1216 },
  // 舌头
  { min: [-0.032, -0.15, -0.218], max: [0.032, -0.115, -0.12], jaw: true, color: 0xf08294 },
];

function smoothstep(x: number, a: number, b: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** 顶点 i 上 Head 骨骼的权重 */
function headWeight(geo: THREE.BufferGeometry, i: number, headIdx: number): number {
  const si = geo.getAttribute('skinIndex');
  const sw = geo.getAttribute('skinWeight');
  let w = 0;
  for (let c = 0; c < 4; c++) if (si.getComponent(i, c) === headIdx) w += sw.getComponent(i, c);
  return w;
}

/** 鼻尖：Head 主导的顶点里最靠前的那个（加载时世界坐标） */
function findNoseTip(meshes: THREE.SkinnedMesh[], headIdx: number): THREE.Vector3 {
  const tip = new THREE.Vector3(0, 0, -Infinity);
  const v = new THREE.Vector3();
  for (const mesh of meshes) {
    const geo = mesh.geometry;
    const pos = geo.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      if (headWeight(geo, i, headIdx) < 0.5) continue;
      v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
      if (v.z > tip.z) tip.copy(v);
    }
  }
  // 最前面那排顶点左右都有，取到的可能偏一侧；模型左右对称，横向固定在中线
  tip.x = 0;
  return tip;
}

/** 把一批顶点复制一份追加到几何末尾（所有属性一起复制），返回 旧下标 → 新下标 */
function duplicateVertices(geo: THREE.BufferGeometry, olds: number[]): Map<number, number> {
  const base = geo.getAttribute('position').count;
  const map = new Map<number, number>();
  olds.forEach((o, k) => map.set(o, base + k));
  for (const name of Object.keys(geo.attributes)) {
    // 加载器给的是独立（非交错）属性，直接按原始数组拷贝，归一化的整型权重也原样保留
    const attr = geo.getAttribute(name) as THREE.BufferAttribute;
    const n = attr.itemSize;
    const src = attr.array;
    const arr = new (src.constructor as new (len: number) => typeof src)((base + olds.length) * n);
    arr.set(src.subarray(0, base * n));
    olds.forEach((o, k) => arr.set(src.subarray(o * n, o * n + n), (base + k) * n));
    geo.setAttribute(name, new THREE.BufferAttribute(arr, n, attr.normalized));
  }
  return map;
}

/** 下颌顶点的蒙皮：从 Head 的权重里按 w 比例分给 Jaw */
function reweightToJaw(geo: THREE.BufferGeometry, i: number, w: number, headIdx: number, jawIdx: number): void {
  const si = geo.getAttribute('skinIndex');
  const sw = geo.getAttribute('skinWeight');
  let head = -1;
  let slot = 0;
  for (let c = 0; c < 4; c++) {
    if (si.getComponent(i, c) === headIdx) head = c;
    if (sw.getComponent(i, c) < sw.getComponent(i, slot)) slot = c;
  }
  if (head < 0) return;
  const hw = sw.getComponent(i, head);
  if (slot === head) slot = (head + 1) % 4;
  // 空槽（或最小的那个）给 Jaw，被挤掉的权重并回 Head
  const spill = sw.getComponent(i, slot);
  si.setComponent(i, slot, jawIdx);
  sw.setComponent(i, slot, hw * w);
  sw.setComponent(i, head, hw * (1 - w) + spill);
}

/** 把一张网格里属于下颌的三角面拆出来（顶点复制一份，与上唇断开），蒙到 Jaw 上 */
function splitJaw(mesh: THREE.SkinnedMesh, tip: THREE.Vector3, headIdx: number, jawIdx: number): void {
  const geo = mesh.geometry;
  const index = geo.getIndex();
  if (!index) return;
  const pos = geo.getAttribute('position');
  const rel = Array.from({ length: pos.count }, (_, i) =>
    new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld).sub(tip),
  );
  const jawTris: number[] = [];
  for (let t = 0; t < index.count; t += 3) {
    const vs = [index.getX(t), index.getX(t + 1), index.getX(t + 2)];
    const allLow = vs.every((v) => rel[v].y < MOUTH_Y && headWeight(geo, v, headIdx) > 0.5);
    const cz = (rel[vs[0]].z + rel[vs[1]].z + rel[vs[2]].z) / 3;
    if (allLow && cz > JAW_BACK_Z) jawTris.push(t);
  }
  if (!jawTris.length) return;
  const olds = [...new Set(jawTris.flatMap((t) => [index.getX(t), index.getX(t + 1), index.getX(t + 2)]))];
  const map = duplicateVertices(geo, olds);
  const idx = Array.from({ length: index.count }, (_, k) => index.getX(k));
  for (const t of jawTris) for (let k = 0; k < 3; k++) idx[t + k] = map.get(idx[t + k])!;
  geo.setIndex(idx);
  for (const [o, n] of map) reweightToJaw(geo, n, smoothstep(rel[o].z, ...JAW_RAMP_Z), headIdx, jawIdx);
}

/** 口腔几块方块：一张蒙皮网格，按块分给 Head / Jaw，坐标换回网格本地 */
function buildMouth(ref: THREE.SkinnedMesh, tip: THREE.Vector3, headIdx: number, jawIdx: number) {
  const toLocal = ref.matrixWorld.clone().invert();
  const parts = MOUTH_PARTS.map((p) => {
    const size = new THREE.Vector3(...p.max).sub(new THREE.Vector3(...p.min));
    const center = new THREE.Vector3(...p.min).add(new THREE.Vector3(...p.max)).multiplyScalar(0.5).add(tip);
    const g = new THREE.BoxGeometry(size.x, size.y, size.z).toNonIndexed();
    g.translate(center.x, center.y, center.z);
    g.applyMatrix4(toLocal);
    const n = g.getAttribute('position').count;
    const rgb = new THREE.Color(p.color).toArray();
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3).map((_, k) => rgb[k % 3]), 3));
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Array(n * 4).fill(0).map((_, k) => (k % 4 ? 0 : p.jaw ? jawIdx : headIdx)), 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(new Array(n * 4).fill(0).map((_, k) => (k % 4 ? 0 : 1)), 4));
    return g;
  });
  const geometry = mergeGeometries(parts);
  for (const g of parts) g.dispose();
  const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7 });
  const mesh = new THREE.SkinnedMesh(geometry, material);
  mesh.name = 'DogMouth';
  mesh.position.copy(ref.position);
  mesh.quaternion.copy(ref.quaternion);
  mesh.scale.copy(ref.scale);
  return mesh;
}

/**
 * 给原模型加下巴：Head 下挂一根 Jaw 骨骼（转轴在嘴角），把下颌三角面切开蒙到 Jaw 上，嘴里补上腭/喉咙/舌头。
 * 绑定姿态下 Jaw 与 Head 的蒙皮完全一致，不转时外观和原模型一样。
 */
function addJaw(model: THREE.Object3D): { geometries: THREE.BufferGeometry[]; materials: THREE.Material[] } {
  const meshes: THREE.SkinnedMesh[] = [];
  model.traverse((o) => {
    if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh);
  });
  const ref = meshes[0];
  const headIdx = ref?.skeleton.bones.findIndex((b) => b.name === 'Head') ?? -1;
  if (!ref || headIdx < 0) return { geometries: [], materials: [] };
  model.updateMatrixWorld(true);
  const head = ref.skeleton.bones[headIdx];
  const tip = findNoseTip(meshes, headIdx);

  // Jaw 在加载时世界里只有平移（朝向与模型一致，绕本地 X 转就是张嘴），换到绑定空间：bindMatrix × matrixWorld⁻¹ × 平移；
  // 挂在 Head 下的本地矩阵 = Head 逆绑定 × Jaw 绑定
  const jawBind = ref.bindMatrix
    .clone()
    .multiply(ref.matrixWorld.clone().invert())
    .multiply(new THREE.Matrix4().makeTranslation(JAW_HINGE.clone().add(tip)));
  const jaw = new THREE.Bone();
  jaw.name = 'Jaw';
  new THREE.Matrix4()
    .multiplyMatrices(ref.skeleton.boneInverses[headIdx], jawBind)
    .decompose(jaw.position, jaw.quaternion, jaw.scale);
  head.add(jaw);
  const jawInverse = jawBind.clone().invert();

  // 原来几张网格共用一套骨骼：同一套旧骨骼只生成一套带 Jaw 的新骨骼
  const skeletons = new Map<THREE.Skeleton, THREE.Skeleton>();
  const withJaw = (old: THREE.Skeleton) => {
    let next = skeletons.get(old);
    if (!next) {
      next = new THREE.Skeleton([...old.bones, jaw], [...old.boneInverses.map((m) => m.clone()), jawInverse.clone()]);
      skeletons.set(old, next);
    }
    return next;
  };
  const mouth = buildMouth(ref, tip, headIdx, ref.skeleton.bones.length);
  ref.parent?.add(mouth);
  mouth.updateMatrixWorld();
  const refSkeleton = ref.skeleton;
  for (const mesh of meshes) {
    const old = mesh.skeleton;
    splitJaw(mesh, tip, headIdx, old.bones.length);
    mesh.bind(withJaw(old), mesh.bindMatrix.clone());
  }
  mouth.bind(withJaw(refSkeleton), ref.bindMatrix.clone());
  // 新骨骼的 matrixWorld 还是初始单位阵；随后量包围盒会按它算蒙皮，先刷新
  model.updateMatrixWorld(true);
  return { geometries: [mouth.geometry], materials: [mouth.material as THREE.Material] };
}

function createBarkText(): THREE.Sprite {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.font = '900 84px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineWidth = 12;
  ctx.strokeStyle = '#1b110c';
  ctx.strokeText('汪!', 128, 68);
  ctx.fillStyle = '#ffe14d';
  ctx.fillText('汪!', 128, 68);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
  sprite.scale.set(0.42, 0.21, 1);
  sprite.renderOrder = 10;
  sprite.visible = false;
  return sprite;
}

/**
 * 骨骼在模型空间里绕某轴转动：预先把模型轴换算到骨骼自身坐标系。
 * rest 为没有动画轨道的骨骼记下的静止姿态：混合器不会每帧复位这类骨骼，
 * 不先复位的话 rotateOnAxis 会一帧帧累加（耳根、尾根、下巴都属于这类）。
 */
interface BoneTwist {
  bone: THREE.Object3D;
  pitch: THREE.Vector3;
  yaw: THREE.Vector3;
  rest: THREE.Quaternion | null;
}

function boneTwist(model: THREE.Object3D, name: string, animated: Set<string>): BoneTwist | null {
  const bone = model.getObjectByName(name);
  if (!bone) return null;
  const inv = bone.getWorldQuaternion(new THREE.Quaternion()).invert();
  return {
    bone,
    pitch: new THREE.Vector3(1, 0, 0).applyQuaternion(inv).normalize(),
    yaw: new THREE.Vector3(0, 1, 0).applyQuaternion(inv).normalize(),
    rest: animated.has(name) ? null : bone.quaternion.clone(),
  };
}

/** 动画片段里带旋转轨道的骨骼名（轨道名形如 "Ear2L.quaternion"） */
function animatedBones(clip: THREE.AnimationClip | null): Set<string> {
  const names = new Set<string>();
  for (const track of clip?.tracks ?? []) if (track.name.endsWith('.quaternion')) names.add(track.name.split('.')[0]);
  return names;
}

/** 每个座位一只：骨骼模型复制自原件（几何与材质共用），动画与“汪!”各自独立 */
export function createDogRig(template: DogTemplate): DogRig {
  const root = new THREE.Group();
  root.name = 'dog';
  const body = new THREE.Group();
  root.add(body);
  const model = cloneSkinned(template.model);
  body.add(model);
  model.updateMatrixWorld(true);

  const mixer = new THREE.AnimationMixer(model);
  if (template.idle) mixer.clipAction(template.idle).play();

  // 加载器会去掉名字里的点：Ear1.L → Ear1L
  const animated = animatedBones(template.idle);
  const twist = (name: string) => boneTwist(model, name, animated);
  const neck = twist('Neck2');
  const head = twist('Head');
  const jaw = twist('Jaw');
  const earL = twist('Ear1L');
  const earR = twist('Ear1R');
  const tails = ['Tail1', 'Tail2', 'Tail3'].map(twist);
  const resets = [neck, head, jaw, earL, earR, ...tails].filter((tw): tw is BoneTwist => !!tw?.rest);

  const barkText = createBarkText();
  root.add(barkText);
  root.visible = false;

  return {
    root,
    body,
    barkText,
    update(dt, open, flop, t) {
      mixer.update(dt);
      for (const tw of resets) tw.bone.quaternion.copy(tw.rest!);
      // 叫：伸脖仰头（绕模型 X 轴负向为抬头）
      if (neck) neck.bone.rotateOnAxis(neck.pitch, -0.3 * open);
      if (head) head.bone.rotateOnAxis(head.pitch, -0.42 * open);
      // 张嘴：下巴绕嘴角往下转
      if (jaw) jaw.bone.rotateOnAxis(jaw.pitch, JAW_OPEN * open);
      // 耳朵往后压，叫完还抖两下
      for (const ear of [earL, earR]) if (ear) ear.bone.rotateOnAxis(ear.pitch, -0.7 * open - flop);
      // 尾巴狂摇，越往尾尖幅度越大
      tails.forEach((tw, i) => tw?.bone.rotateOnAxis(tw.yaw, (0.35 + 0.2 * i) * Math.sin(t * 20 - i * 0.6)));
    },
    dispose() {
      root.removeFromParent();
      mixer.stopAllAction();
      mixer.uncacheRoot(model);
      barkText.material.map?.dispose();
      barkText.material.dispose();
    },
  };
}

/** 一声“汪”的时间曲线：0 → 叫到最响 → 收口，返回 0..1 */
export function barkOpen(sinceBark: number): number {
  if (sinceBark < 0) return 0;
  if (sinceBark < 0.07) return sinceBark / 0.07;
  if (sinceBark < 0.17) return 1;
  if (sinceBark < 0.38) return 1 - (sinceBark - 0.17) / 0.21;
  return 0;
}
