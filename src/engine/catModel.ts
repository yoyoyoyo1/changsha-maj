import * as THREE from 'three/webgpu';
import { createPaperStrips } from './paperStrips';
import { paintTabbyWhite } from './tabbyWhite';
import { getBreedSpec, isTabbyWhite, resolveCatAppearance } from '../shared/catBreeds';
import { compactStaticChildren } from './geometryBatch';
import { buildCatLimbs, type HindLegJoints } from './catLimbs';
import { createSkinnedMesh, writeSkinWeights } from './catSkin';
import { createEyes, createIrisTexture, createMouth, sculptEar, sculptHead } from './catFace';
import type { CatConfig, CatPaintStroke } from '../shared/types';

export interface CatPaintSurface {
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
}

export interface CatRig {
  setPaperStrips: (count: number) => void;
  root: THREE.Group;
  bodyPivot: THREE.Group;
  headGroup: THREE.Group;
  torsoGroup: THREE.Group;
  /** 胸椎：弓背/伏低/前探（静止为 0），衣身随之蒙皮弯曲 */
  chest: THREE.Bone;
  /** 颈椎：伸脖子、点头，头仍可在 headGroup 上单独转 */
  neck: THREE.Group;
  leftEar: THREE.Group;
  rightEar: THREE.Group;
  leftArm: THREE.Group;
  rightArm: THREE.Group;
  /** 前腿的肘、腕关节（静止时旋转为 0），由 setCatRestPose 每帧复位 */
  leftElbow: THREE.Group;
  rightElbow: THREE.Group;
  leftWrist: THREE.Group;
  rightWrist: THREE.Group;
  leftLeg: THREE.Group;
  rightLeg: THREE.Group;
  /** 后腿髋、膝、跗（脚跟）、趾关节，静止为坐姿 */
  leftHind: HindLegJoints;
  rightHind: HindLegJoints;
  /** 尾巴整体摆动与尾尖卷曲的控制节点；实际按多节骨骼带延迟地传到尾尖 */
  tailPivot: THREE.Group;
  tailTip: THREE.Group;
  tailBones: THREE.Bone[];
  /** anger 0..1：压眼皮瞪眼、怒眉、张嘴露獠牙 */
  express: (blink: number, smile?: number, openMouth?: number, anger?: number) => void;
  cheekPawPrint: THREE.Mesh;
  dizzyStars: THREE.Group;
  angerMark: THREE.Group;
  heartMark: THREE.Group;
  hitProxy: THREE.Mesh;
  baseEarZ: number;
  paintTargets: { mesh: THREE.Mesh; part: 'head' | 'body' | 'tail' }[];
  paintCanvases: Record<'head' | 'body' | 'tail', CatPaintSurface>;
  disposables: {
    geometries: THREE.BufferGeometry[];
    materials: THREE.Material[];
    textures: THREE.Texture[];
  };
  config: CatConfig;
}

function drawSinglePaintStroke(ctx: CanvasRenderingContext2D, stroke: CatPaintStroke): void {
  ctx.fillStyle = stroke.color;
  ctx.beginPath();
  ctx.arc(stroke.x * 512, (1 - stroke.y) * 512, stroke.radius * 512, 0, Math.PI * 2);
  ctx.fill();
}

function paintCoatCanvas(
  ctx: CanvasRenderingContext2D,
  config: CatConfig,
  part: 'head' | 'body' | 'tail',
): void {
  const baseColor = part === 'tail' ? config.colors.tail : config.colors.body;
  ctx.fillStyle = baseColor;
  ctx.fillRect(0, 0, 512, 512);

  if (!config.isWhiteMold) {
    if (isTabbyWhite(config)) {
      paintTabbyWhite(ctx, config.colors, part);
    } else if (config.pattern === 'tabby') {
      // 缅因是棕底黑褐虎斑，纹路要比橘猫深得多才看得出来
      const brownTabby = config.breed === 'maine_coon';
      if (part === 'head') {
        // 额头山形虎斑和顺着颧骨收尖的两道侧纹
        ctx.fillStyle = brownTabby ? 'rgba(46,30,18,0.58)' : 'rgba(130,62,16,0.34)';
        ctx.beginPath();
        ctx.moveTo(256, 196);
        ctx.bezierCurveTo(245, 161, 244, 111, 256, 62);
        ctx.bezierCurveTo(268, 111, 267, 161, 256, 196);
        ctx.fill();
        for (const side of [-1, 1]) {
          ctx.save();
          ctx.translate(256, 0);
          ctx.scale(side, 1);
          ctx.beginPath();
          ctx.moveTo(12, 200);
          ctx.bezierCurveTo(12, 166, 20, 128, 54, 98);
          ctx.quadraticCurveTo(36, 135, 38, 174);
          ctx.lineTo(29, 161);
          ctx.quadraticCurveTo(20, 173, 12, 200);
          ctx.fill();
          for (const y of [252, 281]) {
            ctx.beginPath();
            ctx.moveTo(55, y + 12);
            ctx.quadraticCurveTo(91, y + 5, 144, y - 23);
            ctx.bezierCurveTo(130, y + 1, 96, y + 21, 55, y + 12);
            ctx.fill();
          }
          ctx.restore();
        }
      } else if (part === 'tail') {
        // TubeGeometry 的 U 方向沿尾巴长度延伸，竖向条纹才能呈现真实的横环橘猫尾纹
        ctx.fillStyle = brownTabby ? 'rgba(42,27,16,0.6)' : 'rgba(118, 56, 14, 0.36)';
        for (let x = 26; x < 492; x += 56) {
          ctx.fillRect(x, 0, 22, 512);
        }
      }
    } else if (config.pattern === 'calico') {
      // 参考图红框三花猫：雪白底色 + 左侧墨黑眉耳大斑 + 右侧柔和橘金小颊斑 + 头顶墨斑
      if (part === 'head') {
        ctx.fillStyle = '#2a282c';
        ctx.beginPath();
        ctx.moveTo(112, 144);
        ctx.bezierCurveTo(131, 87, 228, 63, 287, 97);
        ctx.bezierCurveTo(323, 129, 295, 156, 264, 160);
        ctx.bezierCurveTo(228, 169, 244, 216, 193, 225);
        ctx.bezierCurveTo(137, 236, 106, 196, 112, 144);
        ctx.fill();
        ctx.fillStyle = '#ea973c';
        ctx.beginPath();
        ctx.moveTo(298, 266);
        ctx.bezierCurveTo(321, 214, 397, 199, 372, 269);
        ctx.bezierCurveTo(359, 331, 292, 350, 298, 266);
        ctx.fill();
        ctx.beginPath();
        ctx.moveTo(126, 291);
        ctx.bezierCurveTo(124, 251, 186, 248, 199, 279);
        ctx.bezierCurveTo(222, 342, 113, 350, 126, 291);
        ctx.fill();
      } else if (part === 'body') {
        ctx.fillStyle = '#2a282c';
        ctx.beginPath();
        ctx.ellipse(150, 180, 90, 74, 0.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#eb9a3e';
        ctx.beginPath();
        ctx.ellipse(354, 300, 86, 70, -0.25, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (config.pattern === 'cow') {
      ctx.fillStyle = '#27262b';
      ctx.beginPath();
      ctx.ellipse(156, 152, 92, 74, 0.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(370, 330, 98, 78, -0.3, 0, Math.PI * 2);
      ctx.fill();
    } else if (config.pattern === 'point') {
      // 参考图暹罗猫：温润收敛的椭圆巧克力重点面罩，外圈清晰露出暖奶额头与颊边
      if (part === 'head') {
        const grad = ctx.createRadialGradient(256, 268, 24, 256, 268, 96);
        grad.addColorStop(0, config.colors.ears);
        grad.addColorStop(0.58, config.colors.ears);
        grad.addColorStop(0.84, 'rgba(70, 53, 45, 0.45)');
        grad.addColorStop(1, 'rgba(70, 53, 45, 0)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 512, 512);
      } else if (part === 'tail') {
        ctx.fillStyle = config.colors.ears;
        ctx.fillRect(0, 0, 512, 512);
      }
    } else if (config.pattern === 'tuxedo') {
      // 参考图黑礼服猫：炭黑面庞 + 精致高耸倒 V 雪白嘴套（尖端直达鼻下）
      ctx.fillStyle = config.colors.belly;
      if (part === 'head') {
        ctx.beginPath();
        ctx.moveTo(256, 254);
        ctx.quadraticCurveTo(206, 276, 178, 344);
        ctx.quadraticCurveTo(256, 416, 334, 344);
        ctx.quadraticCurveTo(306, 276, 256, 254);
        ctx.closePath();
        ctx.fill();
      } else if (part === 'body') {
        ctx.beginPath();
        ctx.ellipse(256, 296, 108, 148, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (part === 'head') {
      // 口鼻垫与下颌的浅毛顺着曲面晕开，保留各自品种的底色。
      if (config.pattern === 'tabby' || config.pattern === 'solid' || config.pattern === 'point') {
        for (const side of [-1, 1]) {
          ctx.save();
          ctx.translate(256 + side * 10, 313);
          ctx.scale(0.64, 1);
          const mask = ctx.createRadialGradient(0, 0, 13, 0, 0, 42);
          const opacity = config.pattern === 'point' ? 0.09 : 0.73;
          mask.addColorStop(0, config.colors.belly);
          mask.addColorStop(1, config.colors.belly + '00');
          ctx.fillStyle = mask;
          ctx.globalAlpha = opacity;
          ctx.fillRect(-44, -44, 88, 88);
          ctx.restore();
        }
      }
      // 与眼窝相接的短毛暗部，眨眼时保留。
      for (const x of [226, 286]) {
        ctx.save();
        ctx.translate(x, 246);
        ctx.scale(0.61, 1);
        const shadow = ctx.createRadialGradient(0, 0, 18, 0, 0, 45);
        shadow.addColorStop(0, 'rgba(58,29,16,0.32)');
        shadow.addColorStop(1, 'rgba(58,29,16,0)');
        ctx.fillStyle = shadow;
        ctx.fillRect(-46, -46, 92, 92);
        ctx.restore();
      }
    }

    if (part === 'head' && config.blush) {
      const drawBlush = (bx: number, by: number) => {
        const g = ctx.createRadialGradient(bx, by, 4, bx, by, 38);
        g.addColorStop(0, 'rgba(244, 128, 136, 0.42)');
        g.addColorStop(1, 'rgba(244, 128, 136, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(bx, by, 38, 0, Math.PI * 2);
        ctx.fill();
      };
      drawBlush(196, 302);
      drawBlush(316, 302);
    }

    // 固定分布的顺毛笔触，撤销和重绘时毛纹不会跳动。
    if (part === 'head' && !getBreedSpec(config.breed).morphology.hairless) {
      for (let pass = 0; pass < 2; pass++) {
        ctx.strokeStyle = pass === 0 ? 'rgba(47,23,10,0.036)' : 'rgba(255,253,242,0.044)';
        ctx.lineWidth = 0.85;
        ctx.beginPath();
        for (let i = 0; i < 3200; i++) {
          const x = (i * 173.19 + pass * 69) % 512;
          const y = (i * i * 0.0571 + 367 * i + pass * 139) % 512;
          const a = (x - 256) * Math.PI / 128;
          ctx.moveTo(x, y);
          ctx.lineTo(x + Math.sin(a) * 2.3, y + (y < 244 ? -5 : 4) * (0.5 + i % 5 / 8));
        }
        ctx.stroke();
      }
    }
  }

  for (const stroke of config.paintStrokes) {
    if (stroke.part !== part) continue;
    drawSinglePaintStroke(ctx, stroke);
  }
}

/**
 * 512×512 高清毛发纹理：
 * 头部 UV 正面居中于 (256, 256)。
 */
function renderCoatTexture(
  config: CatConfig,
  part: 'head' | 'body' | 'tail',
): CatPaintSurface {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  paintCoatCanvas(ctx, config, part);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return { canvas, texture };
}

/** 在工坊画笔拖动时增量绘制单笔到已有 CanvasTexture，避免销毁重建整只 3D 猫咪模型。 */
export function applyCatPaintStroke(rig: CatRig, stroke: CatPaintStroke): void {
  const surface = rig.paintCanvases[stroke.part];
  if (!surface) return;
  const ctx = surface.canvas.getContext('2d');
  if (!ctx) return;
  drawSinglePaintStroke(ctx, stroke);
  surface.texture.needsUpdate = true;
}

/** 在撤销/清空画笔时原地重绘毛发贴图，无需重建任何几何体与材质。 */
export function redrawCatCoatTextures(rig: CatRig, config: CatConfig): void {
  for (const part of ['head', 'body', 'tail'] as const) {
    const surface = rig.paintCanvases[part];
    const ctx = surface.canvas.getContext('2d');
    if (!ctx) continue;
    paintCoatCanvas(ctx, config, part);
    surface.texture.needsUpdate = true;
  }
  rig.config = config;
}

/**
 * 中式团寿铜钱锦缎唐装纹理（512×512），高雅织锦暗纹，避免拉伸塑料感。
 */
function renderTangSuitTexture(config: CatConfig): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = config.colors.outfitPrimary;
  ctx.fillRect(0, 0, 512, 512);

  if (!config.isWhiteMold) {
    // 细密斜织丝绸纹理
    ctx.fillStyle = 'rgba(255,255,255,0.032)';
    for (let x = 0; x < 512; x += 6) {
      ctx.fillRect(x, 0, 1.5, 512);
    }

    // 参考图风格的清雅铜钱团纹暗花（间距匀称、不过分拉伸）
    ctx.strokeStyle = 'rgba(255, 242, 206, 0.28)';
    ctx.lineWidth = 2.2;
    const stepX = 64;
    const stepY = 74;
    for (let row = 0; row < 7; row++) {
      for (let col = 0; col < 8; col++) {
        const cx = col * stepX + (row % 2 === 0 ? 32 : 0);
        const cy = row * stepY + 36;
        ctx.beginPath();
        ctx.arc(cx, cy, 19, 0, Math.PI * 2);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, 12.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeRect(cx - 5, cy - 5, 10, 10);
      }
    }

    // 上轻下沉的自然体积明暗渐变
    const grad = ctx.createLinearGradient(0, 0, 0, 512);
    grad.addColorStop(0, 'rgba(255,255,255,0.07)');
    grad.addColorStop(0.55, 'rgba(0,0,0,0)');
    grad.addColorStop(1, 'rgba(0,0,0,0.22)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 512);

    // 下摆细金边滚条
    ctx.fillStyle = config.colors.outfitTrim;
    ctx.globalAlpha = 0.78;
    ctx.fillRect(0, 482, 512, 10);
    ctx.globalAlpha = 1;
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

function createPawPrintTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 128, 128);
  ctx.fillStyle = '#e04252';
  ctx.beginPath();
  ctx.ellipse(64, 78, 28, 22, 0, 0, Math.PI * 2);
  ctx.fill();
  const toes: [number, number][] = [
    [32, 48],
    [53, 34],
    [76, 34],
    [96, 48],
  ];
  for (const [x, y] of toes) {
    ctx.beginPath();
    ctx.ellipse(x, y, 11, 14, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  const shade = (x: number, y: number, width: number, height: number) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(width, height);
    const grad = ctx.createRadialGradient(0, 0, 0.18, 0, 0, 1);
    grad.addColorStop(0, 'rgba(10,6,3,0.86)');
    grad.addColorStop(0.6, 'rgba(10,6,3,0.45)');
    grad.addColorStop(1, 'rgba(10,6,3,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();
  };
  shade(64, 59, 60, 50);
  for (const side of [-1, 1]) {
    shade(64 + side * 15, 98, 21, 24);
    shade(64 + side * 34, 75, 19, 29);
  }
  return new THREE.CanvasTexture(c);
}

const TORSO_Y = 0.43;
/** 胸椎关节（衣身局部，乘体型比例）：腰线略低于胸口、贴着后背 */
const WAIST_Y = -0.03;
const WAIST_Z = -0.1;
/** 颈椎关节：领口中心 */
const NECK_Y = 0.25;
const NECK_Z = 0.06;
let sharedShadowTex: THREE.CanvasTexture | null = null;
let sharedPawPrintTex: THREE.CanvasTexture | null = null;

export function buildCatRig(config: CatConfig): CatRig {
  config = resolveCatAppearance(config);
  const tabbyWhite = isTabbyWhite(config);
  const calico = !config.isWhiteMold && !tabbyWhite && config.pattern === 'calico';
  const spec = getBreedSpec(config.breed);
  const m = spec.morphology;

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const textures: THREE.Texture[] = [];
  const paintTargets: { mesh: THREE.Mesh; part: 'head' | 'body' | 'tail' }[] = [];

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(mat: T): T => {
    materials.push(mat);
    return mat;
  };

  const furRoughness = m.hairless ? 0.64 : 0.88;
  // 有毛的部位加一层柔光(sheen)：掠射角泛起天鹅绒般的透光边，替代哑光塑料感；无毛猫保持皮肤质感
  const furMaterial = (params: THREE.MeshStandardMaterialParameters) => trackMat(m.hairless
    ? new THREE.MeshStandardMaterial(params)
    : new THREE.MeshPhysicalMaterial({
      // 柔光是叠加的亮色，颜色压暗才不会把深色毛（黑礼服）洗成灰
      ...params, sheen: 1, sheenRoughness: 0.55, sheenColor: new THREE.Color(0x4f443b),
    }));

  const headSurface = renderCoatTexture(config, 'head');
  const bodySurface = renderCoatTexture(config, 'body');
  const tailSurface = renderCoatTexture(config, 'tail');
  const headTex = headSurface.texture;
  const bodyTex = bodySurface.texture;
  const tailTex = tailSurface.texture;
  const suitTex = renderTangSuitTexture(config);
  textures.push(headTex, bodyTex, tailTex, suitTex);

  const headMat = furMaterial({
    color: 0xffffff,
    map: headTex,
    roughness: furRoughness,
    metalness: 0.0,
    envMapIntensity: 0.18,
  });
  const bodyMat = furMaterial({
    color: 0xffffff,
    map: bodyTex,
    roughness: furRoughness,
    metalness: 0.0,
    envMapIntensity: 0.18,
  });
  const earMat = furMaterial({
    vertexColors: true, roughness: furRoughness, envMapIntensity: 0.18,
  });
  const limbMat = furMaterial({
    color: config.colors.limbs,
    vertexColors: tabbyWhite,
    roughness: furRoughness,
    metalness: 0.0,
    envMapIntensity: 0.18,
  });
  const pawMat = furMaterial({
    color: config.colors.paws,
    roughness: 0.84,
    metalness: 0.0,
    envMapIntensity: 0.16,
  });
  const padMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.pads,
      roughness: 0.56,
      metalness: 0.0,
      envMapIntensity: 0.2,
    }),
  );
  const tailMat = furMaterial({
    color: 0xffffff,
    map: tailTex,
    roughness: furRoughness,
    metalness: 0.0,
    envMapIntensity: 0.18,
  });
  const outfitMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: suitTex,
      roughness: 0.72,
      metalness: 0.04,
      envMapIntensity: 0.24,
    }),
  );
  const trimMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.outfitTrim,
      roughness: 0.36,
      metalness: 0.5,
      envMapIntensity: 0.6,
    }),
  );
  const collarMat =
    !config.isWhiteMold && spec.collarColor
      ? trackMat(
          new THREE.MeshStandardMaterial({
            color: spec.collarColor,
            roughness: 0.62,
            metalness: 0.06,
            envMapIntensity: 0.22,
          }),
        )
      : trimMat;

  const irisTexture = createIrisTexture(config.colors.eyes, tabbyWhite);
  textures.push(irisTexture);
  const eyesMat = trackMat(new THREE.MeshStandardMaterial({
    map: irisTexture,
    emissive: 0xffffff,
    emissiveMap: irisTexture,
    // 自发光只用来提亮虹膜暗部，过高会让眼睛像贴片一样发平
    emissiveIntensity: tabbyWhite ? 0.17 : 0.25,
    roughness: 0.2,
    envMapIntensity: 0.16,
  }));
  const noseMat = trackMat(new THREE.MeshStandardMaterial({ color: config.colors.pads, roughness: 0.46 }));
  const darkLineMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x2a1d18, roughness: 0.62 }));

  const root = new THREE.Group();
  const bodyPivot = new THREE.Group();
  root.add(bodyPivot);

  if (!sharedShadowTex) sharedShadowTex = createContactShadowTexture();
  const shadowMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: sharedShadowTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.8,
    }),
  );
  const shadowDisc = new THREE.Mesh(trackGeo(new THREE.CircleGeometry(0.38, 32)), shadowMat);
  shadowDisc.rotation.x = -Math.PI / 2;
  shadowDisc.position.y = 0.0015;
  root.add(shadowDisc);

  // 侧看从后坐的髋部向胸口前倾。截面依次为高度、左右半径、前后半径和脊线偏移。
  const torsoGroup = new THREE.Group();
  torsoGroup.position.y = TORSO_Y;
  bodyPivot.add(torsoGroup);
  const [bx, by, bz] = m.bodyScale;
  const profile = [
    [-0.235, 0.0, 0.0, -0.072],
    [-0.232, 0.216, 0.193, -0.072],
    [-0.215, 0.228, 0.203, -0.069],
    [-0.18, 0.224, 0.197, -0.065],
    [-0.124, 0.209, 0.185, -0.054],
    [-0.065, 0.195, 0.174, -0.036],
    [-0.025, 0.193, 0.171, -0.014],
    [0.022, 0.198, 0.174, 0.007],
    [0.068, 0.21, 0.181, 0.023],
    [0.115, 0.216, 0.181, 0.038],
    [0.16, 0.205, 0.174, 0.048],
    [0.196, 0.184, 0.161, 0.054],
    [0.228, 0.158, 0.151, 0.057],
    [0.25, 0, 0, 0.057],
  ];
  const jacketGeo = trackGeo(new THREE.LatheGeometry(
    profile.map(([y, width]) => new THREE.Vector2(width * bx, y * by)), 32, Math.PI,
  ));
  const jacketPositions = jacketGeo.getAttribute('position');
  for (let i = 0; i < jacketPositions.count; i++) {
    const [y, width, depth, center] = profile[i % profile.length];
    const z = width === 0 ? 0 : jacketPositions.getZ(i) * depth / (width * bx);
    jacketPositions.setZ(i, (z + center) * bz);
    jacketGeo.attributes.uv.setY(i, (y + 0.235) / 0.485);
  }
  jacketGeo.computeVertexNormals();

  // 脊柱分两节：torsoGroup 本身是腰臀，胸椎骨骼挂着肩、脖子和头；衣身按高度在两节之间平滑过渡，
  // 弓背、伏低、前探时唐装跟着弯而不是整块转动。胸椎关节在后背一侧，前倾时胸口收拢。
  const hipsBone = new THREE.Bone();
  const chest = new THREE.Bone();
  chest.position.set(0, WAIST_Y * by, WAIST_Z * bz);
  torsoGroup.add(hipsBone, chest);
  const spineWeights = (p: THREE.Vector3) => {
    const w = THREE.MathUtils.smoothstep(p.y, chest.position.y - 0.11 * by, chest.position.y + 0.09 * by);
    return [1 - w, w];
  };
  /** 胸椎以上的刚体部件：换算到胸椎坐标后挂上去 */
  const onChest = <T extends THREE.Object3D>(obj: T) => {
    obj.position.sub(chest.position);
    chest.add(obj);
    return obj;
  };
  writeSkinWeights(jacketGeo, spineWeights);
  const jacketMesh = createSkinnedMesh(jacketGeo, outfitMat, [hipsBone, chest], torsoGroup);
  jacketMesh.castShadow = jacketMesh.receiveShadow = true;

  // 短衣下方露出的腹毛与臀部仍可在工坊上色。
  const torsoFurDome = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(1, 28, 18)), bodyMat);
  torsoFurDome.scale.set(0.223 * bx, 0.178, 0.195 * bz);
  torsoFurDome.position.set(0, -0.252, -0.078 * bz);
  torsoGroup.add(torsoFurDome);
  paintTargets.push({ mesh: torsoFurDome, part: 'body' });

  const collarBase = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.158 * bx, 0.18 * bx, 0.065, 32, 1, true)),
    collarMat === trimMat ? outfitMat : collarMat,
  );
  collarBase.scale.z = bz / bx;
  collarBase.position.set(0, 0.245 * by, 0.057 * bz);
  const collarRim = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.169 * bx, 0.012, 8, 32)), collarMat,
  );
  collarRim.rotation.x = Math.PI / 2;
  collarRim.scale.y = bz / bx;
  collarRim.position.set(0, 0.249 * by, 0.057 * bz);
  onChest(collarBase);
  onChest(collarRim);

  // 从领口探出的白胸毛，收尖在第一粒盘扣上方；缅因的鬃领用同一块，按 neckFluff 放宽。
  if (tabbyWhite || (m.neckFluff > 0.15 && !config.isWhiteMold)) {
    const bib = trackGeo(new THREE.SphereGeometry(1, 32, 16));
    const pos = bib.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      const edge = Math.max(0, -y) * Math.cos(x * 13);
      pos.setXYZ(i, x * m.neckFluff * (1 + 0.45 * y), 0.273 + 0.085 * y - edge * 0.009,
        0.219 + z * 0.047 - 0.046 * x * x - 0.014 * y);
    }
    bib.computeVertexNormals();
    const bibMat = trackMat(new THREE.MeshStandardMaterial({ color: config.colors.belly, roughness: furRoughness }));
    onChest(new THREE.Mesh(bib, bibMat));
  }

  // 前襟和盘扣共用衣身截面，随着胸腹曲线贴合。
  const seam = profile.slice(2, -1).map(([y, , depth, center]) =>
    new THREE.Vector3(0, y * by, (center + depth) * bz + 0.002));
  const placketGeo = trackGeo(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(seam), 20, 0.0065, 6));
  writeSkinWeights(placketGeo, spineWeights);
  createSkinnedMesh(placketGeo, trimMat, [hipsBone, chest], torsoGroup);
  const loopGeo = trackGeo(new THREE.TorusGeometry(0.009, 0.0035, 6, 10));
  const beadGeo = trackGeo(new THREE.SphereGeometry(0.013, 10, 8));
  for (const index of [8, 6, 4]) {
    const frog = new THREE.Group();
    frog.position.copy(seam[index]);
    frog.position.z += 0.005;
    const knot = new THREE.Mesh(beadGeo, trimMat);
    knot.position.z = 0.006;
    frog.add(knot);
    for (const side of [-1, 1]) {
      const loop = new THREE.Mesh(loopGeo, trimMat);
      loop.position.x = side * 0.024;
      loop.scale.x = 1.95;
      loop.rotation.y = side * 0.13;
      frog.add(loop);
    }
    if (frog.position.y > chest.position.y) onChest(frog);
    else torsoGroup.add(frog);
  }

  // 颈椎：关节藏在领口里，头绕它点头、伸脖子时沿弧线移动；领口和下巴之间补一截颈毛，抬头低头不露缝
  const neck = new THREE.Group();
  neck.position.set(0, NECK_Y * by, NECK_Z * bz);
  const neckBase = neck.position.clone();
  onChest(neck);
  const neckFur = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.1 * bx, 0.13 * bx, 0.2, 20, 1, true)), bodyMat,
  );
  neckFur.scale.z = bz / bx;
  neckFur.position.y = 0.07;
  neck.add(neckFur);

  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.44 * by + 0.048, 0.084).sub(neckBase);
  neck.add(headGroup);

  const head = sculptHead(spec);
  const { rx: headRx, ry: headRy, rz: headRz, eyeX: eyeOffsetX, eyeY: eyeOffsetY, surfaceZ } = head;
  const headMesh = new THREE.Mesh(trackGeo(head.geometry), headMat);
  headMesh.castShadow = true;
  headGroup.add(headMesh);
  paintTargets.push({ mesh: headMesh, part: 'head' });

  const { geometry: eyeGeometry, blink, upperLid } = createEyes(head);
  const eyes = new THREE.Mesh(trackGeo(eyeGeometry), eyesMat);
  headGroup.add(eyes);

  const pointOnFace = (x: number, y: number, offset = 0.003) =>
    new THREE.Vector3(x, y, surfaceZ(x, y) + offset);
  const line = (points: THREE.Vector3[], radius: number, material: THREE.Material = darkLineMat) => {
    const curve = new THREE.CatmullRomCurve3(points);
    const geo = trackGeo(new THREE.TubeGeometry(curve, 12, radius, 6));
    headGroup.add(new THREE.Mesh(geo, material));
    return geo;
  };

  // 圆角倒三角鼻镜，鼻翼略宽，下端接人中和沿口鼻垫弯曲的唇线。
  const noseY = -headRy * 0.185;
  const noseGeo = trackGeo(new THREE.SphereGeometry(1, 20, 12));
  const nosePos = noseGeo.getAttribute('position');
  for (let i = 0; i < nosePos.count; i++) {
    const y = nosePos.getY(i);
    const x = nosePos.getX(i) * (0.029 + y * 0.017);
    nosePos.setXYZ(i, x, 0.019 * y - 0.003 * Math.exp(-((x * 95) ** 2)), 0.017 * nosePos.getZ(i));
  }
  noseGeo.computeVertexNormals();
  const nose = new THREE.Mesh(noseGeo, noseMat);
  nose.position.copy(pointOnFace(0, noseY, 0.008));
  headGroup.add(nose);
  const mouthY = -headRy * 0.325;
  line([pointOnFace(0, noseY), pointOnFace(0, noseY - 0.024), pointOnFace(0, mouthY)], 0.0028);

  const mouth = createMouth(head, tabbyWhite);
  const lips = new THREE.Mesh(trackGeo(mouth.geometry), trackMat(new THREE.MeshBasicMaterial({ vertexColors: true })));
  headGroup.add(lips);
  // 生气的脸：眉心上方两道往下压的怒眉、张嘴时露出的两颗獠牙。平时隐藏。
  const angerFace = new THREE.Group();
  angerFace.visible = false;
  headGroup.add(angerFace);
  const faceTube = (points: THREE.Vector3[], radius: number, material: THREE.Material) => {
    const geo = trackGeo(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points), 16, radius, 6));
    const mesh = new THREE.Mesh(geo, material);
    angerFace.add(mesh);
    return mesh;
  };
  const lidLines: THREE.Mesh[] = [];
  const { eyeWidth, eyeHeight } = head;
  const browMat = trackMat(new THREE.MeshStandardMaterial({
    color: config.colors.body === config.colors.ears ? 0x2a1d18 : 0x241713, roughness: 0.7,
  }));
  const fangs: THREE.Mesh[] = [];
  const fangGeo = trackGeo(new THREE.ConeGeometry(0.0072, 0.024, 8).translate(0, -0.012, 0).rotateX(Math.PI));
  const fangMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xfbf6ec, roughness: 0.35 }));
  for (const side of [-1, 1]) {
    // 怒眼睑：沿压低后的上眼睑画一道粗重的睑线（内低外高），再在内眼角上方压一笔短怒眉
    lidLines.push(faceTube(upperLid(side, -0.12, 0, 1, 0.002), 0.0075, browMat));
    faceTube([
      pointOnFace(side * (eyeOffsetX - eyeWidth * 0.95), eyeOffsetY + eyeHeight * 0.72, 0.008),
      pointOnFace(side * (eyeOffsetX - eyeWidth * 0.25), eyeOffsetY + eyeHeight * 1.18, 0.008),
      pointOnFace(side * (eyeOffsetX + eyeWidth * 0.45), eyeOffsetY + eyeHeight * 1.55, 0.008),
    ], 0.0085, browMat);
    const fang = new THREE.Mesh(fangGeo, fangMat);
    fang.position.copy(pointOnFace(side * 0.027, mouthY - 0.004, 0.006));
    fang.rotation.z = side * 0.12;
    angerFace.add(fang);
    fangs.push(fang);
  }
  const express = (closed: number, smile = 0, openMouth = 0, anger = 0) => {
    // 撇嘴会让外眼角耷下显得委屈，生气时眼睛不跟着撇
    const eyeCurve = smile < 0 ? smile * (1 - anger) : smile;
    blink(THREE.MathUtils.clamp(closed, -0.12, 1), eyeCurve, anger);
    mouth.pose(openMouth, smile);
    angerFace.visible = anger > 0.6;
    // 睑线按全怒睁眼画，眨眼、咽口水眯眼时先收起来
    for (const lid of lidLines) lid.visible = closed < 0.2;
    // 嘴张开时獠牙跟着露出来；闭嘴时收进唇线
    const bite = THREE.MathUtils.smoothstep(openMouth, 0.12, 0.45) * anger;
    for (const fang of fangs) {
      fang.visible = bite > 0.05;
      fang.scale.set(1, Math.max(0.01, bite), 1);
    }
  };

  const coat = new THREE.Color(config.colors.body);
  const darkCoat = coat.r * 0.3 + coat.g * 0.6 + coat.b * 0.1 < 0.12 || config.pattern === 'point' || tabbyWhite;
  const whiskerMat = trackMat(new THREE.MeshStandardMaterial({
    color: darkCoat ? 0xf5f2ea : 0x614d3b, roughness: 0.8,
  }));
  const follicleGeo = trackGeo(new THREE.SphereGeometry(0.0024, 6, 4));
  for (const side of [-1, 1]) {
    const nostril = new THREE.Mesh(follicleGeo, darkLineMat);
    nostril.position.copy(nose.position).add(new THREE.Vector3(side * 0.016, 0.0005, 0.013));
    nostril.scale.set(2.3, 1.15, 0.75);
    nostril.rotation.z = side * 0.32;
    headGroup.add(nostril);
    if (m.hairless) continue;
    for (let w = -1; w <= 1; w++) {
      const wx = side * (0.098 + 0.006 * w);
      const wy = mouthY + 0.009 + w * 0.014;
      for (let i = 0; i < 2; i++) {
        const dot = new THREE.Mesh(follicleGeo, tabbyWhite ? darkLineMat : whiskerMat);
        dot.position.copy(pointOnFace(wx - side * i * 0.014, wy + i * 0.005, 0.001));
        headGroup.add(dot);
      }
      const start = pointOnFace(wx, wy);
      const whisker = line([
        start,
        new THREE.Vector3(side * headRx * 0.54, wy + 0.011 + 0.014 * w, start.z + 0.018),
        new THREE.Vector3(side * headRx * 0.91, wy + 0.004 + 0.032 * w, start.z - 0.012),
        new THREE.Vector3(side * headRx * (1.24 - 0.09 * w * w), wy - 0.043 + 0.055 * w, start.z - 0.082),
      ], tabbyWhite ? 0.00235 : 0.00165, whiskerMat);
      const positions = whisker.getAttribute('position');
      const uvs = whisker.getAttribute('uv');
      const center = new THREE.Vector3();
      const vertex = new THREE.Vector3();
      for (let i = 0; i < positions.count; i++) {
        const t = uvs.getX(i);
        whisker.parameters.path.getPointAt(t, center);
        vertex.fromBufferAttribute(positions, i).lerp(center, 0.84 * t);
        positions.setXYZ(i, vertex.x, vertex.y, vertex.z);
      }
    }
  }

  // 镜桥和镜腿跟随每个品种的眼距、鼻梁高度。
  let glassesDepth: ((x: number) => number) | undefined;
  if (!config.isWhiteMold && (spec.hasGlasses || spec.id === 'siamese')) {
    const glassesMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xe2bb62, roughness: 0.26, metalness: 0.84 }),
    );
    const glassZ = surfaceZ(eyeOffsetX, eyeOffsetY) + 0.064;
    const lensRadius = head.eyeWidth + 0.022;
    const frame = trackGeo(new THREE.TorusGeometry(lensRadius, 0.0048, 8, 36));
    const tilt = 0.42;
    const bridgeX = eyeOffsetX - lensRadius * Math.cos(tilt);
    const bridgeZ = glassZ + lensRadius * Math.sin(tilt);
    const rimX = eyeOffsetX + lensRadius * Math.cos(tilt);
    const rimZ = glassZ - lensRadius * Math.sin(tilt);
    const templeX = headRx * 0.83;
    const templeZ = 0.208;
    glassesDepth = (x) => {
      const ax = Math.abs(x);
      if (ax <= bridgeX) return bridgeZ + 0.012;
      if (ax <= rimX) return glassZ - (ax - eyeOffsetX) * Math.tan(tilt);
      return THREE.MathUtils.lerp(rimZ, templeZ, (ax - rimX) / (templeX - rimX));
    };
    line([
      new THREE.Vector3(-bridgeX, eyeOffsetY, bridgeZ),
      new THREE.Vector3(0, eyeOffsetY + 0.016, bridgeZ + 0.012),
      new THREE.Vector3(bridgeX, eyeOffsetY, bridgeZ),
    ], 0.0045, glassesMat);
    for (const side of [-1, 1]) {
      const rim = new THREE.Mesh(frame, glassesMat);
      rim.position.set(side * eyeOffsetX, eyeOffsetY, glassZ);
      rim.rotation.y = side * tilt;
      headGroup.add(rim);
      line([
        new THREE.Vector3(side * rimX, eyeOffsetY, rimZ),
        new THREE.Vector3(side * templeX, eyeOffsetY + 0.008, templeZ),
        new THREE.Vector3(side * headRx * 0.99, eyeOffsetY + 0.018, 0.08),
        new THREE.Vector3(side * headRx * 0.94, eyeOffsetY + 0.032, -0.01),
      ], 0.0045, glassesMat);
    }
  }

  // 三花款专属中式瓜皮小帽（更饱满精致的深靛帽身 + 金边 + 朱红顶珠）
  if (calico) {
    const capMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x242736, roughness: 0.58, metalness: 0.08 }),
    );
    const capFinialMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xd13328, roughness: 0.34, metalness: 0.12 }),
    );
    const capGroup = new THREE.Group();
    capGroup.position.set(0, headRy * 0.8, 0.008);

    const capDome = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.132, 24, 14, 0, Math.PI * 2, 0, Math.PI * 0.46)),
      capMat,
    );
    capDome.scale.set(1.06, 0.82, 1.04);
    const capRim = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.13, 0.0095, 8, 26)), trimMat);
    capRim.rotation.x = Math.PI / 2;
    capRim.position.y = 0.016;
    const finial = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.027, 12, 10)), capFinialMat);
    finial.position.y = 0.114;

    capGroup.add(capDome, capRim, finial);
    headGroup.add(capGroup);
  }

  const baseEarZ = 0.13 + m.earFlare;
  let earTuftGeo: THREE.BufferGeometry | undefined;
  const buildEar = (side: number) => {
    const pivot = new THREE.Group();
    // 耳根落在头顶两侧的"角"上、位于眼睛上方偏前，而不是挤在头顶正中偏后（鼠耳的位置）
    pivot.position.set(side * headRx * 0.64, headRy * 0.52, 0.045);
    pivot.rotation.z = -side * baseEarZ;
    const color = side < 0 && calico
      ? '#2a282c' : config.colors.ears;
    const ear = new THREE.Mesh(trackGeo(sculptEar(spec, side, color, config.colors.innerEars)), earMat);
    ear.castShadow = true;
    // 耳尖略向前倾，耳腔朝前；放在耳朵网格上，不与动画驱动的 pivot 旋转冲突
    ear.rotation.x = 0.16;
    // 耳尖簇毛：沿耳尖方向翘出一撮细毛，挂在耳朵网格下随耳朵一起转动
    if (m.earTuft && !config.isWhiteMold) {
      // 缅因是标志性的猞猁长耳簇，比狸花加白那撮更长更粗
      const lynx = spec.id === 'maine_coon' ? 1.8 : 1;
      for (const [lean, length] of [[0, 1], [0.35, 0.7], [-0.3, 0.62]]) {
        const tuft = new THREE.Mesh(earTuftGeo ??= trackGeo(
          new THREE.ConeGeometry(0.0095, 0.085, 6).translate(0, 0.0425, 0)), darkLineMat);
        tuft.position.set(side * m.earWidth * 0.0, m.earHeight * 0.97, m.earWidth * 0.06);
        tuft.rotation.z = -side * (0.12 + lean);
        tuft.scale.set(Math.sqrt(lynx), length * lynx, Math.sqrt(lynx));
        ear.add(tuft);
      }
    }
    pivot.add(ear);
    headGroup.add(pivot);
    return pivot;
  };
  const leftEar = buildEar(-1);
  const rightEar = buildEar(1);

  // ==================== 互动/打架/表情特效挂点 ====================
  if (!sharedPawPrintTex) sharedPawPrintTex = createPawPrintTexture();
  const pawPrintMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: sharedPawPrintTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.92,
    }),
  );
  const printGeo = trackGeo(new THREE.PlaneGeometry(0.132, 0.14, 8, 8));
  const printPos = printGeo.attributes.position;
  for (let i = 0; i < printPos.count; i++) {
    const x = headRx * 0.59 + printPos.getX(i);
    const y = -0.078 + printPos.getY(i);
    printPos.setXYZ(i, x, y, surfaceZ(x, y) + 0.005);
  }
  const cheekPawPrint = new THREE.Mesh(printGeo, pawPrintMat);
  cheekPawPrint.visible = false;
  headGroup.add(cheekPawPrint);

  const dizzyStars = new THREE.Group();
  dizzyStars.position.set(0, headRy + 0.16, 0);
  dizzyStars.visible = false;
  const starMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xffd54a }));
  const starGeo = trackGeo(new THREE.OctahedronGeometry(0.044, 0));
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2;
    const star = new THREE.Mesh(starGeo, starMat);
    star.position.set(Math.cos(a) * 0.24, 0, Math.sin(a) * 0.24);
    dizzyStars.add(star);
  }
  headGroup.add(dizzyStars);

  const angerMark = new THREE.Group();
  angerMark.position.set(headRx * 0.72, headRy * 0.85, headRz * 0.65);
  angerMark.visible = false;
  const angerMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xe63946 }));
  const bar1 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.085, 0.02, 0.02)), angerMat);
  bar1.rotation.z = Math.PI / 4;
  const bar2 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.085, 0.02, 0.02)), angerMat);
  bar2.rotation.z = -Math.PI / 4;
  angerMark.add(bar1, bar2);
  headGroup.add(angerMark);

  const heartMark = new THREE.Group();
  heartMark.position.set(0, headRy + 0.18, 0.05);
  heartMark.visible = false;
  const heartMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xff5c8a }));
  const hLeft = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.05, 10, 10)), heartMat);
  hLeft.position.set(-0.038, 0.018, 0);
  const hRight = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.05, 10, 10)), heartMat);
  hRight.position.set(0.038, 0.018, 0);
  const hTip = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.075, 0.1, 8)), heartMat);
  hTip.rotation.x = Math.PI;
  hTip.position.set(0, -0.042, 0);
  heartMark.add(hLeft, hRight, hTip);
  headGroup.add(heartMark);

  const {
    leftArm, rightArm, leftElbow, rightElbow, leftWrist, rightWrist, leftLeg, rightLeg, leftHind, rightHind,
    tailPivot, tailTip, tailTube, tailBones,
  } = buildCatLimbs(
    m, torsoGroup, bodyPivot, { outfitMat, trimMat, limbMat, pawMat, padMat, tailMat }, trackGeo, tabbyWhite, chest,
  );
  paintTargets.push({ mesh: tailTube, part: 'tail' });

  const hitProxy = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.42, 0.42, 1.38, 10)),
    trackMat(new THREE.MeshBasicMaterial({ visible: false })),
  );
  hitProxy.position.y = 0.7;
  hitProxy.name = 'cat_hit_proxy';
  root.add(hitProxy);

  // 在保持各骨骼节点与涂装目标网格完整独立的前提下，合并同节点内部静止小部件以大幅降低 Draw Calls
  compactStaticChildren(
    headGroup,
    trackGeo,
    new Set<THREE.Object3D>([
      headMesh,
      eyes,
      lips,
      angerFace,
      leftEar,
      rightEar,
      cheekPawPrint,
      dizzyStars,
      angerMark,
      heartMark,
    ]),
  );
  compactStaticChildren(
    torsoGroup,
    trackGeo,
    new Set<THREE.Object3D>([jacketMesh, torsoFurDome]),
  );
  compactStaticChildren(chest, trackGeo, new Set<THREE.Object3D>([neck, leftArm, rightArm]));
  // 前腿按关节分三段合批：上臂(袖子+袖口) / 小臂 / 爪子，各段材质数不变，Draw Calls 不增加
  for (const [arm, elbow, wrist] of [[leftArm, leftElbow, leftWrist], [rightArm, rightElbow, rightWrist]]) {
    compactStaticChildren(wrist, trackGeo);
    compactStaticChildren(elbow, trackGeo, new Set<THREE.Object3D>([wrist]));
    compactStaticChildren(arm, trackGeo, new Set<THREE.Object3D>([elbow]));
  }
  compactStaticChildren(dizzyStars, trackGeo);
  compactStaticChildren(angerMark, trackGeo);
  compactStaticChildren(heartMark, trackGeo);

  return {
    setPaperStrips: createPaperStrips(headGroup, head, { geometries, materials, textures }, glassesDepth),
    root,
    bodyPivot,
    headGroup,
    torsoGroup,
    chest,
    neck,
    leftEar,
    rightEar,
    leftArm,
    rightArm,
    leftElbow,
    rightElbow,
    leftWrist,
    rightWrist,
    leftLeg,
    rightLeg,
    leftHind,
    rightHind,
    tailPivot,
    tailTip,
    tailBones,
    express,
    cheekPawPrint,
    dizzyStars,
    angerMark,
    heartMark,
    hitProxy,
    baseEarZ,
    paintTargets,
    paintCanvases: {
      head: headSurface,
      body: bodySurface,
      tail: tailSurface,
    },
    disposables: { geometries, materials, textures },
    config,
  };
}

export function disposeCatRig(rig: CatRig): void {
  rig.disposables.geometries.forEach((g) => g.dispose());
  rig.disposables.materials.forEach((m) => m.dispose());
  rig.disposables.textures.forEach((t) => t.dispose());
}

/** 带缓入缓出的独立动作，结束后严格回到静止值。 */
function pulse(t: number, start: number, duration: number) {
  if (t <= start || t >= start + duration) return 0;
  return Math.sin((t - start) * Math.PI / duration) ** 2;
}

const TEMPO = { orange: 0.93, siamese: 1.02, ragdoll: 1, american_shorthair: 0.97, sphynx: 1.09, maine_coon: 0.88 };
/** 待机循环长度（秒）。前 12 秒是侧耳/伸懒腰/叫/打盹，后段是下面的新增小动作 */
const IDLE_CYCLE = 24;

const smoother = (x: number, a: number, b: number) => THREE.MathUtils.smootherstep(x, a, b);

/** 第 k 下：在 [start, start + n·len] 内每 len 秒一下，返回该下的 0→1→0 力度和所处阶段 */
function strokes(s: number, start: number, len: number, n: number) {
  const k = (s - start) / len;
  if (k <= 0 || k >= n) return { amount: 0, phase: 0 };
  const phase = k - Math.floor(k);
  return { amount: Math.sin(phase * Math.PI) ** 2, phase };
}

const GROOM_START = 16.1;
const GROOM_LENGTH = 4.4;
/** 右前腿关节角（相对静止姿势）：肩 x/y/z、肘屈曲、腕屈曲、腕侧偏、小臂旋外。
 * 三个关键姿势由离线求解得到：爪心到达目标点、掌心朝脸、爪和小臂不穿进头与上衣。 */
type ArmPose = readonly [number, number, number, number, number, number, number];
/** 爪子蜷起贴在嘴前，掌心朝嘴 */
const GROOM_LICK: ArmPose = [-1.3, 0.5, -0.324, -1.144, 1.338, -0.45, 1.3];
/** 擦脸起点：蜷爪贴在胡须垫外侧 */
const GROOM_WIPE_LOW: ArmPose = [-1.411, 0.5, 0.059, -1.576, 1.539, -0.45, 1.3];
/** 擦脸终点：沿脸颊抹到眼睛外侧 */
const GROOM_WIPE_HIGH: ArmPose = [-2, 0.496, 0.318, -0.959, 1.502, -0.45, 1.3];
const blendPose = (a: ArmPose, b: ArmPose, k: number) => a.map((v, i) => v + (b[i] - v) * k) as unknown as ArmPose;

/** 舔爪洗脸分段编排：抬爪(0–0.75s) → 舔三下 → 擦脸两下 → 放下(3.7–4.4s)。
 * 抬爪时腕先蜷、肘再屈、肩最后抬，放下时顺序反过来，爪子走弧线而不是整条腿一起转。 */
function groomPose(cycle: number) {
  const s = cycle - GROOM_START;
  if (s <= 0 || s >= GROOM_LENGTH) return null;
  const up = smoother(s, 0, 0.75) * (1 - smoother(s, 3.7, GROOM_LENGTH));
  // 各关节分别到位：0 肩、3 肘、4/5 腕、6 小臂旋外
  const shoulder = smoother(s, 0.1, 0.75) * (1 - smoother(s, 3.7, 4.25));
  const elbowIn = smoother(s, 0.05, 0.6) * (1 - smoother(s, 3.75, 4.3));
  const wristIn = smoother(s, 0, 0.5) * (1 - smoother(s, 3.85, GROOM_LENGTH));
  const twist = smoother(s, 0.2, 0.75) * (1 - smoother(s, 3.7, 4.2));
  const stage = [shoulder, shoulder, shoulder, elbowIn, wristIn, wristIn, twist];
  // 头比爪子晚约 0.2 秒到位、也晚一点离开，形成跟随
  const head = smoother(s, 0.2, 0.9) * (1 - smoother(s, 3.85, GROOM_LENGTH));
  const lick = strokes(s, 0.8, 0.48, 3);
  // 擦脸：快速往上抹（前 40%），再慢慢落回
  const wipeStroke = strokes(s, 2.25, 0.74, 2);
  const wipe = wipeStroke.amount === 0 ? 0
    : wipeStroke.phase < 0.4 ? smoother(wipeStroke.phase, 0, 0.4) : 1 - smoother(wipeStroke.phase, 0.4, 1);
  const wiping = smoother(s, 2.1, 2.4) * (1 - smoother(s, 3.55, 3.85));
  // 舔：嘴前姿势；擦脸：先移到胡须垫外侧，每一下沿脸颊往上抹再落回
  const face = blendPose(GROOM_LICK, blendPose(GROOM_WIPE_LOW, GROOM_WIPE_HIGH, wipe), wiping);
  const arm = face.map((v, i) => v * stage[i]);
  return {
    armX: arm[0],
    armY: arm[1],
    armZ: arm[2],
    // 每舔一下腕往上迎向舌头
    elbowX: arm[3] - 0.06 * lick.amount,
    wristX: arm[4] + 0.14 * lick.amount,
    wristZ: arm[5],
    forearmTwist: arm[6],
    // 每舔一下头往下点、嘴一张一合；擦脸时头低下来歪进爪子里蹭
    yaw: 0.15 * head + 0.18 * wipe,
    pitch: 0.17 * head + 0.07 * lick.amount + 0.2 * wipe,
    roll: -0.07 * head + 0.32 * wipe,
    lids: Math.max(0.6 * head + 0.15 * lick.amount, 0.95 * wiping),
    mouth: head * (0.1 + 0.42 * lick.amount) * (1 - wiping),
    // 爪子抹过耳根时耳朵被压平
    ears: 0.22 * wipe,
    // 抬起右爪时重心移到左边
    lean: 0.04 * up,
  };
}

/** 循环后段的猫咪小动作，各自缓入缓出，彼此不重叠 */
function idleExtras(cycle: number) {
  const look = pulse(cycle, 12.6, 1.9);
  const slowBlink = pulse(cycle, 14.6, 1.3);
  const groom = groomPose(cycle);
  const yawn = pulse(cycle, 20.7, 1.8);
  const flick = pulse(cycle, 22.7, 0.9);
  return {
    // 东张西望：转向一侧停留再转回
    yaw: 0.3 * look * Math.sign(Math.sin(cycle * 0.37 + 1)) + (groom?.yaw ?? 0),
    pitch: (groom?.pitch ?? 0) - 0.24 * yawn,
    roll: groom?.roll ?? 0,
    lids: Math.max(0.78 * slowBlink, groom?.lids ?? 0, yawn),
    mouth: Math.max(1.05 * yawn, groom?.mouth ?? 0),
    ears: 0.3 * yawn + (groom?.ears ?? 0),
    groom,
    flick,
  };
}

/**
 * 模型换算出的持续情绪（场景里已平滑过）：fear / hesitation 0..1，mood -1..1（0 为平静）。
 * 与事件情绪 mood（胡牌开心、放炮失落等）叠加。
 */
export interface CatEmotionState {
  fear: number;
  hesitation: number;
  mood: number;
}

const CALM: CatEmotionState = { fear: 0, hesitation: 0, mood: 0 };

/** 坐姿待机、牌局情绪与轻点回应共享骨骼。摸牌/出牌时前爪交给牌桌的动作编排。 */
export function updateCatIdleAnimation(
  rig: CatRig,
  elapsed: number,
  phaseOffset: number,
  seated: boolean,
  gazeYaw = 0,
  mood: 'neutral' | 'happy' | 'sad' | 'alert' = 'neutral',
  petTime = Infinity,
  action: 'idle' | 'draw' | 'discard' | 'meld' | 'dice' = 'idle',
  emotion: CatEmotionState = CALM,
): void {
  const t = elapsed * TEMPO[rig.config.breed] + phaseOffset;
  const fear = emotion.fear;
  const doubt = emotion.hesitation;
  const glad = Math.max(0, emotion.mood);
  const gloom = Math.max(0, -emotion.mood);
  // 极度恐惧时上身发抖（脚下不动），视线左右乱瞟
  const panic = THREE.MathUtils.smoothstep(fear, 0.7, 1);
  const tabby = isTabbyWhite(rig.config);
  const playing = action !== 'idle';
  const happy = mood === 'happy';
  const sad = mood === 'sad';
  const alert = mood === 'alert' || action === 'draw';
  const cycle = t % IDLE_CYCLE;
  // 害怕或犹豫时没心思舔爪、伸懒腰
  const free = !playing && mood === 'neutral' && petTime > 1.7 && fear < 0.5 && doubt < 0.5;
  const listen = free ? pulse(cycle, 1.5, 2.2) : 0;
  const stretch = free ? pulse(cycle, 5.6, 1.9) : 0;
  const call = free ? pulse(cycle, 6.02, 0.95) : 0;
  const drowse = free ? pulse(cycle, 10.2, 1.95) : 0;
  const extra = free ? idleExtras(cycle) : null;
  const pet = pulse(petTime, 0, 1.68);
  const delight = pulse(petTime, 0.05, 1.25);
  const gaze = Math.sin(t * 1.22) * Math.max(0, Math.cos(t * 0.69)) ** 4;
  const dart = panic * 0.2 * Math.sin(t * 3.1) * Math.sign(Math.sin(t * 0.9));
  const yaw = THREE.MathUtils.clamp(gazeYaw + gaze * 0.1 + listen * 0.23 + (extra?.yaw ?? 0) + dart, -0.4, 0.4);
  const lift = (tabby ? -0.127 : -0.03) + (seated ? 0.067 : 0);
  const pitch = (sad ? 0.19 : lift) - (happy ? 0.09 : 0) + 0.09 * drowse + (extra?.pitch ?? 0)
    - 0.16 * stretch - 0.105 * pet - 0.055 * listen + (action === 'discard' ? 0.11 : 0)
    // 害怕缩头、犹豫低头看牌、开心抬头、沮丧耷拉
    + 0.12 * fear + 0.1 * doubt - 0.08 * glad + 0.14 * gloom;

  setCatRestPose(rig, 1 + Math.sin(t * 1.95) * 0.009 + 0.019 * stretch);
  rig.torsoGroup.rotation.x = 0;
  // 伸懒腰时胸口挺起、脖子往上伸
  // 害怕时弓背缩脖子；发抖只抖胸口，前爪反向补偿，脚下立稳
  const shake = panic * (0.009 * Math.sin(t * 47) + 0.005 * Math.sin(t * 71 + 1.3));
  rig.chest.rotation.x = -0.1 * stretch + 0.08 * fear;
  rig.chest.rotation.z = shake;
  rig.neck.rotation.x = -0.12 * stretch + 0.07 * fear;
  rig.leftArm.rotation.z -= shake;
  rig.rightArm.rotation.z -= shake;
  // 犹豫时头慢慢左右歪
  rig.headGroup.rotation.z = (tabby ? -0.075 : 0) + Math.sin(t * 0.92) * 0.024
    + 0.21 * listen - 0.15 * stretch + 0.19 * pet + (extra?.roll ?? 0) + 0.18 * doubt * Math.sin(t * 0.8);
  rig.headGroup.rotation.y += (yaw - rig.headGroup.rotation.y) * 0.11;
  rig.headGroup.rotation.x = pitch + 0.014 * Math.sin(t * 1.95 + 0.8);

  const period = 3.7 + (phaseOffset % 1.3);
  const blinkTime = t % period;
  const blink = pulse(blinkTime, period - 0.24, 0.24)
    + (phaseOffset > 2 ? pulse(blinkTime, period - 0.53, 0.19) : 0);
  const joy = happy ? 0.88 + 0.12 * Math.cos(5 * t) : 0;
  // 心情好嘴角上扬、沮丧下垂；害怕和犹豫都让嘴角往下撇
  const moodSmile = 0.75 * glad - 0.7 * gloom - 0.35 * fear - 0.15 * doubt;
  const smile = sad ? -0.8 : THREE.MathUtils.clamp(Math.max(joy, delight, 0.38 * call) + moodSmile, -1, 1);
  // 害怕瞪大眼、犹豫眯眼、沮丧眼皮半垂
  const close = (sad ? 0.33 : alert ? -0.11 : action === 'discard' ? 0.23 : 0)
    - 0.2 * fear + 0.3 * doubt + 0.3 * gloom;
  const lids = Math.max(close + (1 - close) * blink, joy, 0.55 * glad, 1.23 * delight, 1.14 * drowse, 0.36 * call,
    extra?.lids ?? 0);
  // 特别开心时时不时咧嘴笑，害怕时微微张嘴喘
  const grin = THREE.MathUtils.smoothstep(glad, 0.7, 1) * 0.4 * Math.max(0, Math.sin(t * 1.3));
  const meow = Math.max(call, pulse(petTime, 0.16, 0.63), 0.58 * pulse(petTime, 0.8, 0.43),
    extra?.mouth ?? 0, grin, 0.12 * fear);
  // 犹豫时皱眉（只到眉眼斜压，不到龇牙的程度）
  rig.express(alert && blink === 0 ? close : lids, smile,
    happy ? 0.48 + 0.19 * Math.sin(t * 8) : alert ? 0.31 : meow, 0.35 * doubt);

  // 先转耳听声，再跟着歪头。两耳各自轻弹，失落时向外放平。
  const earTime = (t + phaseOffset * 1.7) % 6.2;
  const left = pulse(earTime, 0.23, 0.27) * 0.24 - pulse(earTime, 0.5, 0.19) * 0.08;
  const right = pulse(earTime, 3.1, 0.27) * 0.23 - pulse(earTime, 3.37, 0.19) * 0.08;
  // 害怕飞机耳压平、沮丧耷拉、开心竖起；犹豫时两耳一前一后
  const spread = rig.baseEarZ + (sad ? 0.4 : alert ? -0.125 : 0) + 0.16 * (drowse + pet)
    + (extra?.ears ?? 0) + 0.45 * fear + 0.25 * gloom - 0.1 * glad;
  const waver = 0.18 * doubt * Math.sin(t * 0.8);
  rig.leftEar.rotation.set(-0.15 * pet, -0.08 + 0.15 * gaze + left, spread + left + waver);
  rig.rightEar.rotation.set(-0.22 * listen, 0.08 + 0.15 * gaze - right - listen * 0.3,
    -spread - right - 0.16 * listen + waver);

  if (free || pet > 0) {
    const reach = pulse(petTime, 0.05, 1.46);
    const paw = stretch * (seated ? 0.55 : 0.84) + reach * 1.77;
    rig.leftArm.rotation.x -= paw;
    rig.leftArm.rotation.z -= 0.31 * paw;
    if (reach > 0) rig.leftArm.rotation.z += 0.16 * Math.sin(petTime * 14) * reach;
  }
  // 犹豫时一只前爪抬起悬在胸前来回晃（出牌等动作时前爪交给牌桌编排）
  if (!playing && doubt > 0) {
    rig.rightArm.rotation.x -= 0.55 * doubt * (1 + 0.15 * Math.sin(t * 2.2));
    rig.rightArm.rotation.y += 0.12 * doubt * Math.sin(t * 1.6);
    rig.rightArm.rotation.z -= 0.15 * doubt;
  }
  const groom = extra?.groom;
  // 心情好时身子轻轻左右晃
  rig.torsoGroup.rotation.z = groom ? groom.lean : 0.04 * glad * Math.sin(t * 2.6);
  if (groom) {
    rig.rightArm.rotation.x += groom.armX;
    rig.rightArm.rotation.y += groom.armY;
    rig.rightArm.rotation.z += groom.armZ;
    rig.rightElbow.rotation.set(groom.elbowX, groom.forearmTwist, 0);
    rig.rightWrist.rotation.set(groom.wristX, 0, groom.wristZ);
  }
  // 尾巴：开心摇得快，害怕夹住不摇，沮丧几乎不动，犹豫时尾尖不停轻弹
  const swish = t * ((happy ? 3.8 : alert ? 3 : 1.9) + 2.2 * glad);
  const flick = extra?.flick ?? 0;
  const wag = (sad ? 0.012 : 0.032) * (1 + 1.5 * glad) * (1 - 0.9 * fear) * (1 - 0.6 * gloom);
  rig.tailPivot.rotation.set(0, Math.sin(swish) * wag + 0.16 * flick * Math.sin(t * 7), 0);
  rig.tailTip.rotation.z = Math.sin(swish - 0.55) * 0.16 * (1 - 0.7 * fear) + (listen + pet) * 0.21 + 0.26 * flick
    + 0.25 * doubt * Math.sin(t * 6);
}

/** 待机和动作编排都从同一坐姿开始，缩放时以脚掌支撑面为原点。 */
export function setCatRestPose(rig: CatRig, breathScale = 1): void {
  rig.torsoGroup.scale.set(1, breathScale, 1);
  rig.torsoGroup.position.y = TORSO_Y * breathScale;
  rig.leftLeg.rotation.set(0, 0, 0);
  rig.rightLeg.rotation.set(0, 0, 0);
  rig.chest.rotation.set(0, 0, 0);
  rig.neck.rotation.set(0, 0, 0);
  for (const leg of [rig.leftHind, rig.rightHind]) {
    for (const joint of [leg.hip, leg.knee, leg.hock, leg.toes]) joint.rotation.set(0, 0, 0);
  }
  rig.leftArm.rotation.set(-0.26, 0, 0.06);
  rig.rightArm.rotation.set(-0.26, 0, -0.06);
  for (const joint of [rig.leftElbow, rig.rightElbow, rig.leftWrist, rig.rightWrist]) joint.rotation.set(0, 0, 0);
}
