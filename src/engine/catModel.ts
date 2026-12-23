import * as THREE from 'three/webgpu';
import { getBreedSpec } from '../shared/catBreeds';
import { compactStaticChildren } from './geometryBatch';
import type { CatConfig, CatPaintStroke } from '../shared/types';

export interface CatPaintSurface {
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
}

export interface CatRig {
  root: THREE.Group;
  bodyPivot: THREE.Group;
  headGroup: THREE.Group;
  torsoGroup: THREE.Group;
  leftEar: THREE.Group;
  rightEar: THREE.Group;
  leftArm: THREE.Group;
  rightArm: THREE.Group;
  leftLeg: THREE.Group;
  rightLeg: THREE.Group;
  tailPivot: THREE.Group;
  tailTip: THREE.Group;
  leftEyelid: THREE.Mesh;
  rightEyelid: THREE.Mesh;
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
    // 细腻柔绒质感微笔触
    ctx.fillStyle = 'rgba(0,0,0,0.024)';
    for (let i = 0; i < 360; i++) {
      const x = (i * 89) % 512;
      const y = (i * 151) % 512;
      ctx.fillRect(x, y, 3, 10);
    }

    if (config.pattern === 'tabby') {
      if (part === 'head') {
        // 柔和的橘猫/虎斑额头三道毛纹与淡暖下颌
        const chinGrad = ctx.createRadialGradient(256, 338, 12, 256, 338, 92);
        chinGrad.addColorStop(0, 'rgba(255, 246, 230, 0.72)');
        chinGrad.addColorStop(1, 'rgba(255, 246, 230, 0)');
        ctx.fillStyle = chinGrad;
        ctx.fillRect(0, 0, 512, 512);

        ctx.fillStyle = 'rgba(130, 62, 16, 0.34)';
        for (const [fx, fw, fh, rot] of [
          [256, 16, 56, 0],
          [224, 14, 48, -0.2],
          [288, 14, 48, 0.2],
        ] as const) {
          ctx.save();
          ctx.translate(fx, 148);
          ctx.rotate(rot);
          ctx.beginPath();
          ctx.roundRect(-fw / 2, -fh / 2, fw, fh, fw / 2);
          ctx.fill();
          ctx.restore();
        }
        // 两侧脸颊轻淡虎斑短纹
        ctx.fillStyle = 'rgba(120, 58, 18, 0.26)';
        for (const dy of [258, 286]) {
          ctx.beginPath();
          ctx.roundRect(110, dy, 54, 10, 5);
          ctx.roundRect(348, dy, 54, 10, 5);
          ctx.fill();
        }
      } else if (part === 'tail') {
        // TubeGeometry 的 U 方向沿尾巴长度延伸，竖向条纹才能呈现真实的横环橘猫尾纹
        ctx.fillStyle = 'rgba(118, 56, 14, 0.36)';
        for (let x = 26; x < 492; x += 56) {
          ctx.fillRect(x, 0, 22, 512);
        }
      }
    } else if (config.pattern === 'calico') {
      // 参考图红框三花猫：雪白底色 + 左侧墨黑眉耳大斑 + 右侧柔和橘金小颊斑 + 头顶墨斑
      if (part === 'head') {
        ctx.fillStyle = '#2a282c';
        ctx.beginPath();
        ctx.ellipse(202, 168, 66, 56, -0.22, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.ellipse(268, 128, 52, 34, 0.16, 0, Math.PI * 2);
        ctx.fill();

        // 柔和收敛的侧脸橘金腮斑（避免拉长成横条）
        ctx.fillStyle = '#ea973c';
        ctx.beginPath();
        ctx.ellipse(322, 286, 46, 40, -0.18, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.ellipse(178, 288, 38, 34, 0.2, 0, Math.PI * 2);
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
      drawBlush(172, 304);
      drawBlush(340, 304);
    }
  }

  for (const stroke of config.paintStrokes) {
    if (stroke.part !== part) continue;
    drawSinglePaintStroke(ctx, stroke);
  }
}

/**
 * 512×512 高清毛发纹理：
 * 头部 UV 正面居中于 (256, 256)（因 headMesh.rotation.y = -PI/2）。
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
  const grad = ctx.createRadialGradient(64, 64, 10, 64, 64, 60);
  grad.addColorStop(0, 'rgba(10, 6, 3, 0.62)');
  grad.addColorStop(0.65, 'rgba(10, 6, 3, 0.24)');
  grad.addColorStop(1, 'rgba(10, 6, 3, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

let sharedShadowTex: THREE.CanvasTexture | null = null;
let sharedPawPrintTex: THREE.CanvasTexture | null = null;

/**
 * 按参考图全面重塑的 3D 治愈系唐装拟人猫咪：
 * - 贴合面廓的微曲眼眸（彻底消除侧面/3/4视角眼球凸出问题）
 * - 紧贴鼻梁与鬓角的金丝圆框眼镜（暹罗款，含镜腿不悬空）
 * - 三花款专属中式小红顶瓜皮小帽
 * - 饱满柔和的梨形锦缎唐装、利落立领与三粒金盘扣
 * - 柔和锥形衣袖与白净四趾猫山竹前爪，自然轻搭桌沿不穿模
 * - 纤细灵动的 S 形卷尾
 */
export function buildCatRig(config: CatConfig): CatRig {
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

  const headSurface = renderCoatTexture(config, 'head');
  const bodySurface = renderCoatTexture(config, 'body');
  const tailSurface = renderCoatTexture(config, 'tail');
  const headTex = headSurface.texture;
  const bodyTex = bodySurface.texture;
  const tailTex = tailSurface.texture;
  const suitTex = renderTangSuitTexture(config);
  textures.push(headTex, bodyTex, tailTex, suitTex);

  const headMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: headTex,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
  const bodyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: bodyTex,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
  const bellyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.belly,
      roughness: furRoughness + 0.04,
      metalness: 0.0,
      envMapIntensity: 0.14,
    }),
  );
  const earMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.ears,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
  const innerEarMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.innerEars,
      roughness: 0.86,
      metalness: 0.0,
      envMapIntensity: 0.14,
    }),
  );
  const limbMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.limbs,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
  const pawMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.paws,
      roughness: 0.84,
      metalness: 0.0,
      envMapIntensity: 0.16,
    }),
  );
  const padMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.pads,
      roughness: 0.56,
      metalness: 0.0,
      envMapIntensity: 0.2,
    }),
  );
  const tailMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: tailTex,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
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

  const scleraMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xfbf8f2, roughness: 0.26 }));
  const irisMat = trackMat(
    new THREE.MeshStandardMaterial({ color: config.colors.eyes, roughness: 0.22, metalness: 0.06 }),
  );
  const pupilMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x161316, roughness: 0.14 }));
  const catchlightMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xffffff }));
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
      opacity: 0.5,
    }),
  );
  const shadowDisc = new THREE.Mesh(trackGeo(new THREE.CircleGeometry(0.52, 24)), shadowMat);
  shadowDisc.rotation.x = -Math.PI / 2;
  shadowDisc.position.y = 0.014;
  root.add(shadowDisc);

  // ==================== 饱满梨形锦缎唐装身躯 ====================
  const torsoGroup = new THREE.Group();
  torsoGroup.position.set(0, 0.43, 0);
  bodyPivot.add(torsoGroup);

  const [bx, by, bz] = m.bodyScale;
  const jacketPoints = [
    new THREE.Vector2(0.0, -0.32 * by),
    new THREE.Vector2(0.22 * bx, -0.31 * by),
    new THREE.Vector2(0.325 * bx, -0.22 * by),
    new THREE.Vector2(0.35 * bx, -0.08 * by),
    new THREE.Vector2(0.325 * bx, 0.07 * by),
    new THREE.Vector2(0.265 * bx, 0.19 * by),
    new THREE.Vector2(0.195 * bx, 0.26 * by),
    new THREE.Vector2(0.0, 0.27 * by),
  ];
  const jacketGeo = trackGeo(new THREE.LatheGeometry(jacketPoints, 30));
  const jacketMesh = new THREE.Mesh(jacketGeo, outfitMat);
  jacketMesh.scale.set(1, 1, bz / bx);
  jacketMesh.castShadow = true;
  jacketMesh.receiveShadow = true;
  torsoGroup.add(jacketMesh);

  // 可涂装肩颈毛发底托（兼容涂装工坊 body 笔刷）
  const torsoFurDome = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.21, 18, 14)), bodyMat);
  torsoFurDome.scale.set(bx * 0.9, by * 0.68, bz * 0.9);
  torsoFurDome.position.set(0, 0.22 * by, 0);
  torsoGroup.add(torsoFurDome);
  paintTargets.push({ mesh: torsoFurDome, part: 'body' });

  // 利落中式立领与平滑滚边（去掉臃肿球体围脖）
  const collarBase = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.188 * bx, 0.215 * bx, 0.075, 24, 1, true)),
    collarMat === trimMat ? outfitMat : collarMat,
  );
  collarBase.position.set(0, 0.245 * by, 0);
  torsoGroup.add(collarBase);

  const collarRim = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.192 * bx, 0.022, 12, 28)),
    collarMat,
  );
  collarRim.rotation.x = Math.PI / 2;
  collarRim.scale.set(1, bz / bx, 1);
  collarRim.position.set(0, 0.268 * by, 0);
  torsoGroup.add(collarRim);

  // 前襟滚边与三粒精致横排金盘扣
  const placket = new THREE.Mesh(
    trackGeo(new THREE.CapsuleGeometry(0.012, 0.36 * by, 6, 8)),
    trimMat,
  );
  placket.position.set(0, -0.02 * by, 0.332 * bz);
  placket.rotation.x = -0.09;
  torsoGroup.add(placket);

  const frogYs = [0.12 * by, 0.005 * by, -0.11 * by];
  const frogZs = [0.315 * bz, 0.344 * bz, 0.338 * bz];
  for (let i = 0; i < 3; i++) {
    const frogGroup = new THREE.Group();
    frogGroup.position.set(0, frogYs[i], frogZs[i]);
    const bar = new THREE.Mesh(trackGeo(new THREE.CapsuleGeometry(0.0095, 0.078, 4, 8)), trimMat);
    bar.rotation.z = Math.PI / 2;
    const knotBead = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.016, 10, 8)), trimMat);
    knotBead.position.z = 0.006;
    const leftLoop = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.012, 0.0048, 6, 10)), trimMat);
    leftLoop.position.x = -0.039;
    const rightLoop = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.012, 0.0048, 6, 10)), trimMat);
    rightLoop.position.x = 0.039;
    frogGroup.add(bar, knotBead, leftLoop, rightLoop);
    torsoGroup.add(frogGroup);
  }

  // ==================== 参考图风格圆润猫头与贴面五官 ====================
  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.44 * by + 0.045, 0.015);
  torsoGroup.add(headGroup);

  const [hx, hy, hz] = m.headScale;
  const headRx = 0.285 * hx * 1.1;
  const headRy = 0.285 * hy * 0.94;
  const headRz = 0.285 * hz * 0.98;

  const headMesh = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.285, 32, 24)), headMat);
  // 注意：rotation.y = -PI/2 会将局部 X 映射到世界 +Z（纵深），局部 Z 映射到世界 -X（脸宽）！
  // 因此必须将局部缩放设为 (hz*0.98, hy*0.94, hx*1.1)，才能让猫头圆润宽颊且与 headRx/headRz 精确一致！
  headMesh.scale.set(hz * 0.98, hy * 0.94, hx * 1.1);
  headMesh.rotation.y = -Math.PI / 2;
  headMesh.castShadow = true;
  headGroup.add(headMesh);
  paintTargets.push({ mesh: headMesh, part: 'head' });

  // 贴面微凸口鼻枕（柔和融入脸颊轮廓）
  const muzzleMat = config.pattern === 'point' ? earMat : bellyMat;
  for (const side of [-1, 1]) {
    const muzzle = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.056, 14, 12)), muzzleMat);
    muzzle.position.set(side * 0.048 * hx, -0.056 * hy, headRz * 0.91);
    muzzle.scale.set(1.12, 0.78, 0.54);
    headGroup.add(muzzle);
  }

  // 精致小巧倒三角鼻尖（紧贴脸面清晰可见）
  const nose = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.023, 0.02, 3)), noseMat);
  nose.rotation.x = Math.PI * 0.5;
  nose.rotation.z = Math.PI;
  nose.position.set(0, -0.026 * hy, headRz + 0.012);
  headGroup.add(nose);

  // 柔和 ':3' 微笑唇线
  for (const side of [-1, 1]) {
    const smileArc = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.024, 0.0052, 6, 12, Math.PI * 0.8)),
      darkLineMat,
    );
    smileArc.position.set(side * 0.024 * hx, -0.058 * hy, headRz + 0.006);
    smileArc.rotation.z = Math.PI * 1.1;
    smileArc.rotation.y = side * 0.16;
    headGroup.add(smileArc);
  }

  // 纤细自然胡须（深色猫配雪白胡须，浅色猫配暖炭胡须）
  const isDarkCoat =
    !config.isWhiteMold &&
    (config.colors.body.toLowerCase().startsWith('#1') ||
      config.colors.body.toLowerCase().startsWith('#2') ||
      config.colors.body.toLowerCase().startsWith('#3'));
  const whiskerMat = trackMat(
    new THREE.MeshBasicMaterial({ color: isDarkCoat ? 0xf5f2ea : 0x4b3b30 }),
  );
  const whiskerGeo = trackGeo(new THREE.CylinderGeometry(0.0028, 0.0014, 0.135, 5));
  for (const side of [-1, 1]) {
    for (let w = -1; w <= 1; w++) {
      const wh = new THREE.Mesh(whiskerGeo, whiskerMat);
      wh.position.set(side * headRx * 0.66, -0.052 * hy + w * 0.022, headRz * 0.78);
      wh.rotation.z = side * (Math.PI / 2 + w * 0.14);
      wh.rotation.y = -side * 0.34;
      headGroup.add(wh);
    }
  }

  // 核心重塑：严密贴合椭球脸廓的治愈系圆眸（零深埋、零凸球！）
  const eyeOffsetX = 0.106 * hx;
  const eyeOffsetY = 0.026 * hy;
  const eyeNormSq = Math.min(
    0.85,
    (eyeOffsetX / headRx) ** 2 + (eyeOffsetY / headRy) ** 2,
  );
  const eyeSurfaceZ = headRz * Math.sqrt(1 - eyeNormSq);

  const buildEye = (side: number) => {
    const eyeGroup = new THREE.Group();
    eyeGroup.position.set(side * eyeOffsetX, eyeOffsetY, eyeSurfaceZ - 0.001);
    eyeGroup.rotation.y = side * 0.34;
    eyeGroup.rotation.x = -0.07;

    const rim = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.056, 18, 14)), darkLineMat);
    rim.scale.set(1.06, 1.08, 0.16);
    rim.position.z = 0.001;
    eyeGroup.add(rim);

    const sclera = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.051, 18, 14)), scleraMat);
    sclera.scale.set(1.02, 1.05, 0.19);
    sclera.position.z = 0.003;
    eyeGroup.add(sclera);

    const iris = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.04, 16, 12)), irisMat);
    iris.scale.set(1.0, 1.06, 0.17);
    iris.position.z = 0.009;
    eyeGroup.add(iris);

    const pupil = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.025, 14, 10)), pupilMat);
    pupil.scale.set(0.86, 1.1, 0.14);
    pupil.position.z = 0.0135;
    eyeGroup.add(pupil);

    const shineBig = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.011, 8, 8)), catchlightMat);
    shineBig.scale.set(1, 1, 0.32);
    shineBig.position.set(0.013, 0.016, 0.0175);
    const shineSmall = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0052, 6, 6)), catchlightMat);
    shineSmall.scale.set(1, 1, 0.32);
    shineSmall.position.set(-0.012, -0.013, 0.017);
    eyeGroup.add(shineBig, shineSmall);

    const lidGeo = trackGeo(
      new THREE.SphereGeometry(0.059, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.54),
    );
    const lid = new THREE.Mesh(lidGeo, headMat);
    lid.scale.set(1.06, 1.08, 0.28);
    lid.position.z = 0.006;
    lid.rotation.x = -Math.PI * 0.58;
    eyeGroup.add(lid);

    headGroup.add(eyeGroup);
    return lid;
  };
  const leftEyelid = buildEye(-1);
  const rightEyelid = buildEye(1);

  // 暹罗款贴面金丝圆框眼镜（紧贴鼻梁与鬓角，不埋头也不悬空）
  if (!config.isWhiteMold && (spec.hasGlasses || spec.id === 'siamese')) {
    const glassesMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xe2bb62, roughness: 0.26, metalness: 0.84 }),
    );
    const glassZ = eyeSurfaceZ + 0.024;
    const leftLens = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.065, 0.0056, 8, 28)), glassesMat);
    leftLens.position.set(-eyeOffsetX, eyeOffsetY, glassZ);
    leftLens.rotation.y = -0.24;
    const rightLens = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.065, 0.0056, 8, 28)), glassesMat);
    rightLens.position.set(eyeOffsetX, eyeOffsetY, glassZ);
    rightLens.rotation.y = 0.24;

    const bridge = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.036, 0.0048, 6, 14, Math.PI * 0.72)),
      glassesMat,
    );
    bridge.position.set(0, eyeOffsetY - 0.004, glassZ + 0.015);
    bridge.rotation.z = Math.PI * 0.14;

    const templeGeo = trackGeo(new THREE.CylinderGeometry(0.0042, 0.0036, 0.18, 6));
    templeGeo.rotateX(Math.PI / 2);
    for (const side of [-1, 1]) {
      const temple = new THREE.Mesh(templeGeo, glassesMat);
      temple.position.set(side * (eyeOffsetX + 0.064), eyeOffsetY + 0.006, glassZ - 0.095);
      temple.rotation.y = -side * 0.18;
      headGroup.add(temple);
    }
    headGroup.add(leftLens, rightLens, bridge);
  }

  // 三花款专属中式瓜皮小帽（更饱满精致的深靛帽身 + 金边 + 朱红顶珠）
  if (!config.isWhiteMold && (spec.hasMandarinCap || config.pattern === 'calico')) {
    const capMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x242736, roughness: 0.58, metalness: 0.08 }),
    );
    const capFinialMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xd13328, roughness: 0.34, metalness: 0.12 }),
    );
    const capGroup = new THREE.Group();
    capGroup.position.set(0, headRy * 0.72, -0.008);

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

  // 自然融合于颅骨的俏皮尖耳（三花款按参考图左黑右白配耳！）
  const calicoLeftEarMat =
    !config.isWhiteMold && config.pattern === 'calico'
      ? trackMat(new THREE.MeshStandardMaterial({ color: 0x2a282c, roughness: furRoughness }))
      : earMat;

  const buildEar = (side: number) => {
    const earPivot = new THREE.Group();
    earPivot.position.set(side * headRx * 0.56, headRy * 0.68, -0.012);
    earPivot.rotation.z = -side * (0.24 + m.earFlare);

    const outer = new THREE.Mesh(
      trackGeo(new THREE.ConeGeometry(m.earWidth * 0.58, m.earHeight * 0.96, 16)),
      side === -1 ? calicoLeftEarMat : earMat,
    );
    outer.position.y = m.earHeight * 0.4;
    outer.scale.set(1, 1, 0.58);
    earPivot.add(outer);

    const inner = new THREE.Mesh(
      trackGeo(new THREE.ConeGeometry(m.earWidth * 0.34, m.earHeight * 0.66, 12)),
      innerEarMat,
    );
    inner.position.set(0, m.earHeight * 0.36, 0.032);
    inner.scale.set(1, 1, 0.38);
    earPivot.add(inner);

    headGroup.add(earPivot);
    return earPivot;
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
  const cheekPawPrint = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.16, 0.16)), pawPrintMat);
  cheekPawPrint.position.set(headRx * 0.62, -0.02 * hy, headRz * 0.9);
  cheekPawPrint.rotation.y = 0.52;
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

  // ==================== 柔和锥形唐装衣袖与圆润猫山竹白爪 ====================
  const buildArm = (side: number) => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * (0.29 * bx), 0.125 * by, 0.05);

    // 柔和圆肩衔接，消除僵硬硬柱感
    const shoulder = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.088 * m.limbThickness, 14, 12)),
      outfitMat,
    );
    armPivot.add(shoulder);

    const sleeve = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.076 * m.limbThickness, 0.096 * m.limbThickness, 0.22, 16)),
      outfitMat,
    );
    sleeve.position.set(0, -0.065, 0.085);
    sleeve.rotation.x = -0.92;
    sleeve.castShadow = true;
    armPivot.add(sleeve);

    const cuff = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.093 * m.limbThickness, 0.016, 8, 20)),
      trimMat,
    );
    cuff.position.set(0, -0.132, 0.172);
    cuff.rotation.x = Math.PI / 2 - 0.92;
    armPivot.add(cuff);

    const forearm = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.058 * m.limbThickness, 0.064 * m.limbThickness, 0.085, 12)),
      limbMat,
    );
    forearm.position.set(0, -0.155, 0.21);
    forearm.rotation.x = -1.04;
    armPivot.add(forearm);

    const pawGroup = new THREE.Group();
    pawGroup.position.set(0, -0.178, 0.262);
    armPivot.add(pawGroup);

    const palm = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.076 * m.limbThickness, 14, 12)),
      pawMat,
    );
    palm.scale.set(1.06, 0.82, 1.1);
    pawGroup.add(palm);

    const toeOffsets = [-0.044, -0.015, 0.015, 0.044];
    const toeGeo = trackGeo(new THREE.SphereGeometry(0.025 * m.limbThickness, 10, 8));
    const toePadGeo = trackGeo(new THREE.SphereGeometry(0.014 * m.limbThickness, 8, 6));
    for (let i = 0; i < 4; i++) {
      const tx = toeOffsets[i] * m.limbThickness;
      const tz = (i === 1 || i === 2 ? 0.062 : 0.045) * m.limbThickness;
      const toe = new THREE.Mesh(toeGeo, pawMat);
      toe.position.set(tx, -0.01, tz);
      toe.scale.set(0.95, 0.86, 1.12);
      pawGroup.add(toe);

      const tPad = new THREE.Mesh(toePadGeo, padMat);
      tPad.position.set(tx, -0.03, tz + 0.007);
      pawGroup.add(tPad);
    }

    const mainPad = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.034 * m.limbThickness, 10, 8)),
      padMat,
    );
    mainPad.scale.set(1.12, 0.52, 0.92);
    mainPad.position.set(0, -0.045, 0.006);
    pawGroup.add(mainPad);

    torsoGroup.add(armPivot);
    return armPivot;
  };
  const leftArm = buildArm(-1);
  const rightArm = buildArm(1);

  // ==================== 后腿坐姿 ====================
  const buildLeg = (side: number) => {
    const legPivot = new THREE.Group();
    legPivot.position.set(side * 0.15 * bx, 0.21, 0.03);

    const thigh = new THREE.Mesh(
      trackGeo(new THREE.CapsuleGeometry(0.066 * m.limbThickness, 0.13, 6, 10)),
      limbMat,
    );
    thigh.position.set(0, -0.085, 0.02);
    legPivot.add(thigh);

    const foot = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.072 * m.limbThickness, 12, 10)),
      pawMat,
    );
    foot.scale.set(0.94, 0.62, 1.24);
    foot.position.set(0, -0.18, 0.065);
    legPivot.add(foot);

    bodyPivot.add(legPivot);
    return legPivot;
  };
  const leftLeg = buildLeg(-1);
  const rightLeg = buildLeg(1);

  // ==================== 纤细灵动 S 形弯尾（参考图比例） ====================
  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, -0.2 * by, -0.3 * bz);
  torsoGroup.add(tailPivot);

  const tLen = m.tailLength;
  const tailCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0.02, 0.02, -tLen * 0.34),
    new THREE.Vector3(0.06, tLen * 0.2, -tLen * 0.64),
    new THREE.Vector3(0.03, tLen * 0.48, -tLen * 0.72),
    new THREE.Vector3(-0.02, tLen * 0.62, -tLen * 0.66),
  ]);
  const tailTube = new THREE.Mesh(
    trackGeo(new THREE.TubeGeometry(tailCurve, 22, m.tailThickness * 0.72, 10, false)),
    tailMat,
  );
  tailPivot.add(tailTube);
  paintTargets.push({ mesh: tailTube, part: 'tail' });

  const tailTip = new THREE.Group();
  tailTip.position.set(-0.02, tLen * 0.62, -tLen * 0.66);
  tailPivot.add(tailTip);

  const tailTipCap = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(m.tailThickness * 0.76, 10, 10)),
    tailMat,
  );
  tailTip.add(tailTipCap);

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
      leftEyelid,
      rightEyelid,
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
    new Set<THREE.Object3D>([jacketMesh, torsoFurDome, headGroup, leftArm, rightArm, tailPivot]),
  );
  compactStaticChildren(leftArm, trackGeo);
  compactStaticChildren(rightArm, trackGeo);
  compactStaticChildren(leftEar, trackGeo);
  compactStaticChildren(rightEar, trackGeo);
  compactStaticChildren(leftLeg, trackGeo);
  compactStaticChildren(rightLeg, trackGeo);
  compactStaticChildren(dizzyStars, trackGeo);
  compactStaticChildren(angerMark, trackGeo);
  compactStaticChildren(heartMark, trackGeo);

  return {
    root,
    bodyPivot,
    headGroup,
    torsoGroup,
    leftEar,
    rightEar,
    leftArm,
    rightArm,
    leftLeg,
    rightLeg,
    tailPivot,
    tailTip,
    leftEyelid,
    rightEyelid,
    cheekPawPrint,
    dizzyStars,
    angerMark,
    heartMark,
    hitProxy,
    baseEarZ: 0.24 + m.earFlare,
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

/**
 * 赋予猫咪更自然的生命感：错峰呼吸、随机感眨眼、偶发轻抖耳尖、温和视线追踪与坐姿松弛感。
 */
export function updateCatIdleAnimation(
  rig: CatRig,
  elapsed: number,
  phaseOffset: number,
  seated: boolean,
  gazeYaw = 0,
  mood: 'neutral' | 'happy' | 'sad' | 'alert' = 'neutral',
): void {
  const t = elapsed + phaseOffset;

  // 柔和呼吸起伏（每次重设前倾角，避免动作结束后残余歪斜）
  rig.torsoGroup.scale.y = 1 + Math.sin(t * 1.95) * 0.014;
  rig.torsoGroup.rotation.x = 0;
  rig.headGroup.rotation.z = Math.sin(t * 0.92) * 0.022;

  // 平滑视线跟随（克制小幅转头，绝不机械摇头）
  const clampedGaze = Math.max(-0.32, Math.min(0.32, gazeYaw));
  rig.headGroup.rotation.y += (clampedGaze - rig.headGroup.rotation.y) * 0.08;

  // 情绪低头/抬头微反馈（放炮略垂耳低头、起胡轻扬头）
  const targetHeadX = mood === 'sad' ? 0.16 : mood === 'happy' ? -0.08 : 0.02;
  rig.headGroup.rotation.x += (targetHeadX - rig.headGroup.rotation.x) * 0.08;

  // 自然错峰眨眼（含偶发二次轻眨）
  const period = 3.7 + (phaseOffset % 1.3);
  const blinkCycle = t % period;
  let blinkAmt = 0;
  if (blinkCycle > period - 0.17) {
    blinkAmt = Math.sin(((blinkCycle - (period - 0.17)) / 0.17) * Math.PI);
  } else if (phaseOffset > 2 && blinkCycle > period - 0.42 && blinkCycle < period - 0.28) {
    blinkAmt = Math.sin(((blinkCycle - (period - 0.42)) / 0.14) * Math.PI) * 0.85;
  }
  const lidAngle = -Math.PI * 0.56 + blinkAmt * Math.PI * 0.52;
  rig.leftEyelid.rotation.x = lidAngle;
  rig.rightEyelid.rotation.x = lidAngle;

  // 左右耳错峰独立微颤（使用构建期缓存的 baseEarZ，消除每帧 getBreedSpec 查表开销）
  const baseEarZ = rig.baseEarZ;
  const earCycle = (t * 0.8 + phaseOffset * 1.7) % 6.2;
  const leftTwitch = earCycle < 0.22 ? Math.sin((earCycle / 0.22) * Math.PI * 2) * 0.11 : 0;
  const rightTwitch =
    earCycle > 3.1 && earCycle < 3.32
      ? Math.sin(((earCycle - 3.1) / 0.22) * Math.PI * 2) * 0.11
      : 0;
  const droop = mood === 'sad' ? 0.22 : mood === 'alert' ? -0.08 : 0;
  rig.leftEar.rotation.z = baseEarZ + droop + leftTwitch;
  rig.rightEar.rotation.z = -(baseEarZ + droop) - rightTwitch;

  // 优雅 S 尾慢摆（归位 X/Z 轴防止惊吓后抬头残留）
  const tailSpeed = mood === 'happy' ? 3.8 : mood === 'alert' ? 3.0 : 1.9;
  rig.tailPivot.rotation.set(0, Math.sin(t * tailSpeed) * (mood === 'sad' ? 0.12 : 0.26), 0);
  rig.tailTip.rotation.z = Math.sin(t * tailSpeed - 0.55) * 0.18;

  if (seated) {
    rig.leftLeg.rotation.x = -1.15;
    rig.rightLeg.rotation.x = -1.15;
    // 前爪微抬轻落于桌沿上方，绝不穿插进红木桌框
    rig.leftArm.rotation.x = -0.26 + Math.sin(t * 1.7) * 0.03;
    rig.rightArm.rotation.x = -0.26 + Math.cos(t * 1.7) * 0.03;
    rig.leftArm.rotation.z = 0.06;
    rig.rightArm.rotation.z = -0.06;
  } else {
    rig.leftLeg.rotation.x = 0;
    rig.rightLeg.rotation.x = 0;
    rig.leftArm.rotation.x = 0.22;
    rig.rightArm.rotation.x = 0.22;
    rig.leftArm.rotation.z = 0;
    rig.rightArm.rotation.z = 0;
  }
}
