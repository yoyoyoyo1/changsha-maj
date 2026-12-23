import * as THREE from 'three/webgpu';
import { cos, fract, instancedBufferAttribute, sin, texture, uniform, vec3 } from 'three/tsl';
import { getSpectatorSeatPose } from '../shared/matchConfig';
import { compactStaticChildren } from './geometryBatch';

export interface TeahouseRefs {
  root: THREE.Group;
  tableTopY: number;
  floorMesh: THREE.Mesh;
  centerDialCanvas: HTMLCanvasElement;
  centerDialTexture: THREE.CanvasTexture;
  diceMeshes: [THREE.Mesh, THREE.Mesh];
  teacups: THREE.Group[]; // 0..3 matching local rotated seats
  lanterns: THREE.Group[];
  updateCenterDial: (
    round: number,
    remaining: number,
    activeSeat: number,
    kamoMode: boolean,
    viewerSeat?: number,
  ) => void;
  setDiceValues: (d1: number, d2: number) => void;
  triggerDiceRoll: (d1: number, d2: number, delaySec?: number) => void;
  updateDiceRoll: (dt: number) => void;
  updateAtmosphere: (elapsed: number, animated: boolean) => void;
  setShadowsEnabled: (enabled: boolean) => void;
  setMaxAnisotropy: (maxAnisotropy: number) => void;
  markBundleNeedsUpdate: () => void;
  dispose: () => void;
}

/** 暖胡桃木茶馆地板纹理 */
function createWoodPlankTexture(): { colorTex: THREE.CanvasTexture; bumpTex: THREE.CanvasTexture } {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#473930';
  ctx.fillRect(0, 0, 512, 512);

  const plankH = 64;
  for (let row = 0; row < 8; row++) {
    const y = row * plankH;
    const tone = 68 + ((row * 13) % 14);
    ctx.fillStyle = `rgb(${tone + 15}, ${tone + 2}, ${tone - 9})`;
    ctx.fillRect(0, y + 2, 512, plankH - 3);

    ctx.strokeStyle = 'rgba(26, 17, 11, 0.24)';
    ctx.lineWidth = 1.4;
    for (let g = 0; g < 7; g++) {
      ctx.beginPath();
      const gy = y + 7 + g * 8;
      ctx.moveTo(0, gy);
      ctx.bezierCurveTo(170, gy + 2.5, 340, gy - 2.5, 512, gy);
      ctx.stroke();
    }

    ctx.fillStyle = '#281e18';
    ctx.fillRect(0, y, 512, 2.5);
    const jointX = ((row * 197) % 360) + 70;
    ctx.fillRect(jointX, y, 2, plankH);
  }

  const colorTex = new THREE.CanvasTexture(c);
  colorTex.colorSpace = THREE.SRGBColorSpace;
  colorTex.wrapS = colorTex.wrapT = THREE.RepeatWrapping;
  colorTex.repeat.set(6, 6);

  const bumpTex = new THREE.CanvasTexture(c);
  bumpTex.wrapS = bumpTex.wrapT = THREE.RepeatWrapping;
  bumpTex.repeat.set(6, 6);

  return { colorTex, bumpTex };
}

/** 细腻酸枝红木纹理（支持横竖双方向避免拉伸） */
function createMahoganyGrainTexture(vertical = false): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = vertical ? 128 : 512;
  c.height = vertical ? 512 : 128;
  const ctx = c.getContext('2d')!;

  if (vertical) {
    ctx.translate(64, 256);
    ctx.rotate(Math.PI / 2);
    ctx.translate(-256, -64);
  }

  const baseGrad = ctx.createLinearGradient(0, 0, 0, 128);
  baseGrad.addColorStop(0, '#723822');
  baseGrad.addColorStop(0.32, '#86452b');
  baseGrad.addColorStop(0.68, '#662f1b');
  baseGrad.addColorStop(1, '#522313');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, 512, 128);

  for (let i = 0; i < 36; i++) {
    const y = (i / 36) * 128;
    const isHighlight = i % 5 === 0;
    ctx.strokeStyle = isHighlight ? 'rgba(186, 120, 76, 0.25)' : 'rgba(38, 14, 7, 0.34)';
    ctx.lineWidth = isHighlight ? 2 : 1.6 + (i % 3);
    ctx.beginPath();
    ctx.moveTo(0, y);
    const wave = ((i % 5) - 2) * 3.2;
    ctx.bezierCurveTo(160, y + wave, 350, y - wave, 512, y);
    ctx.stroke();
  }

  ctx.fillStyle = 'rgba(216, 156, 108, 0.2)';
  ctx.fillRect(0, 4, 512, 3);
  ctx.fillStyle = 'rgba(28, 10, 5, 0.42)';
  ctx.fillRect(0, 122, 512, 6);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

/** 1024×1024 墨翠绒面麻将桌布（内边柔和暗角 + 精致回纹细金边 + 中央同心圆环） */
function createFeltTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 1024;
  const ctx = c.getContext('2d')!;

  const grad = ctx.createRadialGradient(512, 512, 70, 512, 512, 720);
  grad.addColorStop(0, '#367d5e');
  grad.addColorStop(0.68, '#2b6c50');
  grad.addColorStop(0.92, '#225841');
  grad.addColorStop(1, '#18402f');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 1024);

  // 细密毛呢织物颗粒感
  for (let i = 0; i < 9000; i++) {
    const x = (i * 137) % 1024;
    const y = (i * 223) % 1024;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.022)' : 'rgba(0,0,0,0.036)';
    ctx.fillRect(x, y, 2, 2);
  }

  // 四周贴近木框的接触暗影渐晕，增强桌槽下沉立体感
  const edgeShade = 48;
  const topG = ctx.createLinearGradient(0, 0, 0, edgeShade);
  topG.addColorStop(0, 'rgba(8, 22, 15, 0.42)');
  topG.addColorStop(1, 'rgba(8, 22, 15, 0)');
  ctx.fillStyle = topG;
  ctx.fillRect(0, 0, 1024, edgeShade);

  const botG = ctx.createLinearGradient(0, 1024, 0, 1024 - edgeShade);
  botG.addColorStop(0, 'rgba(8, 22, 15, 0.42)');
  botG.addColorStop(1, 'rgba(8, 22, 15, 0)');
  ctx.fillStyle = botG;
  ctx.fillRect(0, 1024 - edgeShade, 1024, edgeShade);

  const leftG = ctx.createLinearGradient(0, 0, edgeShade, 0);
  leftG.addColorStop(0, 'rgba(8, 22, 15, 0.42)');
  leftG.addColorStop(1, 'rgba(8, 22, 15, 0)');
  ctx.fillStyle = leftG;
  ctx.fillRect(0, 0, edgeShade, 1024);

  const rightG = ctx.createLinearGradient(1024, 0, 1024 - edgeShade, 0);
  rightG.addColorStop(0, 'rgba(8, 22, 15, 0.42)');
  rightG.addColorStop(1, 'rgba(8, 22, 15, 0)');
  ctx.fillStyle = rightG;
  ctx.fillRect(1024 - edgeShade, 0, edgeShade, 1024);

  // 克制典雅的双重细金框与四角小回纹
  ctx.strokeStyle = 'rgba(218, 186, 114, 0.36)';
  ctx.lineWidth = 4;
  ctx.strokeRect(32, 32, 960, 960);

  ctx.strokeStyle = 'rgba(218, 186, 114, 0.2)';
  ctx.lineWidth = 2;
  ctx.strokeRect(46, 46, 932, 932);

  // 中央转盘外同心细金环
  ctx.strokeStyle = 'rgba(218, 186, 114, 0.32)';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(512, 512, 174, 0, Math.PI * 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** 暖光宣纸竹影窗格纹理（呼应参考图北墙竹影窗景） */
function createBambooWindowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  const bg = ctx.createRadialGradient(512, 230, 60, 512, 256, 560);
  bg.addColorStop(0, '#f0d59c');
  bg.addColorStop(0.55, '#d9b574');
  bg.addColorStop(1, '#a98146');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 1024, 512);

  // 柔和宣纸纤维
  ctx.fillStyle = 'rgba(130, 92, 42, 0.05)';
  for (let i = 0; i < 400; i++) {
    ctx.fillRect((i * 79) % 1024, (i * 53) % 512, 24, 1.5);
  }

  // 淡墨窗外竹影
  ctx.strokeStyle = 'rgba(92, 70, 38, 0.28)';
  ctx.fillStyle = 'rgba(84, 64, 34, 0.24)';
  const stalks = [
    [220, 512, 260, 60],
    [310, 512, 290, 90],
    [680, 512, 735, 50],
    [780, 512, 755, 110],
  ];
  for (const [x0, y0, x1, y1] of stalks) {
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo((x0 + x1) / 2 + 12, (y0 + y1) / 2, x1, y1);
    ctx.stroke();

    for (let k = 0; k < 5; k++) {
      const t = 0.22 + k * 0.16;
      const lx = x0 + (x1 - x0) * t;
      const ly = y0 + (y1 - y0) * t;
      for (const dir of [-1, 1]) {
        ctx.save();
        ctx.translate(lx, ly);
        ctx.rotate(dir * (0.45 + (k % 2) * 0.25));
        ctx.beginPath();
        ctx.ellipse(dir * 42, 0, 44, 10, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** 长沙湖湘水墨立轴挂画（岳麓清风 / 爱晚听秋） */
function createChangshaScrollTexture(title: string, accentMaple: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0, '#dfd1b6');
  grad.addColorStop(1, '#c5b28e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 512);

  // 远山淡墨
  ctx.fillStyle = 'rgba(54, 60, 56, 0.34)';
  ctx.beginPath();
  ctx.moveTo(0, 360);
  ctx.quadraticCurveTo(80, 220, 150, 290);
  ctx.quadraticCurveTo(210, 230, 256, 310);
  ctx.lineTo(256, 512);
  ctx.lineTo(0, 512);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = 'rgba(34, 42, 38, 0.52)';
  ctx.beginPath();
  ctx.moveTo(0, 430);
  ctx.quadraticCurveTo(100, 330, 180, 390);
  ctx.quadraticCurveTo(225, 360, 256, 400);
  ctx.lineTo(256, 512);
  ctx.lineTo(0, 512);
  ctx.closePath();
  ctx.fill();

  if (accentMaple) {
    // 爱晚亭红枫点景
    ctx.fillStyle = 'rgba(176, 46, 36, 0.68)';
    for (const [mx, my, mr] of [
      [176, 178, 22],
      [198, 198, 16],
      [154, 196, 15],
    ]) {
      ctx.beginPath();
      ctx.arc(mx, my, mr, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    ctx.fillStyle = 'rgba(176, 52, 40, 0.65)';
    ctx.beginPath();
    ctx.arc(182, 130, 24, 0, Math.PI * 2);
    ctx.fill();
  }

  // 竖排题字与朱红印章
  ctx.fillStyle = '#2a221c';
  ctx.font = 'bold 28px "Noto Serif SC", "Songti SC", serif';
  ctx.textAlign = 'center';
  for (let i = 0; i < title.length; i++) {
    ctx.fillText(title[i], 52, 86 + i * 36);
  }
  ctx.fillStyle = '#a62820';
  ctx.fillRect(38, 86 + title.length * 36, 28, 28);
  ctx.fillStyle = '#f5ead6';
  ctx.font = 'bold 16px "Noto Serif SC", serif';
  ctx.fillText('湘', 52, 106 + title.length * 36);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** 柔和热茶蒸汽精灵贴图 */
function createSteamTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(32, 32, 4, 32, 32, 30);
  g.addColorStop(0, 'rgba(255, 248, 236, 0.42)');
  g.addColorStop(0.55, 'rgba(255, 244, 226, 0.14)');
  g.addColorStop(1, 'rgba(255, 244, 226, 0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

/** 桌底与木凳柔和接触阴影 */
function createFloorShadowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(128, 128, 28, 128, 128, 124);
  g.addColorStop(0, 'rgba(8, 5, 3, 0.62)');
  g.addColorStop(0.62, 'rgba(8, 5, 3, 0.25)');
  g.addColorStop(1, 'rgba(8, 5, 3, 0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
}

function createDieFaceTexture(pips: number): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 96;
  c.height = 96;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#f6f0e4';
  ctx.fillRect(0, 0, 96, 96);
  ctx.strokeStyle = '#d3c8b2';
  ctx.lineWidth = 6;
  ctx.strokeRect(3, 3, 90, 90);

  const isRed = pips === 1 || pips === 4;
  ctx.fillStyle = isRed ? '#c62b22' : '#201d1a';
  const r = pips === 1 ? 14.5 : 9;

  const coords: Record<number, [number, number][]> = {
    1: [[48, 48]],
    2: [[27, 27], [69, 69]],
    3: [[24, 24], [48, 48], [72, 72]],
    4: [[26, 26], [70, 26], [26, 70], [70, 70]],
    5: [[26, 26], [70, 26], [48, 48], [26, 70], [70, 70]],
    6: [[27, 22], [69, 22], [27, 48], [69, 48], [27, 74], [69, 74]],
  };

  for (const [px, py] of coords[pips] ?? coords[1]) {
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createScreenInkTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0, '#e3d6bc');
  grad.addColorStop(1, '#c8b694');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 512);

  ctx.fillStyle = 'rgba(54, 62, 58, 0.35)';
  ctx.beginPath();
  ctx.moveTo(0, 390);
  ctx.quadraticCurveTo(120, 210, 240, 320);
  ctx.quadraticCurveTo(360, 180, 512, 310);
  ctx.lineTo(512, 512);
  ctx.lineTo(0, 512);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = 'rgba(34, 42, 38, 0.58)';
  ctx.beginPath();
  ctx.moveTo(0, 440);
  ctx.quadraticCurveTo(160, 310, 300, 400);
  ctx.quadraticCurveTo(420, 340, 512, 420);
  ctx.lineTo(512, 512);
  ctx.lineTo(0, 512);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = 'rgba(176, 52, 42, 0.72)';
  ctx.beginPath();
  ctx.arc(385, 118, 34, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#a82c24';
  ctx.fillRect(42, 42, 36, 62);
  ctx.fillStyle = '#f2e6cf';
  ctx.font = 'bold 20px "Noto Serif SC", serif';
  ctx.textAlign = 'center';
  ctx.fillText('岳', 60, 68);
  ctx.fillText('麓', 60, 94);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createPlaqueTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 160;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#28120c';
  ctx.fillRect(0, 0, 512, 160);
  ctx.strokeStyle = '#d4aa55';
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, 492, 140);

  ctx.fillStyle = '#ebd08a';
  ctx.font = '900 72px "Noto Serif SC", "Songti SC", serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('岳 麓 茶 馆', 256, 82);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const WIND_CHARS = ['东', '南', '西', '北'];

/**
 * 512×512 高清中央嵌入式茶木转盘：
 * 含四向风位标（东/南/西/北）、柔和金色当前行动方向灯条、清晰醒目的余牌数与局数。
 */
function drawCenterDial(
  canvas: HTMLCanvasElement,
  round: number,
  remaining: number,
  activeSeat: number,
  kamoMode: boolean,
  viewerSeat = 0,
): void {
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#201b19';
  ctx.fillRect(0, 0, 512, 512);

  // 温润金属漆面内嵌边框
  ctx.strokeStyle = '#cfa95e';
  ctx.lineWidth = 14;
  ctx.strokeRect(10, 10, 492, 492);

  ctx.strokeStyle = 'rgba(182, 146, 78, 0.45)';
  ctx.lineWidth = 4;
  ctx.strokeRect(28, 28, 456, 456);

  // 中心微径向光晕
  const innerG = ctx.createRadialGradient(256, 256, 24, 256, 256, 210);
  innerG.addColorStop(0, '#2c2623');
  innerG.addColorStop(1, '#1a1513');
  ctx.fillStyle = innerG;
  ctx.fillRect(32, 32, 448, 448);

  // 四方风位与当前行动柔和灯带（0=下/本地, 1=右, 2=上, 3=左）
  const edgeBars: [number, number, number, number][] = [
    [136, 462, 240, 14], // bottom
    [462, 136, 14, 240], // right
    [136, 36, 240, 14], // top
    [36, 136, 14, 240], // left
  ];
  const windCoords: [number, number][] = [
    [256, 434], // bottom
    [434, 256], // right
    [256, 78], // top
    [78, 256], // left
  ];

  for (let local = 0; local < 4; local++) {
    const isActive = local === activeSeat;
    const bar = edgeBars[local];
    ctx.fillStyle = isActive ? '#f0c563' : 'rgba(140, 114, 72, 0.24)';
    ctx.beginPath();
    ctx.roundRect(bar[0], bar[1], bar[2], bar[3], 6);
    ctx.fill();

    const windLabel = WIND_CHARS[(viewerSeat + local) % 4];
    const [wx, wy] = windCoords[local];
    ctx.fillStyle = isActive ? '#ffe6a3' : '#9c8668';
    ctx.font = 'bold 34px "Noto Serif SC", "Songti SC", serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(windLabel, wx, wy);
  }

  // 局数与模式
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#d8bc7d';
  ctx.font = 'bold 34px "Noto Serif SC", "Noto Sans SC", sans-serif';
  ctx.fillText(`第 ${Math.max(1, round)} 局`, 256, 176);

  // 清晰醒目的余牌数
  ctx.fillStyle = '#faf2e1';
  ctx.font = '900 116px "DIN Alternate", "Bahnschrift", monospace';
  ctx.fillText(String(remaining), 256, 268);

  // 克制模式小标签
  ctx.fillStyle = kamoMode ? '#e89578' : '#8fd0a8';
  ctx.font = 'bold 26px "Noto Sans SC", sans-serif';
  ctx.fillText(kamoMode ? '卡摸 · 余牌' : '常规 · 余牌', 256, 356);
}

export function buildTeahouseScene(scene: THREE.Scene, maxAnisotropy: number): TeahouseRefs {
  const root = new THREE.Group();
  scene.add(root);

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const textures: THREE.Texture[] = [];
  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    materials.push(m);
    return m;
  };

  // ==================== 茶馆木地板与围护建筑 ====================
  const { colorTex: woodTex, bumpTex: woodBump } = createWoodPlankTexture();
  woodTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(woodTex, woodBump);

  const floorMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: woodTex,
      bumpMap: woodBump,
      bumpScale: 0.014,
      roughness: 0.82,
      metalness: 0.02,
      envMapIntensity: 0.16,
    }),
  );
  // WebGPU Render Bundle 容器：仅容纳静态且纯不透明的茶馆建筑/桌凳/装饰物，预录制渲染指令大幅降低 CPU 提交开销
  const staticBundle = new THREE.BundleGroup();
  staticBundle.name = 'teahouse_static_bundle';
  root.add(staticBundle);

  // 静态茶馆结构容器：墙面、护墙板、格窗、屏风、博古架、桌面框体与木凳最终按共享材质静态合批并移入 BundleGroup
  const staticStage = new THREE.Group();
  staticStage.name = 'teahouse_static_stage';

  // 透明接触阴影独立置于 BundleGroup 之外，避免深度排序透明物体进入 Render Bundle
  const staticShadowDecals = new THREE.Group();
  staticShadowDecals.name = 'teahouse_floor_shadows';
  root.add(staticShadowDecals);

  const floorMesh = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(18, 18)), floorMat);
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.receiveShadow = true;
  floorMesh.name = 'teahouse_floor';
  floorMesh.updateMatrix();
  floorMesh.matrixAutoUpdate = false;
  staticBundle.add(floorMesh);

  // 温润茶褐灰墙面 + 实木护墙板（彻底告别纯黑空洞背景）
  const wallMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x3b2d23,
      roughness: 0.9,
      metalness: 0,
      envMapIntensity: 0.1,
    }),
  );
  const wainscotMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x2c1f16,
      roughness: 0.78,
      metalness: 0.03,
      envMapIntensity: 0.14,
    }),
  );
  const timberMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x5c331e,
      roughness: 0.58,
      metalness: 0.05,
      envMapIntensity: 0.26,
    }),
  );
  const brassMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xdab868,
      roughness: 0.3,
      metalness: 0.82,
      envMapIntensity: 0.85,
    }),
  );

  const bambooWinTex = createBambooWindowTexture();
  bambooWinTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(bambooWinTex);
  const bambooWindowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: bambooWinTex,
      emissive: new THREE.Color(0xdba453),
      emissiveMap: bambooWinTex,
      emissiveIntensity: 0.42,
      roughness: 0.92,
      envMapIntensity: 0.05,
    }),
  );

  // 静态结构暂存容器（后续合批后将纯不透明网格并入 staticBundle）

  const wallH = 5.6;
  // 温馨包厢尺度（5.0m 半径），让北墙暖光竹影格窗与书画立轴自然映入经典与全景视角背景！
  const roomHalf = 5.0;
  const wallPositions: { pos: [number, number, number]; rotY: number }[] = [
    { pos: [0, wallH / 2, -roomHalf], rotY: 0 },
    { pos: [0, wallH / 2, roomHalf], rotY: Math.PI },
    { pos: [-roomHalf, wallH / 2, 0], rotY: Math.PI / 2 },
    { pos: [roomHalf, wallH / 2, 0], rotY: -Math.PI / 2 },
  ];

  const wallGeo = trackGeo(new THREE.PlaneGeometry(roomHalf * 2, wallH));
  const wainscotGeo = trackGeo(new THREE.BoxGeometry(roomHalf * 2, 1.18, 0.12));
  const beamGeo = trackGeo(new THREE.BoxGeometry(roomHalf * 2, 0.085, 0.14));

  for (let wi = 0; wi < wallPositions.length; wi++) {
    const w = wallPositions[wi];
    const wg = new THREE.Group();
    wg.position.set(...w.pos);
    wg.rotation.y = w.rotY;

    const plane = new THREE.Mesh(wallGeo, wallMat);
    wg.add(plane);

    const wainscot = new THREE.Mesh(wainscotGeo, wainscotMat);
    wainscot.position.set(0, -wallH / 2 + 0.59, 0.05);
    wg.add(wainscot);

    // 贯穿茶馆的红木腰线（精确贴合窗台高度，呼应参考图）
    const wallBeam = new THREE.Mesh(beamGeo, timberMat);
    wallBeam.position.set(0, -wallH / 2 + 1.2, 0.11);
    wg.add(wallBeam);

    // 北墙宽幅暖光竹影雕花格窗（底部 1.22m 直上 3.45m，在经典/全景/大厅视角中均温暖呈现）
    const windowXs = wi === 0 ? [0] : [-2.6, 2.6];
    for (const wx of windowXs) {
      const isNorthCenter = wi === 0 && wx === 0;
      const winW = isNorthCenter ? 5.2 : 2.1;
      const winH = isNorthCenter ? 2.2 : 1.85;
      const winY = isNorthCenter ? -wallH / 2 + 2.32 : -wallH / 2 + 2.35;

      const winPanel = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(winW, winH)), bambooWindowMat);
      // 必须置于 frame 前表面 (+0.06) 之前，确保暖光竹影宣纸清晰呈现！
      winPanel.position.set(wx, winY, 0.064);
      wg.add(winPanel);

      const frame = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(winW + 0.18, winH + 0.18, 0.1)), timberMat);
      frame.position.set(wx, winY, 0.01);
      wg.add(frame);

      const vCols = isNorthCenter ? [-2.0, -1.33, -0.66, 0, 0.66, 1.33, 2.0] : [-0.52, 0, 0.52];
      for (const lx of vCols) {
        const mullion = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.048, winH, 0.05)), timberMat);
        mullion.position.set(wx + lx, winY, 0.078);
        wg.add(mullion);
      }
      for (const ly of [-winH * 0.28, 0, winH * 0.28]) {
        const bar = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(winW, 0.048, 0.05)), timberMat);
        bar.position.set(wx, winY + ly, 0.078);
        wg.add(bar);
      }
    }
    staticStage.add(wg);
  }

  // 长沙特色书画立轴（东西墙对称点缀）
  const scrollLeftTex = createChangshaScrollTexture('岳麓清风', false);
  const scrollRightTex = createChangshaScrollTexture('爱晚听秋', true);
  textures.push(scrollLeftTex, scrollRightTex);

  const buildWallScroll = (
    tex: THREE.CanvasTexture,
    pos: [number, number, number],
    rotY: number,
  ) => {
    const g = new THREE.Group();
    g.position.set(...pos);
    g.rotation.y = rotY;
    const mat = trackMat(new THREE.MeshStandardMaterial({ map: tex, roughness: 0.88 }));
    const body = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.95, 1.9)), mat);
    const rodGeo = trackGeo(new THREE.CylinderGeometry(0.022, 0.022, 1.1, 10));
    rodGeo.rotateZ(Math.PI / 2);
    const topRod = new THREE.Mesh(rodGeo, timberMat);
    topRod.position.y = 0.96;
    const botRod = new THREE.Mesh(rodGeo, timberMat);
    botRod.position.y = -0.96;
    g.add(body, topRod, botRod);
    staticStage.add(g);
  };
  buildWallScroll(scrollLeftTex, [-roomHalf + 0.14, 2.35, 0], Math.PI / 2);
  buildWallScroll(scrollRightTex, [roomHalf - 0.14, 2.35, 0], -Math.PI / 2);

  // 四角立柱
  const pillarGeo = trackGeo(new THREE.CylinderGeometry(0.2, 0.23, wallH, 12));
  for (const px of [-4.72, 4.72]) {
    for (const pz of [-4.72, 4.72]) {
      const pillar = new THREE.Mesh(pillarGeo, timberMat);
      pillar.position.set(px, wallH / 2, pz);
      staticStage.add(pillar);
    }
  }

  // 北墙「岳麓茶馆」金字牌匾
  const plaqueTex = createPlaqueTexture();
  textures.push(plaqueTex);
  const plaqueMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: plaqueTex,
      roughness: 0.52,
      metalness: 0.16,
    }),
  );
  const plaque = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.8, 0.86, 0.1)), [
    timberMat,
    timberMat,
    timberMat,
    timberMat,
    plaqueMat,
    timberMat,
  ]);
  plaque.position.set(0, 4.18, -roomHalf + 0.12);
  plaque.updateMatrix();
  plaque.matrixAutoUpdate = false;
  staticBundle.add(plaque);

  // 水墨山水折扇屏风
  const screenTex = createScreenInkTexture();
  textures.push(screenTex);
  const screenFaceMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xffffff, map: screenTex, roughness: 0.88 }),
  );
  const buildFoldingScreen = (x: number, z: number, rotY: number) => {
    const sg = new THREE.Group();
    sg.position.set(x, 0, z);
    sg.rotation.y = rotY;
    const angles = [-0.24, 0.16, -0.2, 0.22];
    for (let i = 0; i < 4; i++) {
      const panel = new THREE.Group();
      panel.position.set((i - 1.5) * 0.56, 1.08, (i % 2) * 0.09);
      panel.rotation.y = angles[i];
      const frame = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.58, 2.16, 0.04)), timberMat);
      const art = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.48, 1.94)), screenFaceMat);
      art.position.z = 0.024;
      panel.add(frame, art);
      sg.add(panel);
    }
    staticStage.add(sg);
  };
  buildFoldingScreen(-3.6, -3.9, 0.62);
  buildFoldingScreen(3.6, -3.9, -0.62);

  // 镂空实木博古茶架（真正的多层隔板结构，茶罐与紫砂壶稳稳立于层板之上）
  const shelfGroup = new THREE.Group();
  shelfGroup.position.set(-4.58, 0, -1.75);
  shelfGroup.rotation.y = Math.PI / 2;
  const shelfBack = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.42, 2.05, 0.04)), wainscotMat);
  shelfBack.position.set(0, 1.025, -0.14);
  shelfGroup.add(shelfBack);
  for (const sx of [-0.68, 0.68]) {
    const upright = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.06, 2.05, 0.3)), timberMat);
    upright.position.set(sx, 1.025, 0);
    shelfGroup.add(upright);
  }
  for (const sy of [0.12, 0.72, 1.32, 2.02]) {
    const plank = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.42, 0.05, 0.32)), timberMat);
    plank.position.set(0, sy, 0);
    shelfGroup.add(plank);
  }
  const celadonMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x6ba18e, roughness: 0.32, metalness: 0.06 }),
  );
  const clayMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x7b3e2b, roughness: 0.54, metalness: 0.04 }),
  );
  for (const [jx, jy, mat] of [
    [-0.36, 0.87, celadonMat],
    [0.32, 0.87, clayMat],
    [-0.24, 1.47, clayMat],
    [0.34, 1.47, celadonMat],
  ] as const) {
    const jar = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.115, 14, 10)), mat);
    jar.scale.set(1, 1.15, 1);
    jar.position.set(jx, jy, 0.02);
    shelfGroup.add(jar);
  }
  staticStage.add(shelfGroup);

  // 暖红丝绸挂灯笼（自身高自发光保留视觉暖意，移除 4 盏覆盖全房间的动态 PointLight，改由顶灯+半光统一照明）
  const lanterns: THREE.Group[] = [];
  const lanternBodyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xd64526,
      emissive: 0xe87324,
      emissiveIntensity: 0.88,
      roughness: 0.72,
    }),
  );
  const lanternCoords: [number, number][] = [
    [-4.1, -4.1],
    [4.1, -4.1],
    [-4.1, 4.1],
    [4.1, 4.1],
  ];
  for (const [lx, lz] of lanternCoords) {
    const lg = new THREE.Group();
    lg.position.set(lx, 5.75, lz);
    const cord = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.015, 0.015, 1.05, 6)), timberMat);
    cord.position.y = -0.52;
    lg.add(cord);

    const body = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.3, 14, 12)), lanternBodyMat);
    body.scale.set(1.0, 1.18, 1.0);
    body.position.y = -1.2;
    lg.add(body);

    const topCap = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.13, 0.17, 0.08, 12)), brassMat);
    topCap.position.y = -0.86;
    const botCap = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.15, 0.11, 0.08, 12)), brassMat);
    botCap.position.y = -1.54;
    const tassel = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.048, 0.26, 8)), lanternBodyMat);
    tassel.position.y = -1.72;
    lg.add(topCap, botCap, tassel);

    compactStaticChildren(lg, trackGeo);
    root.add(lg);
    lanterns.push(lg);
  }

  // ==================== 精修红木麻将桌（低檐不挡手牌 + 细腻铜包角） ====================
  const tableTopY = 1.05;
  const tableGroup = new THREE.Group();
  staticStage.add(tableGroup);

  const mahoganyLongTex = createMahoganyGrainTexture(false);
  mahoganyLongTex.anisotropy = Math.min(8, maxAnisotropy);
  const mahoganySideTex = createMahoganyGrainTexture(true);
  mahoganySideTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(mahoganyLongTex, mahoganySideTex);

  const mahoganyRailLongMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: mahoganyLongTex,
      roughness: 0.44,
      metalness: 0.05,
      envMapIntensity: 0.34,
    }),
  );
  const mahoganyRailSideMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: mahoganySideTex,
      roughness: 0.44,
      metalness: 0.05,
      envMapIntensity: 0.34,
    }),
  );
  const mahoganyDarkMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x4b2012,
      roughness: 0.54,
      metalness: 0.05,
      envMapIntensity: 0.24,
    }),
  );

  // 桌底接触阴影，让桌子稳稳扎根地板
  const floorShadowTex = createFloorShadowTexture();
  textures.push(floorShadowTex);
  const tableShadowMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: floorShadowTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.65,
    }),
  );
  const tableShadow = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(3.4, 3.4)), tableShadowMat);
  tableShadow.rotation.x = -Math.PI / 2;
  tableShadow.position.y = 0.008;
  staticShadowDecals.add(tableShadow);

  const plinth = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.76, 0.94, 0.14, 16)), mahoganyDarkMat);
  plinth.position.y = 0.07;
  const column = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.36, 0.46, 0.72, 16)), mahoganyDarkMat);
  column.position.y = 0.5;
  const underBox = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.58, 0.21, 2.58)), mahoganyDarkMat);
  underBox.position.y = 0.91;
  underBox.castShadow = true;
  underBox.receiveShadow = true;
  tableGroup.add(plinth, column, underBox);

  // 优化高度的红木桌沿（顶部仅高于桌面 4.95cm，既具厚重实体感又彻底杜绝遮挡底部手牌！）
  const rimH = 0.095;
  const rimY = tableTopY + 0.002;
  const railLong = trackGeo(new THREE.BoxGeometry(2.74, rimH, 0.24));
  const railSide = trackGeo(new THREE.BoxGeometry(0.24, rimH, 2.26));

  const rimNorth = new THREE.Mesh(railLong, mahoganyRailLongMat);
  rimNorth.position.set(0, rimY, -1.25);
  const rimSouth = new THREE.Mesh(railLong, mahoganyRailLongMat);
  rimSouth.position.set(0, rimY, 1.25);
  const rimEast = new THREE.Mesh(railSide, mahoganyRailSideMat);
  rimEast.position.set(1.25, rimY, 0);
  const rimWest = new THREE.Mesh(railSide, mahoganyRailSideMat);
  rimWest.position.set(-1.25, rimY, 0);
  [rimNorth, rimSouth, rimEast, rimWest].forEach((r) => {
    r.castShadow = true;
    r.receiveShadow = true;
    tableGroup.add(r);
  });

  // 精致内收线脚
  const lipLong = trackGeo(new THREE.BoxGeometry(2.3, 0.024, 0.03));
  const lipSide = trackGeo(new THREE.BoxGeometry(0.03, 0.024, 2.26));
  const lipCoords: [THREE.BufferGeometry, number, number][] = [
    [lipLong, 0, -1.135],
    [lipLong, 0, 1.135],
    [lipSide, 1.135, 0],
    [lipSide, -1.135, 0],
  ];
  for (const [geo, lx, lz] of lipCoords) {
    const lip = new THREE.Mesh(geo, mahoganyDarkMat);
    lip.position.set(lx, tableTopY + 0.012, lz);
    tableGroup.add(lip);
  }

  // 精致倒角拉丝黄铜包角（带圆润边角与装饰铆钉，取代生硬方块）
  const cornerShape = new THREE.Shape();
  const cs = 0.132;
  const cr = 0.026;
  cornerShape.moveTo(-cs + cr, -cs);
  cornerShape.lineTo(cs - cr, -cs);
  cornerShape.quadraticCurveTo(cs, -cs, cs, -cs + cr);
  cornerShape.lineTo(cs, cs - cr);
  cornerShape.quadraticCurveTo(cs, cs, cs - cr, cs);
  cornerShape.lineTo(-cs + cr, cs);
  cornerShape.quadraticCurveTo(-cs, cs, -cs, cs - cr);
  cornerShape.lineTo(-cs, -cs + cr);
  cornerShape.quadraticCurveTo(-cs, -cs, -cs + cr, -cs);

  const cornerCapGeo = trackGeo(
    new THREE.ExtrudeGeometry(cornerShape, {
      depth: rimH + 0.008,
      bevelEnabled: true,
      bevelThickness: 0.007,
      bevelSize: 0.007,
      bevelSegments: 2,
      curveSegments: 5,
    }),
  );
  cornerCapGeo.rotateX(-Math.PI / 2);
  cornerCapGeo.translate(0, -(rimH + 0.008) / 2, 0);

  const rivetGeo = trackGeo(new THREE.SphereGeometry(0.014, 10, 8));
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const cap = new THREE.Mesh(cornerCapGeo, brassMat);
      cap.position.set(sx * 1.245, rimY + 0.003, sz * 1.245);
      cap.castShadow = true;
      tableGroup.add(cap);

      const rivet = new THREE.Mesh(rivetGeo, brassMat);
      rivet.scale.set(1, 0.45, 1);
      rivet.position.set(sx * 1.245, rimY + rimH / 2 + 0.014, sz * 1.245);
      tableGroup.add(rivet);
    }
  }

  // 1024×1024 柔和翠绿织物桌面
  const feltTex = createFeltTexture();
  feltTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(feltTex);
  const feltMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: feltTex,
      roughness: 0.94,
      metalness: 0.0,
      envMapIntensity: 0.08,
    }),
  );
  const feltTop = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(2.26, 2.26)), feltMat);
  feltTop.rotation.x = -Math.PI / 2;
  feltTop.position.y = tableTopY;
  feltTop.receiveShadow = true;
  tableGroup.add(feltTop);

  // 中央嵌入式 512×512 电子风位转盘
  const centerDialCanvas = document.createElement('canvas');
  centerDialCanvas.width = 512;
  centerDialCanvas.height = 512;
  drawCenterDial(centerDialCanvas, 1, 55, 0, false, 0);
  const centerDialTexture = new THREE.CanvasTexture(centerDialCanvas);
  centerDialTexture.colorSpace = THREE.SRGBColorSpace;
  centerDialTexture.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(centerDialTexture);

  const dialMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: centerDialTexture,
      emissive: new THREE.Color(0xffffff),
      emissiveMap: centerDialTexture,
      emissiveIntensity: 0.22,
      roughness: 0.62,
      metalness: 0.08,
      envMapIntensity: 0.22,
    }),
  );
  const dialPlate = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.45, 0.02, 0.45)), [
    brassMat,
    brassMat,
    dialMat,
    mahoganyDarkMat,
    brassMat,
    brassMat,
  ]);
  dialPlate.position.y = tableTopY + 0.01;
  dialPlate.updateMatrix();
  dialPlate.matrixAutoUpdate = false;
  root.add(dialPlate);

  // 两枚精绘象牙红黑点数骰子
  const dieFaceOrder = [1, 6, 2, 5, 3, 4];
  const dieMats = dieFaceOrder.map((pips) => {
    const t = createDieFaceTexture(pips);
    textures.push(t);
    return trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: t,
        emissive: new THREE.Color(0xffffff),
        emissiveMap: t,
        emissiveIntensity: 0.2,
        roughness: 0.62,
        metalness: 0.0,
        envMapIntensity: 0.16,
      }),
    );
  });
  const diceGeo = trackGeo(new THREE.BoxGeometry(0.05, 0.05, 0.05));
  const d1 = new THREE.Mesh(diceGeo, dieMats);
  d1.position.set(-0.13, tableTopY + 0.046, -0.125);
  d1.rotation.y = 0.22;
  d1.castShadow = true;
  const d2 = new THREE.Mesh(diceGeo, dieMats);
  d2.position.set(0.13, tableTopY + 0.046, -0.125);
  d2.rotation.y = -0.18;
  d2.castShadow = true;
  root.add(d1, d2);

  // ==================== 四方红木圆凳与观战小方凳（含接地阴影） ====================
  const stoolSeats: [number, number][] = [
    [0, 1.98],
    [1.98, 0],
    [0, -1.98],
    [-1.98, 0],
  ];
  const stoolTopGeo = trackGeo(new THREE.CylinderGeometry(0.39, 0.36, 0.07, 22));
  const stoolLegGeo = trackGeo(new THREE.CylinderGeometry(0.038, 0.03, 0.62, 10));
  const cushionMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x9c3228, roughness: 0.86 }));
  const cushionGeo = trackGeo(new THREE.CylinderGeometry(0.35, 0.36, 0.055, 22));
  const stoolShadowGeo = trackGeo(new THREE.PlaneGeometry(1.1, 1.1));

  for (const [sx, sz] of stoolSeats) {
    const stool = new THREE.Group();
    stool.position.set(sx, 0, sz);

    const sh = new THREE.Mesh(stoolShadowGeo, tableShadowMat);
    sh.rotation.x = -Math.PI / 2;
    sh.position.set(sx, 0.008, sz);
    staticShadowDecals.add(sh);

    const top = new THREE.Mesh(stoolTopGeo, mahoganyDarkMat);
    top.position.y = 0.62;
    top.castShadow = true;
    const cushion = new THREE.Mesh(cushionGeo, cushionMat);
    cushion.position.y = 0.675;
    stool.add(top, cushion);
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
      const leg = new THREE.Mesh(stoolLegGeo, mahoganyDarkMat);
      leg.position.set(Math.cos(a) * 0.23, 0.31, Math.sin(a) * 0.23);
      stool.add(leg);
    }
    staticStage.add(stool);
  }

  // 4 张观战小方凳
  const specStoolTopGeo = trackGeo(new THREE.BoxGeometry(0.54, 0.058, 0.54));
  const specCushionGeo = trackGeo(new THREE.BoxGeometry(0.46, 0.042, 0.46));
  const specCushionMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x2d5845, roughness: 0.88 }));
  const specLegGeo = trackGeo(new THREE.CylinderGeometry(0.03, 0.026, 0.52, 8));
  for (let s = 0; s < 4; s++) {
    const pose = getSpectatorSeatPose(s, 0);
    const spStool = new THREE.Group();
    spStool.position.set(pose.x, 0, pose.z);
    spStool.rotation.y = pose.rotY;
    const spTop = new THREE.Mesh(specStoolTopGeo, mahoganyDarkMat);
    spTop.position.y = 0.52;
    spTop.castShadow = true;
    const spCush = new THREE.Mesh(specCushionGeo, specCushionMat);
    spCush.position.y = 0.562;
    spStool.add(spTop, spCush);
    for (const lx of [-0.19, 0.19]) {
      for (const lz of [-0.19, 0.19]) {
        const leg = new THREE.Mesh(specLegGeo, mahoganyDarkMat);
        leg.position.set(lx, 0.26, lz);
        spStool.add(leg);
      }
    }
    staticStage.add(spStool);
  }

  // ==================== 4 张对称精修边几、青瓷茶杯、紫砂茶壶与袅袅茶气 ====================
  const sideStandGeo = trackGeo(new THREE.BoxGeometry(0.44, 0.04, 0.44));
  const standPositions: [number, number][] = [
    [1.76, 1.72], // 东/南角（本地玩家右后侧）
    [1.72, -1.24], // 右侧茶几
    [-1.72, -1.24], // 左侧远茶几
    [-1.76, 1.72], // 左前外侧茶几
  ];
  for (const [tx, tz] of standPositions) {
    const stand = new THREE.Mesh(sideStandGeo, mahoganyRailLongMat);
    stand.position.set(tx, tableTopY - 0.02, tz);
    stand.castShadow = true;
    stand.receiveShadow = true;
    staticStage.add(stand);

    const standLeg = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.045, 0.055, tableTopY - 0.04, 10)),
      mahoganyDarkMat,
    );
    standLeg.position.set(tx, (tableTopY - 0.04) / 2, tz);
    staticStage.add(standLeg);
  }

  // 左远茶几放精致紫砂茶壶
  const teapotGroup = new THREE.Group();
  teapotGroup.position.set(-1.72, tableTopY + 0.005, -1.24);
  const potBody = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.105, 16, 12)), clayMat);
  potBody.scale.set(1.12, 0.86, 1.12);
  potBody.position.y = 0.088;
  const potLid = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.024, 10, 8)), clayMat);
  potLid.position.y = 0.172;
  const potSpout = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.015, 0.026, 0.12, 8)), clayMat);
  potSpout.position.set(0.11, 0.105, 0);
  potSpout.rotation.z = -0.9;
  const potHandle = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.055, 0.012, 6, 12, Math.PI)), clayMat);
  potHandle.position.set(-0.1, 0.095, 0);
  potHandle.rotation.z = Math.PI / 2;
  teapotGroup.add(potBody, potLid, potSpout, potHandle);
  staticStage.add(teapotGroup);

  const cupOuterMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xf1ece2, roughness: 0.3, metalness: 0.04 }),
  );
  const teaLiquidMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xa6611e,
      emissive: 0x3b1c06,
      emissiveIntensity: 0.25,
      roughness: 0.2,
      metalness: 0.0,
    }),
  );

  const cupPositions: [number, number, number][] = [
    [1.76, tableTopY + 0.006, 1.72],
    [1.72, tableTopY + 0.006, -1.24],
    [-1.72, tableTopY + 0.006, -1.39],
    [-1.76, tableTopY + 0.006, 1.72],
  ];

  const steamTex = createSteamTexture();
  textures.push(steamTex);
  const steamData = new Float32Array(cupPositions.length * 2 * 4);
  let steamIdx = 0;

  const teacups: THREE.Group[] = [];
  for (let i = 0; i < cupPositions.length; i++) {
    const [cx, cy, cz] = cupPositions[i];
    const saucer = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.11, 0.072, 0.016, 18)),
      cupOuterMat,
    );
    saucer.position.set(cx, cy, cz);
    staticStage.add(saucer);

    const cupGroup = new THREE.Group();
    cupGroup.position.set(cx, cy + 0.008, cz);
    const cupMesh = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.072, 0.05, 0.105, 18)),
      cupOuterMat,
    );
    cupMesh.position.y = 0.052;
    cupMesh.castShadow = true;

    const handle = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.03, 0.0075, 6, 12, Math.PI)),
      cupOuterMat,
    );
    handle.position.set(0.066, 0.058, 0);
    handle.rotation.z = -Math.PI / 2;

    const tea = new THREE.Mesh(trackGeo(new THREE.CircleGeometry(0.064, 16)), teaLiquidMat);
    tea.rotation.x = -Math.PI / 2;
    tea.position.y = 0.092;

    cupGroup.add(cupMesh, handle, tea);
    compactStaticChildren(cupGroup, trackGeo);
    root.add(cupGroup);
    teacups.push(cupGroup);

    // 记录每杯 2 缕热气的基底坐标与错峰相位，交由 TSL SpriteNodeMaterial 在 GPU 端一次合批绘制
    for (let s = 0; s < 2; s++) {
      const base = steamIdx * 4;
      steamData[base] = cx;
      steamData[base + 1] = cy + 0.13;
      steamData[base + 2] = cz;
      steamData[base + 3] = i * 1.6 + s * 3.1;
      steamIdx++;
    }
  }

  // 8 缕茶气合并为 1 个 Instanced Sprite（1 Draw Call，TSL 全 GPU 动画，0 每帧 CPU 位移计算）
  const steamTimeUniform = uniform(0);
  const steamBasePhaseAttr = new THREE.InstancedBufferAttribute(steamData, 4);
  const steamInfo = instancedBufferAttribute<'vec4'>(steamBasePhaseAttr, 'vec4');
  const steamCycle = fract(steamTimeUniform.mul(0.28).add(steamInfo.w));
  const steamSample = texture(steamTex);

  const steamMat = trackMat(
    new THREE.SpriteNodeMaterial({
      transparent: true,
      depthWrite: false,
    }),
  );
  steamMat.positionNode = vec3(
    steamInfo.x.add(sin(steamTimeUniform.mul(1.4).add(steamInfo.w)).mul(0.022)),
    steamInfo.y.add(steamCycle.mul(0.28)),
    steamInfo.z.add(cos(steamTimeUniform.mul(1.1).add(steamInfo.w)).mul(0.018)),
  );
  steamMat.scaleNode = steamCycle.mul(0.11).add(0.09);
  steamMat.colorNode = steamSample.rgb;
  steamMat.opacityNode = steamSample.a.mul(sin(steamCycle.mul(Math.PI)).mul(0.26));

  const steamSprite = new THREE.Sprite(steamMat);
  steamSprite.count = steamIdx;
  steamSprite.frustumCulled = false;
  steamSprite.updateMatrix();
  steamSprite.matrixAutoUpdate = false;
  root.add(steamSprite);

  // 合批静态茶馆不透明道具并移入 WebGPU BundleGroup，冻结全部静态变换矩阵
  const batchedStaticMeshes = compactStaticChildren(staticStage, trackGeo, undefined, true);
  for (const mesh of batchedStaticMeshes) {
    staticBundle.add(mesh);
  }
  staticBundle.updateMatrix();
  staticBundle.matrixAutoUpdate = false;
  staticBundle.needsUpdate = true;

  // 合并 5 处地面透明接触阴影为单个网格（置于 BundleGroup 外保持正确透明排序）
  compactStaticChildren(staticShadowDecals, trackGeo, undefined, true);
  staticShadowDecals.updateMatrix();
  staticShadowDecals.matrixAutoUpdate = false;

  // ==================== 精简高效的老茶馆暖光系统（由 8 盏实时光源减至 4 盏静态光源，降半 PBR 片元光照开销） ====================
  const hemi = new THREE.HemisphereLight(0xf6d9ad, 0x332014, 0.68);
  root.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffe7c2, 1.0);
  keyLight.position.set(3.8, 6.8, 4.4);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  // 紧贴牌桌与四猫核心区域（±3.1m），阴影有效像素密度提升 ~3.1x 同时缩减深度裁剪开销
  keyLight.shadow.camera.near = 2.2;
  keyLight.shadow.camera.far = 14.5;
  keyLight.shadow.camera.left = -3.1;
  keyLight.shadow.camera.right = 3.1;
  keyLight.shadow.camera.top = 3.1;
  keyLight.shadow.camera.bottom = -3.1;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.02;
  root.add(keyLight);

  // 北窗暖金轮廓补光：让暹罗猫与黑礼服猫轮廓从深木背景中清晰分离
  const rimLight = new THREE.DirectionalLight(0xf5c87f, 0.46);
  rimLight.position.set(-2.5, 4.2, -5.8);
  root.add(rimLight);

  // 顶部静态暖色茶馆主吊灯点光（取代原先 4 盏随灯笼每帧移动的全屋 PointLight）
  const overheadWarmLight = new THREE.PointLight(0xffb566, 2.8, 13.5, 1.45);
  overheadWarmLight.position.set(0, 4.65, 0);
  root.add(overheadWarmLight);

  const dieFaceRotations: Record<number, [number, number, number]> = {
    1: [0, 0, Math.PI / 2],
    2: [0, 0, 0],
    3: [-Math.PI / 2, 0, 0],
    4: [Math.PI / 2, 0, 0],
    5: [Math.PI, 0, 0],
    6: [0, 0, -Math.PI / 2],
  };

  const diceRestY = tableTopY + 0.046;
  const diceGlowMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0xffd978,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  const diceGlowRing = new THREE.Mesh(
    trackGeo(new THREE.RingGeometry(0.18, 0.27, 36)),
    diceGlowMat,
  );
  diceGlowRing.rotation.x = -Math.PI / 2;
  diceGlowRing.position.set(0, tableTopY + 0.015, -0.125);
  diceGlowRing.visible = false;
  root.add(diceGlowRing);

  const diceRollState = {
    active: false,
    elapsed: 0,
    delay: 0,
    duration: 1.35,
    targetV1: 2,
    targetV2: 5,
  };

  d1.rotation.order = d2.rotation.order = 'YXZ';
  let dialKey = '';

  const snapDiceToValues = (v1: number, v2: number) => {
    const r1 = dieFaceRotations[v1] ?? dieFaceRotations[2];
    const r2 = dieFaceRotations[v2] ?? dieFaceRotations[5];
    d1.position.set(-0.13, diceRestY, -0.125);
    d2.position.set(0.13, diceRestY, -0.125);
    d1.scale.setScalar(1);
    d2.scale.setScalar(1);
    d1.rotation.set(r1[0], r1[1] + 0.2, r1[2]);
    d2.rotation.set(r2[0], r2[1] - 0.16, r2[2]);
    diceGlowRing.visible = false;
    diceGlowMat.opacity = 0;
  };

  return {
    root,
    tableTopY,
    floorMesh,
    centerDialCanvas,
    centerDialTexture,
    diceMeshes: [d1, d2],
    teacups,
    lanterns,
    updateCenterDial(round, remaining, activeSeat, kamoMode, viewerSeat = 0) {
      const key = [round, remaining, activeSeat, kamoMode, viewerSeat].join('/');
      if (key === dialKey) return;
      dialKey = key;
      drawCenterDial(centerDialCanvas, round, remaining, activeSeat, kamoMode, viewerSeat);
      centerDialTexture.needsUpdate = true;
    },
    setDiceValues(v1, v2) {
      if (diceRollState.active) {
        diceRollState.targetV1 = v1;
        diceRollState.targetV2 = v2;
        return;
      }
      snapDiceToValues(v1, v2);
    },
    triggerDiceRoll(v1, v2, delaySec = 0) {
      diceRollState.active = true;
      diceRollState.elapsed = 0;
      diceRollState.delay = Math.max(0, delaySec);
      diceRollState.targetV1 = v1;
      diceRollState.targetV2 = v2;
      diceGlowRing.visible = true;
      diceGlowMat.opacity = 0.25;
      diceGlowRing.scale.setScalar(0.82);
    },
    updateDiceRoll(dt) {
      if (!diceRollState.active) return;
      diceRollState.elapsed += dt;
      if (diceRollState.elapsed < diceRollState.delay) {
        // 蓄力阶段：骰子在中心盘轻颤并伴随金环呼吸
        const pre = diceRollState.elapsed / Math.max(0.01, diceRollState.delay);
        const jitter = Math.sin(diceRollState.elapsed * 42) * 0.012;
        d1.position.set(-0.13 + jitter, diceRestY + 0.015 * pre, -0.125 - jitter * 0.6);
        d2.position.set(0.13 - jitter, diceRestY + 0.015 * pre, -0.125 + jitter * 0.6);
        diceGlowMat.opacity = 0.28 + Math.sin(pre * Math.PI * 3) * 0.16;
        diceGlowRing.scale.setScalar(0.84 + pre * 0.24);
        return;
      }

      const rollElapsed = diceRollState.elapsed - diceRollState.delay;
      const p = Math.min(1, rollElapsed / diceRollState.duration);
      if (p >= 1) {
        diceRollState.active = false;
        snapDiceToValues(diceRollState.targetV1, diceRollState.targetV2);
        return;
      }
      const bounce =
        p < 0.56
          ? Math.sin((p / 0.56) * Math.PI) * 0.34
          : p < 0.84
            ? Math.sin(((p - 0.56) / 0.28) * Math.PI) * 0.12
            : Math.sin(((p - 0.84) / 0.16) * Math.PI) * 0.04;
      const spread = Math.sin(p * Math.PI) * 0.07;
      const scalePop = 1 + Math.sin(p * Math.PI) * 0.22;
      d1.position.set(-0.13 + spread * 0.55, diceRestY + bounce, -0.125 + spread);
      d2.position.set(0.13 - spread * 0.55, diceRestY + bounce * 0.94, -0.125 + spread * 0.85);
      d1.scale.setScalar(scalePop);
      d2.scale.setScalar(scalePop);
      diceGlowMat.opacity = (1 - p) * 0.55;
      diceGlowRing.scale.setScalar(1.02 + p * 0.48);

      const r1 = dieFaceRotations[diceRollState.targetV1] ?? dieFaceRotations[2];
      const r2 = dieFaceRotations[diceRollState.targetV2] ?? dieFaceRotations[5];
      const spinLeft = (1 - p) * (1 - p);
      d1.rotation.set(
        r1[0] + spinLeft * Math.PI * 8,
        r1[1] + 0.2 + spinLeft * Math.PI * 6,
        r1[2] + spinLeft * Math.PI * 5,
      );
      d2.rotation.set(
        r2[0] - spinLeft * Math.PI * 7,
        r2[1] - 0.16 + spinLeft * Math.PI * 8,
        r2[2] - spinLeft * Math.PI * 5,
      );
    },
    updateAtmosphere(elapsed, animated) {
      steamSprite.visible = animated;
      if (animated) {
        steamTimeUniform.value = elapsed;
      }
    },
    setShadowsEnabled(enabled) {
      keyLight.castShadow = enabled;
      staticBundle.needsUpdate = true;
    },
    setMaxAnisotropy(maxAniso) {
      const capped = Math.min(8, Math.max(1, maxAniso));
      woodTex.anisotropy = capped;
      bambooWinTex.anisotropy = capped;
      mahoganyLongTex.anisotropy = capped;
      mahoganySideTex.anisotropy = capped;
      feltTex.anisotropy = capped;
      centerDialTexture.anisotropy = capped;
    },
    markBundleNeedsUpdate() {
      staticBundle.needsUpdate = true;
    },
    dispose() {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
    },
  };
}
