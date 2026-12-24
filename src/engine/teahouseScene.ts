import * as THREE from 'three/webgpu';
import { createWindowLightMap } from './windowLight';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { cos, fract, instancedBufferAttribute, sin, texture, uniform, vec3 } from 'three/tsl';
import { getSpectatorSeatPose } from '../shared/matchConfig';
import { compactStaticChildren } from './geometryBatch';
import { createTeahouseShadows } from './contactShadows';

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

/** 深浅木丝沿板材方向分布，遇木结自然散开。 */
function drawGrain(ctx: CanvasRenderingContext2D, width: number, height: number, id: number): void {
  const knotX = width * (0.24 + (id * 13 % 37) / 80);
  const knotY = height * (0.26 + (id * 7 % 31) / 62);
  const knotSize = id % 3 === 0 ? 0.14 : 0.032;
  for (let i = 0; i < height * 0.78; i++) {
    const h = i * 1.32 + Math.sin(i + id);
    const offset = (h - knotY) / height;
    ctx.strokeStyle = i % 4 ? 'rgba(32,13,7,0.17)' : 'rgba(231,169,104,0.16)';
    ctx.lineWidth = 0.4 + ((i * 17 + id) % 19) * 0.045;
    ctx.beginPath();
    for (let u = 0; u <= width + 8; u += 8) {
      const ripple = 1.4 * Math.sin(u * 0.021 + id + i * 0.08) + 0.36 * Math.sin(i * 3 + u * 0.116);
      const bend = Math.exp(-(((u - knotX) / height) ** 2 + (offset / 0.26) ** 2));
      ctx.lineTo(u, h + ripple + height * knotSize * Math.tanh(offset * 18) * bend);
    }
    ctx.stroke();
  }
  if (knotSize > 0.1) {
    ctx.save();
    ctx.translate(knotX, knotY);
    ctx.scale(height * 0.29, height * 0.052);
    const knot = ctx.createRadialGradient(-0.2, 0, 0, 0, 0, 1);
    knot.addColorStop(0, 'rgba(41,17,9,0.48)');
    knot.addColorStop(0.36, 'rgba(41,17,9,0.24)');
    knot.addColorStop(0.58, 'rgba(41,17,9,0.09)');
    knot.addColorStop(0.73, 'rgba(41,17,9,0.24)');
    knot.addColorStop(1, 'rgba(41,17,9,0)');
    ctx.fillStyle = knot;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();
  }
}

/** 每块板有独立的明暗和断面，重复纹理左右切口来自同一块板。 */
function createWoodPlankTexture(): { colorTex: THREE.CanvasTexture; bumpTex: THREE.CanvasTexture } {
  const c = document.createElement('canvas');
  const size = 1024;
  c.width = c.height = size;
  const ctx = c.getContext('2d')!;
  const plankH = 64;
  const drawBoard = (x: number, y: number, width: number, id: number) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.beginPath();
    ctx.rect(0, 0, width, plankH);
    ctx.clip();
    const tone = 83 + (id * 17 % 23);
    const shade = ctx.createLinearGradient(0, 0, 0, plankH);
    shade.addColorStop(0, '#26190f');
    shade.addColorStop(0.035, `rgb(${tone + 21}, ${tone - 5}, ${tone - 22})`);
    shade.addColorStop(0.1, `rgb(${tone}, ${tone - 24}, ${tone - 39})`);
    shade.addColorStop(0.9, `rgb(${tone + 7}, ${tone - 19}, ${tone - 31})`);
    shade.addColorStop(1, '#352017');
    ctx.fillStyle = shade;
    ctx.fillRect(0, 0, width, plankH);
    drawGrain(ctx, width, plankH, id);
    ctx.fillStyle = 'rgba(23,13,7,0.8)';
    ctx.fillRect(0, 0, 1.5, plankH);
    ctx.fillStyle = 'rgba(240,181,126,0.26)';
    ctx.fillRect(1.5, 2, 1.2, plankH - 4);
    ctx.restore();
  };
  for (let row = 0; row < size / plankH; row++) {
    const y = row * plankH;
    const joint = (row * 227 + 41) % 480;
    const width = 388 + (row * 91 % 152);
    drawBoard(joint - size + width, y, size - width, row * 2 + 1);
    drawBoard(joint, y, width, row * 2);
    drawBoard(joint + width, y, size - width, row * 2 + 1);
  }

  const colorTex = new THREE.CanvasTexture(c);
  colorTex.colorSpace = THREE.SRGBColorSpace;
  const bumpTex = new THREE.CanvasTexture(c);
  for (const tex of [colorTex, bumpTex]) {
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(4, 4);
  }
  return { colorTex, bumpTex };
}

/** 横竖扶手沿木料长度展开同一张纹理。 */
function createMahoganyGrainTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 128;
  const ctx = c.getContext('2d')!;
  const base = ctx.createLinearGradient(0, 0, 0, 128);
  base.addColorStop(0, '#522717');
  base.addColorStop(0.16, '#8d482a');
  base.addColorStop(0.55, '#a05a35');
  base.addColorStop(0.86, '#803d22');
  base.addColorStop(1, '#532311');
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, c.width, c.height);
  drawGrain(ctx, c.width, c.height, 0);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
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

  // 固定种子的短纤维，避免等距取模形成斜向的重复亮点。
  let seed = 0x19ac;
  for (let i = 0; i < 24000; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const x = seed & 1023;
    const y = (seed >>> 16) & 1023;
    ctx.fillStyle = seed >>> 31 ? 'rgba(237,255,221,0.055)' : 'rgba(2,19,11,0.1)';
    ctx.fillRect(x, y, 1 + ((seed >>> 12) & 1), 2);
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

  // 四角织入连续回纹，中央留给牌河。
  ctx.strokeStyle = 'rgba(229,194,117,0.37)';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(29, 29, 966, 966, 16);
  ctx.stroke();
  ctx.save();
  ctx.translate(512, 512);
  for (let i = 0; i < 4; i++) {
    ctx.rotate(Math.PI / 2);
    ctx.beginPath();
    ctx.moveTo(-407, -470);
    ctx.lineTo(426, -470);
    ctx.lineTo(426, -426);
    ctx.lineTo(470, -426);
    ctx.lineTo(470, -470);
    ctx.lineTo(440, -470);
    ctx.lineTo(440, -440);
    ctx.lineTo(455, -440);
    ctx.lineTo(455, -456);
    ctx.stroke();
    ctx.strokeRect(404, -422, 14, 14);
  }
  ctx.restore();

  // 转盘下沿的环境遮蔽烘入台呢，关闭实时阴影时仍贴合桌面。
  ctx.save();
  ctx.shadowColor = 'rgba(2,17,14,0.92)';
  ctx.shadowBlur = 16;
  ctx.shadowOffsetY = 5;
  ctx.fillStyle = '#184530';
  ctx.beginPath();
  ctx.roundRect(412, 412, 200, 200, 10);
  ctx.fill();
  ctx.restore();
  ctx.strokeStyle = 'rgba(218,186,114,0.24)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(512, 512, 171, 0, Math.PI * 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** 护墙板顺纹竖拼，线脚的内侧留一条背光暗边。 */
function createWainscotTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d')!;
  const base = ctx.createLinearGradient(0, 0, 0, 256);
  base.addColorStop(0, '#43241a');
  base.addColorStop(0.25, '#683b24');
  base.addColorStop(0.85, '#592f1f');
  base.addColorStop(1, '#3c1d13');
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 256, 256);
  ctx.save();
  ctx.translate(256, 0);
  ctx.rotate(Math.PI / 2);
  drawGrain(ctx, 256, 256, 4);
  ctx.restore();
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(255,198,132,0.13)';
  ctx.strokeRect(19, 19, 218, 218);
  ctx.strokeStyle = 'rgba(24,8,4,0.42)';
  ctx.strokeRect(23, 23, 210, 210);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** 朱红圆垫沿截面展开，绿方垫沿四周压线。 */
function cushionFabric(round: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = round ? 256 : 512;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = round ? '#ad3729' : '#3b6a54';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = 'rgba(243,214,162,0.11)';
  for (let y = 0; y < c.height; y += 4) {
    for (let x = y % 8; x < c.width; x += 8) ctx.fillRect(x, y, 4, 1);
  }
  ctx.strokeStyle = round ? '#efb871' : '#a9af79';
  ctx.lineWidth = 3;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  if (round) {
    ctx.moveTo(0, 68);
    ctx.lineTo(512, 68);
  } else {
    ctx.roundRect(30, 30, 452, 452, 23);
  }
  ctx.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** 暖光宣纸竹影窗格纹理 */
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

  // 淡墨竹影。近处枝叶较深，远竹透过宣纸只留下浅影。
  for (const [x, lean, width] of [
    [84, 82, 7], [186, -72, 10], [316, 46, 6], [675, -30, 5], [744, 124, 11], [943, -104, 7],
  ]) {
    ctx.save();
    ctx.translate(x, 512);
    ctx.rotate(lean / 512);
    ctx.globalAlpha = width * 0.026;
    ctx.strokeStyle = ctx.fillStyle = '#453e23';
    for (let k = 0; k < 7; k++) {
      const y = -k * 86 - (x % 43);
      ctx.fillRect(-width / 2, y, width, 84);
      ctx.fillRect(-width * 0.78, y, width * 1.56, 4);
      if (k === 0) continue;
      ctx.save();
      ctx.translate(0, y);
      ctx.scale((k + width) % 2 ? -1 : 1, 1);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.quadraticCurveTo(35, -35, 96, -28);
      ctx.stroke();
      for (let i = 0; i < 6; i++) {
        ctx.save();
        ctx.translate(21 + i * 13, -14 - i * 3);
        ctx.rotate(Math.sin(i + k * 2) * 1.16);
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.quadraticCurveTo(26, -12, 54 + i * 2, 10);
        ctx.quadraticCurveTo(20, 5, 0, 0);
        ctx.fill();
        ctx.restore();
      }
      ctx.restore();
    }
    ctx.restore();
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

/** 升起的茶气由细到散，沿 S 形路径减淡。 */
function createSteamTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 96;
  const ctx = c.getContext('2d')!;
  for (let y = 12; y < 90; y += 2) {
    const t = (90 - y) / 78;
    const x = 48 + 10 * Math.sin(t * 6.5);
    const r = 5 + 11 * t;
    const vapor = ctx.createRadialGradient(x, y, 0, x, y, r);
    vapor.addColorStop(0, `rgba(255,247,233,${0.15 * Math.sin(t * Math.PI)})`);
    vapor.addColorStop(1, 'rgba(255,247,233,0)');
    ctx.fillStyle = vapor;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }
  return new THREE.CanvasTexture(c);
}

/** RoundedBoxGeometry 的六个面沿用 BoxGeometry 的 +X/-X/+Y/-Y/+Z/-Z 顺序。 */
function createDiceAtlas(geometry: RoundedBoxGeometry): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 384;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff8e9';
  ctx.fillRect(0, 0, c.width, c.height);
  const coords: Record<number, [number, number][]> = {
    1: [[48, 48]],
    2: [[27, 27], [69, 69]],
    3: [[24, 24], [48, 48], [72, 72]],
    4: [[26, 26], [70, 26], [26, 70], [70, 70]],
    5: [[26, 26], [70, 26], [48, 48], [26, 70], [70, 70]],
    6: [[27, 22], [69, 22], [27, 48], [69, 48], [27, 74], [69, 74]],
  };
  const uv = geometry.getAttribute('uv');
  const order = [1, 6, 2, 5, 3, 4];
  geometry.groups.forEach(({ start, count }, face) => {
    const value = order[face];
    const red = value === 1 || value === 4;
    const r = value === 1 ? 16 : 9.5;
    // 图集单元四周留 16px 空白，缩小时也不会串到相邻的点数。
    const x = (face % 3) * 128 + 16;
    const y = Math.floor(face / 3) * 128 + 16;
    for (const [px, py] of coords[value]) {
      const g = ctx.createLinearGradient(0, y + py - r, 0, y + py + r);
      g.addColorStop(0, red ? '#6f110d' : '#100f12');
      g.addColorStop(0.8, red ? '#e13323' : '#30282a');
      g.addColorStop(1, red ? '#ff7862' : '#695850');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x + px, y + py, r, 0, Math.PI * 2);
      ctx.fill();
    }
    for (let i = start; i < start + count; i++) {
      uv.setXY(i, (x + uv.getX(i) * 96) / c.width, 1 - (y + (1 - uv.getY(i)) * 96) / c.height);
    }
  });
  geometry.clearGroups();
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

  ctx.fillStyle = 'rgba(176, 52, 42, 0.72)';
  ctx.beginPath();
  ctx.arc(336, 151, 31, 0, Math.PI * 2);
  ctx.fill();

  // 四扇连景，群山远淡近浓，山脊下方以淡墨留出雾气。
  for (let layer = 0; layer < 5; layer++) {
    const base = 192 + layer * 59;
    const ink = ctx.createLinearGradient(0, base - 44, 0, base + 90);
    ink.addColorStop(0, `rgba(43,57,51,${0.2 + layer * 0.145})`);
    ink.addColorStop(1, 'rgba(105,112,98,0.1)');
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.moveTo(0, 512);
    for (let x = 0; x <= 512; x += 2) {
      const u = x + layer * 107;
      const ridge = 40 * Math.sin(u * 0.019) + 22 * Math.sin(u * 0.04)
        + 7 * Math.sin(u * 0.12) + 2 * Math.sin(u * 0.73) + Math.sin(u * 1.45);
      ctx.lineTo(x, base + ridge);
    }
    ctx.lineTo(512, 512);
    ctx.fill();
  }
  ctx.strokeStyle = 'rgba(54,52,41,0.7)';
  ctx.lineWidth = 2;
  for (const [x, y] of [[252, 142], [277, 136], [285, 115]]) {
    ctx.beginPath();
    ctx.moveTo(x - 8, y - 4);
    ctx.quadraticCurveTo(x - 3, y - 4, x, y);
    ctx.quadraticCurveTo(x + 3, y - 5, x + 9, y - 6);
    ctx.stroke();
  }
  ctx.fillStyle = '#a82c24';
  ctx.fillRect(36, 42, 22, 41);
  ctx.fillStyle = '#f2e6cf';
  ctx.font = 'bold 15px "Noto Serif SC", serif';
  ctx.textAlign = 'center';
  ctx.fillText('岳', 47, 59);
  ctx.fillText('麓', 47, 77);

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

  // 细内缘留出实体金属座的高光。
  ctx.strokeStyle = 'rgba(193,157,88,0.55)';
  ctx.lineWidth = 4;
  ctx.strokeRect(16, 16, 480, 480);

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

  // 从底面沿器物外壁向上取点，再沿内壁回转。为釉色或描边指定色值时按环插值。
  const lathe = (profile: [number, number, number?][], segments = 24) => {
    const path = profile.map(([r, y]) => new THREE.Vector2(r, y));
    const geo = trackGeo(new THREE.LatheGeometry(path, segments));
    if (profile.some(([, , tint]) => tint !== undefined)) {
      const colors = profile.map(([, , tint]) => new THREE.Color(tint ?? 0xffffff));
      const attr = new THREE.Float32BufferAttribute(new Float32Array(geo.attributes.position.count * 3), 3);
      for (let i = 0; i < attr.count; i++) {
        const color = colors[i % colors.length];
        attr.setXYZ(i, color.r, color.g, color.b);
      }
      geo.setAttribute('color', attr);
    }
    return geo;
  };

  // ==================== 茶馆木地板与围护建筑 ====================
  const { colorTex: woodTex, bumpTex: woodBump } = createWoodPlankTexture();
  woodTex.anisotropy = woodBump.anisotropy = Math.min(8, maxAnisotropy);
  const floorLight = createWindowLightMap();
  textures.push(woodTex, woodBump, floorLight);

  const floorMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: woodTex,
      lightMap: floorLight,
      lightMapIntensity: 5.4,
      bumpMap: woodBump,
      bumpScale: 0.006,
      roughness: 0.62,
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
  const beamGeo = trackGeo(new RoundedBoxGeometry(roomHalf * 2, 0.085, 0.14, 1, 0.012));
  const panelGeo = trackGeo(new RoundedBoxGeometry(0.934, 0.924, 0.042, 1, 0.018));
  const panelTex = createWainscotTexture();
  textures.push(panelTex);
  const panelMat = trackMat(new THREE.MeshStandardMaterial({ map: panelTex, roughness: 0.58 }));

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

    // 护墙板之间保留阴缝，下沿与踢脚线衔接。
    for (let i = 0; i < 10; i++) {
      const panel = new THREE.Mesh(panelGeo, panelMat);
      panel.position.set(i - 4.5, -wallH / 2 + 0.62, 0.109);
      wg.add(panel);
    }
    const baseboard = new THREE.Mesh(beamGeo, timberMat);
    baseboard.position.set(0, -wallH / 2 + 0.055, 0.088);
    wg.add(baseboard);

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

      const columns = isNorthCenter ? 8 : 4;
      const pitch = winW / columns;
      const uprightGeo = trackGeo(new THREE.BoxGeometry(0.042, winH, 0.052));
      const crossGeo = trackGeo(new THREE.BoxGeometry(winW, 0.044, 0.048));
      const detailGeo = trackGeo(new THREE.BoxGeometry(0.022, winH * 0.22, 0.03));
      for (let i = 0; i <= columns; i++) {
        const x = wx - winW / 2 + pitch * i;
        const mullion = new THREE.Mesh(uprightGeo, timberMat);
        mullion.position.set(x, winY, 0.085);
        wg.add(mullion);
        if (i === columns) break;
        for (const edge of [-1, 1]) {
          for (const fraction of [0.22, 0.78]) {
            const fret = new THREE.Mesh(detailGeo, timberMat);
            fret.position.set(x + pitch * fraction, winY + edge * winH * 0.39, 0.083);
            wg.add(fret);
          }
        }
      }
      for (const ly of [-0.28, 0, 0.28]) {
        const bar = new THREE.Mesh(crossGeo, timberMat);
        bar.position.set(wx, winY + winH * ly, 0.078);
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
    const frameGeo = trackGeo(new RoundedBoxGeometry(0.58, 2.16, 0.04, 1, 0.008));
    const hingeGeo = trackGeo(new THREE.CylinderGeometry(0.012, 0.012, 0.11, 8));
    for (let i = 0; i < 4; i++) {
      const panel = new THREE.Group();
      panel.position.set((i - 1.5) * 0.56, 1.08, 0);
      panel.rotation.y = (i % 2 ? 1 : -1) * 0.26;
      const frame = new THREE.Mesh(frameGeo, timberMat);
      const artGeo = trackGeo(new THREE.PlaneGeometry(0.504, 1.94));
      const uv = artGeo.attributes.uv;
      for (let j = 0; j < uv.count; j++) uv.setX(j, (uv.getX(j) + i) / 4);
      const art = new THREE.Mesh(artGeo, screenFaceMat);
      art.position.z = 0.021;
      panel.add(frame, art);
      if (i < 3) {
        for (const y of [-0.7, 0.7]) {
          const hinge = new THREE.Mesh(hingeGeo, brassMat);
          hinge.position.set(0.29, y, 0.022);
          panel.add(hinge);
        }
      }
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
  const jarGeo = lathe([
    [0, 0], [0.071, 0], [0.09, 0.012], [0.108, 0.062], [0.111, 0.15],
    [0.098, 0.19], [0.068, 0.217], [0.068, 0.233], [0.081, 0.235],
    [0.08, 0.247], [0.041, 0.258], [0.019, 0.27], [0, 0.274],
  ], 16);
  for (const [jx, jy, mat] of [
    [-0.36, 0.745, celadonMat],
    [0.32, 0.745, clayMat],
    [-0.24, 1.345, clayMat],
    [0.34, 1.345, celadonMat],
  ] as const) {
    const jar = new THREE.Mesh(jarGeo, mat);
    jar.scale.y = mat === celadonMat ? 1.21 : 0.92;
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

  const mahoganyTex = createMahoganyGrainTexture();
  mahoganyTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(mahoganyTex);

  const mahoganyMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: mahoganyTex,
      roughness: 0.4,
      metalness: 0.03,
      envMapIntensity: 0.36,
    }),
  );
  const mahoganyDarkMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xa47f6b,
      map: mahoganyTex,
      roughness: 0.54,
      metalness: 0.05,
      envMapIntensity: 0.24,
    }),
  );

  const plinth = new THREE.Mesh(lathe([
    [0, 0], [0.92, 0], [0.94, 0.014], [0.94, 0.04], [0.924, 0.052],
    [0.884, 0.057], [0.878, 0.072], [0.846, 0.089], [0.765, 0.112],
    [0.73, 0.123], [0.71, 0.136], [0, 0.136],
  ], 36), mahoganyDarkMat);
  const column = new THREE.Mesh(lathe([
    [0.59, 0.13], [0.574, 0.16], [0.523, 0.185], [0.49, 0.22], [0.452, 0.226],
    [0.44, 0.246], [0.389, 0.49], [0.38, 0.677], [0.429, 0.735], [0.622, 0.798], [0.65, 0.82],
  ], 24), mahoganyDarkMat);
  const underBox = new THREE.Mesh(trackGeo(new RoundedBoxGeometry(2.58, 0.21, 2.58, 2, 0.035)), mahoganyDarkMat);
  underBox.position.y = 0.91;
  underBox.castShadow = true;
  underBox.receiveShadow = true;
  const apron = new THREE.Mesh(trackGeo(new RoundedBoxGeometry(2.61, 0.038, 2.61, 1, 0.012)), mahoganyDarkMat);
  apron.position.y = 0.845;
  tableGroup.add(plinth, column, underBox, apron);

  // 保留原扶手高度及桌内净宽。圆角木条两端伸入铜套，拼接处没有重叠的可见平面。
  const rimY = tableTopY + 0.002;
  const railGeo = trackGeo(new RoundedBoxGeometry(2.3, 0.095, 0.24, 2, 0.026));
  const lipGeo = trackGeo(new RoundedBoxGeometry(2.28, 0.026, 0.03, 1, 0.009));
  const wireGeo = trackGeo(new THREE.CylinderGeometry(0.004, 0.004, 2.26, 6));
  wireGeo.rotateZ(Math.PI / 2);
  for (let i = 0; i < 4; i++) {
    const side = new THREE.Group();
    side.rotation.y = i * Math.PI / 2;
    const rail = new THREE.Mesh(railGeo, mahoganyMat);
    rail.position.set(0, rimY, 1.25);
    rail.castShadow = rail.receiveShadow = true;
    const lip = new THREE.Mesh(lipGeo, mahoganyDarkMat);
    lip.position.set(0, tableTopY + 0.011, 1.135);
    side.add(rail, lip);
    for (const z of [1.168, 1.332]) {
      const inlay = new THREE.Mesh(wireGeo, brassMat);
      inlay.position.set(0, rimY + 0.046, z);
      side.add(inlay);
    }
    tableGroup.add(side);
  }

  // 铜套包住接缝，内嵌黑檀色印面与朝向桌心的猫掌浮雕。
  const capGeo = trackGeo(new RoundedBoxGeometry(0.274, 0.108, 0.274, 2, 0.027));
  const sealGeo = trackGeo(new RoundedBoxGeometry(0.214, 0.035, 0.214, 2, 0.016));
  const sealRingGeo = trackGeo(new THREE.TorusGeometry(0.078, 0.0038, 5, 24));
  const padGeo = trackGeo(new THREE.SphereGeometry(1, 10, 6));
  for (let i = 0; i < 4; i++) {
    const corner = new THREE.Group();
    const angle = i * Math.PI / 2 + Math.PI / 4;
    corner.position.set(Math.sin(angle) * 1.76, rimY, Math.cos(angle) * 1.76);
    corner.rotation.y = angle;
    const cap = new THREE.Mesh(capGeo, brassMat);
    cap.rotation.y = Math.PI / 4;
    cap.castShadow = true;
    const seal = new THREE.Mesh(sealGeo, mahoganyDarkMat);
    seal.rotation.y = cap.rotation.y;
    seal.position.y = 0.041;
    const ring = new THREE.Mesh(sealRingGeo, brassMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.058;
    const palm = new THREE.Mesh(padGeo, brassMat);
    palm.scale.set(0.037, 0.008, 0.029);
    palm.position.set(0, 0.058, 0.023);
    corner.add(cap, seal, ring, palm);
    for (const j of [-1.5, -0.5, 0.5, 1.5]) {
      const toe = new THREE.Mesh(padGeo, brassMat);
      toe.scale.set(0.012, 0.007, 0.017);
      toe.position.set(j * 0.03, 0.058, Math.abs(j) > 1 ? -0.012 : -0.035);
      toe.rotation.y = -j * 0.35;
      corner.add(toe);
    }
    tableGroup.add(corner);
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
  // 单独的金属座和嵌入式屏幕，避免将文字贴图拉伸到倒角。
  const bezel = new THREE.Mesh(trackGeo(new RoundedBoxGeometry(0.45, 0.02, 0.45, 2, 0.009)), brassMat);
  bezel.position.y = tableTopY + 0.009;
  tableGroup.add(bezel);
  const dialPlate = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.426, 0.426)), dialMat);
  dialPlate.rotation.x = -Math.PI / 2;
  dialPlate.position.y = tableTopY + 0.02;
  dialPlate.updateMatrix();
  dialPlate.matrixAutoUpdate = false;
  root.add(dialPlate);

  // 两枚骰子复用一张图集和一个倒角网格，每颗仅一次绘制。
  const diceGeo = trackGeo(new RoundedBoxGeometry(0.05, 0.05, 0.05, 2, 0.0065));
  const diceAtlas = createDiceAtlas(diceGeo);
  textures.push(diceAtlas);
  const dieMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: diceAtlas,
      emissive: 0xffffff,
      emissiveMap: diceAtlas,
      emissiveIntensity: 0.16,
      roughness: 0.37,
      envMapIntensity: 0.36,
    }),
  );
  const d1 = new THREE.Mesh(diceGeo, dieMat);
  d1.position.set(-0.13, tableTopY + 0.046, -0.125);
  d1.rotation.y = 0.22;
  d1.castShadow = true;
  const d2 = new THREE.Mesh(diceGeo, dieMat);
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
  const stoolTopGeo = lathe([
    [0, -0.035], [0.35, -0.035], [0.38, -0.022], [0.39, -0.009],
    [0.39, 0.018], [0.378, 0.035], [0, 0.035],
  ]);
  const stoolLegGeo = lathe([
    [0.03, -0.31], [0.034, -0.303], [0.034, -0.28], [0.028, -0.267],
    [0.031, -0.21], [0.035, 0.135], [0.041, 0.143], [0.042, 0.163],
    [0.036, 0.177], [0.041, 0.25], [0.054, 0.289],
  ], 10);
  const footRailGeo = trackGeo(new THREE.TorusGeometry(0.23, 0.015, 6, 24));
  footRailGeo.rotateX(Math.PI / 2);
  const roundFabric = cushionFabric(true);
  const squareFabric = cushionFabric(false);
  textures.push(roundFabric, squareFabric);
  const cushionMat = trackMat(new THREE.MeshStandardMaterial({
    map: roundFabric, vertexColors: true, roughness: 0.9,
  }));
  const cushionGeo = lathe([
    [0, -0.022, 0x9e8982], [0.332, -0.022, 0xc8aaa5], [0.354, -0.012, 0xf5e3d9],
    [0.356, 0.002], [0.354, 0.007, 0xf6ccb9], [0.351, 0.011, 0xbe8d86],
    [0.345, 0.017], [0.334, 0.022], [0.32, 0.025], [0.225, 0.028, 0xc3a8a2],
    [0, 0.027, 0x9c746a],
  ], 32);

  for (const [sx, sz] of stoolSeats) {
    const stool = new THREE.Group();
    stool.position.set(sx, 0, sz);

    const top = new THREE.Mesh(stoolTopGeo, mahoganyDarkMat);
    top.position.y = 0.62;
    top.castShadow = true;
    const cushion = new THREE.Mesh(cushionGeo, cushionMat);
    cushion.position.y = 0.675;
    const footRail = new THREE.Mesh(footRailGeo, mahoganyDarkMat);
    footRail.position.y = 0.17;
    stool.add(top, cushion, footRail);
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
      const leg = new THREE.Mesh(stoolLegGeo, mahoganyDarkMat);
      leg.position.set(Math.cos(a) * 0.23, 0.31, Math.sin(a) * 0.23);
      stool.add(leg);
    }
    staticStage.add(stool);
  }

  // 4 张观战小方凳
  const specStoolTopGeo = trackGeo(new RoundedBoxGeometry(0.54, 0.058, 0.54, 1, 0.014));
  const specCushionGeo = trackGeo(new RoundedBoxGeometry(0.46, 0.042, 0.46, 2, 0.02));
  // 方垫仅上表面走明线。侧面使用织物中心区域的纹理。
  for (const { start, count, materialIndex } of specCushionGeo.groups) {
    if (materialIndex === 2) continue;
    const uv = specCushionGeo.attributes.uv;
    for (let i = start; i < start + count; i++) {
      uv.setXY(i, 0.12 + 0.76 * uv.getX(i), 0.45 + 0.1 * uv.getY(i));
    }
  }
  const specCushionMat = trackMat(new THREE.MeshStandardMaterial({ map: squareFabric, roughness: 0.88 }));
  const stretcherGeo = trackGeo(new THREE.BoxGeometry(0.38, 0.032, 0.024));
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
    for (let corner = 0; corner < 4; corner++) {
      const support = new THREE.Group();
      support.rotation.y = corner * Math.PI / 2;
      const leg = new THREE.Mesh(stoolLegGeo, mahoganyDarkMat);
      leg.position.set(0.19, 0.26, 0.19);
      leg.scale.set(0.85, 0.26 / 0.31, 0.85);
      const stretcher = new THREE.Mesh(stretcherGeo, mahoganyDarkMat);
      stretcher.position.set(0, 0.14, 0.19);
      support.add(leg, stretcher);
      spStool.add(support);
    }
    staticStage.add(spStool);
  }

  // ==================== 4 张对称精修边几、青瓷茶杯、紫砂茶壶与袅袅茶气 ====================
  const sideStandGeo = trackGeo(new RoundedBoxGeometry(0.44, 0.04, 0.44, 2, 0.015));
  const standLegGeo = lathe([
    [0, 0], [0.15, 0], [0.15, 0.022], [0.115, 0.044], [0.055, 0.087],
    [0.042, 0.86], [0.058, 0.94], [0.135, 1.01], [0, 1.01],
  ], 14);
  const standPositions: [number, number][] = [
    [1.76, 1.72], // 东/南角（本地玩家右后侧）
    [1.72, -1.24], // 右侧茶几
    [-1.72, -1.24], // 左侧远茶几
    [-1.76, 1.72], // 左前外侧茶几
  ];
  for (const [tx, tz] of standPositions) {
    const stand = new THREE.Mesh(sideStandGeo, mahoganyMat);
    stand.position.set(tx, tableTopY - 0.02, tz);
    stand.castShadow = true;
    stand.receiveShadow = true;
    staticStage.add(stand);

    const standLeg = new THREE.Mesh(standLegGeo, mahoganyDarkMat);
    standLeg.position.set(tx, 0, tz);
    staticStage.add(standLeg);
  }

  // 紫砂壶与茶盏在同一张边几上错开放置，避免壶身穿过杯托。
  const teapotGroup = new THREE.Group();
  teapotGroup.position.set(-1.76, tableTopY, -1.151);
  const potBody = new THREE.Mesh(lathe([
    [0, 0], [0.061, 0], [0.065, 0.009], [0.087, 0.022], [0.108, 0.047],
    [0.114, 0.071], [0.107, 0.096], [0.085, 0.118], [0.062, 0.129],
    [0.062, 0.139], [0, 0.139],
  ]), clayMat);
  const potLid = new THREE.Mesh(lathe([
    [0, 0.138], [0.069, 0.138], [0.066, 0.146], [0.045, 0.154],
    [0.012, 0.158], [0.011, 0.165], [0.021, 0.175], [0.017, 0.185], [0, 0.189],
  ], 18), clayMat);
  const potSpout = new THREE.Mesh(lathe([
    [0.032, 0], [0.028, 0.041], [0.017, 0.084], [0.019, 0.106],
    [0.012, 0.106], [0.01, 0.083], [0, 0.064],
  ], 12), clayMat);
  potSpout.position.set(0.089, 0.07, 0);
  potSpout.rotation.z = -0.81;
  const potHandle = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.05, 0.012, 8, 14, Math.PI)), clayMat);
  potHandle.position.set(-0.081, 0.075, 0);
  potHandle.rotation.z = Math.PI / 2;
  potHandle.scale.y = 1.5;
  teapotGroup.add(potBody, potLid, potSpout, potHandle);
  staticStage.add(teapotGroup);

  const porcelainMat = trackMat(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.26 }));
  const teaLiquidMat = trackMat(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.16 }));
  const saucerGeo = lathe([
    [0, 0, 0x568779], [0.062, 0, 0x83ab9a], [0.103, 0.015, 0xd0ece1],
    [0.109, 0.022, 0x679686], [0.106, 0.025, 0xf8edcf], [0.085, 0.017, 0xd1e4d9],
    [0.06, 0.014, 0x90b2a6], [0.038, 0.014, 0x425e57], [0, 0.014, 0x425e57],
  ]);
  // 青瓷盏的截面延伸至杯内，保留釉面薄口和琥珀茶汤上方的空腔。
  const cupGeo = lathe([
    [0, 0, 0x93a69a], [0.039, 0, 0x7e9b8c], [0.04, 0.009, 0xb7d1bc],
    [0.047, 0.016, 0x8bad9f], [0.057, 0.032, 0xb3d6cb], [0.066, 0.072, 0xd2eadf],
    [0.068, 0.084, 0x45776d], [0.069, 0.088, 0x45776d], [0.071, 0.094, 0xe1f2e9],
    [0.074, 0.104, 0xfff4d9], [0.07, 0.105, 0xfff7df], [0.066, 0.096, 0xc4ded1],
    [0.057, 0.048, 0x91afa3], [0, 0.03, 0x91afa3],
  ]);
  const teaGeo = lathe([
    [0.066, 0.09, 0x763914], [0.063, 0.087, 0xf0a047], [0.048, 0.087, 0xb3621f], [0, 0.087, 0x8f4816],
  ]);

  const cupPositions: [number, number, number][] = [
    [1.76, tableTopY, 1.72],
    [1.72, tableTopY, -1.24],
    [-1.65, tableTopY, -1.348],
    [-1.76, tableTopY, 1.72],
  ];

  const steamTex = createSteamTexture();
  textures.push(steamTex);
  const steamData = new Float32Array(cupPositions.length * 2 * 4);
  let steamIdx = 0;

  const teacups: THREE.Group[] = [];
  for (let i = 0; i < cupPositions.length; i++) {
    const [cx, cy, cz] = cupPositions[i];
    const saucer = new THREE.Mesh(saucerGeo, porcelainMat);
    saucer.position.set(cx, cy, cz);
    staticStage.add(saucer);

    // 以杯沿落桌一侧为翻倒支点，对齐茶泼动画绕 Z 轴的转动。
    const cupGroup = new THREE.Group();
    const pivotOffset = 0.061;
    cupGroup.position.set(cx - pivotOffset, cy + 0.014, cz);
    const cupMesh = new THREE.Mesh(cupGeo, porcelainMat);
    cupMesh.castShadow = true;
    const tea = new THREE.Mesh(teaGeo, teaLiquidMat);
    cupMesh.position.x = tea.position.x = pivotOffset;
    cupGroup.add(cupMesh, tea);
    root.add(cupGroup);
    teacups.push(cupGroup);

    // 记录每杯 2 缕热气的基底坐标与错峰相位，交由 TSL SpriteNodeMaterial 在 GPU 端一次合批绘制
    for (let s = 0; s < 2; s++) {
      const base = steamIdx * 4;
      steamData[base] = cx;
      steamData[base + 1] = cy + 0.13;
      steamData[base + 2] = cz;
      steamData[base + 3] = i * 1.6 + s * 3.5;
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
  steamMat.scaleNode = steamCycle.mul(0.09).add(0.16);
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

  // 透明的接触阴影单独合批，按场景中的实际位置放置。
  root.add(createTeahouseShadows(tableTopY, trackGeo, trackMat, textures, {
    seats: stoolSeats, stands: standPositions, cups: cupPositions, pot: teapotGroup.position,
  }));

  // ==================== 精简高效的老茶馆暖光系统（由 8 盏实时光源减至 4 盏静态光源，降半 PBR 片元光照开销） ====================
  const hemi = new THREE.HemisphereLight(0xe3edff, 0x704135, 0.46);
  root.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffe2b0, 1.62);
  keyLight.position.set(-3.2, 6.4, -5.6);
  keyLight.shadow.radius = 2.2;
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
  keyLight.shadow.normalBias = 0.009;
  root.add(keyLight);

  // 从东南侧给面部和牌面柔和补光。
  const rimLight = new THREE.DirectionalLight(0xfff2dc, 0.56);
  rimLight.position.set(4.1, 3.2, 4.8);
  root.add(rimLight);

  // 顶部静态暖色茶馆主吊灯点光（取代原先 4 盏随灯笼每帧移动的全屋 PointLight）
  const overheadWarmLight = new THREE.PointLight(0xffcc8a, 6.5, 7.5, 2);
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
      woodTex.anisotropy = woodBump.anisotropy = capped;
      bambooWinTex.anisotropy = capped;
      mahoganyTex.anisotropy = capped;
      feltTex.anisotropy = capped;
      centerDialTexture.anisotropy = capped;
    },
    markBundleNeedsUpdate() {
      staticBundle.needsUpdate = true;
    },
    dispose() {
      keyLight.shadow.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
    },
  };
}
