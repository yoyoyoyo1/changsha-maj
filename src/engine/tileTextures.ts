import * as THREE from 'three';
import type { TileBackStyle, TileCode } from '../shared/types';
import { tileRank, tileSuit } from '../shared/mahjongRules';

const CN_DIGITS = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];

const BACK_COLORS: Record<TileBackStyle, { main: string; rim: string; grain: string }> = {
  jade: { main: '#2c7657', rim: '#235e45', grain: '#378a67' },
  amber: { main: '#be842e', rim: '#996720', grain: '#d39a40' },
  azure: { main: '#2f5c8d', rim: '#24486f', grain: '#3d6ea3' },
};

/** 绘制带有节纹的竹节，八条复用同一轮廓旋转拼接。 */
function drawBambooStick(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
  angle = 0,
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.fillStyle = color;
  ctx.strokeStyle = '#1d2b1f';
  ctx.lineWidth = 2;

  // Segmented bamboo silhouette
  const r = w * 0.45;
  ctx.beginPath();
  ctx.roundRect(-w / 2, -h / 2, w, h, r);
  ctx.fill();
  ctx.stroke();

  // Bamboo middle node accent
  ctx.fillStyle = '#efe8d8';
  ctx.fillRect(-w * 0.28, -2.5, w * 0.56, 5);
  ctx.fillRect(-w * 0.18, -h * 0.34, w * 0.36, h * 0.22);
  ctx.fillRect(-w * 0.18, h * 0.12, w * 0.36, h * 0.22);
  ctx.restore();
}

/** 一条的雀鸟图案。 */
function drawBirdOneTiao(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
  ctx.save();
  ctx.translate(cx, cy);
  // Traditional stylized green/red sparrow on 1-Tiao
  ctx.fillStyle = '#1f6c43';
  ctx.beginPath();
  ctx.ellipse(0, 12, 34, 44, -0.15, 0, Math.PI * 2);
  ctx.fill();

  // Wing & tail plumes
  ctx.fillStyle = '#c2342a';
  ctx.beginPath();
  ctx.moveTo(-26, 42);
  ctx.lineTo(-42, 86);
  ctx.lineTo(-4, 62);
  ctx.lineTo(14, 92);
  ctx.lineTo(28, 42);
  ctx.closePath();
  ctx.fill();

  // Head
  ctx.fillStyle = '#1f6c43';
  ctx.beginPath();
  ctx.arc(-8, -44, 24, 0, Math.PI * 2);
  ctx.fill();

  // Crest & beak
  ctx.fillStyle = '#c2342a';
  ctx.beginPath();
  ctx.moveTo(-28, -46);
  ctx.lineTo(-50, -38);
  ctx.lineTo(-26, -30);
  ctx.closePath();
  ctx.fill();

  ctx.beginPath();
  ctx.arc(6, -64, 10, 0, Math.PI * 2);
  ctx.fill();

  // Eye
  ctx.fillStyle = '#f5efe2';
  ctx.beginPath();
  ctx.arc(-14, -48, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#181818';
  ctx.beginPath();
  ctx.arc(-15, -48, 3, 0, Math.PI * 2);
  ctx.fill();

  // Gold belly stripe
  ctx.strokeStyle = '#d4a648';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(6, 12, 22, -0.6, 1.4);
  ctx.stroke();
  ctx.restore();
}

/** 绘制筒子同心圆与一筒花心。 */
function drawTongCircle(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  color: string,
  big = false,
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(0, 0, r, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = '#f3ede0';
  ctx.lineWidth = big ? 5 : 3.2;
  ctx.beginPath();
  ctx.arc(0, 0, r * 0.68, 0, Math.PI * 2);
  ctx.stroke();

  if (big) {
    // Decorative flower petals inside 1-Tong
    ctx.fillStyle = '#c2342a';
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.42, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f3ede0';
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(Math.cos(a) * r * 0.54, Math.sin(a) * r * 0.54, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = '#e5bc5b';
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.18, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.fillStyle = '#f3ede0';
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.25, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

const faces = new Map<TileCode, HTMLCanvasElement>();

/** 牌面和放大提示共用高清图，采用两倍像素密度并给左上角留出读数区。 */
export function renderTileFaceCanvas(code: TileCode): HTMLCanvasElement {
  const cached = faces.get(code);
  if (cached) return cached;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 672;
  const ctx = canvas.getContext('2d')!;

  ctx.scale(2, 2);
  // Matte warm bone-ivory base (non-glaring, easy on the eyes under warm teahouse lights)
  ctx.fillStyle = '#e5decb';
  ctx.fillRect(0, 0, 256, 336);

  // Subtle carved border frame
  ctx.strokeStyle = '#cfc1a6';
  ctx.lineWidth = 6;
  ctx.strokeRect(10, 10, 236, 316);

  const suit = tileSuit(code);
  const rank = tileRank(code);

  // Small crisp corner index for instant legibility even at steep camera angles
  ctx.fillStyle = suit === 'wan' ? '#a62620' : suit === 'tiao' ? '#1c693e' : '#1f497d';
  ctx.font = 'bold 26px "Noto Sans SC", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(String(rank), 22, 18);

  if (suit === 'wan') {
    // Top Chinese numeral (deep navy/charcoal ink)
    ctx.fillStyle = '#1e2736';
    ctx.font = '900 108px "Noto Serif SC", "Songti SC", serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(CN_DIGITS[rank - 1], 128, 108);

    // Bottom 万 character (rich vermilion red)
    ctx.fillStyle = '#b92620';
    ctx.font = '900 118px "Noto Serif SC", "Songti SC", serif';
    ctx.fillText('萬', 128, 236);
  } else if (suit === 'tiao') {
    const green = '#1c6d42';
    const red = '#bd2a22';
    const blue = '#1e487a';
    if (rank === 1) {
      drawBirdOneTiao(ctx, 128, 174);
    } else if (rank === 2) {
      drawBambooStick(ctx, 128, 108, 28, 100, green);
      drawBambooStick(ctx, 128, 230, 28, 100, blue);
    } else if (rank === 3) {
      drawBambooStick(ctx, 128, 100, 26, 94, blue);
      drawBambooStick(ctx, 84, 224, 26, 94, green);
      drawBambooStick(ctx, 172, 224, 26, 94, green);
    } else if (rank === 4) {
      drawBambooStick(ctx, 84, 108, 26, 94, blue);
      drawBambooStick(ctx, 172, 108, 26, 94, green);
      drawBambooStick(ctx, 84, 228, 26, 94, green);
      drawBambooStick(ctx, 172, 228, 26, 94, blue);
    } else if (rank === 5) {
      drawBambooStick(ctx, 72, 104, 24, 90, green);
      drawBambooStick(ctx, 184, 104, 24, 90, blue);
      drawBambooStick(ctx, 128, 168, 24, 92, red);
      drawBambooStick(ctx, 72, 232, 24, 90, blue);
      drawBambooStick(ctx, 184, 232, 24, 90, green);
    } else if (rank === 6) {
      for (const x of [72, 128, 184]) {
        drawBambooStick(ctx, x, 106, 22, 92, green);
        drawBambooStick(ctx, x, 228, 22, 92, green);
      }
    } else if (rank === 7) {
      drawBambooStick(ctx, 128, 76, 22, 72, red);
      for (const x of [72, 128, 184]) {
        drawBambooStick(ctx, x, 166, 22, 74, green);
        drawBambooStick(ctx, x, 256, 22, 74, blue);
      }
    } else if (rank === 8) {
      // 上 M 下 W，端点相连，中央留缝。八根竹节全部为翠绿。
      for (const side of [-1, 1]) {
        for (let i = 0; i < 4; i++) {
          const x = 128 + (i - 1.5) * 36;
          const angle = side * (i % 2 === 0 ? -1 : 1) * Math.atan2(36, 92);
          drawBambooStick(ctx, x, 172 + side * 64, 21, 113, green, angle);
        }
      }
    } else {
      for (const x of [72, 128, 184]) {
        drawBambooStick(ctx, x, 80, 22, 68, red);
        drawBambooStick(ctx, x, 168, 22, 68, blue);
        drawBambooStick(ctx, x, 256, 22, 68, green);
      }
    }
  } else {
    // Tong (Circles)
    const green = '#1d6c42';
    const red = '#bd2a22';
    const blue = '#1f497d';
    if (rank === 1) {
      drawTongCircle(ctx, 128, 174, 72, green, true);
    } else if (rank === 2) {
      drawTongCircle(ctx, 128, 108, 42, green);
      drawTongCircle(ctx, 128, 234, 42, blue);
    } else if (rank === 3) {
      drawTongCircle(ctx, 74, 88, 34, blue);
      drawTongCircle(ctx, 128, 170, 34, red);
      drawTongCircle(ctx, 182, 252, 34, green);
    } else if (rank === 4) {
      drawTongCircle(ctx, 82, 108, 36, blue);
      drawTongCircle(ctx, 174, 108, 36, green);
      drawTongCircle(ctx, 82, 232, 36, green);
      drawTongCircle(ctx, 174, 232, 36, blue);
    } else if (rank === 5) {
      drawTongCircle(ctx, 74, 94, 32, blue);
      drawTongCircle(ctx, 182, 94, 32, green);
      drawTongCircle(ctx, 128, 170, 32, red);
      drawTongCircle(ctx, 74, 246, 32, green);
      drawTongCircle(ctx, 182, 246, 32, blue);
    } else if (rank === 6) {
      drawTongCircle(ctx, 82, 92, 31, green);
      drawTongCircle(ctx, 174, 92, 31, green);
      drawTongCircle(ctx, 82, 186, 31, red);
      drawTongCircle(ctx, 174, 186, 31, red);
      drawTongCircle(ctx, 82, 256, 31, red);
      drawTongCircle(ctx, 174, 256, 31, red);
    } else if (rank === 7) {
      drawTongCircle(ctx, 68, 76, 26, green);
      drawTongCircle(ctx, 128, 94, 26, green);
      drawTongCircle(ctx, 188, 112, 26, green);
      drawTongCircle(ctx, 82, 186, 28, red);
      drawTongCircle(ctx, 174, 186, 28, red);
      drawTongCircle(ctx, 82, 254, 28, red);
      drawTongCircle(ctx, 174, 254, 28, red);
    } else if (rank === 8) {
      for (const y of [76, 138, 200, 262]) {
        drawTongCircle(ctx, 82, y, 27, blue);
        drawTongCircle(ctx, 174, y, 27, blue);
      }
    } else {
      for (const x of [72, 128, 184]) {
        drawTongCircle(ctx, x, 88, 25, green);
        drawTongCircle(ctx, x, 170, 25, red);
        drawTongCircle(ctx, x, 252, 25, blue);
      }
    }
  }

  faces.set(code, canvas);
  return canvas;
}

/** 牌背纹样。 */
function renderTileBackCanvas(style: TileBackStyle): HTMLCanvasElement {
  const c = BACK_COLORS[style];
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 168;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = c.main;
  ctx.fillRect(0, 0, 128, 168);

  // Fine matte resin micro-grain (subtle, non-shiny)
  ctx.strokeStyle = c.rim;
  ctx.lineWidth = 5;
  ctx.strokeRect(8, 8, 112, 152);

  ctx.strokeStyle = c.grain;
  ctx.lineWidth = 2;
  ctx.strokeRect(18, 18, 92, 132);
  return canvas;
}

export class TileResourcePool {
  readonly tileW = 0.132;
  readonly tileH = 0.178;
  readonly tileD = 0.088;

  readonly bodyGeometry: THREE.BufferGeometry;
  readonly backCapGeometry: THREE.BufferGeometry;
  readonly facePlateGeometry: THREE.PlaneGeometry;

  readonly bodyMaterial: THREE.MeshStandardMaterial;
  readonly faceMaterials: THREE.MeshStandardMaterial[] = [];
  readonly backMaterials: Record<TileBackStyle, THREE.MeshStandardMaterial>;
  private textures: THREE.Texture[] = [];

  constructor(maxAnisotropy: number) {
    // 1. Bevelled extruded tile body (strictly matte bone-ivory, high roughness, low envMapIntensity)
    const w = this.tileW;
    const h = this.tileH;
    const r = 0.014;
    const shape = new THREE.Shape();
    shape.moveTo(-w / 2 + r, -h / 2);
    shape.lineTo(w / 2 - r, -h / 2);
    shape.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + r);
    shape.lineTo(w / 2, h / 2 - r);
    shape.quadraticCurveTo(w / 2, h / 2, w / 2 - r, h / 2);
    shape.lineTo(-w / 2 + r, h / 2);
    shape.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - r);
    shape.lineTo(-w / 2, -h / 2 + r);
    shape.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + r, -h / 2);

    const bodyGeo = new THREE.ExtrudeGeometry(shape, {
      depth: this.tileD * 0.68,
      bevelEnabled: true,
      bevelThickness: 0.008,
      bevelSize: 0.007,
      bevelSegments: 2,
      curveSegments: 4,
    });
    bodyGeo.translate(0, 0, -this.tileD * 0.22);
    this.bodyGeometry = bodyGeo;

    // 2. Bevelled back cap in Jade/Amber/Azure
    const backGeo = new THREE.ExtrudeGeometry(shape, {
      depth: this.tileD * 0.3,
      bevelEnabled: true,
      bevelThickness: 0.007,
      bevelSize: 0.006,
      bevelSegments: 2,
      curveSegments: 4,
    });
    backGeo.translate(0, 0, -this.tileD * 0.52);
    this.backCapGeometry = backGeo;

    // 3. Recessed carved face plate on +Z
    this.facePlateGeometry = new THREE.PlaneGeometry(w * 0.92, h * 0.92);

    // STRICT ANTI-GLARE MATTE MATERIALS: roughness >= 0.88, metalness = 0, envMapIntensity <= 0.10
    this.bodyMaterial = new THREE.MeshStandardMaterial({
      color: 0xe3dac6,
      roughness: 0.92,
      metalness: 0.0,
      envMapIntensity: 0.09,
    });

    const createBackMat = (style: TileBackStyle) => {
      const tex = new THREE.CanvasTexture(renderTileBackCanvas(style));
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(8, maxAnisotropy);
      this.textures.push(tex);
      return new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: tex,
        roughness: 0.88,
        metalness: 0.0,
        envMapIntensity: 0.12,
      });
    };

    this.backMaterials = {
      jade: createBackMat('jade'),
      amber: createBackMat('amber'),
      azure: createBackMat('azure'),
    };

    for (let code = 0; code < 27; code++) {
      const tex = new THREE.CanvasTexture(renderTileFaceCanvas(code));
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = Math.min(8, maxAnisotropy);
      this.textures.push(tex);
      this.faceMaterials.push(
        new THREE.MeshStandardMaterial({
          color: 0xffffff,
          map: tex,
          roughness: 0.94, // Ultra-matte engraved surface — zero blinding glare!
          metalness: 0.0,
          envMapIntensity: 0.07,
          polygonOffset: true,
          polygonOffsetFactor: -1,
          polygonOffsetUnits: -1,
        }),
      );
    }
  }

  createTileMesh(code: TileCode | null, backStyle: TileBackStyle): THREE.Group {
    const group = new THREE.Group();
    const body = new THREE.Mesh(this.bodyGeometry, this.bodyMaterial);
    const back = new THREE.Mesh(this.backCapGeometry, this.backMaterials[backStyle]);
    back.name = 'tile_back';
    group.add(body, back);

    if (code !== null && code >= 0 && code < 27) {
      const face = new THREE.Mesh(this.facePlateGeometry, this.faceMaterials[code]);
      face.position.z = this.tileD * 0.46 + 0.0095;
      face.name = 'tile_face';
      group.add(face);
    }
    return group;
  }

  dispose(): void {
    this.bodyGeometry.dispose();
    this.backCapGeometry.dispose();
    this.facePlateGeometry.dispose();
    this.bodyMaterial.dispose();
    this.faceMaterials.forEach((m) => m.dispose());
    Object.values(this.backMaterials).forEach((m) => m.dispose());
    this.textures.forEach((t) => t.dispose());
  }
}
