import * as THREE from 'three/webgpu';
import { color, instancedDynamicBufferAttribute, mix, texture, uv } from 'three/tsl';
import type { TileBackStyle, TileCode } from '../shared/types';
import { tileRank, tileSuit } from '../shared/mahjongRules';

const CN_DIGITS = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];

/** 麻将牌高清源分辨率（4x 逻辑坐标 256×336 -> 1024×1344），2D 与 3D 全局共用同一缓存。 */
export const TILE_FACE_WIDTH = 1024;
export const TILE_FACE_HEIGHT = 1344;
const LOGICAL_W = 256;
const LOGICAL_H = 336;
const PIXEL_SCALE = TILE_FACE_WIDTH / LOGICAL_W;

const INK_WAN_NUM = '#161b24';
const INK_RED = '#bf1f1a';
const INK_GREEN = '#11683a';
const INK_BLUE = '#16457e';
const INK_GOLD = '#c9932e';
const INK_OUTLINE = '#102418';

const BACK_COLORS: Record<
  TileBackStyle,
  { main: string; deep: string; rim: string; inner: string; highlight: string }
> = {
  jade: {
    main: '#247353',
    deep: '#19543c',
    rim: '#164532',
    inner: '#34916b',
    highlight: 'rgba(204, 245, 224, 0.24)',
  },
  amber: {
    main: '#b87d28',
    deep: '#8e5d19',
    rim: '#734912',
    inner: '#d3983f',
    highlight: 'rgba(255, 236, 194, 0.24)',
  },
  azure: {
    main: '#28578a',
    deep: '#1d4169',
    rim: '#163352',
    inner: '#3c71aa',
    highlight: 'rgba(202, 228, 255, 0.24)',
  },
};

/** 绘制传统雕刻竹节（粗轮廓 + 双节高光），支持旋转拼接用于八条 M/W 结构。 */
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

  // 轻微雕刻下沉影，增强实体立体感
  ctx.fillStyle = 'rgba(40, 28, 16, 0.14)';
  ctx.beginPath();
  ctx.roundRect(-w / 2 + 1.5, -h / 2 + 2, w, h, w * 0.44);
  ctx.fill();

  // 竹节主体：上下两端微微收束呈真实竹段造型
  const halfW = w / 2;
  const halfH = h / 2;
  const waist = halfW * 0.78;
  ctx.fillStyle = color;
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2.4;

  ctx.beginPath();
  ctx.moveTo(-halfW * 0.85, -halfH);
  ctx.quadraticCurveTo(0, -halfH - 2, halfW * 0.85, -halfH);
  ctx.quadraticCurveTo(halfW, -halfH * 0.45, waist, 0);
  ctx.quadraticCurveTo(halfW, halfH * 0.45, halfW * 0.85, halfH);
  ctx.quadraticCurveTo(0, halfH + 2, -halfW * 0.85, halfH);
  ctx.quadraticCurveTo(-halfW, halfH * 0.45, -waist, 0);
  ctx.quadraticCurveTo(-halfW, -halfH * 0.45, -halfW * 0.85, -halfH);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // 中央竹节横环与上下内槽高光
  ctx.fillStyle = '#f6f1e4';
  ctx.beginPath();
  ctx.roundRect(-waist * 0.82, -3.2, waist * 1.64, 6.4, 2.5);
  ctx.fill();

  // 上下两段竖向雕刻凹槽
  ctx.fillStyle = 'rgba(248, 243, 230, 0.88)';
  ctx.beginPath();
  ctx.roundRect(-w * 0.17, -halfH * 0.76, w * 0.34, halfH * 0.56, w * 0.14);
  ctx.roundRect(-w * 0.17, halfH * 0.2, w * 0.34, halfH * 0.56, w * 0.14);
  ctx.fill();

  // 中心细筋线增强层次
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(0, -halfH * 0.68);
  ctx.lineTo(0, -halfH * 0.26);
  ctx.moveTo(0, halfH * 0.26);
  ctx.lineTo(0, halfH * 0.68);
  ctx.stroke();

  ctx.restore();
}

/** 一条（幺鸡）：传统绿羽红冠蓝尾雀鸟，轮廓分明、缩小时一眼辨识。 */
function drawBirdOneTiao(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
  ctx.save();
  ctx.translate(cx, cy);

  // 底部装饰竹叶枝条
  ctx.strokeStyle = INK_GREEN;
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(-64, 86);
  ctx.quadraticCurveTo(0, 72, 68, 92);
  ctx.stroke();

  // 展翅尾羽（红、蓝、绿三层传统配色）
  ctx.fillStyle = INK_RED;
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.moveTo(-18, 28);
  ctx.lineTo(-68, 84);
  ctx.lineTo(-24, 66);
  ctx.lineTo(-10, 108);
  ctx.lineTo(14, 68);
  ctx.lineTo(54, 96);
  ctx.lineTo(36, 30);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // 钴蓝羽尾点缀
  ctx.fillStyle = INK_BLUE;
  ctx.beginPath();
  ctx.moveTo(-8, 44);
  ctx.lineTo(-34, 88);
  ctx.lineTo(0, 74);
  ctx.lineTo(28, 86);
  ctx.lineTo(18, 44);
  ctx.closePath();
  ctx.fill();

  // 翡翠绿饱满鸟身
  ctx.fillStyle = INK_GREEN;
  ctx.beginPath();
  ctx.ellipse(2, 8, 46, 54, -0.14, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // 侧翼层叠羽毛纹（米白 + 鎏金）
  ctx.fillStyle = '#f6f0e2';
  ctx.beginPath();
  ctx.ellipse(14, 14, 24, 34, 0.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = INK_GREEN;
  ctx.lineWidth = 3;
  ctx.stroke();

  // 羽纹弧线
  ctx.strokeStyle = INK_GOLD;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(10, 8, 17, -0.5, 1.5);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(16, 22, 14, -0.4, 1.4);
  ctx.stroke();

  // 翠绿颈部与头部
  ctx.fillStyle = INK_GREEN;
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.arc(-8, -58, 30, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // 传统朱红鸟冠（三瓣冠羽）
  ctx.fillStyle = INK_RED;
  ctx.beginPath();
  ctx.arc(-4, -90, 11, 0, Math.PI * 2);
  ctx.arc(12, -84, 10, 0, Math.PI * 2);
  ctx.arc(22, -72, 8.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // 锐利朱红鸟喙
  ctx.fillStyle = INK_RED;
  ctx.beginPath();
  ctx.moveTo(-34, -64);
  ctx.lineTo(-68, -52);
  ctx.lineTo(-32, -44);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // 醒目眼白与墨瞳
  ctx.fillStyle = '#fbf7ec';
  ctx.beginPath();
  ctx.arc(-16, -62, 9, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = INK_OUTLINE;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = '#12151a';
  ctx.beginPath();
  ctx.arc(-18, -62, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(-19.5, -63.5, 1.8, 0, Math.PI * 2);
  ctx.fill();

  // 腹部赤红胸羽点缀
  ctx.fillStyle = INK_RED;
  ctx.beginPath();
  ctx.ellipse(-20, 6, 13, 24, 0.15, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

/** 传统雕刻筒子圆饼：外环深边 + 内圈花瓣齿纹 + 同心圆心。 */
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

  // 轻微雕刻底影
  ctx.fillStyle = 'rgba(40, 26, 14, 0.14)';
  ctx.beginPath();
  ctx.arc(1.5, 2, r, 0, Math.PI * 2);
  ctx.fill();

  // 外缘主色圆饼
  ctx.fillStyle = color;
  ctx.strokeStyle = '#122130';
  ctx.lineWidth = big ? 3.2 : 2.2;
  ctx.beginPath();
  ctx.arc(0, 0, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // 象牙白内刻环
  ctx.strokeStyle = '#f7f2e5';
  ctx.lineWidth = big ? 6 : Math.max(3.4, r * 0.125);
  ctx.beginPath();
  ctx.arc(0, 0, r * 0.72, 0, Math.PI * 2);
  ctx.stroke();

  if (big) {
    // 一筒繁花大饼：外圈 12 朵米白祥云珠 + 朱红花心 + 鎏金蕊
    ctx.fillStyle = '#f7f2e5';
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(Math.cos(a) * r * 0.85, Math.sin(a) * r * 0.85, 5.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = INK_RED;
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.56, 0, Math.PI * 2);
    ctx.fill();

    // 8 瓣雕刻花瓣
    ctx.fillStyle = '#f7f2e5';
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      ctx.save();
      ctx.rotate(a);
      ctx.beginPath();
      ctx.ellipse(r * 0.36, 0, r * 0.14, r * 0.085, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    ctx.fillStyle = INK_BLUE;
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.25, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#f0c458';
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.13, 0, Math.PI * 2);
    ctx.fill();
  } else {
    // 普通筒子：6 瓣细密刻花 + 清晰内圈 + 象牙圆心
    const petals = 6;
    ctx.fillStyle = '#f7f2e5';
    for (let i = 0; i < petals; i++) {
      const a = (i / petals) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(Math.cos(a) * r * 0.48, Math.sin(a) * r * 0.48, Math.max(2.6, r * 0.115), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.34, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f7f2e5';
    ctx.beginPath();
    ctx.arc(0, 0, r * 0.2, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

const faceCanvasCache = new Map<TileCode, HTMLCanvasElement>();
const faceDataUrlCache = new Map<TileCode, string>();
const backCanvasCache = new Map<TileBackStyle, HTMLCanvasElement>();
const backDataUrlCache = new Map<TileBackStyle, string>();

/**
 * 渲染全部 27 种高清麻将牌面（1024×1344），核心图案占有效区域 78%~85%，
 * 2D 公共麻将组件与 3D WebGL 牌面严格共用此缓存。
 */
export function renderTileFaceCanvas(code: TileCode): HTMLCanvasElement {
  const safeCode = Math.max(0, Math.min(26, Math.floor(code)));
  const cached = faceCanvasCache.get(safeCode);
  if (cached) return cached;

  const canvas = document.createElement('canvas');
  canvas.width = TILE_FACE_WIDTH;
  canvas.height = TILE_FACE_HEIGHT;
  const ctx = canvas.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.scale(PIXEL_SCALE, PIXEL_SCALE);

  // 1. 干净柔和的暖象牙白牌底（微径向高光，拒绝灰暗与刺眼纯白）
  const bgGrad = ctx.createRadialGradient(128, 152, 24, 128, 168, 224);
  bgGrad.addColorStop(0, '#faf6ec');
  bgGrad.addColorStop(0.76, '#f4eee0');
  bgGrad.addColorStop(1, '#e8dfc9');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);

  // 2. 细腻内凹雕刻框线（仅留 7px 外边，把最大面积留给核心牌面图案）
  ctx.strokeStyle = 'rgba(186, 168, 136, 0.55)';
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.roundRect(7, 7, LOGICAL_W - 14, LOGICAL_H - 14, 12);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(255, 253, 247, 0.75)';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.roundRect(10.5, 10.5, LOGICAL_W - 21, LOGICAL_H - 21, 9);
  ctx.stroke();

  const suit = tileSuit(safeCode);
  const rank = tileRank(safeCode);

  // 3. 加大加粗的左上角数字角标（收窄白描边至 3px，确保 WebGL 缩小采样后依然锐利饱满）
  const indexColor = suit === 'wan' ? INK_RED : suit === 'tiao' ? INK_GREEN : INK_BLUE;
  ctx.save();
  ctx.font = '900 36px "Noto Sans SC", "Microsoft YaHei", "PingFang SC", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.lineWidth = 3;
  ctx.strokeStyle = 'rgba(250, 246, 236, 0.94)';
  ctx.lineJoin = 'round';
  ctx.strokeText(String(rank), 14, 10);
  ctx.fillStyle = indexColor;
  ctx.fillText(String(rank), 14, 10);
  ctx.restore();

  // 4. 27 种核心牌面图案绘制（居中放大、线条饱满）
  if (suit === 'wan') {
    const numChar = CN_DIGITS[rank - 1];
    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';

    // 上部黑色中文数字（对一/二/三等横画较细的字形适当加粗描边，确保 28×37px 小牌亦笔锋饱满）
    ctx.font = '900 118px "Noto Serif SC", "Songti SC", "SimSun", "STSong", "Microsoft YaHei", serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.fillText(numChar, 130, 112);
    ctx.strokeStyle = INK_WAN_NUM;
    ctx.lineWidth = rank === 1 ? 12 : rank === 2 ? 11 : rank === 3 ? 9.5 : 5;
    ctx.strokeText(numChar, 128, 109);
    ctx.fillStyle = INK_WAN_NUM;
    ctx.fillText(numChar, 128, 109);

    // 下部传统朱红「萬」字
    ctx.font = '900 130px "Noto Serif SC", "Songti SC", "SimSun", "STSong", "Microsoft YaHei", serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.fillText('萬', 130, 244);
    ctx.strokeStyle = '#921612';
    ctx.lineWidth = 4.2;
    ctx.strokeText('萬', 128, 241);
    ctx.fillStyle = INK_RED;
    ctx.fillText('萬', 128, 241);
    ctx.restore();
  } else if (suit === 'tiao') {
    if (rank === 1) {
      drawBirdOneTiao(ctx, 132, 178);
    } else if (rank === 2) {
      drawBambooStick(ctx, 128, 104, 34, 116, INK_GREEN);
      drawBambooStick(ctx, 128, 236, 34, 116, INK_BLUE);
    } else if (rank === 3) {
      drawBambooStick(ctx, 128, 98, 32, 108, INK_BLUE);
      drawBambooStick(ctx, 76, 232, 32, 108, INK_GREEN);
      drawBambooStick(ctx, 180, 232, 32, 108, INK_GREEN);
    } else if (rank === 4) {
      drawBambooStick(ctx, 78, 104, 31, 108, INK_BLUE);
      drawBambooStick(ctx, 178, 104, 31, 108, INK_GREEN);
      drawBambooStick(ctx, 78, 234, 31, 108, INK_GREEN);
      drawBambooStick(ctx, 178, 234, 31, 108, INK_BLUE);
    } else if (rank === 5) {
      drawBambooStick(ctx, 64, 102, 28, 102, INK_GREEN);
      drawBambooStick(ctx, 192, 102, 28, 102, INK_BLUE);
      drawBambooStick(ctx, 128, 170, 30, 108, INK_RED);
      drawBambooStick(ctx, 64, 238, 28, 102, INK_BLUE);
      drawBambooStick(ctx, 192, 238, 28, 102, INK_GREEN);
    } else if (rank === 6) {
      // 六条：严格上下两排、每排三根翠绿竖直竹节，排间清晰留缝
      for (const x of [62, 128, 194]) {
        drawBambooStick(ctx, x, 102, 28, 106, INK_GREEN);
        drawBambooStick(ctx, x, 236, 28, 106, INK_GREEN);
      }
    } else if (rank === 7) {
      // 七条：顶部居中单根朱红竹节 + 中排三根翠绿 + 底排三根钴蓝
      drawBambooStick(ctx, 128, 68, 27, 82, INK_RED);
      for (const x of [62, 128, 194]) {
        drawBambooStick(ctx, x, 166, 26, 84, INK_GREEN);
        drawBambooStick(ctx, x, 264, 26, 84, INK_BLUE);
      }
    } else if (rank === 8) {
      // 八条：八根翠绿竹节构成对称上 M 下 W 折线结构，端头洁净相接、零轮廓叠压
      const spanX = 44;
      const stickH = 95;
      const tilt = Math.atan2(spanX, 94);
      for (const side of [-1, 1]) {
        const baseY = 172 + side * 62;
        for (let i = 0; i < 4; i++) {
          const x = 128 + (i - 1.5) * spanX;
          const angle = side * (i % 2 === 0 ? -1 : 1) * tilt;
          drawBambooStick(ctx, x, baseY, 22, stickH, INK_GREEN, angle);
        }
      }
    } else {
      // 九条：三排三列红/蓝/绿分色，与六条/七条/八条清晰区隔
      for (const x of [62, 128, 194]) {
        drawBambooStick(ctx, x, 72, 26, 78, INK_RED);
        drawBambooStick(ctx, x, 170, 26, 78, INK_BLUE);
        drawBambooStick(ctx, x, 268, 26, 78, INK_GREEN);
      }
    }
  } else {
    // 筒子 (18..26)
    if (rank === 1) {
      drawTongCircle(ctx, 128, 176, 84, INK_GREEN, true);
    } else if (rank === 2) {
      drawTongCircle(ctx, 128, 106, 50, INK_GREEN);
      drawTongCircle(ctx, 128, 238, 50, INK_BLUE);
    } else if (rank === 3) {
      drawTongCircle(ctx, 72, 86, 40, INK_BLUE);
      drawTongCircle(ctx, 128, 172, 40, INK_RED);
      drawTongCircle(ctx, 184, 258, 40, INK_GREEN);
    } else if (rank === 4) {
      drawTongCircle(ctx, 76, 106, 42, INK_BLUE);
      drawTongCircle(ctx, 180, 106, 42, INK_GREEN);
      drawTongCircle(ctx, 76, 236, 42, INK_GREEN);
      drawTongCircle(ctx, 180, 236, 42, INK_BLUE);
    } else if (rank === 5) {
      drawTongCircle(ctx, 68, 90, 36, INK_BLUE);
      drawTongCircle(ctx, 188, 90, 36, INK_GREEN);
      drawTongCircle(ctx, 128, 172, 36, INK_RED);
      drawTongCircle(ctx, 68, 254, 36, INK_GREEN);
      drawTongCircle(ctx, 188, 254, 36, INK_BLUE);
    } else if (rank === 6) {
      // 六筒：上排两枚翠绿，下排四枚朱红（2×2 紧凑分组）
      drawTongCircle(ctx, 78, 86, 35, INK_GREEN);
      drawTongCircle(ctx, 178, 86, 35, INK_GREEN);
      drawTongCircle(ctx, 78, 192, 35, INK_RED);
      drawTongCircle(ctx, 178, 192, 35, INK_RED);
      drawTongCircle(ctx, 78, 270, 35, INK_RED);
      drawTongCircle(ctx, 178, 270, 35, INK_RED);
    } else if (rank === 7) {
      // 七筒：上部三枚翠绿斜排向右下微让，与左上角标 7 保持充裕呼吸间距 + 下部四枚朱红（2×2）
      drawTongCircle(ctx, 71, 78, 28.5, INK_GREEN);
      drawTongCircle(ctx, 132, 98, 28.5, INK_GREEN);
      drawTongCircle(ctx, 194, 118, 28.5, INK_GREEN);
      drawTongCircle(ctx, 78, 196, 32.5, INK_RED);
      drawTongCircle(ctx, 178, 196, 32.5, INK_RED);
      drawTongCircle(ctx, 78, 272, 32.5, INK_RED);
      drawTongCircle(ctx, 178, 272, 32.5, INK_RED);
    } else if (rank === 8) {
      // 八筒：四排两列共八枚钴蓝大筒
      for (const y of [66, 135, 204, 273]) {
        drawTongCircle(ctx, 78, y, 31, INK_BLUE);
        drawTongCircle(ctx, 178, y, 31, INK_BLUE);
      }
    } else {
      // 九筒：三排三列绿/红/蓝整齐排列
      for (const x of [62, 128, 194]) {
        drawTongCircle(ctx, x, 80, 30, INK_GREEN);
        drawTongCircle(ctx, x, 172, 30, INK_RED);
        drawTongCircle(ctx, x, 264, 30, INK_BLUE);
      }
    }
  }

  faceCanvasCache.set(safeCode, canvas);
  return canvas;
}

/** 获取 2D 组件共用的牌面 DataURL（自动缓存，避免重复编码）。 */
export function getTileFaceDataUrl(code: TileCode): string {
  const safeCode = Math.max(0, Math.min(26, Math.floor(code)));
  const cached = faceDataUrlCache.get(safeCode);
  if (cached) return cached;
  // HUD 最大牌宽 70 CSS px，只编码缩略图，避免首次结算同步编码数十张 4x 大图。
  const preview = document.createElement('canvas');
  preview.width = LOGICAL_W;
  preview.height = LOGICAL_H;
  const ctx = preview.getContext('2d')!;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(renderTileFaceCanvas(safeCode), 0, 0, LOGICAL_W, LOGICAL_H);
  const url = preview.toDataURL('image/png');
  faceDataUrlCache.set(safeCode, url);
  return url;
}

/** 与 2D 手牌共用的玉色牌背。四周留出纯色边，供倒角和侧壁采样。 */
export function renderTileBackCanvas(style: TileBackStyle): HTMLCanvasElement {
  const cached = backCanvasCache.get(style);
  if (cached) return cached;

  const c = BACK_COLORS[style];
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 336;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = c.deep;
  ctx.fillRect(0, 0, 256, 336);
  const grad = ctx.createRadialGradient(90, 90, 14, 116, 144, 202);
  grad.addColorStop(0, c.inner);
  grad.addColorStop(0.64, c.main);
  grad.addColorStop(1, c.deep);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.roundRect(9, 9, 238, 318, 20);
  ctx.fill();

  // 内凹边框，底部留一道反光。
  ctx.strokeStyle = c.rim;
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.roundRect(10, 10, 236, 316, 18);
  ctx.stroke();
  ctx.strokeStyle = c.highlight;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(14, 15, 228, 308, 15);
  ctx.stroke();

  // 茶馆猫爪印。单色阴刻，牌墙缩小时仍能看清外轮廓。
  ctx.translate(128, 168);
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.arc(0, 0, 65, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = c.highlight;
  ctx.beginPath();
  ctx.moveTo(0, -6);
  ctx.bezierCurveTo(20, -6, 44, 32, 25, 39);
  ctx.bezierCurveTo(16, 43, 8, 36, 0, 36);
  ctx.bezierCurveTo(-8, 36, -16, 43, -25, 39);
  ctx.bezierCurveTo(-44, 32, -20, -6, 0, -6);
  ctx.closePath();
  ctx.fill();
  for (const sign of [-1, 1]) {
    ctx.beginPath();
    ctx.ellipse(sign * 15, -29, 11, 16, sign * 0.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(sign * 39, -7, 10, 14, sign * 0.46, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(0, sign * 78);
    ctx.lineTo(8, sign * 91);
    ctx.lineTo(0, sign * 104);
    ctx.lineTo(-8, sign * 91);
    ctx.closePath();
    ctx.fill();
  }

  backCanvasCache.set(style, canvas);
  return canvas;
}

export function getTileBackDataUrl(style: TileBackStyle = 'jade'): string {
  const cached = backDataUrlCache.get(style);
  if (cached) return cached;
  const url = renderTileBackCanvas(style).toDataURL('image/png');
  backDataUrlCache.set(style, url);
  return url;
}

/**
 * 渲染全部 27 张麻将牌的高清总览校验图（3 行 × 9 列：万、条、筒）。
 * 供开发验收与质量检查直接导出。
 */
export function renderAllTilesPreviewSheet(): HTMLCanvasElement {
  const cols = 9;
  const rows = 3;
  const tileW = 200;
  const tileH = 262;
  const gapX = 20;
  const gapY = 38;
  const padX = 48;
  const padTop = 104;
  const padBottom = 56;
  const width = padX * 2 + cols * tileW + (cols - 1) * gapX;
  const height = padTop + padBottom + rows * tileH + (rows - 1) * gapY;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;

  // 深胡桃木茶馆陈列底板
  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, '#1e130c');
  bg.addColorStop(1, '#120b07');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = 'rgba(201, 164, 92, 0.45)';
  ctx.lineWidth = 3;
  ctx.strokeRect(18, 18, width - 36, height - 36);

  ctx.fillStyle = '#f6ecd7';
  ctx.font = '900 34px "Noto Serif SC", "Songti SC", serif';
  ctx.textAlign = 'center';
  ctx.fillText('岳麓茶馆 · 全部 27 种麻将牌高清校验总览（1024×1344 源纹理）', width / 2, 62);

  const rowTitles = ['万字（0–8）', '条子（9–17 · 重点校验一条/六条/七条/八条/九条）', '筒子（18–26 · 重点校验六筒/七筒/八筒/九筒）'];
  for (let row = 0; row < rows; row++) {
    const yBase = padTop + row * (tileH + gapY);
    ctx.fillStyle = '#d7b670';
    ctx.font = 'bold 18px "Noto Sans SC", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(rowTitles[row], padX, yBase - 12);

    for (let col = 0; col < cols; col++) {
      const code = row * 9 + col;
      const x = padX + col * (tileW + gapX);
      const y = yBase;

      // 立体厚度底座
      ctx.fillStyle = '#247353';
      ctx.beginPath();
      ctx.roundRect(x - 2, y + 6, tileW + 4, tileH + 4, 14);
      ctx.fill();

      ctx.fillStyle = '#d9cfb8';
      ctx.beginPath();
      ctx.roundRect(x, y + 3, tileW, tileH + 2, 13);
      ctx.fill();

      // 牌面原图
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(x, y, tileW, tileH, 12);
      ctx.clip();
      ctx.drawImage(renderTileFaceCanvas(code), x, y, tileW, tileH);
      ctx.restore();

      ctx.strokeStyle = 'rgba(70, 48, 28, 0.35)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(x, y, tileW, tileH, 12);
      ctx.stroke();
    }
  }
  return canvas;
}

const ATLAS_W = 4096;
const ATLAS_H = 2048;
const ATLAS_COLS = 9;
const ATLAS_CELL_W = 452;
const ATLAS_CELL_H = 680;
const ATLAS_TILE_W = 420;
const ATLAS_TILE_H = 552;
const ATLAS_PAD_X = (ATLAS_CELL_W - ATLAS_TILE_W) / 2;
const ATLAS_PAD_Y = (ATLAS_CELL_H - ATLAS_TILE_H) / 2;

export type TileAtlasUvRect = readonly [number, number, number, number];

const TILE_SIZE = { w: 0.136, h: 0.184, d: 0.092 };
const FACE_OFFSET = 0.0005;

/** 用同一组圆角轮廓生成牌身和背板，接缝共边，省去两片不可见的内盖。 */
export function createTileGeometry() {
  const { w, h, d } = TILE_SIZE;
  const radius = 0.018;
  const bevel = 0.0065;
  const seamZ = -d * 0.18;
  const steps = 3;
  const ringSize = 4 * (steps + 1);

  function surface(part: 'body' | 'back' | 'face') {
    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];
    // 背板绕 Y 轴转半圈，保证从背面看 UV 及三角形绕序均为正向。
    const side = part === 'back' ? -1 : 1;

    function ring(z: number, inset: number, slope: number, shade = 1) {
      const start = positions.length / 3;
      const r = radius - inset;
      for (let corner = 0; corner < 4; corner++) {
        const cx = (corner === 0 || corner === 3 ? 1 : -1) * (w / 2 - radius);
        const cy = (corner < 2 ? 1 : -1) * (h / 2 - radius);
        for (let i = 0; i <= steps; i++) {
          const angle = (corner + i / steps) * Math.PI / 2;
          const dx = Math.cos(angle);
          const dy = Math.sin(angle);
          const x = cx + r * dx;
          const y = cy + r * dy;
          positions.push(side * x, y, z);
          normals.push(side * dx * Math.cos(slope), dy * Math.cos(slope), side * Math.sin(slope));
          colors.push(shade, shade, shade);
          uvs.push(0.5 + x / (w - 2 * inset), 0.5 + y / (h - 2 * inset));
        }
      }
      if (start > 0) {
        for (let i = 0; i < ringSize; i++) {
          const a = start + i;
          const b = start + (i + 1) % ringSize;
          indices.push(a - ringSize, b - ringSize, a, a, b - ringSize, b);
        }
      }
    }

    const endZ = part === 'face' ? 0 : side * d / 2;
    if (part === 'face') {
      ring(0, bevel, Math.PI / 2);
    } else {
      // 两层材料向拼缝微收，在沟底烘入一线暗色。
      ring(seamZ, 0.0018, -Math.PI / 3, 0.58);
      ring(seamZ + side * 0.0024, 0, 0, 0.94);
      // 1/4 圆倒角，使用解析法线让高光连续经过直边和圆角。
      for (let i = 0; i <= steps; i++) {
        const slope = (i / steps) * Math.PI / 2;
        ring(endZ - side * bevel * (1 - Math.sin(slope)), bevel * (1 - Math.cos(slope)), slope);
      }
    }

    const center = positions.length / 3;
    positions.push(0, 0, endZ);
    normals.push(0, 0, side);
    colors.push(1, 1, 1);
    uvs.push(0.5, 0.5);
    const last = center - ringSize;
    for (let i = 0; i < ringSize; i++) {
      indices.push(center, last + i, last + (i + 1) % ringSize);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(indices);
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
    if (part !== 'body') geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    if (part !== 'face') geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    return geometry;
  }

  return { body: surface('body'), back: surface('back'), face: surface('face') };
}

export class TileResourcePool {
  readonly tileW = TILE_SIZE.w;
  readonly tileH = TILE_SIZE.h;
  readonly tileD = TILE_SIZE.d;
  /** 实测几何组合外包围盒尺寸（确保与排版步长严格吻合、零穿插） */
  readonly actualBounds: { w: number; h: number; d: number };

  readonly bodyGeometry: THREE.BufferGeometry;
  readonly backCapGeometry: THREE.BufferGeometry;
  readonly facePlateGeometry: THREE.BufferGeometry;

  readonly bodyMaterial: THREE.MeshStandardMaterial;
  readonly backMaterials: Record<TileBackStyle, THREE.MeshStandardMaterial>;
  readonly atlasTexture: THREE.CanvasTexture;
  readonly faceMaterial: THREE.MeshStandardMaterial;
  readonly disabledFaceMaterial: THREE.MeshStandardMaterial;
  readonly highlightFaceMaterial: THREE.MeshStandardMaterial;

  private aniso: number;
  private readonly uvRects: TileAtlasUvRect[] = [];
  private readonly faceGeometries: THREE.BufferGeometry[] = [];
  private textures: THREE.Texture[] = [];

  constructor(maxAnisotropy: number) {
    this.aniso = Math.min(16, Math.max(4, maxAnisotropy));

    const { body: bodyGeo, back: backGeo, face } = createTileGeometry();
    this.bodyGeometry = bodyGeo;
    this.backCapGeometry = backGeo;
    this.facePlateGeometry = face;

    // 测量组合实体精确包围盒
    bodyGeo.computeBoundingBox();
    backGeo.computeBoundingBox();
    const fullBox = new THREE.Box3();
    if (bodyGeo.boundingBox) fullBox.union(bodyGeo.boundingBox);
    if (backGeo.boundingBox) fullBox.union(backGeo.boundingBox);
    const boxSize = new THREE.Vector3();
    fullBox.getSize(boxSize);
    this.actualBounds = {
      w: Number(boxSize.x.toFixed(4)),
      h: Number(boxSize.y.toFixed(4)),
      d: Number((boxSize.z + FACE_OFFSET).toFixed(4)),
    };

    // 牌墙只用牌身投影。两色交界没有内盖，双面投影能覆盖平放和翻转的牌。
    this.bodyMaterial = new THREE.MeshStandardMaterial({
      color: 0xf1eadb,
      vertexColors: true,
      shadowSide: THREE.DoubleSide,
      roughness: 0.38,
      metalness: 0.0,
      envMapIntensity: 0.24,
    });

    const createBackMat = (style: TileBackStyle) => {
      const tex = new THREE.CanvasTexture(renderTileBackCanvas(style));
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = this.aniso;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      this.textures.push(tex);
      return new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: tex,
        vertexColors: true,
        roughness: 0.32,
        metalness: 0,
        envMapIntensity: 0.34,
      });
    };

    this.backMaterials = {
      jade: createBackMat('jade'),
      amber: createBackMat('amber'),
      azure: createBackMat('azure'),
    };

    // 全部 27 张牌面打包为单张 4096×2048 图集（9×3），留出象牙白边防止 Mipmap 渗色。
    const atlasCanvas = document.createElement('canvas');
    atlasCanvas.width = ATLAS_W;
    atlasCanvas.height = ATLAS_H;
    const actx = atlasCanvas.getContext('2d')!;
    actx.fillStyle = '#e8dfc9';
    actx.fillRect(0, 0, ATLAS_W, ATLAS_H);
    actx.imageSmoothingEnabled = true;
    actx.imageSmoothingQuality = 'high';

    for (let code = 0; code < 27; code++) {
      const col = code % ATLAS_COLS;
      const row = Math.floor(code / ATLAS_COLS);
      const px = col * ATLAS_CELL_W + ATLAS_PAD_X;
      const py = row * ATLAS_CELL_H + ATLAS_PAD_Y;
      const src = renderTileFaceCanvas(code);
      actx.drawImage(src, px, py, ATLAS_TILE_W, ATLAS_TILE_H);

      // 8px 边缘像素外扩，防止高斜角采样高阶 Mipmap 时相邻槽位渗色
      const pad = 8;
      actx.drawImage(src, 0, 0, src.width, 2, px, py - pad, ATLAS_TILE_W, pad);
      actx.drawImage(src, 0, src.height - 2, src.width, 2, px, py + ATLAS_TILE_H, ATLAS_TILE_W, pad);
      actx.drawImage(src, 0, 0, 2, src.height, px - pad, py, pad, ATLAS_TILE_H);
      actx.drawImage(src, src.width - 2, 0, 2, src.height, px + ATLAS_TILE_W, py, pad, ATLAS_TILE_H);

      const uOffset = (px + 0.5) / ATLAS_W;
      const uScale = (ATLAS_TILE_W - 1) / ATLAS_W;
      const vOffset = 1 - (py + ATLAS_TILE_H - 0.5) / ATLAS_H;
      const vScale = (ATLAS_TILE_H - 1) / ATLAS_H;
      const rect: TileAtlasUvRect = [uOffset, vOffset, uScale, vScale];
      this.uvRects.push(rect);

      // 手牌、飞牌与实例化的牌河使用相同的圆角轮廓及 UV。
      const geo = this.facePlateGeometry.clone();
      const uvAttr = geo.attributes.uv;
      for (let i = 0; i < uvAttr.count; i++) {
        const u = uvAttr.getX(i);
        const v = uvAttr.getY(i);
        uvAttr.setXY(i, uOffset + u * uScale, vOffset + v * vScale);
      }
      uvAttr.needsUpdate = true;
      this.faceGeometries.push(geo);
    }

    this.atlasTexture = new THREE.CanvasTexture(atlasCanvas);
    this.atlasTexture.colorSpace = THREE.SRGBColorSpace;
    this.atlasTexture.anisotropy = this.aniso;
    this.atlasTexture.generateMipmaps = true;
    this.atlasTexture.minFilter = THREE.LinearMipmapLinearFilter;
    this.atlasTexture.magFilter = THREE.LinearFilter;
    this.textures.push(this.atlasTexture);

    this.faceMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: this.atlasTexture,
      emissive: new THREE.Color(0xffffff),
      emissiveMap: this.atlasTexture,
      emissiveIntensity: 0.44,
      roughness: 0.72,
      metalness: 0.0,
      envMapIntensity: 0.06,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    this.disabledFaceMaterial = new THREE.MeshStandardMaterial({
      color: 0xbdb5a5,
      map: this.atlasTexture,
      emissive: new THREE.Color(0xcbc4b4),
      emissiveMap: this.atlasTexture,
      emissiveIntensity: 0.18,
      roughness: 0.84,
      metalness: 0.0,
      envMapIntensity: 0.04,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    this.highlightFaceMaterial = new THREE.MeshStandardMaterial({
      color: 0xfff3cc,
      map: this.atlasTexture,
      emissive: new THREE.Color(0xffda78),
      emissiveMap: this.atlasTexture,
      emissiveIntensity: 0.62,
      roughness: 0.72,
      metalness: 0.0,
      envMapIntensity: 0.06,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
  }

  setMaxAnisotropy(maxAnisotropy: number): void {
    this.aniso = Math.min(16, Math.max(1, maxAnisotropy));
    for (const tex of this.textures) {
      tex.anisotropy = this.aniso;
    }
  }

  getAtlasUvRect(code: TileCode): TileAtlasUvRect {
    const safe = Math.max(0, Math.min(26, Math.floor(code)));
    return this.uvRects[safe];
  }

  getFaceGeometry(code: TileCode): THREE.BufferGeometry {
    const safe = Math.max(0, Math.min(26, Math.floor(code)));
    return this.faceGeometries[safe];
  }

  getFaceMaterial(_code?: TileCode): THREE.MeshStandardMaterial {
    return this.faceMaterial;
  }

  getDisabledFaceMaterial(_code?: TileCode): THREE.MeshStandardMaterial {
    return this.disabledFaceMaterial;
  }

  getHighlightFaceMaterial(_code?: TileCode): THREE.MeshStandardMaterial {
    return this.highlightFaceMaterial;
  }

  /**
   * 为静态牌河/副露/亮牌 InstancedMesh 构建 TSL 节点材质：
   * 通过逐实例 UV 矩形与高亮状态，将整桌数十张牌面合并为 1 次 Draw Call！
   */
  createInstancedFaceMaterial(
    uvRectAttr: THREE.InstancedBufferAttribute,
    highlightAttr: THREE.InstancedBufferAttribute,
  ): THREE.MeshStandardNodeMaterial {
    const uvRect = instancedDynamicBufferAttribute<'vec4'>(uvRectAttr, 'vec4');
    const highlight = instancedDynamicBufferAttribute<'float'>(highlightAttr, 'float');
    const tileUv = uv().mul(uvRect.zw).add(uvRect.xy);
    const texSample = texture(this.atlasTexture, tileUv);

    const mat = new THREE.MeshStandardNodeMaterial({
      roughness: 0.72,
      metalness: 0.0,
      envMapIntensity: 0.06,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    const baseTint = mix(color(0xffffff), color(0xfff3cc), highlight);
    const emissiveTint = mix(color(0xffffff).mul(0.44), color(0xffda78).mul(0.62), highlight);
    mat.colorNode = texSample.rgb.mul(baseTint);
    mat.emissiveNode = texSample.rgb.mul(emissiveTint);
    return mat;
  }

  createTileMesh(code: TileCode | null, backStyle: TileBackStyle): THREE.Group {
    const group = new THREE.Group();
    const body = new THREE.Mesh(this.bodyGeometry, this.bodyMaterial);
    const back = new THREE.Mesh(this.backCapGeometry, this.backMaterials[backStyle]);
    back.name = 'tile_back';
    group.add(body, back);

    if (code !== null && code >= 0 && code < 27) {
      const face = new THREE.Mesh(this.getFaceGeometry(code), this.faceMaterial);
      face.position.z = this.tileD / 2 + FACE_OFFSET;
      face.name = 'tile_face';
      face.userData.code = code;
      group.add(face);
    }
    return group;
  }

  dispose(): void {
    this.bodyGeometry.dispose();
    this.backCapGeometry.dispose();
    this.facePlateGeometry.dispose();
    this.faceGeometries.forEach((g) => g.dispose());
    this.bodyMaterial.dispose();
    this.faceMaterial.dispose();
    this.disabledFaceMaterial.dispose();
    this.highlightFaceMaterial.dispose();
    Object.values(this.backMaterials).forEach((m) => m.dispose());
    this.textures.forEach((t) => t.dispose());
  }
}
