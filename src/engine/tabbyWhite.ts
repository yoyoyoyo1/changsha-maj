import type { CatColorPalette } from '../shared/types';

/** 狸花加白的纹路按展开后的头部坐标绘制，眼心位于 (226,249) 和 (286,249)。 */
export function paintTabbyWhite(
  ctx: CanvasRenderingContext2D, colors: CatColorPalette, part: 'head' | 'body' | 'tail',
) {
  ctx.save();
  const fill = (color: string | CanvasGradient, path: string) => {
    ctx.fillStyle = color;
    ctx.fill(new Path2D(path));
  };
  // 简州猫的狸花是灰棕底上的细密鲭鱼纹：粗纹压淡，再叠一层细纹
  const ink = 'rgba(30,25,22,0.6)';
  const fineStripes = (lines: [number, number, number, number, number, number][]) => {
    ctx.strokeStyle = 'rgba(28,23,20,0.32)';
    ctx.lineWidth = 2.4;
    ctx.lineCap = 'round';
    for (const [x0, y0, cx, cy, x1, y1] of lines) {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.quadraticCurveTo(cx, cy, x1, y1);
      ctx.stroke();
    }
  };
  if (part === 'head') {
    const cap = ctx.createLinearGradient(0, 90, 0, 345);
    cap.addColorStop(0, colors.tail);
    cap.addColorStop(0.42, colors.ears);
    cap.addColorStop(0.73, colors.limbs);
    cap.addColorStop(1, colors.ears);
    ctx.fillStyle = cap;
    ctx.fillRect(0, 0, 512, 512);
    fill(ink, 'M235 0 Q256 82 256 156 Q274 64 277 0');
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.translate(256, 0);
      ctx.scale(side, 1);
      // 额纹、眉骨上方的浅毛、从眼尾绕过耳后的深纹。
      fill(ink, 'M34 22 C11 91 19 133 15 159 L18 154 Q13 184 20 205 Q21 181 28 164 L26 169 Q21 131 62 22');
      fill(ink, 'M91 31 Q38 112 33 189 Q50 154 71 147 L62 146 Q81 110 133 29');
      fill('rgba(255,229,188,0.21)', 'M17 221 Q32 193 69 180 L63 187 Q74 182 94 179 Q65 187 34 220');
      fill(ink, 'M31 234 Q78 216 145 156 C117 213 87 229 31 234');
      fill(ink, 'M42 246 C88 280 147 241 182 198 Q164 245 126 270 L140 267 Q101 296 42 246');
      fill(ink, 'M57 282 C101 311 158 280 180 253 Q143 338 57 304');
      fill(ink, 'M97 349 C173 348 187 273 242 247 Q191 328 178 333 L192 328 Q130 383 97 349');
      // 额头竖向细纹 + 颊侧顺着眼尾往后的细纹；白色区域随后覆盖，不必单独裁剪
      const fine: [number, number, number, number, number, number][] = [];
      for (let k = 0; k < 7; k++) {
        const x = 8 + k * 13;
        fine.push([x, 8, x + 4 + k, 90, x + 2 + k * 2, 176 - k * 6]);
      }
      for (let k = 0; k < 6; k++) {
        const y = 196 + k * 22;
        fine.push([24, y, 100, y - 22 - k * 3, 176, y - 52 - k * 2]);
      }
      fineStripes(fine);
      ctx.restore();
    }
    // 细白鼻梁在眉间微微偏向一侧，眼下白毛分两翼展开到下颌。
    fill(colors.body, `M0 397 Q98 440 153 354 L144 357 Q178 333 189 291 L180 296
      Q201 280 211 273 C241 293 244 250 242 228 L244 231
      Q242 200 249 175 L251 178 Q252 154 256 145 L258 158 L261 153 L262 171 L264 166 Q272 194 269 233
      C269 274 281 290 302 273 L328 291 L321 291 Q335 329 363 348 L354 346
      C388 389 424 419 512 397 V512 H0 Z`);
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.translate(256, side === 1 ? 0 : -2);
      ctx.scale(side, 1);
      fill('rgba(37,26,20,0.69)', 'M13 242 Q17 204 37 211 L54 220 Q43 219 40 238 L22 229 Z');
      // 鼻翼下的两小块棕色胡须垫，根部颜色较深，向外收尖。
      const patch = ctx.createRadialGradient(8, 303, 1, 9, 300, 21);
      patch.addColorStop(0, '#deb582');
      patch.addColorStop(0.52, '#bd8851');
      patch.addColorStop(1, '#59402d');
      fill(patch, 'M0 281 C9 275 21 292 22 307 L19 305 L20 313 Q10 321 0 307 Z');
      fill(ink, 'M0 275 Q13 274 18 294 Q11 284 0 286 Z');
      fill('rgba(57,35,22,0.69)', 'M13 296 Q21 295 21 304 Q18 300 13 296 M11 305 L19 307 L19 311 Z');
      ctx.restore();
    }
  } else if (part === 'tail') {
    // 沿尾巴长度的深灰环纹，末梢整段加深。
    ctx.fillStyle = ink;
    for (let x = 7; x < 440; x += 59) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.bezierCurveTo(x - 18, 155, x + 22, 359, x, 512);
      ctx.lineTo(x + 33, 512);
      ctx.bezierCurveTo(x + 51, 333, x + 21, 140, x + 33, 0);
      ctx.fill();
    }
    ctx.fillRect(462, 0, 50, 512);
  } else {
    // 身体球面未旋转，正面在 x=128，腹侧留白。
    fill(colors.ears, 'M0 0 H512 V470 H323 Q227 434 217 293 Q134 44 49 285 Q32 374 0 390 Z');
    fill(ink, 'M370 0 Q348 263 254 304 Q322 297 380 203 L391 387 L408 219 Q440 279 509 256 Q409 218 406 0');
  }
  ctx.restore();
}
