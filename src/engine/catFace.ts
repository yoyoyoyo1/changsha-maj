import * as THREE from 'three/webgpu';
import type { CatBreedSpec } from '../shared/catBreeds';

// 三维脸型和五官使用同一张高度曲面，侧看时眼角、鼻翼和胡须根都落在皮肤上。
export function sculptHead(spec: CatBreedSpec) {
  const [hx, hy, hz] = spec.morphology.headScale;
  const slender = spec.id === 'siamese' || spec.morphology.hairless;
  const rx = 0.338 * hx;
  const ry = 0.286 * hy;
  const rz = 0.285 * hz;
  const eyeX = rx * 0.363;
  const eyeY = ry * 0.042;
  const eyeWidth = rx * (slender ? 0.201 : spec.id === 'ragdoll' ? 0.195 : 0.184);
  const eyeHeight = ry * (slender ? 0.172 : spec.id === 'ragdoll' ? 0.212 : 0.188);
  const bell = (t: number) => Math.exp(-t * t);
  const halfWidth = (v: number) =>
    rx * Math.sqrt(Math.max(0, 1 - v * v)) *
    (1 - 0.05 * v + (slender ? 0.015 : 0.064) * bell((v + 0.24) / 0.38)
      - (slender ? 0.29 : 0.16) * bell((v + 0.84) / 0.26));

  function relief(x: number, v: number) {
    const u = Math.abs(x) / rx;
    const brow = 0.014 * bell((u - 0.39) / 0.26) * bell((v - 0.26) / 0.13);
    const socket = -0.016 * bell((u - 0.375) / 0.24) * bell((v - 0.05) / 0.21);
    const bridge = (slender ? 0.056 : 0.043) * bell(u / 0.155) * bell((v + 0.135) / 0.31);
    const muzzle = 0.082 * bell((u - 0.145) / 0.177) * bell((v + 0.304) / 0.184);
    const chin = 0.063 * bell(u / 0.295) * bell((v + 0.575) / 0.19);
    return (brow + socket + bridge + muzzle + chin) * Math.max(0, 1 - v ** 8);
  }

  function surfaceZ(x: number, y: number) {
    const v = y / ry;
    if (Math.abs(v) >= 1) return 0;
    const front = Math.sqrt(Math.max(0, 1 - (x / halfWidth(v)) ** 2));
    return rz * Math.sqrt(1 - v * v) * front + relief(x, v) * front ** 2;
  }

  // 保留原球面 UV 和正面中心 (0.5, 0.5)，旧涂装仍然跟随头部表面。
  const segments = 64;
  const rows = 40;
  const geometry = new THREE.SphereGeometry(1, segments, rows).rotateY(-Math.PI / 2);
  const p = geometry.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const v = p.getY(i);
    const r = Math.sqrt(1 - v * v);
    const x = r > 0 ? (p.getX(i) / r) * halfWidth(v) : 0;
    const front = r > 0 ? Math.max(0, p.getZ(i) / r) : 0;
    p.setXYZ(i, x, ry * v, rz * p.getZ(i) + relief(x, v) * front ** 2);
  }
  geometry.computeVertexNormals();
  const normals = geometry.getAttribute('normal');
  const n = new THREE.Vector3();
  for (let j = 0; j <= rows; j++) {
    const first = j * (segments + 1);
    if (j === 0 || j === rows) {
      for (let i = first; i <= first + segments; i++) normals.setXYZ(i, 0, j === 0 ? 1 : -1, 0);
    } else {
      n.fromBufferAttribute(normals, first)
        .add(new THREE.Vector3().fromBufferAttribute(normals, first + segments)).normalize();
      normals.setXYZ(first, n.x, n.y, n.z);
      normals.setXYZ(first + segments, n.x, n.y, n.z);
    }
  }
  return { geometry, rx, ry, rz, eyeX, eyeY, eyeWidth, eyeHeight, surfaceZ };
}

export function createIrisTexture(eyeColor: string, roundPupils = false) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  const iris = new THREE.Color(eyeColor);
  const tint = (strength: number) => iris.clone().multiplyScalar(strength).getStyle();
  ctx.fillStyle = '#201615';
  ctx.fillRect(0, 0, 256, 256);
  const pigment = ctx.createRadialGradient(128, 152, 32, 128, 130, 120);
  pigment.addColorStop(0, tint(1.75));
  pigment.addColorStop(0.58, tint(1.32));
  pigment.addColorStop(0.83, tint(0.72));
  pigment.addColorStop(1, tint(0.12));
  ctx.fillStyle = pigment;
  ctx.beginPath();
  ctx.arc(128, 128, 121, 0, 2 * Math.PI);
  ctx.fill();
  for (let i = 0; i < 128; i++) {
    const a = i * Math.PI / 64;
    const r = 76 + 25 * Math.sin(i * 19);
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = i % 3 === 0 ? 'rgba(36,17,8,0.12)' : 'rgba(255,238,195,0.12)';
    ctx.beginPath();
    ctx.moveTo(128 + r * Math.sin(a), 128 + r * Math.cos(a));
    ctx.lineTo(128 + 107 * Math.sin(a), 128 + 107 * Math.cos(a));
    ctx.stroke();
  }
  ctx.fillStyle = '#100e11';
  ctx.beginPath();
  ctx.ellipse(128, 116, roundPupils ? 68 : 65, roundPupils ? 75 : 87, 0, 0, Math.PI * 2);
  ctx.fill();
  const shade = ctx.createLinearGradient(0, 35, 0, 210);
  shade.addColorStop(0, 'rgba(10,6,9,0.72)');
  shade.addColorStop(0.52, 'rgba(10,6,9,0.06)');
  shade.addColorStop(1, 'rgba(255,224,178,0.14)');
  ctx.fillStyle = shade;
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillStyle = 'rgba(219,235,255,0.075)';
  ctx.beginPath();
  ctx.ellipse(131, 80, 71, 21, -0.09, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#fffaf2';
  for (const [x, y, r] of [[166, 77, 20], [188, 99, 6], [86, 179, 5]]) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/** 两眼共用一张曲面。眼睑合拢时只露出可见范围内的虹膜，不压扁瞳孔。 */
export function createEyes(head: ReturnType<typeof sculptHead>) {
  const { eyeX, eyeY, eyeWidth, eyeHeight, surfaceZ } = head;
  const cols = 28;
  const rows = 12;
  const count = (cols + 1) * (rows + 1);
  const geometry = new THREE.BufferGeometry();
  const positions = new THREE.BufferAttribute(new Float32Array(count * 2 * 3), 3);
  const uv = new THREE.BufferAttribute(new Float32Array(count * 2 * 2), 2);
  geometry.setAttribute('position', positions.setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute('uv', uv.setUsage(THREE.DynamicDrawUsage));
  const indices: number[] = [];
  for (let k = 0; k < 2; k++) {
    for (let i = 0; i < cols; i++) {
      for (let j = 0; j < rows; j++) {
        const a = k * count + i * (rows + 1) + j;
        const b = a + rows + 1;
        indices.push(a, b, b + 1, a, b + 1, a + 1);
      }
    }
  }
  geometry.setIndex(indices);

  // 正弧度使眼睑笑成弯月，负弧度让外眼角耷下。轻微负闭合量表示警觉睁眼。
  let lastBlink = -1, lastCurve = 0;
  function blink(amount: number, curve = 0) {
    if (lastBlink === amount && lastCurve === curve) return;
    lastBlink = amount;
    lastCurve = curve;
    const open = 1 - amount;
    for (let k = 0; k < 2; k++) {
      const side = k * 2 - 1;
      for (let i = 0; i <= cols; i++) {
        const u = (i / cols) * 2 - 1;
        const x = side * eyeX + u * eyeWidth;
        const span = Math.max(0, 1 - u * u) ** 0.58;
        const center = eyeY + side * u * (0.005 + Math.min(0, curve) * 0.023)
          + (Math.max(0, curve) * 0.044 - amount * 0.017) * span;
        for (let j = 0; j <= rows; j++) {
          const id = k * count + i * (rows + 1) + j;
          const t = 2 * THREE.MathUtils.clamp((j - 2) / (rows - 4), 0, 1) - 1;
          const border = j === 0 ? -0.004 : j === rows ? 0.007 : 0;
          const y = center + span * (open * t * eyeHeight + border);
          const z = surfaceZ(x, y) + 0.003 + open * 0.02 * span * span * (1 - t * t);
          positions.setXYZ(id, x, y, z);
          if (j < 2 || j > rows - 2 || amount > 0.87) uv.setXY(id, 0.002, 0.998);
          else uv.setXY(id, 0.5 + u * 0.465, 0.5 + (y - eyeY) / (eyeWidth * 2.12));
        }
      }
    }
    positions.needsUpdate = uv.needsUpdate = true;
    geometry.computeVertexNormals();
  }
  blink(0);
  return { geometry, blink };
}

/** 上唇跟随胡须垫，张嘴时才展开下唇和舌尖。所有顶点沿口鼻曲面移动。 */
export function createMouth(head: ReturnType<typeof sculptHead>, tabbyWhite: boolean) {
  const mouthY = -head.ry * 0.325;
  const cols = 32, rows = 10;
  const geometry = new THREE.PlaneGeometry(1, 1, cols, rows);
  const positions = geometry.getAttribute('position') as THREE.BufferAttribute;
  positions.setUsage(THREE.DynamicDrawUsage);
  const colors = new THREE.BufferAttribute(new Float32Array(positions.count * 3), 3);
  const lip = new THREE.Color('#30201d');
  const inside = new THREE.Color('#431924');
  const tongue = new THREE.Color('#f28b91');
  for (let j = 0; j <= rows; j++) {
    for (let i = 0; i <= cols; i++) {
      const u = Math.abs(i * 2 / cols - 1);
      const c = j <= 1 || j >= rows - 1 ? lip : j >= 6 + 5 * u * u ? tongue : inside;
      colors.setXYZ(j * (cols + 1) + i, c.r, c.g, c.b);
    }
  }
  geometry.setAttribute('color', colors);

  let lastOpen = -1, lastSmile = 0;
  function pose(open: number, smile: number) {
    if (open === lastOpen && smile === lastSmile) return;
    lastOpen = open;
    lastSmile = smile;
    for (let i = 0; i <= cols; i++) {
      const u = i * 2 / cols - 1;
      const a = Math.abs(u);
      const x = u * (tabbyWhite ? 0.065 : 0.078);
      const upper = mouthY - (tabbyWhite ? 0.027 * a : 0.052 * a * (1 - a))
        + smile * a * a * (tabbyWhite ? 0.039 : 0.016);
      const gap = open * 0.054 * Math.max(0, 1 - (a / 0.68) ** 2) ** 1.4;
      for (let j = 0; j <= rows; j++) {
        // 闭嘴时把内侧各行合在一起，只显示唇线。
        const edge = j === 0 ? 0.0035 : j === rows ? -0.0035 : 0;
        const y = upper + edge - gap * j / rows;
        positions.setXYZ(j * (cols + 1) + i, x, y, head.surfaceZ(x, y) + 0.0036);
      }
    }
    positions.needsUpdate = true;
  }
  pose(0, 0);
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, mouthY, head.rz), 0.18);
  return { geometry, pose };
}

/** 耳背、卷边和内耳共用一片连续的网格，颜色沿折边过渡。 */
export function sculptEar(
  spec: CatBreedSpec, side: number, coat: string, lining: string,
) {
  const { earHeight: h, earWidth: w } = spec.morphology;
  const outline = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.72, 0.03, 0.14),
    new THREE.Vector3(-0.46, 0.52, 0.23),
    new THREE.Vector3(-0.08, 0.95, 0.08),
    new THREE.Vector3(0.08, 0.99, 0.05),
    new THREE.Vector3(0.26, 0.86, 0),
    new THREE.Vector3(0.57, 0.36, -0.13),
    new THREE.Vector3(0.61, 0.05, -0.21),
    new THREE.Vector3(0.28, -0.2, -0.12),
    new THREE.Vector3(-0.4, -0.19, 0.02),
  ], true);
  const segments = 44;
  const shape = outline.getSpacedPoints(segments);
  const fur = new THREE.Color(coat);
  const pink = new THREE.Color(lining);
  const positions: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];
  // 从耳背中央沿外轮廓翻到耳腔内部
  for (const [r, depth, blend, light] of [
    [0, -0.42, 0, 1], [0.58, -0.34, 0, 1], [0.91, -0.14, 0, 1],
    [1, 0.04, 0, 1], [0.96, 0.17, 0, 1.06], [0.86, 0.24, 0, 1.1],
    [0.76, 0.21, 0.62, 1], [0.69, 0.145, 1, 0.94], [0.48, 0.012, 1, 0.78],
    [0.23, -0.04, 1, 0.63], [0, -0.05, 1, 0.56],
  ]) {
    const base = positions.length / 3;
    const color = fur.clone().lerp(pink, blend).multiplyScalar(light);
    for (let i = 0; i < segments; i++) {
      const p = shape[i];
      positions.push(side * w * p.x * r, h * (0.35 + (p.y - 0.35) * r), w * (p.z * r + depth));
      const tip = spec.morphology.earTuft
        ? 1 - 0.84 * THREE.MathUtils.smoothstep(0.35 + (p.y - 0.35) * r, 0.8, 0.98) : 1;
      colors.push(color.r * tip, color.g * tip, color.b * tip);
      if (!base) continue;
      const a = base + i;
      const b = base + (i + 1) % segments;
      if (side === 1) indices.push(a - segments, a, b, a - segments, b, b - segments);
      else indices.push(a - segments, b, a, a - segments, b - segments, b);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}
