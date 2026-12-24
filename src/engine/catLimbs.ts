import * as THREE from 'three/webgpu';
import type { CatBreedSpec } from '../shared/catBreeds';

type Morphology = CatBreedSpec['morphology'];
type LimbMaterials = Record<'outfitMat' | 'trimMat' | 'padMat' | 'tailMat', THREE.Material>
  & Record<'limbMat' | 'pawMat', THREE.Material & { color: THREE.Color }>;
type TrackGeometry = <G extends THREE.BufferGeometry>(geometry: G) => G;

/** 沿掌宽取截面，三道趾沟只压低前半掌，保留连续圆润的掌背及脚跟。 */
function makePawGeometry(): THREE.BufferGeometry {
  const half = [0, 0.065, 0.16, 0.25, 0.36, 0.43, 0.49, 0.56, 0.68, 0.79, 0.89, 0.97, 1];
  const sections = [...half.slice(1).reverse().map(x => -x), ...half];
  const positions: number[] = [];
  const indices: number[] = [];
  const sides = 16;
  for (const [i, x] of sections.entries()) {
    const span = Math.sqrt(1 - x * x);
    const cleft = Math.min(Math.abs(x), Math.abs(Math.abs(x) - 0.49));
    const groove = Math.exp(-((cleft / 0.084) ** 2));
    for (let j = 0; j < sides; j++) {
      const angle = j * Math.PI * 2 / sides;
      const z = Math.cos(angle);
      const ridges = Math.max(0, z) ** 2 * groove;
      const y = Math.sin(angle) * span * (0.061 - 0.014 * ridges) - 0.009 * z * span;
      positions.push(0.082 * x, Math.max(-0.054, y), z * span * (0.094 - 0.013 * ridges));
      if (i === 0) continue;
      const a = (i - 1) * sides + j;
      const b = (i - 1) * sides + (j + 1) % sides;
      if (i > 1) indices.push(a, a + sides, b);
      if (i < sections.length - 1) indices.push(b, a + sides, b + sides);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setIndex(indices);
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.computeVertexNormals();
  for (let i = 0; i < sides; i++) {
    geo.attributes.normal.setXYZ(i, -1, 0, 0);
    geo.attributes.normal.setXYZ(positions.length / 3 - i - 1, 1, 0, 0);
  }
  return geo;
}

/** 保留原尾巴 UV 的方向，末端三圈沿同一条切线收成半球，涂装笔刷能覆盖至尾尖。 */
function makeTailGeometry(curve: THREE.CatmullRomCurve3, thickness: number) {
  const segments = 32;
  const capRings = 3;
  const sides = 12;
  const frames = curve.computeFrenetFrames(segments, false);
  const axis = frames.tangents[segments];
  const length = curve.getLength();
  const capLength = thickness * 0.6 * Math.PI / 2;
  const count = (segments + capRings + 1) * (sides + 1);
  const position = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
  const normal = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
  const uv = new THREE.BufferAttribute(new Float32Array(count * 2), 2);
  const bend = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
  const indices: number[] = [];
  const point = new THREE.Vector3();
  const direction = new THREE.Vector3();
  for (let ring = 0; ring <= segments + capRings; ring++) {
    const section = Math.min(ring, segments);
    const t = section / segments;
    const radius = thickness * (0.96 - 0.36 * THREE.MathUtils.smoothstep(t, 0, 1));
    const cap = (ring - section) / capRings;
    const angle = cap * Math.PI / 2;
    const center = curve.getPointAt(t);
    const u = (length * t + capLength * cap) / (length + capLength);
    for (let j = 0; j <= sides; j++) {
      const i = ring * (sides + 1) + j;
      const phi = j / sides * Math.PI * 2;
      direction.copy(frames.normals[section]).multiplyScalar(-Math.cos(phi))
        .addScaledVector(frames.binormals[section], Math.sin(phi))
        .multiplyScalar(Math.cos(angle)).addScaledVector(axis, Math.sin(angle));
      point.copy(center).addScaledVector(direction, radius);
      position.setXYZ(i, point.x, point.y, point.z);
      normal.setXYZ(i, direction.x, direction.y, direction.z);
      uv.setXY(i, u, j / sides);
      const flick = THREE.MathUtils.smoothstep(u, 0.73, 1);
      bend.setXYZ(i, -0.022 * flick, 0.016 * flick, 0.006 * flick);
      if (ring > 0 && j > 0) {
        const a = i - sides - 2;
        indices.push(a, i - 1, a + 1);
        if (cap < 1) indices.push(i - 1, i, a + 1);
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setIndex(indices);
  geo.setAttribute('position', position);
  geo.setAttribute('normal', normal);
  geo.setAttribute('uv', uv);
  geo.morphTargetsRelative = true;
  geo.morphAttributes.position = [bend];
  return geo;
}

export function buildCatLimbs(
  m: Morphology,
  torsoGroup: THREE.Group,
  bodyPivot: THREE.Group,
  materials: LimbMaterials,
  trackGeo: TrackGeometry,
  tabbyWhite = false,
) {
  const { outfitMat, trimMat, limbMat, pawMat, padMat, tailMat } = materials;
  const [bx, by, bz] = m.bodyScale;
  const thickness = m.limbThickness;
  const lathe = (profile: [number, number][], segments = 20) =>
    trackGeo(new THREE.LatheGeometry(profile.map(([r, height]) => new THREE.Vector2(r * thickness, height)), segments));

  // 前腿从肩胛往下收，腕部再略向前，掌心平贴座面。负角度沿用出牌动作的基准姿势。
  const shoulderY = 0.08 * by;
  const shoulderHeight = torsoGroup.position.y + shoulderY;

  // 只让狸花加白使用分侧的顶点色。袜口沿腿内侧倾斜，正面看右侧略高。
  const markLeg = (source: THREE.BufferGeometry, side: number, front: boolean) => {
    if (!tabbyWhite) return source;
    const geo = trackGeo(source.clone());
    const p = geo.attributes.position;
    const colors = new THREE.BufferAttribute(new Float32Array(p.count * 3), 3);
    // 顶点色与材质在线性空间相乘，将袜口还原为相邻脚掌的颜色。
    const base = limbMat.color;
    const white = pawMat.color;
    const sock = new THREE.Color(
      white.r / Math.max(0.001, base.r),
      white.g / Math.max(0.001, base.g),
      white.b / Math.max(0.001, base.b),
    );
    const tint = new THREE.Color();
    const { smoothstep } = THREE.MathUtils;
    for (let i = 0; i < p.count; i++) {
      const x = side * p.getX(i) / (front ? 0.063 * thickness : 0.112);
      const z = front ? (p.getZ(i) - 0.06) / 0.063 : p.getZ(i) / 0.18;
      const height = p.getY(i) + (front ? shoulderHeight : 0.155);
      const edge = front ? (side > 0 ? 0.17 : 0.136) + 0.016 * x : 0.082 - 0.018 * x;
      const seam = edge + 0.005 * Math.sin(5 * x + 2 * z);
      const whiteAmount = 1 - smoothstep(height, seam - 0.006, seam + 0.006);

      // 横纹随腕骨弯曲，向腿内侧变细、变浅。
      const phase = (height - (front ? 0.146 : 0.12)) / (front ? 0.042 : 0.078);
      const wave = phase + 0.15 * z + 0.075 * Math.sin(4 * x + 19 * height + side);
      const band = smoothstep(Math.cos(wave * 2 * Math.PI), -0.03 - 0.24 * x, 0.85);
      const depth = 0.9 * band * smoothstep(x, -1.1, -0.1);
      tint.setRGB(1 - depth, 1 - depth * 0.97, 1 - depth * 0.94).lerp(sock, whiteAmount);
      colors.setXYZ(i, tint.r, tint.g, tint.b);
    }
    geo.setAttribute('color', colors);
    return geo;
  };

  const pawGeo = trackGeo(makePawGeometry());
  // 前掌后侧向上包住腕骨，让脚背曲线顺势接入小臂。
  const frontPawGeo = trackGeo(pawGeo.clone());
  const frontPawPos = frontPawGeo.attributes.position;
  for (let i = 0; i < frontPawPos.count; i++) {
    const y = frontPawPos.getY(i);
    const z = frontPawPos.getZ(i);
    const instep = THREE.MathUtils.smoothstep(y, 0, 0.06) * THREE.MathUtils.smoothstep(-z, -0.042, 0.05);
    // 在掌底给肉垫留出空间，抬爪时可看见完整掌心和四枚趾垫。
    const sole = THREE.MathUtils.smoothstep(z, -0.054, -0.031);
    frontPawPos.setY(i, Math.max(-0.054 + sole * 0.013, y) + 0.036 * instep);
  }
  frontPawGeo.computeVertexNormals();
  const padGeo = trackGeo(new THREE.SphereGeometry(1, 12, 8));
  const cuffGeo = lathe([
    [0.076, -0.251], [0.085, -0.249], [0.089, -0.244],
    [0.088, -0.227], [0.084, -0.224], [0.079, -0.224],
  ]);
  const sleeveGeo = lathe([
    [0, -0.243], [0.083, -0.242], [0.084, -0.224], [0.082, -0.191],
    [0.085, -0.153], [0.094, -0.10], [0.097, -0.047], [0.096, 0.002],
    [0.088, 0.037], [0.071, 0.066], [0.045, 0.088], [0, 0.096],
  ], 20);
  const wristProfile: [number, number][] = [
    [0.032, -shoulderHeight + 0.055], [0.05, -shoulderHeight + 0.076],
    [0.059, -shoulderHeight + 0.096],
    [0.059, -0.365], [0.065, -0.304], [0.072, -0.26], [0.077, -0.228],
  ];
  // 在有花纹的手腕上插值取样，保留原曲面和袖口位置。
  const wristGeo = lathe(tabbyWhite ? wristProfile.flatMap(([r, y], i) => {
    if (i === 0) return [wristProfile[0]];
    const [prevR, prevY] = wristProfile[i - 1];
    const steps = Math.max(1, Math.ceil((y - prevY) / 0.008));
    return Array.from({ length: steps }, (_, k): [number, number] => [
      THREE.MathUtils.lerp(prevR, r, (k + 1) / steps),
      THREE.MathUtils.lerp(prevY, y, (k + 1) / steps),
    ]);
  }) : wristProfile);
  for (const geo of [cuffGeo, sleeveGeo, wristGeo]) {
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const y = p.getY(i);
      const curve = THREE.MathUtils.smoothstep(-y, -0.08, 0.24);
      p.setZ(i, p.getZ(i) + 0.054 * curve + 0.025 * THREE.MathUtils.smoothstep(-y, 0.34, 0.46));
      if (geo === sleeveGeo) geo.attributes.uv.setY(i, (y + 0.243) / 0.339);
    }
    geo.computeVertexNormals();
    // 旋转曲面正前方是 UV 接缝，左右两端共用一个平滑法线。
    const normal = geo.attributes.normal;
    const rows = geo.parameters.points.length;
    const a = new THREE.Vector3(), b = new THREE.Vector3();
    for (let j = 0; j < rows; j++) {
      const end = normal.count - rows + j;
      a.fromBufferAttribute(normal, j).add(b.fromBufferAttribute(normal, end)).normalize();
      normal.setXYZ(j, a.x, a.y, a.z);
      normal.setXYZ(end, a.x, a.y, a.z);
    }
  }

  const buildArm = (side: number) => {
    const arm = new THREE.Group();
    arm.position.set(side * 0.139 * bx, shoulderY, 0.095 * bz);
    arm.rotation.set(-0.26, 0, -side * 0.06);
    const resting = new THREE.Group();
    resting.quaternion.copy(arm.quaternion).invert();
    arm.add(resting);

    const foreleg = new THREE.Group();
    foreleg.rotation.z = -side * 0.116 * bx;
    const sleeve = new THREE.Mesh(sleeveGeo, outfitMat);
    sleeve.castShadow = true;
    foreleg.add(sleeve, new THREE.Mesh(cuffGeo, trimMat), new THREE.Mesh(markLeg(wristGeo, side, true), limbMat));
    resting.add(foreleg);

    const paw = new THREE.Group();
    paw.scale.setScalar(thickness);
    paw.position.set(-side * 0.05 * bx, -shoulderHeight + 0.054 * thickness, 0.119);
    paw.rotation.y = side * 0.085;
    paw.add(new THREE.Mesh(frontPawGeo, pawMat));
    const pad = new THREE.Mesh(padGeo, padMat);
    pad.scale.set(0.04, 0.012, 0.028);
    pad.position.set(0, -0.042, -0.009);
    paw.add(pad);
    for (const tx of [-0.053, -0.018, 0.018, 0.053]) {
      const outer = Math.abs(tx) > 0.04;
      const toe = new THREE.Mesh(padGeo, padMat);
      toe.scale.set(0.014, 0.012, 0.018);
      toe.position.set(tx, outer ? -0.039 : -0.041, outer ? 0.031 : 0.047);
      toe.rotation.set(-0.24, tx * 3, tx * 7);
      paw.add(toe);
    }
    resting.add(paw);
    torsoGroup.add(arm);
    return arm;
  };

  // 坐姿重心在臀部。大腿贴着身体两侧，膝盖高于脚跟，后掌从折起的腿下向前露出。
  const thighGeo = trackGeo(new THREE.SphereGeometry(1, 22, tabbyWhite ? 32 : 16));
  const thighPos = thighGeo.attributes.position;
  for (let i = 0; i < thighPos.count; i++) {
    const x = thighPos.getX(i);
    const y = thighPos.getY(i);
    const z = thighPos.getZ(i);
    // 前上方的膝盖鼓起、后下方向脚踝收拢，侧看是有体积的蛋形腿肚而不是贴片
    const knee = Math.exp(-(((y - 0.25) / 0.6) ** 2 + ((z - 0.55) / 0.6) ** 2));
    const hock = Math.max(0, -y) * Math.max(0, -z);
    const thick = 0.124 * (1 - y * 0.1 + 0.16 * knee - 0.22 * hock);
    thighPos.setXYZ(i, thick * x,
      Math.max(-0.155, y * 0.18 + z * 0.018), z * 0.18 + 0.047 * y + 0.018 * knee);
  }
  thighGeo.computeVertexNormals();

  // 坐姿时从脚踝到脚掌那段长长的跖骨平贴在座面上：后粗前细，压扁一点贴地
  const shinLength = 0.2;
  const shinRadius = 0.034;
  const shinGeo = trackGeo(new THREE.CapsuleGeometry(shinRadius, shinLength, 6, 12));
  shinGeo.rotateX(Math.PI / 2);
  const shinPos = shinGeo.attributes.position;
  for (let i = 0; i < shinPos.count; i++) {
    const t = THREE.MathUtils.clamp(shinPos.getZ(i) / (shinLength + 2 * shinRadius) + 0.5, 0, 1);
    const taper = 1.12 - 0.3 * t;
    shinPos.setXYZ(i, shinPos.getX(i) * taper, shinPos.getY(i) * taper * 0.82, shinPos.getZ(i));
  }
  shinGeo.computeVertexNormals();
  shinGeo.computeBoundingBox();
  const shinBottom = shinGeo.boundingBox!.min.y;
  const buildLeg = (side: number) => {
    const leg = new THREE.Group();
    leg.position.set(side * 0.177 * bx, 0.155 * by, -0.071 * bz);
    const thigh = new THREE.Mesh(markLeg(thighGeo, side, false), limbMat);
    thigh.scale.set(bx, by, bz);
    const foot = new THREE.Mesh(pawGeo, pawMat);
    foot.scale.set(0.91 * thickness, 0.87 * thickness, 1.29 * thickness);
    foot.position.set(side * 0.022, -leg.position.y + 0.054 * foot.scale.y, 0.145 * bz);
    foot.rotation.y = side * 0.16;
    // 跖骨从大腿后下方的脚踝伸向脚跟，底面贴座面
    const shin = new THREE.Mesh(markLeg(shinGeo, side, false), limbMat);
    shin.position.set(side * 0.03, -leg.position.y - shinBottom, 0.01 * bz);
    shin.rotation.y = side * 0.12;
    leg.add(thigh, shin, foot);
    bodyPivot.add(leg);
    return leg;
  };

  // 尾巴依体型沿臀侧环回，尾尖留在前爪旁边。
  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, 0.13, -0.215 * bz);
  bodyPivot.add(tailPivot);
  const reach = (m.tailLength - 0.88) * 0.78;
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0.055),
    new THREE.Vector3(0.091 * bx, -0.041, -0.058 * bz),
    new THREE.Vector3(0.249 * bx, -0.071, -0.02 * bz),
    new THREE.Vector3(0.335 * bx, -0.073, 0.125 * bz),
    new THREE.Vector3(0.323 * bx, -0.079, 0.295 * bz),
    new THREE.Vector3(0.26 * bx, -0.084, 0.436 * bz),
    new THREE.Vector3(0.156 * bx, -0.083, 0.326 + 0.215 * bz),
    new THREE.Vector3(0.055 * bx - reach, -0.067, 0.356 + 0.215 * bz),
  ]);
  const tailTip = new THREE.Group();
  tailTip.position.copy(curve.getPoint(1));
  const tailTube = new THREE.Mesh(trackGeo(makeTailGeometry(curve, m.tailThickness)), tailMat);
  tailPivot.add(tailTube, tailTip);
  // 沿用动画骨骼提供的摆角，弯曲只作用于尾尖，网格、UV 和笔刷命中面保持连续。
  tailTube.onBeforeRender = () => {
    tailTube.morphTargetInfluences![0] = tailTip.rotation.z / 0.18;
  };
  return {
    leftArm: buildArm(-1), rightArm: buildArm(1),
    leftLeg: buildLeg(-1), rightLeg: buildLeg(1),
    tailPivot, tailTip, tailTube,
  };
}
