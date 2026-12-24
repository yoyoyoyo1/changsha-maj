import * as THREE from 'three/webgpu';
import type { CatBreedSpec } from '../shared/catBreeds';
import { createSkinnedMesh, segmentDistance, writeSkinWeights } from './catSkin';

type Morphology = CatBreedSpec['morphology'];
type LimbMaterials = Record<'outfitMat' | 'trimMat' | 'padMat' | 'tailMat', THREE.Material>
  & Record<'limbMat' | 'pawMat', THREE.Material & { color: THREE.Color }>;
type TrackGeometry = <G extends THREE.BufferGeometry>(geometry: G) => G;
/** 后腿四个关节：髋（大腿）、膝（小腿）、跗（脚跟，跖骨）、趾（后掌）。静止时就是坐姿 */
export interface HindLegJoints {
  hip: THREE.Bone;
  knee: THREE.Bone;
  hock: THREE.Bone;
  toes: THREE.Bone;
}
/** 尾椎骨骼节数 */
const TAIL_BONES = 8;

/** 肘关节高度（前腿局部坐标），正好落在袖口内 */
const ELBOW_Y = -0.236;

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
  /** 前腿挂在胸椎上；不传时挂在衣身上 */
  chest: THREE.Object3D = torsoGroup,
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
    // 肘关节藏在袖口里：袖子是上臂，袖口以下的小臂和爪子挂在肘上
    const elbow = new THREE.Group();
    elbow.position.set(0, ELBOW_Y, 0.054 * THREE.MathUtils.smoothstep(-ELBOW_Y, -0.08, 0.24));
    const forearm = new THREE.Mesh(markLeg(wristGeo, side, true), limbMat);
    forearm.position.copy(elbow.position).negate();
    elbow.add(forearm);
    foreleg.add(sleeve, new THREE.Mesh(cuffGeo, trimMat), elbow);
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
    // 腕关节在掌根后上方、小臂末端；爪子先按静止姿势换算进腕、再一起挂到肘上
    const wrist = new THREE.Group();
    wrist.position.set(paw.position.x, paw.position.y + 0.05 * thickness, paw.position.z - 0.045 * thickness);
    resting.add(wrist);
    arm.updateMatrixWorld(true);
    wrist.attach(paw);
    elbow.attach(wrist);
    if (chest !== torsoGroup) arm.position.sub(chest.position);
    chest.add(arm);
    return { arm, elbow, wrist };
  };
  const left = buildArm(-1);
  const right = buildArm(1);

  // 坐姿后腿：臀腿是一团下宽上窄的泪滴形肉（侧看从髋部斜铺到膝盖），
  // 底面贴座面、后端顶出脚跟，后掌从臀腿前下方露出、位于前爪外侧稍后。
  const bell = (v: number) => Math.exp(-v * v);
  const thighGeo = trackGeo(new THREE.SphereGeometry(1, 24, tabbyWhite ? 32 : 18));
  const thighPos = thighGeo.attributes.position;
  for (let i = 0; i < thighPos.count; i++) {
    const x = thighPos.getX(i);
    const y = thighPos.getY(i);
    const z = thighPos.getZ(i);
    // 侧看泪滴：越往下越长、重心越靠前（膝盖顶在前下方），顶部收向髋部
    const centerZ = -0.04 - 0.06 * y;
    const halfLength = 0.138 - 0.026 * y;
    // 侧面最鼓处在大腿中段偏前，脚跟一侧收薄，正面看臀腿比胸口更宽
    const knee = bell((y + 0.15) / 0.55) * bell((z - 0.45) / 0.55);
    const hock = bell((y + 0.75) / 0.35) * bell((z + 0.8) / 0.4);
    const width = 0.11 * (0.92 + 0.16 * knee - 0.25 * hock - 0.15 * Math.max(0, y) ** 2);
    const height = y * 0.152 + 0.002 + 0.016 * knee;
    // 底面压平贴座面，不用硬截断，避免出现折痕
    const floor = -0.15;
    const flat = height < floor + 0.03 ? floor + 0.03 * Math.exp((height - floor - 0.03) / 0.03) : height;
    // 后下方贴地处向后顶出脚跟（跟骨），跖骨即沿臀腿底面贴着座面伸向后掌
    const heel = bell((y + 0.82) / 0.28) * Math.max(0, -z) ** 2;
    thighPos.setXYZ(i, width * x, flat, centerZ + halfLength * z - 0.035 * heel);
  }
  thighGeo.computeVertexNormals();

  // 坐姿里四段腿骨都折叠在这团臀腿里：大腿从髋部斜向前下到膝，小腿从膝折回到脚跟，
  // 跖骨从脚跟沿座面伸向后掌。按顶点到各段骨的距离分配蒙皮权重，站起来时腿能逐节展开。
  const hindJoint = (y: number, z: number) => new THREE.Vector3(0, y * by, z * bz);
  const HIP = hindJoint(0.07, -0.11);
  const KNEE = hindJoint(-0.03, 0.1);
  const HOCK = hindJoint(-0.125, -0.16);
  const TOES = hindJoint(-0.12, 0.15);
  const buildLeg = (side: number) => {
    const leg = new THREE.Group();
    leg.position.set(side * 0.177 * bx, 0.155 * by, -0.071 * bz);
    bodyPivot.add(leg);
    const hip = new THREE.Bone();
    hip.position.copy(HIP);
    const knee = new THREE.Bone();
    knee.position.subVectors(KNEE, HIP);
    const hock = new THREE.Bone();
    hock.position.subVectors(HOCK, KNEE);
    const toes = new THREE.Bone();
    toes.position.subVectors(TOES, HOCK);
    leg.add(hip);
    hip.add(knee);
    knee.add(hock);
    hock.add(toes);

    const geo = trackGeo(markLeg(thighGeo, side, false).clone());
    geo.scale(bx, by, bz);
    writeSkinWeights(geo, (p) => [HIP, KNEE, HOCK].map((a, i) => {
      const b = [KNEE, HOCK, TOES][i];
      const d = segmentDistance(p, a, b);
      return 1 / (d * d + 0.0004) ** 2;
    }));
    createSkinnedMesh(geo, limbMat, [hip, knee, hock, toes], leg);

    const foot = new THREE.Mesh(pawGeo, pawMat);
    foot.scale.set(0.9 * thickness, 0.84 * thickness, 1.2 * thickness);
    foot.position.set(side * 0.03 * bx, -leg.position.y + 0.054 * foot.scale.y, 0.205 * bz).sub(TOES);
    foot.rotation.y = side * 0.1;
    toes.add(foot);
    return { leg, joints: { hip, knee, hock, toes } satisfies HindLegJoints };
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
  // 尾巴是一串尾椎骨：tailPivot / tailTip 仍是动画写入的控制节点，
  // 每帧把左右摆角分摊到各节，越往尾尖跟得越慢，甩尾时形成从根到尖传过去的波。
  const tailRoot = new THREE.Group();
  tailRoot.position.copy(tailPivot.position);
  bodyPivot.add(tailRoot);
  const tailBones: THREE.Bone[] = [];
  for (let i = 0; i < TAIL_BONES; i++) {
    const bone = new THREE.Bone();
    const at = curve.getPointAt(i / TAIL_BONES);
    bone.position.copy(at);
    if (i > 0) bone.position.sub(curve.getPointAt((i - 1) / TAIL_BONES));
    (i === 0 ? tailRoot : tailBones[i - 1]).add(bone);
    tailBones.push(bone);
  }
  const tailTip = new THREE.Group();
  tailTip.position.copy(curve.getPoint(1)).sub(curve.getPointAt((TAIL_BONES - 1) / TAIL_BONES));
  tailBones[TAIL_BONES - 1].add(tailTip);
  const tailGeo = trackGeo(makeTailGeometry(curve, m.tailThickness));
  const tailU = tailGeo.getAttribute('uv');
  const tailLength = curve.getLength();
  const capLength = m.tailThickness * 0.6 * Math.PI / 2;
  writeSkinWeights(tailGeo, (_, i) => {
    // uv.x 沿尾长（含尾尖半球），换回曲线参数后在相邻两节之间线性过渡
    const t = Math.min(1, tailU.getX(i) * (tailLength + capLength) / tailLength);
    const k = Math.min(TAIL_BONES - 1, t * TAIL_BONES);
    const n = Math.floor(k);
    const w = new Array(TAIL_BONES).fill(0);
    w[n] = 1 - (k - n);
    if (n + 1 < TAIL_BONES) w[n + 1] = k - n;
    else w[n] = 1;
    return w;
  });
  const tailTube = createSkinnedMesh(tailGeo, tailMat, tailBones, tailRoot);
  // 沿用动画骨骼提供的摆角，弯曲只作用于尾尖，网格、UV 和笔刷命中面保持连续。
  tailTube.onBeforeRender = () => {
    tailTube.morphTargetInfluences![0] = tailTip.rotation.z / 0.18;
  };
  // 根部占三分之一，其余均分；抬尾、侧倾整条从根部转，左右摆逐节带延迟
  const share = tailBones.map((_, i) => (i === 0 ? 0.34 : 0.66 / (TAIL_BONES - 1)));
  const swing = tailBones.map(() => 0);
  let lastUpdate = -1;
  const baseUpdate = tailRoot.updateMatrixWorld.bind(tailRoot);
  tailRoot.updateMatrixWorld = (force?: boolean) => {
    const now = performance.now();
    const dt = lastUpdate < 0 ? 1 : Math.min(0.1, Math.max(0, (now - lastUpdate) / 1000));
    lastUpdate = now;
    const r = tailPivot.rotation;
    tailBones[0].rotation.x = r.x;
    tailBones[0].rotation.z = r.z;
    for (let i = 0; i < TAIL_BONES; i++) {
      const rate = 34 - 22 * (i / (TAIL_BONES - 1));
      swing[i] += (r.y * share[i] - swing[i]) * (1 - Math.exp(-rate * dt));
      tailBones[i].rotation.y = swing[i];
    }
    baseUpdate(force);
  };
  const leftHind = buildLeg(-1);
  const rightHind = buildLeg(1);
  return {
    leftArm: left.arm, rightArm: right.arm,
    leftElbow: left.elbow, rightElbow: right.elbow,
    leftWrist: left.wrist, rightWrist: right.wrist,
    leftLeg: leftHind.leg, rightLeg: rightHind.leg,
    leftHind: leftHind.joints, rightHind: rightHind.joints,
    tailPivot, tailTip, tailTube, tailBones,
  };
}
