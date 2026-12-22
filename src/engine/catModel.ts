import * as THREE from 'three';
import { getBreedSpec } from '../shared/catBreeds';
import type { CatConfig } from '../shared/types';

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
  // Paintable meshes for 3D brush raycasting in Workshop
  paintTargets: { mesh: THREE.Mesh; part: 'head' | 'body' | 'tail' }[];
  // Dynamic textures/materials for disposal
  disposables: {
    geometries: THREE.BufferGeometry[];
    materials: THREE.Material[];
    textures: THREE.Texture[];
  };
  config: CatConfig;
}

function renderCoatTexture(
  config: CatConfig,
  part: 'head' | 'body' | 'tail',
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;

  const baseColor = part === 'tail' ? config.colors.tail : config.colors.body;
  ctx.fillStyle = baseColor;
  ctx.fillRect(0, 0, 256, 256);

  if (!config.isWhiteMold) {
    // Soft plush velvet-fur micro-strokes
    ctx.fillStyle = 'rgba(0,0,0,0.032)';
    for (let i = 0; i < 220; i++) {
      const x = (i * 53) % 256;
      const y = (i * 97) % 256;
      ctx.fillRect(x, y, 2, 6);
    }

    // Breed coat pattern overlays
    if (config.pattern === 'tabby') {
      ctx.fillStyle = 'rgba(48, 26, 12, 0.36)';
      if (part === 'head') {
        // Forehead classic 'M' tabby stripes
        ctx.lineWidth = 7;
        ctx.lineCap = 'round';
        ctx.strokeStyle = 'rgba(54, 28, 12, 0.48)';
        ctx.beginPath();
        ctx.moveTo(100, 56);
        ctx.lineTo(112, 86);
        ctx.lineTo(128, 66);
        ctx.lineTo(144, 86);
        ctx.lineTo(156, 56);
        ctx.stroke();
        // Cheek tabby bars
        for (const dy of [126, 146]) {
          ctx.fillRect(36, dy, 40, 6);
          ctx.fillRect(180, dy, 40, 6);
        }
      } else {
        for (let y = 16; y < 246; y += 28) {
          ctx.fillRect(0, y, 256, 10);
        }
      }
    } else if (config.pattern === 'calico') {
      // Bold stylized calico patches matching reference cat
      ctx.fillStyle = '#e07a26';
      ctx.beginPath();
      ctx.ellipse(68, 86, 54, 46, 0.25, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(202, 182, 46, 38, -0.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#2c2725';
      ctx.beginPath();
      ctx.ellipse(186, 82, 48, 42, -0.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(76, 198, 38, 32, 0.2, 0, Math.PI * 2);
      ctx.fill();
    } else if (config.pattern === 'cow') {
      ctx.fillStyle = '#252328';
      ctx.beginPath();
      ctx.ellipse(76, 74, 48, 38, 0.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.ellipse(190, 174, 52, 42, -0.3, 0, Math.PI * 2);
      ctx.fill();
    } else if (config.pattern === 'point') {
      // Siamese rich chocolate mask centered cleanly around eyes & nose
      if (part === 'head') {
        const grad = ctx.createRadialGradient(128, 138, 16, 128, 138, 76);
        grad.addColorStop(0, config.colors.ears);
        grad.addColorStop(0.68, config.colors.ears);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 256, 256);
      } else if (part === 'tail') {
        ctx.fillStyle = config.colors.ears;
        ctx.fillRect(0, 0, 256, 256);
      }
    } else if (config.pattern === 'tuxedo') {
      // Crisp white tuxedo lower muzzle & chin bib
      ctx.fillStyle = config.colors.belly;
      if (part === 'head') {
        ctx.beginPath();
        ctx.ellipse(128, 172, 60, 44, 0, 0, Math.PI * 2);
        ctx.fill();
      } else if (part === 'body') {
        ctx.beginPath();
        ctx.ellipse(128, 148, 56, 76, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Soft warm cheek blush on head
    if (part === 'head' && config.blush) {
      const drawBlush = (bx: number, by: number) => {
        const g = ctx.createRadialGradient(bx, by, 2, bx, by, 22);
        g.addColorStop(0, 'rgba(244, 124, 134, 0.52)');
        g.addColorStop(1, 'rgba(244, 124, 134, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(bx, by, 22, 0, Math.PI * 2);
        ctx.fill();
      };
      drawBlush(82, 154);
      drawBlush(174, 154);
    }
  }

  // Apply custom freehand workshop brush strokes for this part
  for (const stroke of config.paintStrokes) {
    if (stroke.part !== part) continue;
    ctx.fillStyle = stroke.color;
    ctx.beginPath();
    ctx.arc(stroke.x * 256, (1 - stroke.y) * 256, stroke.radius * 256, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Procedural Chinese Silk Brocade Texture (中式团纹锦缎唐装) inspired by the reference screenshot.
 * Uses player's custom outfitPrimary and outfitTrim colors so all workshop customization shines!
 */
function renderTangSuitTexture(config: CatConfig): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = config.colors.outfitPrimary;
  ctx.fillRect(0, 0, 512, 512);

  if (!config.isWhiteMold) {
    // Subtle vertical woven silk sheen lines
    ctx.fillStyle = 'rgba(255,255,255,0.035)';
    for (let x = 0; x < 512; x += 6) {
      ctx.fillRect(x, 0, 2, 512);
    }

    // Auspicious Chinese coin/cloud brocade medallions (团寿/铜钱暗纹)
    ctx.strokeStyle = 'rgba(255, 240, 200, 0.24)';
    ctx.lineWidth = 2.4;
    const step = 64;
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const cx = col * step + (row % 2 === 0 ? 32 : 0);
        const cy = row * step + 32;
        ctx.beginPath();
        ctx.arc(cx, cy, 20, 0, Math.PI * 2);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, 13, 0, Math.PI * 2);
        ctx.stroke();

        // Inner auspicious square hole (铜钱方孔)
        ctx.strokeRect(cx - 5.5, cy - 5.5, 11, 11);
      }
    }

    // Subtle bottom darker gradient for grounded volume
    const grad = ctx.createLinearGradient(0, 0, 0, 512);
    grad.addColorStop(0, 'rgba(255,255,255,0.08)');
    grad.addColorStop(0.55, 'rgba(0,0,0,0)');
    grad.addColorStop(1, 'rgba(0,0,0,0.22)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 512);

    // Subtle decorative gold piping stripe along lower hem
    ctx.fillStyle = config.colors.outfitTrim;
    ctx.globalAlpha = 0.72;
    ctx.fillRect(0, 476, 512, 12);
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
  const grad = ctx.createRadialGradient(64, 64, 8, 64, 64, 60);
  grad.addColorStop(0, 'rgba(12, 8, 4, 0.55)');
  grad.addColorStop(0.65, 'rgba(12, 8, 4, 0.22)');
  grad.addColorStop(1, 'rgba(12, 8, 4, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

let sharedShadowTex: THREE.CanvasTexture | null = null;
let sharedPawPrintTex: THREE.CanvasTexture | null = null;

/**
 * Construct an expressive, chibi-stylized 10-breed anthropomorphic Chinese Brocade Tang-suit 3D Cat.
 * Modeled closely after the cozy teahouse reference aesthetic: plump round head & cheeks,
 * rich silk brocade Tang jacket with frog buttons, expressive dual-sparkle eyes & :3 mouth,
 * forward-ready plump "cat mangosteen" paws, and smooth S-curved TubeGeometry tail.
 * Bottom-center pivot at y = 0 so it sits flush on floor or wooden stool.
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

  const furRoughness = m.hairless ? 0.62 : 0.86;

  const headTex = renderCoatTexture(config, 'head');
  const bodyTex = renderCoatTexture(config, 'body');
  const tailTex = renderCoatTexture(config, 'tail');
  const suitTex = renderTangSuitTexture(config);
  textures.push(headTex, bodyTex, tailTex, suitTex);

  const headMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: headTex,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.22,
    }),
  );
  const bodyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: bodyTex,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.22,
    }),
  );
  const bellyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.belly,
      roughness: furRoughness + 0.04,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
  const earMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.ears,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.2,
    }),
  );
  const innerEarMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.innerEars,
      roughness: 0.84,
      metalness: 0.0,
      envMapIntensity: 0.16,
    }),
  );
  const limbMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.limbs,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.2,
    }),
  );
  const pawMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.paws,
      roughness: 0.84,
      metalness: 0.0,
      envMapIntensity: 0.18,
    }),
  );
  const padMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.pads,
      roughness: 0.56,
      metalness: 0.0,
      envMapIntensity: 0.24,
    }),
  );
  const tailMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: tailTex,
      roughness: furRoughness,
      metalness: 0.0,
      envMapIntensity: 0.2,
    }),
  );
  const outfitMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: suitTex,
      roughness: 0.68,
      metalness: 0.06,
      envMapIntensity: 0.3,
    }),
  );
  const trimMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.colors.outfitTrim,
      roughness: 0.36,
      metalness: 0.52,
      envMapIntensity: 0.68,
    }),
  );
  const scleraMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xfbf8f2, roughness: 0.24 }));
  const irisMat = trackMat(
    new THREE.MeshStandardMaterial({ color: config.colors.eyes, roughness: 0.2, metalness: 0.08 }),
  );
  const pupilMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x151214, roughness: 0.12 }));
  const catchlightMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xffffff }));
  const noseMat = trackMat(new THREE.MeshStandardMaterial({ color: config.colors.pads, roughness: 0.48 }));
  const darkLineMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x2b1d18, roughness: 0.6 }));

  const root = new THREE.Group();
  const bodyPivot = new THREE.Group();
  root.add(bodyPivot);

  // Soft radial contact shadow flush on floor/stool
  if (!sharedShadowTex) sharedShadowTex = createContactShadowTexture();
  const shadowMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: sharedShadowTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.45,
    }),
  );
  const shadowDisc = new THREE.Mesh(trackGeo(new THREE.CircleGeometry(0.56, 24)), shadowMat);
  shadowDisc.rotation.x = -Math.PI / 2;
  shadowDisc.position.y = 0.014;
  root.add(shadowDisc);

  // ==================== PLUMP ROUND CHIBI TORSO & BROCADE TANG SUIT ====================
  const torsoGroup = new THREE.Group();
  torsoGroup.position.set(0, 0.45, 0);
  bodyPivot.add(torsoGroup);

  const [bx, by, bz] = m.bodyScale;

  // Sculpted LatheGeometry plump teardrop/pear Tang-suit silhouette (like reference screenshot!)
  const jacketPoints = [
    new THREE.Vector2(0.0, -0.31 * by),
    new THREE.Vector2(0.21 * bx, -0.30 * by),
    new THREE.Vector2(0.31 * bx, -0.22 * by),
    new THREE.Vector2(0.335 * bx, -0.09 * by),
    new THREE.Vector2(0.315 * bx, 0.06 * by),
    new THREE.Vector2(0.26 * bx, 0.18 * by),
    new THREE.Vector2(0.19 * bx, 0.25 * by),
    new THREE.Vector2(0.0, 0.26 * by),
  ];
  const jacketGeo = trackGeo(new THREE.LatheGeometry(jacketPoints, 26));
  const jacketMesh = new THREE.Mesh(jacketGeo, outfitMat);
  jacketMesh.scale.set(1, 1, bz / bx);
  jacketMesh.castShadow = true;
  jacketMesh.receiveShadow = true;
  torsoGroup.add(jacketMesh);

  // Paintable underlying upper-body fur neck/shoulder dome (keeps workshop 'body' painting alive!)
  const torsoFurDome = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.22, 18, 14)), bodyMat);
  torsoFurDome.scale.set(bx * 0.92, by * 0.72, bz * 0.92);
  torsoFurDome.position.set(0, 0.21 * by, 0);
  torsoGroup.add(torsoFurDome);
  paintTargets.push({ mesh: torsoFurDome, part: 'body' });

  // Stand-up Mandarin collar (立领) with gold piping
  const collarBase = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.185 * bx, 0.21 * bx, 0.085, 22, 1, true)),
    outfitMat,
  );
  collarBase.position.set(0, 0.245 * by, 0);
  torsoGroup.add(collarBase);

  const collarRim = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.185 * bx, 0.021, 10, 24)),
    trimMat,
  );
  collarRim.rotation.x = Math.PI / 2;
  collarRim.scale.set(1, bz / bx, 1);
  collarRim.position.set(0, 0.275 * by, 0);
  torsoGroup.add(collarRim);

  // Sculpted central brocade placket & 3 knotted gold frog buttons (盘扣)
  const placket = new THREE.Mesh(
    trackGeo(new THREE.CapsuleGeometry(0.015, 0.37 * by, 6, 8)),
    trimMat,
  );
  placket.position.set(0, -0.02 * by, 0.318 * bz);
  placket.rotation.x = -0.1;
  torsoGroup.add(placket);

  const frogYs = [0.125 * by, 0.005 * by, -0.11 * by];
  const frogZs = [0.304 * bz, 0.332 * bz, 0.326 * bz];
  for (let i = 0; i < 3; i++) {
    const frogGroup = new THREE.Group();
    frogGroup.position.set(0, frogYs[i], frogZs[i]);
    const bar = new THREE.Mesh(trackGeo(new THREE.CapsuleGeometry(0.011, 0.084, 4, 8)), trimMat);
    bar.rotation.z = Math.PI / 2;
    const knotBead = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.019, 10, 8)), trimMat);
    knotBead.position.z = 0.007;
    const leftLoop = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.014, 0.0055, 6, 10)), trimMat);
    leftLoop.position.x = -0.042;
    const rightLoop = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.014, 0.0055, 6, 10)), trimMat);
    rightLoop.position.x = 0.042;
    frogGroup.add(bar, knotBead, leftLoop, rightLoop);
    torsoGroup.add(frogGroup);
  }

  // Fluffy plush neck ruff for long-haired breeds (Ragdoll & Maine Coon)
  if (m.neckFluff >= 0.7) {
    const ruffCount = 12;
    const ruffRadius = 0.205 * bx;
    for (let i = 0; i < ruffCount; i++) {
      const a = (i / ruffCount) * Math.PI * 2;
      const puff = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.062, 10, 10)), bellyMat);
      puff.scale.set(1.08, 0.72, 0.92);
      puff.position.set(
        Math.cos(a) * ruffRadius,
        0.245 * by - Math.cos(a * 2) * 0.01,
        Math.sin(a) * ruffRadius * 0.9 + 0.025,
      );
      torsoGroup.add(puff);
    }
  }

  // ==================== EXPRESSIVE CHIBI HEAD (REFERENCE STYLE) ====================
  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.44 * by + 0.06, 0.02);
  torsoGroup.add(headGroup);

  const [hx, hy, hz] = m.headScale;
  // Seamless plump oblate chibi cat cranium (smooth silhouette — zero bumpy cheek seams!)
  const headMesh = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.285, 28, 22)), headMat);
  headMesh.scale.set(hx * 1.12, hy * 0.95, hz * 1.0);
  headMesh.rotation.y = -Math.PI / 2; // Center UV front face on +Z
  headMesh.castShadow = true;
  headGroup.add(headMesh);
  paintTargets.push({ mesh: headMesh, part: 'head' });

  // Soft front muzzle pillows flush against lower front face
  for (const side of [-1, 1]) {
    const muzzle = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.064, 14, 12)), bellyMat);
    muzzle.position.set(side * 0.056 * hx, -0.054 * hy, 0.266 * hz + 0.005);
    muzzle.scale.set(1.16, 0.84, 0.68);
    headGroup.add(muzzle);
  }

  // Cute glossy rounded-triangle nose sitting proudly on front of muzzle
  const nose = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.026, 0.025, 3)), noseMat);
  nose.rotation.x = Math.PI * 0.5;
  nose.rotation.z = Math.PI;
  nose.position.set(0, -0.02 * hy, 0.285 * hz + 0.032);
  headGroup.add(nose);

  // Sweet ':3' cat smile curve directly below nose
  for (const side of [-1, 1]) {
    const smileArc = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.029, 0.006, 6, 12, Math.PI * 0.82)),
      darkLineMat,
    );
    smileArc.position.set(side * 0.028 * hx, -0.056 * hy, 0.285 * hz + 0.022);
    smileArc.rotation.z = Math.PI * 1.09;
    smileArc.rotation.y = side * 0.16;
    headGroup.add(smileArc);
  }

  // Crisp whiskers (3 per cheek, light tone on dark fur and dark tone on light fur!)
  const isDarkCoat =
    !config.isWhiteMold &&
    (config.colors.body.toLowerCase().startsWith('#1') || config.colors.body.toLowerCase().startsWith('#2'));
  const whiskerMat = trackMat(
    new THREE.MeshBasicMaterial({ color: isDarkCoat ? 0xebe4d8 : 0x3b2c22 }),
  );
  const whiskerGeo = trackGeo(new THREE.CylinderGeometry(0.0038, 0.002, 0.15, 5));
  for (const side of [-1, 1]) {
    for (let w = -1; w <= 1; w++) {
      const wh = new THREE.Mesh(whiskerGeo, whiskerMat);
      wh.position.set(side * 0.2 * hx, -0.045 * hy + w * 0.024, 0.215 * hz);
      wh.rotation.z = side * (Math.PI / 2 + w * 0.16);
      wh.rotation.y = -side * 0.26;
      headGroup.add(wh);
    }
  }

  // Big Expressive Stylized Eyes seated cleanly ON the front ellipsoid surface (never buried on any breed!)
  const buildEye = (side: number) => {
    const eyeGroup = new THREE.Group();
    eyeGroup.position.set(side * 0.114 * hx, 0.038 * hy, 0.278 * hz + 0.008);
    eyeGroup.rotation.y = side * 0.24;

    // Dark eyelash rim behind sclera
    const rim = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.068, 16, 14)), darkLineMat);
    rim.scale.set(1.06, 1.06, 0.44);
    rim.position.z = -0.004;
    eyeGroup.add(rim);

    const sclera = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.062, 16, 14)), scleraMat);
    sclera.scale.set(1.02, 1.04, 0.52);
    eyeGroup.add(sclera);

    const iris = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.048, 14, 12)), irisMat);
    iris.scale.set(1.0, 1.04, 0.44);
    iris.position.z = 0.021;
    eyeGroup.add(iris);

    const pupil = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.028, 12, 10)), pupilMat);
    pupil.scale.set(0.76, 1.15, 0.34);
    pupil.position.z = 0.036;
    eyeGroup.add(pupil);

    // Dual sparkle catchlights (big top-left + tiny bottom-right)
    const shineBig = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.012, 8, 8)), catchlightMat);
    shineBig.position.set(0.015, 0.018, 0.046);
    const shineSmall = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.006, 6, 6)), catchlightMat);
    shineSmall.position.set(-0.014, -0.014, 0.045);
    eyeGroup.add(shineBig, shineSmall);

    // Upper eyelid cap for natural blinking & squinting
    const lidGeo = trackGeo(
      new THREE.SphereGeometry(0.072, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.54),
    );
    const lid = new THREE.Mesh(lidGeo, headMat);
    lid.scale.set(1.06, 1.08, 0.64);
    lid.rotation.x = -Math.PI * 0.6;
    eyeGroup.add(lid);

    headGroup.add(eyeGroup);
    return lid;
  };
  const leftEyelid = buildEye(-1);
  const rightEyelid = buildEye(1);

  // Signature subtle teahouse scholar glasses for Siamese (matching reference!)
  if (!config.isWhiteMold && spec.id === 'siamese') {
    const glassesMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xd9ad54, roughness: 0.28, metalness: 0.82 }),
    );
    const leftLens = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.074, 0.0075, 8, 20)), glassesMat);
    leftLens.position.set(-0.114 * hx, 0.038 * hy, 0.285 * hz + 0.056);
    leftLens.rotation.y = -0.22;
    const rightLens = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.074, 0.0075, 8, 20)), glassesMat);
    rightLens.position.set(0.114 * hx, 0.038 * hy, 0.285 * hz + 0.056);
    rightLens.rotation.y = 0.22;
    const bridge = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.072, 0.009, 0.009)), glassesMat);
    bridge.position.set(0, 0.044 * hy, 0.285 * hz + 0.07);
    headGroup.add(leftLens, rightLens, bridge);
  }

  // Sculpted Ears (Upright / Sphynx Wide-Set Radar / Ragdoll Delicate Ear Tufts)
  const buildEar = (side: number) => {
    const earPivot = new THREE.Group();
    earPivot.position.set(side * 0.168 * hx, 0.2 * hy, -0.01);
    earPivot.rotation.z = -side * (0.2 + m.earFlare);

    const outer = new THREE.Mesh(
      trackGeo(new THREE.ConeGeometry(m.earWidth * 0.6, m.earHeight * 1.0, 14)),
      earMat,
    );
    outer.position.y = m.earHeight * 0.44;
    outer.scale.set(1, 1, 0.62);
    earPivot.add(outer);

    const inner = new THREE.Mesh(
      trackGeo(new THREE.ConeGeometry(m.earWidth * 0.36, m.earHeight * 0.72, 12)),
      innerEarMat,
    );
    inner.position.set(0, m.earHeight * 0.4, 0.038);
    inner.scale.set(1, 1, 0.4);
    earPivot.add(inner);

    if (m.earTuft) {
      const tuft = new THREE.Mesh(
        trackGeo(new THREE.ConeGeometry(0.028, 0.095, 6)),
        earMat,
      );
      tuft.position.set(0, m.earHeight * 0.96, 0);
      earPivot.add(tuft);
    }

    headGroup.add(earPivot);
    return earPivot;
  };
  const leftEar = buildEar(-1);
  const rightEar = buildEar(1);

  // ==================== IMPACT & EMOTE VFX ATTACHMENTS ON HEAD ====================
  if (!sharedPawPrintTex) sharedPawPrintTex = createPawPrintTexture();
  const pawPrintMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: sharedPawPrintTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.92,
    }),
  );
  const cheekPawPrint = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.17, 0.17)), pawPrintMat);
  cheekPawPrint.position.set(0.2 * hx, -0.02 * hy, 0.28 * hz);
  cheekPawPrint.rotation.y = 0.55;
  cheekPawPrint.visible = false;
  headGroup.add(cheekPawPrint);

  const dizzyStars = new THREE.Group();
  dizzyStars.position.set(0, 0.44 * hy, 0);
  dizzyStars.visible = false;
  const starMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xffd54a }));
  const starGeo = trackGeo(new THREE.OctahedronGeometry(0.048, 0));
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2;
    const star = new THREE.Mesh(starGeo, starMat);
    star.position.set(Math.cos(a) * 0.26, 0, Math.sin(a) * 0.26);
    dizzyStars.add(star);
  }
  headGroup.add(dizzyStars);

  const angerMark = new THREE.Group();
  angerMark.position.set(0.24 * hx, 0.28 * hy, 0.2 * hz);
  angerMark.visible = false;
  const angerMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xe63946 }));
  const bar1 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.09, 0.022, 0.022)), angerMat);
  bar1.rotation.z = Math.PI / 4;
  const bar2 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.09, 0.022, 0.022)), angerMat);
  bar2.rotation.z = -Math.PI / 4;
  angerMark.add(bar1, bar2);
  headGroup.add(angerMark);

  const heartMark = new THREE.Group();
  heartMark.position.set(0, 0.46 * hy, 0.06);
  heartMark.visible = false;
  const heartMat = trackMat(new THREE.MeshBasicMaterial({ color: 0xff5c8a }));
  const hLeft = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.055, 10, 10)), heartMat);
  hLeft.position.set(-0.042, 0.02, 0);
  const hRight = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.055, 10, 10)), heartMat);
  hRight.position.set(0.042, 0.02, 0);
  const hTip = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.082, 0.11, 8)), heartMat);
  hTip.rotation.x = Math.PI;
  hTip.position.set(0, -0.045, 0);
  heartMark.add(hLeft, hRight, hTip);
  headGroup.add(heartMark);

  // ==================== ARMS & PLUMP "CAT MANGOSTEEN" PAWS (猫山竹前爪) ====================
  const buildArm = (side: number) => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * (0.335 * bx), 0.12 * by, 0.06);

    // Wide flared brocade Tang-suit sleeve angled naturally forward toward the table
    const sleeve = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.085 * m.limbThickness, 0.115 * m.limbThickness, 0.24, 14)),
      outfitMat,
    );
    sleeve.position.set(0, -0.08, 0.08);
    sleeve.rotation.x = -0.82;
    sleeve.castShadow = true;
    armPivot.add(sleeve);

    // Gold embroidered sleeve cuff ring
    const cuff = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.11 * m.limbThickness, 0.02, 8, 18)),
      trimMat,
    );
    cuff.position.set(0, -0.155, 0.165);
    cuff.rotation.x = Math.PI / 2 - 0.82;
    armPivot.add(cuff);

    // Short plush wrist fur peeking out of cuff
    const forearm = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.066 * m.limbThickness, 0.072 * m.limbThickness, 0.11, 12)),
      limbMat,
    );
    forearm.position.set(0, -0.185, 0.21);
    forearm.rotation.x = -0.98;
    armPivot.add(forearm);

    // Plump "Cat Mangosteen" Paw (饱满圆润4趾肉垫猫山竹爪)
    const pawGroup = new THREE.Group();
    pawGroup.position.set(0, -0.215, 0.275);
    armPivot.add(pawGroup);

    const palm = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.084 * m.limbThickness, 14, 12)),
      pawMat,
    );
    palm.scale.set(1.08, 0.84, 1.12);
    pawGroup.add(palm);

    // 4 chubby rounded mangosteen toes + cute colored toe beans!
    const toeOffsets = [-0.05, -0.017, 0.017, 0.05];
    const toeGeo = trackGeo(new THREE.SphereGeometry(0.028 * m.limbThickness, 10, 8));
    const toePadGeo = trackGeo(new THREE.SphereGeometry(0.016 * m.limbThickness, 8, 6));
    for (let i = 0; i < 4; i++) {
      const tx = toeOffsets[i] * m.limbThickness;
      const tz = (i === 1 || i === 2 ? 0.068 : 0.05) * m.limbThickness;
      const toe = new THREE.Mesh(toeGeo, pawMat);
      toe.position.set(tx, -0.012, tz);
      toe.scale.set(0.96, 0.88, 1.14);
      pawGroup.add(toe);

      const tPad = new THREE.Mesh(toePadGeo, padMat);
      tPad.position.set(tx, -0.034, tz + 0.008);
      pawGroup.add(tPad);
    }

    const mainPad = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.038 * m.limbThickness, 10, 8)),
      padMat,
    );
    mainPad.scale.set(1.15, 0.56, 0.96);
    mainPad.position.set(0, -0.05, 0.008);
    pawGroup.add(mainPad);

    torsoGroup.add(armPivot);
    return armPivot;
  };
  const leftArm = buildArm(-1);
  const rightArm = buildArm(1);

  // ==================== HIND LEGS ====================
  const buildLeg = (side: number) => {
    const legPivot = new THREE.Group();
    legPivot.position.set(side * 0.16 * bx, 0.22, 0.03);

    const thigh = new THREE.Mesh(
      trackGeo(new THREE.CapsuleGeometry(0.074 * m.limbThickness, 0.14, 6, 10)),
      limbMat,
    );
    thigh.position.set(0, -0.09, 0.02);
    legPivot.add(thigh);

    const foot = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.08 * m.limbThickness, 12, 10)),
      pawMat,
    );
    foot.scale.set(0.96, 0.65, 1.28);
    foot.position.set(0, -0.19, 0.07);
    legPivot.add(foot);

    bodyPivot.add(legPivot);
    return legPivot;
  };
  const leftLeg = buildLeg(-1);
  const rightLeg = buildLeg(1);

  // ==================== SMOOTH S-CURVED SCULPTED TAIL (TubeGeometry) ====================
  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, -0.2 * by, -0.3 * bz);
  torsoGroup.add(tailPivot);

  const tLen = m.tailLength;
  const tailCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.04, -tLen * 0.34),
    new THREE.Vector3(0, tLen * 0.24, -tLen * 0.62),
    new THREE.Vector3(0, tLen * 0.56, -tLen * 0.72),
  ]);
  const tailTube = new THREE.Mesh(
    trackGeo(new THREE.TubeGeometry(tailCurve, 18, m.tailThickness * 0.76, 10, false)),
    tailMat,
  );
  tailTube.castShadow = true;
  tailPivot.add(tailTube);
  paintTargets.push({ mesh: tailTube, part: 'tail' });

  const tailTip = new THREE.Group();
  tailTip.position.set(0, tLen * 0.56, -tLen * 0.72);
  tailPivot.add(tailTip);

  const tailTipCap = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(m.tailThickness * 0.84, 10, 10)),
    tailMat,
  );
  tailTipCap.scale.set(1, 1.15, 1);
  tailTip.add(tailTipCap);

  // Invisible simplified proxy cylinder for fast raycasting clicks on 3D opponent cats
  const hitProxy = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.45, 0.45, 1.42, 10)),
    trackMat(new THREE.MeshBasicMaterial({ visible: false })),
  );
  hitProxy.position.y = 0.72;
  hitProxy.name = 'cat_hit_proxy';
  root.add(hitProxy);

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
    paintTargets,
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
 * Animate calm idle breathing, blinking, gentle paw sway, and smooth curved tail wag.
 */
export function updateCatIdleAnimation(
  rig: CatRig,
  elapsed: number,
  phaseOffset: number,
  seated: boolean,
): void {
  const t = elapsed + phaseOffset;

  // Cozy breathing & slight head bob
  rig.torsoGroup.scale.y = 1 + Math.sin(t * 2.1) * 0.016;
  rig.headGroup.rotation.z = Math.sin(t * 1.05) * 0.032;

  // Natural blinking every ~4 seconds
  const blinkCycle = t % 4.1;
  const blinkAmt =
    blinkCycle > 3.92 ? Math.sin(((blinkCycle - 3.92) / 0.18) * Math.PI) : 0;
  const lidAngle = -Math.PI * 0.56 + blinkAmt * Math.PI * 0.54;
  rig.leftEyelid.rotation.x = lidAngle;
  rig.rightEyelid.rotation.x = lidAngle;

  // Graceful curved tail wag
  rig.tailPivot.rotation.y = Math.sin(t * 2.2) * 0.3;
  rig.tailTip.rotation.z = Math.sin(t * 2.2 - 0.6) * 0.22;

  // Seated table-ready arm posture vs standing posture
  if (seated) {
    rig.leftLeg.rotation.x = -1.15;
    rig.rightLeg.rotation.x = -1.15;
    rig.leftArm.rotation.x = -0.18 + Math.sin(t * 1.9) * 0.04;
    rig.rightArm.rotation.x = -0.18 + Math.cos(t * 1.9) * 0.04;
    rig.leftArm.rotation.z = 0.08;
    rig.rightArm.rotation.z = -0.08;
  } else {
    rig.leftLeg.rotation.x = 0;
    rig.rightLeg.rotation.x = 0;
    rig.leftArm.rotation.x = 0.24;
    rig.rightArm.rotation.x = 0.24;
    rig.leftArm.rotation.z = 0;
    rig.rightArm.rotation.z = 0;
  }
}
