import * as THREE from 'three';
import { getSpectatorSeatPose } from '../shared/matchConfig';

export interface TeahouseRefs {
  root: THREE.Group;
  tableTopY: number;
  floorMesh: THREE.Mesh;
  centerDialCanvas: HTMLCanvasElement;
  centerDialTexture: THREE.CanvasTexture;
  diceMeshes: [THREE.Mesh, THREE.Mesh];
  teacups: THREE.Group[]; // index 0..3 matching local rotated seats (0=bottom, 1=right, 2=top, 3=left)
  lanterns: THREE.Group[];
  updateCenterDial: (round: number, remaining: number, activeSeat: number, kamoMode: boolean) => void;
  setDiceValues: (d1: number, d2: number) => void;
  triggerDiceRoll: (d1: number, d2: number) => void;
  updateDiceRoll: (dt: number) => void;
  dispose: () => void;
}

/**
 * Warm muted horizontal walnut floor planks matching the cozy reference teahouse.
 */
function createWoodPlankTexture(): { colorTex: THREE.CanvasTexture; bumpTex: THREE.CanvasTexture } {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#4c3e35';
  ctx.fillRect(0, 0, 512, 512);

  const plankH = 64;
  for (let row = 0; row < 8; row++) {
    const y = row * plankH;
    const tone = 72 + ((row * 13) % 14);
    ctx.fillStyle = `rgb(${tone + 14}, ${tone + 1}, ${tone - 10})`;
    ctx.fillRect(0, y + 2, 512, plankH - 3);

    // Horizontal brushed wood fibers
    ctx.strokeStyle = 'rgba(30, 20, 14, 0.22)';
    ctx.lineWidth = 1.4;
    for (let g = 0; g < 7; g++) {
      ctx.beginPath();
      const gy = y + 7 + g * 8;
      ctx.moveTo(0, gy);
      ctx.bezierCurveTo(170, gy + 2.5, 340, gy - 2.5, 512, gy);
      ctx.stroke();
    }

    // Plank seam
    ctx.fillStyle = '#2d221b';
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

/**
 * Rich striped rosewood / mahogany wood-grain texture for the carved table rails (like reference!).
 */
function createMahoganyGrainTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext('2d')!;

  const baseGrad = ctx.createLinearGradient(0, 0, 0, 128);
  baseGrad.addColorStop(0, '#783c26');
  baseGrad.addColorStop(0.32, '#8b4a30');
  baseGrad.addColorStop(0.68, '#6c331e');
  baseGrad.addColorStop(1, '#582716');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, 512, 128);

  // Flowing dark & amber rosewood grain streaks
  for (let i = 0; i < 34; i++) {
    const y = (i / 34) * 128;
    const isHighlight = i % 4 === 0;
    ctx.strokeStyle = isHighlight
      ? 'rgba(182, 114, 72, 0.28)'
      : 'rgba(42, 16, 8, 0.36)';
    ctx.lineWidth = isHighlight ? 2.2 : 1.8 + (i % 3);
    ctx.beginPath();
    ctx.moveTo(0, y);
    const wave = ((i % 5) - 2) * 3.5;
    ctx.bezierCurveTo(160, y + wave, 350, y - wave, 512, y);
    ctx.stroke();
  }

  // Subtle top/bottom beveled highlight border along rail length
  ctx.fillStyle = 'rgba(210, 148, 102, 0.22)';
  ctx.fillRect(0, 4, 512, 3);
  ctx.fillStyle = 'rgba(32, 12, 6, 0.4)';
  ctx.fillRect(0, 122, 512, 6);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

/**
 * Sage-emerald matte velvet tabletop baize with delicate gold double-border & center dial halo (like reference!).
 */
function createFeltTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;

  // Soft warm radial felt vignette
  const grad = ctx.createRadialGradient(256, 256, 40, 256, 256, 360);
  grad.addColorStop(0, '#367e5f');
  grad.addColorStop(0.7, '#2d6f53');
  grad.addColorStop(1, '#235a43');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 512);

  // Subtle matte felt wool micro-grain
  for (let i = 0; i < 3600; i++) {
    const x = (i * 73) % 512;
    const y = (i * 119) % 512;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.026)' : 'rgba(0,0,0,0.04)';
    ctx.fillRect(x, y, 2, 2);
  }

  // Refined Chinese gold inner framing lines
  ctx.strokeStyle = 'rgba(218, 186, 114, 0.38)';
  ctx.lineWidth = 3;
  ctx.strokeRect(16, 16, 480, 480);

  ctx.strokeStyle = 'rgba(218, 186, 114, 0.22)';
  ctx.lineWidth = 1.6;
  ctx.strokeRect(24, 24, 464, 464);

  // Delicate center concentric gold circle surrounding the electric dial (matches reference!)
  ctx.strokeStyle = 'rgba(218, 186, 114, 0.34)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(256, 256, 86, 0, Math.PI * 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Painted 6-face ivory die face texture with authentic Chinese red (1 & 4) and charcoal (2, 3, 5, 6) pips.
 */
function createDieFaceTexture(pips: number): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#f2ece0';
  ctx.fillRect(0, 0, 64, 64);

  ctx.strokeStyle = '#d3c9b4';
  ctx.lineWidth = 4;
  ctx.strokeRect(2, 2, 60, 60);

  const isRed = pips === 1 || pips === 4;
  ctx.fillStyle = isRed ? '#c83428' : '#25211e';
  const r = pips === 1 ? 10 : 6.2;

  const coords: Record<number, [number, number][]> = {
    1: [[32, 32]],
    2: [[18, 18], [46, 46]],
    3: [[16, 16], [32, 32], [48, 48]],
    4: [[18, 18], [46, 18], [18, 46], [46, 46]],
    5: [[17, 17], [47, 17], [32, 32], [17, 47], [47, 47]],
    6: [[18, 15], [46, 15], [18, 32], [46, 32], [18, 49], [46, 49]],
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
  ctx.fillStyle = '#2a120c';
  ctx.fillRect(0, 0, 512, 160);
  ctx.strokeStyle = '#d4aa55';
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, 492, 140);

  ctx.fillStyle = '#e8c46f';
  ctx.font = '900 72px "Noto Serif SC", "Songti SC", serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('岳 麓 茶 馆', 256, 82);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function drawCenterDial(
  canvas: HTMLCanvasElement,
  round: number,
  remaining: number,
  activeSeat: number,
  kamoMode: boolean,
): void {
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#272321';
  ctx.fillRect(0, 0, 256, 256);

  // Double gold bevel frame (matches reference screenshot center square!)
  ctx.strokeStyle = '#d3b267';
  ctx.lineWidth = 10;
  ctx.strokeRect(8, 8, 240, 240);

  ctx.strokeStyle = '#8b6d33';
  ctx.lineWidth = 3;
  ctx.strokeRect(20, 20, 216, 216);

  // Subtle wind indicator bar on the active turn edge
  const edgeBars: [number, number, number, number][] = [
    [56, 232, 144, 8], // 0: bottom
    [232, 56, 8, 144], // 1: right
    [56, 16, 144, 8], // 2: top
    [16, 56, 8, 144], // 3: left
  ];
  const bar = edgeBars[activeSeat] ?? edgeBars[0];
  ctx.fillStyle = '#f3cb68';
  ctx.fillRect(bar[0], bar[1], bar[2], bar[3]);

  // Crisp round header & giant wall remaining counter
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#d8bc7d';
  ctx.font = 'bold 26px "Noto Serif SC", "Noto Sans SC", sans-serif';
  ctx.fillText(`东风${Math.max(1, round)}局`, 128, 96);

  ctx.fillStyle = '#f8f0dc';
  ctx.font = '900 66px monospace';
  ctx.fillText(String(remaining), 128, 154);

  ctx.fillStyle = kamoMode ? '#e68c74' : '#8fd0a8';
  ctx.font = 'bold 17px "Noto Sans SC", sans-serif';
  ctx.fillText(kamoMode ? '卡摸' : '常规', 128, 204);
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

  // ==================== FLOOR & ARCHITECTURE (18m x 18m Warm Teahouse) ====================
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
      envMapIntensity: 0.18,
    }),
  );
  const floorMesh = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(18, 18)), floorMat);
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.receiveShadow = true;
  floorMesh.name = 'teahouse_floor';
  root.add(floorMesh);

  // Subtle dark teahouse walls & clean timber trim beams matching reference backdrop
  const wallMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x352a22,
      roughness: 0.92,
      metalness: 0,
      envMapIntensity: 0.08,
    }),
  );
  const wainscotMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x291f18,
      roughness: 0.84,
      metalness: 0.03,
      envMapIntensity: 0.1,
    }),
  );
  const timberMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x5c3420,
      roughness: 0.62,
      metalness: 0.05,
      envMapIntensity: 0.25,
    }),
  );
  const brassMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xd9b864,
      roughness: 0.34,
      metalness: 0.78,
      envMapIntensity: 0.82,
    }),
  );

  const wallH = 6.2;
  const roomHalf = 8.4;
  const wallPositions: { pos: [number, number, number]; rotY: number }[] = [
    { pos: [0, wallH / 2, -roomHalf], rotY: 0 },
    { pos: [0, wallH / 2, roomHalf], rotY: Math.PI },
    { pos: [-roomHalf, wallH / 2, 0], rotY: Math.PI / 2 },
    { pos: [roomHalf, wallH / 2, 0], rotY: -Math.PI / 2 },
  ];

  const wallGeo = trackGeo(new THREE.PlaneGeometry(roomHalf * 2, wallH));
  const wainscotGeo = trackGeo(new THREE.BoxGeometry(roomHalf * 2, 1.25, 0.12));
  const beamGeo = trackGeo(new THREE.BoxGeometry(roomHalf * 2, 0.11, 0.14));
  const latticeGlowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xe2be82,
      emissive: 0xc2883a,
      emissiveIntensity: 0.28,
      roughness: 0.94,
      envMapIntensity: 0.06,
    }),
  );

  for (let wi = 0; wi < wallPositions.length; wi++) {
    const w = wallPositions[wi];
    const wg = new THREE.Group();
    wg.position.set(...w.pos);
    wg.rotation.y = w.rotY;

    const plane = new THREE.Mesh(wallGeo, wallMat);
    wg.add(plane);

    const wainscot = new THREE.Mesh(wainscotGeo, wainscotMat);
    wainscot.position.set(0, -wallH / 2 + 0.625, 0.05);
    wg.add(wainscot);

    // Horizontal architectural timber rail across wall (clean reference line right behind the top cat!)
    const wallBeam = new THREE.Mesh(beamGeo, timberMat);
    wallBeam.position.set(0, wi === 0 ? -1.18 : -0.55, 0.12);
    wg.add(wallBeam);

    // Warm shoji lattice windows (centered prominently on north wall directly behind top cat like reference!)
    const windowXs = wi === 0 ? [0] : [-4.2, 4.2];
    for (const wx of windowXs) {
      const isNorthCenter = wi === 0 && wx === 0;
      const winW = isNorthCenter ? 5.6 : 2.6;
      const winH = isNorthCenter ? 1.85 : 2.1;
      const winY = isNorthCenter ? -1.12 : 0.62;

      const winPanel = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(winW, winH)), latticeGlowMat);
      winPanel.position.set(wx, winY, 0.04);
      wg.add(winPanel);

      const frame = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(winW + 0.18, winH + 0.18, 0.09)), timberMat);
      frame.position.set(wx, winY, 0.01);
      wg.add(frame);

      const vCols = isNorthCenter ? [-2.1, -1.4, -0.7, 0, 0.7, 1.4, 2.1] : [-0.65, 0, 0.65];
      for (const lx of vCols) {
        const mullion = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.055, winH, 0.08)), timberMat);
        mullion.position.set(wx + lx, winY, 0.06);
        wg.add(mullion);
      }
      for (const ly of [-winH * 0.28, 0, winH * 0.28]) {
        const bar = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(winW, 0.055, 0.08)), timberMat);
        bar.position.set(wx, winY + ly, 0.06);
        wg.add(bar);
      }
    }
    root.add(wg);
  }

  // Timber Corner Pillars
  const pillarGeo = trackGeo(new THREE.CylinderGeometry(0.24, 0.28, wallH, 12));
  for (const px of [-7.9, 7.9]) {
    for (const pz of [-7.9, 7.9]) {
      const pillar = new THREE.Mesh(pillarGeo, timberMat);
      pillar.position.set(px, wallH / 2, pz);
      root.add(pillar);
    }
  }

  // Calligraphy Plaque ("岳麓茶馆") high on North Wall
  const plaqueTex = createPlaqueTexture();
  textures.push(plaqueTex);
  const plaqueMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: plaqueTex,
      roughness: 0.55,
      metalness: 0.15,
    }),
  );
  const plaque = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(3.2, 1.0, 0.12)), [
    timberMat,
    timberMat,
    timberMat,
    timberMat,
    plaqueMat,
    timberMat,
  ]);
  plaque.position.set(0, 5.25, -roomHalf + 0.14);
  root.add(plaque);

  // Chinese Folding Ink-Painting Screens in far corners (unobtrusive in classic view, rich in panoramic/roaming)
  const screenTex = createScreenInkTexture();
  textures.push(screenTex);
  const screenFaceMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: screenTex,
      roughness: 0.9,
      metalness: 0,
    }),
  );
  const buildFoldingScreen = (x: number, z: number, rotY: number) => {
    const sg = new THREE.Group();
    sg.position.set(x, 0, z);
    sg.rotation.y = rotY;
    const angles = [-0.28, 0.18, -0.22, 0.25];
    for (let i = 0; i < 4; i++) {
      const panel = new THREE.Group();
      panel.position.set((i - 1.5) * 0.72, 1.32, (i % 2) * 0.12);
      panel.rotation.y = angles[i];
      const frame = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.74, 2.64, 0.05)), timberMat);
      const art = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.62, 2.38)), screenFaceMat);
      art.position.z = 0.028;
      panel.add(frame, art);
      sg.add(panel);
    }
    root.add(sg);
  };
  buildFoldingScreen(-6.2, -6.4, 0.55);
  buildFoldingScreen(6.2, -6.4, -0.55);

  // Hanging Warm Paper Lanterns
  const lanterns: THREE.Group[] = [];
  const lanternBodyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xd94826,
      emissive: 0xe67222,
      emissiveIntensity: 0.78,
      roughness: 0.74,
    }),
  );
  const lanternCoords: [number, number][] = [
    [-4.6, -4.6],
    [4.6, -4.6],
    [-4.6, 4.6],
    [4.6, 4.6],
  ];
  for (const [lx, lz] of lanternCoords) {
    const lg = new THREE.Group();
    lg.position.set(lx, 5.6, lz);
    const cord = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.015, 0.015, 1.1, 6)), timberMat);
    cord.position.y = -0.55;
    lg.add(cord);

    const body = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.3, 14, 12)), lanternBodyMat);
    body.scale.set(1.0, 1.18, 1.0);
    body.position.y = -1.25;
    lg.add(body);

    const topCap = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.13, 0.17, 0.08, 12)), brassMat);
    topCap.position.y = -0.9;
    const botCap = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.15, 0.11, 0.08, 12)), brassMat);
    botCap.position.y = -1.6;
    const tassel = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.048, 0.26, 8)), lanternBodyMat);
    tassel.position.y = -1.78;
    lg.add(topCap, botCap, tassel);

    const pLight = new THREE.PointLight(0xffaa58, 1.15, 13, 1.8);
    pLight.position.y = -1.3;
    lg.add(pLight);

    root.add(lg);
    lanterns.push(lg);
  }

  // ==================== REDESIGNED 3D ROSEWOOD MAHOGANY MAHJONG TABLE ====================
  const tableTopY = 1.05;
  const tableGroup = new THREE.Group();
  root.add(tableGroup);

  const mahoganyTex = createMahoganyGrainTexture();
  mahoganyTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(mahoganyTex);

  const mahoganyRailMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: mahoganyTex,
      roughness: 0.46,
      metalness: 0.05,
      envMapIntensity: 0.34,
    }),
  );
  const mahoganyDarkMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x4d2113,
      roughness: 0.56,
      metalness: 0.05,
      envMapIntensity: 0.26,
    }),
  );

  // Pedestal base, sculpted apron skirt & under-table chassis
  const plinth = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.76, 0.92, 0.14, 8)), mahoganyDarkMat);
  plinth.position.y = 0.07;
  const column = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.38, 0.48, 0.72, 8)), mahoganyDarkMat);
  column.position.y = 0.5;
  const underBox = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.56, 0.2, 2.56)), mahoganyDarkMat);
  underBox.position.y = 0.91;
  underBox.castShadow = true;
  underBox.receiveShadow = true;
  tableGroup.add(plinth, column, underBox);

  // Tiered Beveled Rosewood Rim Rails (outer width 2.74m, inner well 2.26m -> generous 0.24m wide striped rim!)
  const rimH = 0.125;
  const rimY = tableTopY + 0.02;
  const railLong = trackGeo(new THREE.BoxGeometry(2.74, rimH, 0.24));
  const railSide = trackGeo(new THREE.BoxGeometry(0.24, rimH, 2.26));

  const rimNorth = new THREE.Mesh(railLong, mahoganyRailMat);
  rimNorth.position.set(0, rimY, -1.25);
  const rimSouth = new THREE.Mesh(railLong, mahoganyRailMat);
  rimSouth.position.set(0, rimY, 1.25);
  const rimEast = new THREE.Mesh(railSide, mahoganyRailMat);
  rimEast.position.set(1.25, rimY, 0);
  const rimWest = new THREE.Mesh(railSide, mahoganyRailMat);
  rimWest.position.set(-1.25, rimY, 0);
  [rimNorth, rimSouth, rimEast, rimWest].forEach((r) => {
    r.castShadow = true;
    r.receiveShadow = true;
    tableGroup.add(r);
  });

  // Recessed inner molding lip framing the green felt cleanly (gives rich depth like reference!)
  const lipLong = trackGeo(new THREE.BoxGeometry(2.3, 0.032, 0.035));
  const lipSide = trackGeo(new THREE.BoxGeometry(0.035, 0.032, 2.26));
  const lipCoords: [THREE.BufferGeometry, number, number][] = [
    [lipLong, 0, -1.135],
    [lipLong, 0, 1.135],
    [lipSide, 1.135, 0],
    [lipSide, -1.135, 0],
  ];
  for (const [geo, lx, lz] of lipCoords) {
    const lip = new THREE.Mesh(geo, mahoganyDarkMat);
    lip.position.set(lx, tableTopY + 0.016, lz);
    tableGroup.add(lip);
  }

  // Sculpted Satin-Brass Corner Caps (L-wrapped gold corner plates like the reference screenshot!)
  const cornerCapGeo = trackGeo(new THREE.BoxGeometry(0.28, rimH + 0.018, 0.28));
  const cornerTrimHGeo = trackGeo(new THREE.BoxGeometry(0.36, rimH + 0.014, 0.14));
  const cornerTrimVGeo = trackGeo(new THREE.BoxGeometry(0.14, rimH + 0.014, 0.36));
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const cap = new THREE.Mesh(cornerCapGeo, brassMat);
      cap.position.set(sx * 1.24, rimY + 0.005, sz * 1.24);
      const wingX = new THREE.Mesh(cornerTrimHGeo, brassMat);
      wingX.position.set(sx * 1.16, rimY + 0.004, sz * 1.31);
      const wingZ = new THREE.Mesh(cornerTrimVGeo, brassMat);
      wingZ.position.set(sx * 1.31, rimY + 0.004, sz * 1.16);
      tableGroup.add(cap, wingX, wingZ);
    }
  }

  // Matte Sage-Emerald Velvet Tabletop (strictly matte, zero glare!)
  const feltTex = createFeltTexture();
  feltTex.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(feltTex);
  const feltMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: feltTex,
      roughness: 0.96,
      metalness: 0.0,
      envMapIntensity: 0.08,
    }),
  );
  const feltTop = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(2.26, 2.26)), feltMat);
  feltTop.rotation.x = -Math.PI / 2;
  feltTop.position.y = tableTopY;
  feltTop.receiveShadow = true;
  tableGroup.add(feltTop);

  // Central Electric Control Dial (sleek gold-framed square like reference!)
  const centerDialCanvas = document.createElement('canvas');
  centerDialCanvas.width = 256;
  centerDialCanvas.height = 256;
  drawCenterDial(centerDialCanvas, 1, 55, 0, false);
  const centerDialTexture = new THREE.CanvasTexture(centerDialCanvas);
  centerDialTexture.colorSpace = THREE.SRGBColorSpace;
  centerDialTexture.anisotropy = Math.min(8, maxAnisotropy);
  textures.push(centerDialTexture);

  const dialMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: centerDialTexture,
      roughness: 0.68,
      metalness: 0.08,
      envMapIntensity: 0.2,
    }),
  );
  const dialPlate = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.44, 0.022, 0.44)), [
    brassMat,
    brassMat,
    dialMat,
    mahoganyDarkMat,
    brassMat,
    brassMat,
  ]);
  dialPlate.position.y = tableTopY + 0.011;
  tableGroup.add(dialPlate);

  // Two Painted 6-Face Ivory 3D Dice with real red & charcoal pips!
  const dieFaceOrder = [1, 6, 2, 5, 3, 4];
  const dieMats = dieFaceOrder.map((pips) => {
    const t = createDieFaceTexture(pips);
    textures.push(t);
    return trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: t,
        roughness: 0.72,
        metalness: 0.0,
        envMapIntensity: 0.16,
      }),
    );
  });
  const diceGeo = trackGeo(new THREE.BoxGeometry(0.054, 0.054, 0.054));
  const d1 = new THREE.Mesh(diceGeo, dieMats);
  d1.position.set(-0.14, tableTopY + 0.05, -0.135);
  d1.rotation.y = 0.22;
  d1.castShadow = true;
  const d2 = new THREE.Mesh(diceGeo, dieMats);
  d2.position.set(0.14, tableTopY + 0.05, -0.135);
  d2.rotation.y = -0.18;
  d2.castShadow = true;
  tableGroup.add(d1, d2);

  // ==================== 4 WOODEN STOOLS & SIDE TEA TRAYS WITH CUPS/DISHES ====================
  const stoolSeats: [number, number][] = [
    [0, 1.98],
    [1.98, 0],
    [0, -1.98],
    [-1.98, 0],
  ];
  const stoolTopGeo = trackGeo(new THREE.CylinderGeometry(0.39, 0.36, 0.07, 20));
  const stoolLegGeo = trackGeo(new THREE.CylinderGeometry(0.04, 0.032, 0.62, 8));
  const cushionMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x9c3228, roughness: 0.88 }));
  const cushionGeo = trackGeo(new THREE.CylinderGeometry(0.35, 0.36, 0.055, 20));

  for (const [sx, sz] of stoolSeats) {
    const stool = new THREE.Group();
    stool.position.set(sx, 0, sz);
    const top = new THREE.Mesh(stoolTopGeo, mahoganyDarkMat);
    top.position.y = 0.62;
    const cushion = new THREE.Mesh(cushionGeo, cushionMat);
    cushion.position.y = 0.675;
    stool.add(top, cushion);
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
      const leg = new THREE.Mesh(stoolLegGeo, mahoganyDarkMat);
      leg.position.set(Math.cos(a) * 0.23, 0.31, Math.sin(a) * 0.23);
      stool.add(leg);
    }
    root.add(stool);
  }

  // 4 Fixed Side-Rear Spectator Viewing Stools (观战小方凳，位于每位牌手侧后方)
  const specStoolTopGeo = trackGeo(new THREE.BoxGeometry(0.56, 0.06, 0.56));
  const specCushionGeo = trackGeo(new THREE.BoxGeometry(0.48, 0.045, 0.48));
  const specCushionMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x2f5a46, roughness: 0.9 }));
  const specLegGeo = trackGeo(new THREE.CylinderGeometry(0.032, 0.028, 0.52, 8));
  for (let s = 0; s < 4; s++) {
    const pose = getSpectatorSeatPose(s, 0);
    const spStool = new THREE.Group();
    spStool.position.set(pose.x, 0, pose.z);
    spStool.rotation.y = pose.rotY;
    const spTop = new THREE.Mesh(specStoolTopGeo, mahoganyDarkMat);
    spTop.position.y = 0.52;
    spTop.castShadow = true;
    const spCush = new THREE.Mesh(specCushionGeo, specCushionMat);
    spCush.position.y = 0.565;
    spStool.add(spTop, spCush);
    for (const lx of [-0.2, 0.2]) {
      for (const lz of [-0.2, 0.2]) {
        const leg = new THREE.Mesh(specLegGeo, mahoganyDarkMat);
        leg.position.set(lx, 0.26, lz);
        spStool.add(leg);
      }
    }
    root.add(spStool);
  }

  // Clean side tea stands at back-left & back-right flanks matching the reference screenshot!
  // Front rosewood corners stay 100% pure & unobstructed like the reference!
  const sideStandGeo = trackGeo(new THREE.BoxGeometry(0.44, 0.04, 0.44));
  const standPositions: [number, number][] = [
    [-1.64, -1.16],
    [1.64, -1.16],
    [0.92, -1.78],
    [1.82, 1.82],
    [-1.82, 1.82],
  ];
  for (const [tx, tz] of standPositions) {
    const stand = new THREE.Mesh(sideStandGeo, mahoganyRailMat);
    stand.position.set(tx, tableTopY - 0.01, tz);
    stand.castShadow = true;
    stand.receiveShadow = true;
    root.add(stand);

    const standLeg = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.05, 0.06, tableTopY - 0.03, 10)), mahoganyDarkMat);
    standLeg.position.set(tx, (tableTopY - 0.03) / 2, tz);
    root.add(standLeg);
  }

  // Brushed brass snack dish on the back-left side stand (clean solo prop just like reference!)
  const snackDish = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.145, 0.095, 0.032, 20)), brassMat);
  snackDish.position.set(-1.64, tableTopY + 0.026, -1.16);
  root.add(snackDish);

  // 4 Porcelain Teacups with matching saucers (back-right & rear stands match reference; front corners stay spotless!)
  const cupOuterMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xebe6db, roughness: 0.34, metalness: 0.04 }),
  );
  const teaLiquidMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x8f5622, roughness: 0.26, metalness: 0.0 }),
  );
  const cupPositions: [number, number, number][] = [
    [1.82, tableTopY + 0.016, 1.82], // seat 0 tucked discreetly outside front-right frame
    [1.64, tableTopY + 0.016, -1.16], // seat 1 (back-right tea stand like reference!)
    [0.92, tableTopY + 0.016, -1.78], // seat 2 dedicated rear stand
    [-1.82, tableTopY + 0.016, 1.82], // seat 3 tucked discreetly outside front-left frame
  ];
  const teacups: THREE.Group[] = [];
  for (const [cx, cy, cz] of cupPositions) {
    const saucer = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.115, 0.075, 0.018, 18)),
      cupOuterMat,
    );
    saucer.position.set(cx, cy, cz);
    root.add(saucer);

    const cupGroup = new THREE.Group();
    cupGroup.position.set(cx, cy + 0.01, cz);
    const cupMesh = new THREE.Mesh(
      trackGeo(new THREE.CylinderGeometry(0.074, 0.052, 0.11, 18)),
      cupOuterMat,
    );
    cupMesh.position.y = 0.055;
    cupMesh.castShadow = true;

    const handle = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.032, 0.008, 6, 12, Math.PI)), cupOuterMat);
    handle.position.set(0.068, 0.062, 0);
    handle.rotation.z = -Math.PI / 2;

    const tea = new THREE.Mesh(trackGeo(new THREE.CircleGeometry(0.064, 16)), teaLiquidMat);
    tea.rotation.x = -Math.PI / 2;
    tea.position.y = 0.095;

    cupGroup.add(cupMesh, handle, tea);
    root.add(cupGroup);
    teacups.push(cupGroup);
  }

  // ==================== WARM ANTI-GLARE TEAHOUSE LIGHTING RIG ====================
  const hemi = new THREE.HemisphereLight(0xf3d4a6, 0x26180f, 0.48);
  root.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffe4bc, 0.86);
  keyLight.position.set(4.5, 6.4, 4.2);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.camera.near = 1;
  keyLight.shadow.camera.far = 22;
  keyLight.shadow.camera.left = -5.5;
  keyLight.shadow.camera.right = 5.5;
  keyLight.shadow.camera.top = 5.5;
  keyLight.shadow.camera.bottom = -5.5;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.02;
  root.add(keyLight);

  const warmFill = new THREE.DirectionalLight(0xdec5a8, 0.24);
  warmFill.position.set(-4.8, 4.5, -3.6);
  root.add(warmFill);

  // Snap dice orientation so top face cleanly shows rolled pip value (1..6)
  const dieFaceRotations: Record<number, [number, number, number]> = {
    1: [0, 0, Math.PI / 2],
    2: [0, 0, 0],
    3: [-Math.PI / 2, 0, 0],
    4: [Math.PI / 2, 0, 0],
    5: [Math.PI, 0, 0],
    6: [0, 0, -Math.PI / 2],
  };

  const diceRestY = tableTopY + 0.05;
  const diceRollState = {
    active: false,
    elapsed: 0,
    duration: 0.78,
    targetV1: 2,
    targetV2: 5,
  };

  // 让点数朝上后再绕世界竖轴偏转，避免顶面随偏角倾斜。
  d1.rotation.order = d2.rotation.order = 'YXZ';
  let dialKey = '';

  /** 两枚骰子归位并显示真实点数。 */
  const snapDiceToValues = (v1: number, v2: number) => {
    const r1 = dieFaceRotations[v1] ?? dieFaceRotations[2];
    const r2 = dieFaceRotations[v2] ?? dieFaceRotations[5];
    d1.position.set(-0.14, diceRestY, -0.135);
    d2.position.set(0.14, diceRestY, -0.135);
    d1.rotation.set(r1[0], r1[1] + 0.2, r1[2]);
    d2.rotation.set(r2[0], r2[1] - 0.16, r2[2]);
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
    updateCenterDial(round, remaining, activeSeat, kamoMode) {
      const key = [round, remaining, activeSeat, kamoMode].join('/');
      if (key === dialKey) return;
      dialKey = key;
      drawCenterDial(centerDialCanvas, round, remaining, activeSeat, kamoMode);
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
    triggerDiceRoll(v1, v2) {
      diceRollState.active = true;
      diceRollState.elapsed = 0;
      diceRollState.targetV1 = v1;
      diceRollState.targetV2 = v2;
    },
    updateDiceRoll(dt) {
      if (!diceRollState.active) return;
      diceRollState.elapsed += dt;
      const p = Math.min(1, diceRollState.elapsed / diceRollState.duration);
      if (p >= 1) {
        diceRollState.active = false;
        snapDiceToValues(diceRollState.targetV1, diceRollState.targetV2);
        return;
      }
      // Double-bounce arc + decaying rapid spin onto exact pip faces
      const bounce =
        p < 0.65
          ? Math.sin((p / 0.65) * Math.PI) * 0.28
          : Math.sin(((p - 0.65) / 0.35) * Math.PI) * 0.085;
      const spread = Math.sin(p * Math.PI) * 0.06;
      d1.position.set(-0.14 + spread * 0.5, diceRestY + bounce, -0.135 + spread);
      d2.position.set(0.14 - spread * 0.5, diceRestY + bounce * 0.92, -0.135 + spread * 0.8);

      const r1 = dieFaceRotations[diceRollState.targetV1] ?? dieFaceRotations[2];
      const r2 = dieFaceRotations[diceRollState.targetV2] ?? dieFaceRotations[5];
      const spinLeft = (1 - p) * (1 - p);
      d1.rotation.set(
        r1[0] + spinLeft * Math.PI * 6,
        r1[1] + 0.2 + spinLeft * Math.PI * 5,
        r1[2] + spinLeft * Math.PI * 4,
      );
      d2.rotation.set(
        r2[0] - spinLeft * Math.PI * 5,
        r2[1] - 0.16 + spinLeft * Math.PI * 6,
        r2[2] - spinLeft * Math.PI * 4,
      );
    },
    dispose() {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
    },
  };
}
