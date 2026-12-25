import * as THREE from 'three/webgpu';
import { PAPER_STRIPS } from '../shared/paperStrips';
import type { sculptHead } from './catFace';
import type { CatRig } from './catModel';

const rows = 12;
const columns = 4;
const indicesPerStrip = rows * columns * 6;

function paperTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 96;
  canvas.height = 320;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#fff8dc';
  ctx.fillRect(0, 0, 96, 320);
  ctx.fillStyle = '#e6bc7a';
  ctx.fillRect(0, 0, 96, 30);
  ctx.fillStyle = '#c34029';
  ctx.fillRect(0, 288, 96, 5);
  ctx.fillRect(0, 300, 96, 3);
  // 纸尾的爪印
  for (const [x, y, r] of [[48, 253, 16], [21, 238, 7], [38, 225, 7], [58, 225, 7], [75, 238, 7]]) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fill();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

type Head = Pick<ReturnType<typeof sculptHead>, 'rx' | 'ry' | 'surfaceZ'>;

export function paperGeometry({ rx, ry, surfaceZ }: Head, glassesDepth?: (x: number) => number) {
  const positions: number[] = [];
  const uv: number[] = [];
  const indices: number[] = [];
  PAPER_STRIPS.forEach(([x, y, length, drift], i) => {
    for (let row = 0; row <= rows; row++) {
      const t = row / rows;
      for (let col = 0; col <= columns; col++) {
        const u = col / columns;
        const px = (x + (u - 0.5) * 0.245 + drift * t) * rx;
        const py = (y - length * t + drift * (u - 0.5) * 0.28) * ry;
        // 上端沿脸型贴合，下端自然垂落并向外卷起，避免穿进胡须垫和眼镜。
        const anchor = surfaceZ(px, (y - length * Math.min(t, 0.1)) * ry);
        const lift = ry * (0.03 + 0.13 * t + 0.23 * t ** 4 + 0.018 * Math.floor(i / 3));
        const surface = Math.max(anchor, surfaceZ(px, py));
        // 从额头垂下的纸条绕过镜框，贴在眼睛下方的纸条仍从脸颊起贴。
        const lensLift = glassesDepth && y > 0
          ? Math.max(0, glassesDepth(px) - surface) * THREE.MathUtils.smoothstep(t, 0, 0.25)
          : 0;
        const z = surface + lensLift + lift;
        const k = positions.length / 3;
        positions.push(px, py, z);
        uv.push(u, 1 - t);
        if (col < columns && row < rows) {
          const next = k + columns + 1;
          indices.push(k, next, k + 1, k + 1, next, next + 1);
        }
      }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

export function createPaperStrips(
  parent: THREE.Group, head: Head, resources: CatRig['disposables'], glassesDepth?: (x: number) => number,
) {
  let mesh: THREE.Mesh | undefined;
  return (count: number) => {
    if (!mesh) {
      if (!count) return;
      const geometry = paperGeometry(head, glassesDepth);
      const map = paperTexture();
      const material = new THREE.MeshStandardMaterial({ map, side: THREE.DoubleSide, roughness: 0.95 });
      resources.geometries.push(geometry);
      resources.materials.push(material);
      resources.textures.push(map);
      mesh = new THREE.Mesh(geometry, material);
      mesh.name = 'paper-strips';
      parent.add(mesh);
    }
    mesh.visible = count > 0;
    mesh.geometry.setDrawRange(0, Math.min(count, PAPER_STRIPS.length) * indicesPerStrip);
  };
}
