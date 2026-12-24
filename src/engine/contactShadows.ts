import * as THREE from 'three/webgpu';
import { instancedDynamicBufferAttribute } from 'three/tsl';
import { getSpectatorSeatPose } from '../shared/matchConfig';
import type { TileResourcePool } from './tileTextures';

/** 圆形与圆角矩形共用同一衰减曲线，纹理只在建场时生成。 */
function shadowMap(square: boolean) {
  const size = 96;
  const rgba = new Uint8Array(size * size * 4).fill(255);
  const inset = square ? 0.49 : 0;
  for (let i = 0; i < size * size; i++) {
    const u = Math.abs(((i % size) + 0.5) * 2 / size - 1);
    const v = Math.abs((Math.floor(i / size) + 0.5) * 2 / size - 1);
    const r = inset + Math.hypot(Math.max(0, u - inset), Math.max(0, v - inset));
    rgba[i * 4 + 3] = 255 * (1 - THREE.MathUtils.smoothstep(r, square ? 0.49 : 0.12, 1));
  }
  const map = new THREE.DataTexture(rgba, size, size);
  map.magFilter = map.minFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

/** 地面和茶具的遮蔽合成一个透明网格，关闭实时阴影后也保留物体的接触感。 */
export function createTeahouseShadows(
  tableTopY: number,
  trackGeo: <T extends THREE.BufferGeometry>(geo: T) => T,
  trackMat: <T extends THREE.Material>(mat: T) => T,
  textures: THREE.Texture[],
  layout: {
    seats: [number, number][];
    stands: [number, number][];
    cups: [number, number, number][];
    pot: THREE.Vector3;
  },
): THREE.Group {
  const positions: number[] = [], uvs: number[] = [], colors: number[] = [], indices: number[] = [];
  function patch(
    x: number, z: number, radius: number, opacity: number,
    depth = radius, yaw = 0, y = 0, strip = false,
  ) {
    const base = positions.length / 3;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    for (const [u, v] of [[-1, -1], [-1, 1], [1, 1], [1, -1]]) {
      positions.push(x + u * radius * c + v * depth * s, y + 0.001, z - u * radius * s + v * depth * c);
      uvs.push(strip ? 0.5 : (u + 1) / 2, (v + 1) / 2);
      colors.push(1, 1, 1, opacity);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  // 墙脚、折屏与博古架的长边。沿墙只取纹理中心线，避免接缝深浅不一。
  for (const sign of [-1, 1]) {
    patch(0, sign * 4.96, 5, 0.47, 0.58, 0, 0, true);
    patch(sign * 4.96, 0, 5, 0.47, 0.58, Math.PI / 2, 0, true);
    patch(sign * 3.6, -3.86, 1.59, 0.57, 0.32, -sign * 0.62);
  }
  patch(-4.58, -1.75, 0.51, 0.62, 1.09);

  // 桌底与凳面形成宽影，另在每根凳脚、茶几底座下叠加短影。
  patch(0.08, 0.1, 2.28, 0.48);
  patch(0, 0, 1.43, 0.84);
  function stool(x: number, z: number, yaw: number, legOffset: number, radius: number) {
    patch(x + 0.036, z + 0.044, radius, 0.42);
    for (let i = 0; i < 4; i++) {
      const angle = (i + 0.5) * Math.PI / 2 - yaw;
      const lx = x + Math.cos(angle) * legOffset;
      const lz = z + Math.sin(angle) * legOffset;
      patch(lx, lz, 0.14, 0.29);
      patch(lx, lz, 0.072, 0.76);
    }
  }
  for (const [x, z] of layout.seats) stool(x, z, 0, 0.23, 0.69);
  for (let seat = 0; seat < 4; seat++) {
    const { x, z, rotY } = getSpectatorSeatPose(seat);
    stool(x, z, rotY, 0.19 * Math.SQRT2, 0.58);
  }
  for (const [x, z] of layout.stands) {
    patch(x, z, 0.47, 0.31);
    patch(x, z, 0.25, 0.8);
  }
  // 共用边几的壶和茶盏靠近桌边，阴影不能越过圆角边沿悬在空中。
  function teaware(x: number, z: number) {
    const edge = 0.21;
    const stand = layout.stands.find(([sx, sz]) => Math.abs(x - sx) < edge && Math.abs(z - sz) < edge);
    if (!stand) return;
    const rx = Math.min(0.15, edge - Math.abs(x - stand[0]));
    const rz = Math.min(0.15, edge - Math.abs(z - stand[1]));
    patch(x, z, rx, 0.8, rz, 0, tableTopY);
  }
  for (const [x, , z] of layout.cups) teaware(x, z);
  teaware(layout.pot.x, layout.pot.z);

  const map = shadowMap(false);
  textures.push(map);
  const geometry = trackGeo(new THREE.BufferGeometry());
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 4));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const material = trackMat(new THREE.MeshBasicMaterial({
    map, color: 0x100905, vertexColors: true, transparent: true, depthWrite: false,
  }));
  const group = new THREE.Group();
  group.name = 'teahouse_contact_shadows';
  group.add(new THREE.Mesh(geometry, material));
  return group;
}

/** 一批实例依次存放牌墙、静态桌牌和活动手牌。仅在抬牌、变更视角或飞牌落地时更新末段。 */
export class TileContactShadows {
  readonly mesh: THREE.InstancedMesh<THREE.PlaneGeometry, THREE.MeshBasicNodeMaterial>;
  private readonly opacity: THREE.InstancedBufferAttribute;
  private readonly wallTile = new THREE.Matrix4();
  private readonly projection = new THREE.Matrix4();
  private wallCount = 0;
  private staticCount = 0;
  private moving: { tile: THREE.Object3D; y: number; tilt: number; visible: boolean }[] = [];

  constructor(private pool: TileResourcePool, private tableY: number, capacity: number) {
    this.opacity = new THREE.InstancedBufferAttribute(new Float32Array(capacity), 1);
    this.opacity.setUsage(THREE.DynamicDrawUsage);
    const mat = new THREE.MeshBasicNodeMaterial({
      map: shadowMap(true), color: 0x02100b, transparent: true, depthWrite: false,
    });
    mat.opacityNode = instancedDynamicBufferAttribute<'float'>(this.opacity, 'float');
    const quad = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
    this.mesh = new THREE.InstancedMesh(quad, mat, capacity);
    this.mesh.name = 'tile_contact_shadows';
    this.mesh.frustumCulled = false;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.renderOrder = -1;
    this.mesh.count = 0;
  }

  private append(matrix: THREE.Matrix4): void {
    // 四家均沿桌边排牌，取世界矩阵各轴的投影长度即可兼容横放、斜立与平放。
    const m = matrix.elements;
    const { tileW: w, tileH: h, tileD: d } = this.pool;
    const height = w * Math.abs(m[1]) + h * Math.abs(m[5]) + d * Math.abs(m[9]);
    const gap = m[13] - height / 2 - this.tableY;
    if (gap >= 0.05 || this.mesh.count >= this.opacity.count) return;
    const width = w * Math.abs(m[0]) + h * Math.abs(m[4]) + d * Math.abs(m[8]);
    const depth = w * Math.abs(m[2]) + h * Math.abs(m[6]) + d * Math.abs(m[10]);
    this.projection.makeScale(width * 1.52, 1, depth * 1.52).setPosition(m[12], this.tableY + 0.001, m[14]);
    this.opacity.setX(this.mesh.count, 0.52 * (1 - THREE.MathUtils.smoothstep(gap, 0.004, 0.05)));
    this.mesh.setMatrixAt(this.mesh.count++, this.projection);
  }

  private upload(): void {
    this.mesh.visible = this.mesh.count > 0;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.opacity.needsUpdate = true;
  }

  setWall(wall: THREE.InstancedMesh): void {
    this.moving.length = this.mesh.count = 0;
    for (let i = 0; i < wall.count; i++) {
      wall.getMatrixAt(i, this.wallTile);
      this.append(this.wallTile);
    }
    this.staticCount = this.wallCount = this.mesh.count;
    this.upload();
  }

  setTiles(root: THREE.Group): void {
    this.mesh.count = this.wallCount;
    this.moving.length = 0;
    for (const frame of root.children) {
      for (const tile of frame.children) {
        const body = tile.children[0] as THREE.Mesh | undefined;
        if (body?.geometry !== this.pool.bodyGeometry) continue;
        // 已合批的原始牌身不可见，但其几何体在静态实例中仍然显示。
        if (!body.visible) this.append(tile.matrixWorld);
        else this.moving.push({ tile, y: NaN, tilt: NaN, visible: false });
      }
    }
    this.staticCount = this.mesh.count;
    this.update(true);
  }

  update(force = false): void {
    let changed = force;
    for (const entry of this.moving) {
      const { tile } = entry;
      if (!force && tile.visible === entry.visible &&
          Math.abs(tile.position.y - entry.y) < 0.0001 && Math.abs(tile.rotation.x - entry.tilt) < 0.001) continue;
      entry.y = tile.position.y;
      entry.tilt = tile.rotation.x;
      entry.visible = tile.visible;
      tile.updateWorldMatrix(false, false);
      changed = true;
    }
    if (!changed) return;
    this.mesh.count = this.staticCount;
    for (const { tile } of this.moving) if (tile.visible) this.append(tile.matrixWorld);
    this.upload();
  }

  dispose(): void {
    this.mesh.dispose();
    this.mesh.geometry.dispose();
    this.mesh.material.map?.dispose();
    this.mesh.material.dispose();
  }
}
