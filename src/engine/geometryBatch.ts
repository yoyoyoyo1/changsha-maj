import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export interface BatchPart {
  geo: THREE.BufferGeometry;
  matrix: THREE.Matrix4;
}

/**
 * 安全合批同一材质下的多个几何体：
 * 自动统一索引属性与 UV 属性（只变换顶点/法线矩阵，保留原始纹理 UV），
 * 不依赖复杂预处理即可零警告地合并 Box/Plane/Sphere/Cylinder/Extrude 等几何体。
 */
export function mergeBatchParts(parts: BatchPart[]): THREE.BufferGeometry | null {
  if (parts.length === 0) return null;
  if (parts.length === 1) {
    const solo = parts[0].geo.clone();
    solo.applyMatrix4(parts[0].matrix);
    return solo;
  }

  let needNonIndexed = false;
  let allHaveUv = true;
  for (const p of parts) {
    if (!p.geo.index) needNonIndexed = true;
    if (!p.geo.getAttribute('uv')) allHaveUv = false;
  }

  const prepared: THREE.BufferGeometry[] = [];
  for (const p of parts) {
    let g = p.geo.clone();
    if (needNonIndexed && g.index) {
      const nonIdx = g.toNonIndexed();
      g.dispose();
      g = nonIdx;
    }
    if (!allHaveUv && g.getAttribute('uv')) {
      g.deleteAttribute('uv');
    }
    g.applyMatrix4(p.matrix);
    prepared.push(g);
  }

  const merged = mergeGeometries(prepared, false);
  for (const g of prepared) g.dispose();
  return merged;
}

/**
 * 将容器（场景静态分组或单一骨骼节点）内部带单材质的静态子节点按 (材质 + 阴影) 合批，
 * 排除传入的动态节点与涂装目标网格，保持视觉与动画行为完全一致。
 */
export function compactStaticChildren(
  container: THREE.Object3D,
  trackGeo: <T extends THREE.BufferGeometry>(g: T) => T,
  excludeObjects?: Set<THREE.Object3D>,
  freezeMatrix = true,
): THREE.Mesh[] {
  container.updateMatrixWorld(true);
  const invContainer = container.matrixWorld.clone().invert();
  const buckets = new Map<
    string,
    { mat: THREE.Material; castShadow: boolean; receiveShadow: boolean; parts: BatchPart[] }
  >();
  const matIds = new Map<THREE.Material, number>();
  let nextMatId = 1;

  const toRemove: THREE.Object3D[] = [];
  const absorbedGeos = new Set<THREE.BufferGeometry>();
  const collect = (node: THREE.Object3D) => {
    if (excludeObjects?.has(node)) return;
    // 蒙皮网格随骨骼变形、骨骼下挂的部件随关节运动，都不能并进静态合批
    if ((node as THREE.SkinnedMesh).isSkinnedMesh || (node as THREE.Bone).isBone) return;
    if ((node as THREE.Mesh).isMesh) {
      const mesh = node as THREE.Mesh;
      if (mesh.visible && !Array.isArray(mesh.material)) {
        const mat = mesh.material;
        let mid = matIds.get(mat);
        if (!mid) {
          mid = nextMatId++;
          matIds.set(mat, mid);
        }
        const key = `${mid}_${mesh.castShadow ? 1 : 0}_${mesh.receiveShadow ? 1 : 0}`;
        let bucket = buckets.get(key);
        if (!bucket) {
          bucket = {
            mat,
            castShadow: mesh.castShadow,
            receiveShadow: mesh.receiveShadow,
            parts: [],
          };
          buckets.set(key, bucket);
        }
        const relMatrix = new THREE.Matrix4().multiplyMatrices(invContainer, mesh.matrixWorld);
        bucket.parts.push({ geo: mesh.geometry, matrix: relMatrix });
        absorbedGeos.add(mesh.geometry);
        toRemove.push(mesh);
      }
      return;
    }
    for (const child of node.children) {
      collect(child);
    }
  };

  for (const child of container.children) {
    collect(child);
  }

  // 先移除已收编的零散网格及空辅助子组，再挂载合并网格
  for (const obj of toRemove) {
    obj.parent?.remove(obj);
  }
  for (let i = container.children.length - 1; i >= 0; i--) {
    const ch = container.children[i];
    if (!excludeObjects?.has(ch) && ch.type === 'Group' && ch.children.length === 0) {
      container.remove(ch);
    }
  }

  // 立即释放已被完全吸收、不再被剩余网格引用的源几何体，避免冗余 CPU/GPU 内存驻留
  if (absorbedGeos.size > 0) {
    const stillUsed = new Set<THREE.BufferGeometry>();
    container.traverse((node) => {
      if ((node as THREE.Mesh).isMesh) {
        stillUsed.add((node as THREE.Mesh).geometry);
      }
    });
    for (const g of absorbedGeos) {
      if (!stillUsed.has(g)) g.dispose();
    }
  }

  const created: THREE.Mesh[] = [];
  for (const bucket of buckets.values()) {
    const merged = mergeBatchParts(bucket.parts);
    if (!merged) continue;
    trackGeo(merged);
    const mesh = new THREE.Mesh(merged, bucket.mat);
    mesh.castShadow = bucket.castShadow;
    mesh.receiveShadow = bucket.receiveShadow;
    if (freezeMatrix) {
      mesh.updateMatrix();
      mesh.matrixAutoUpdate = false;
    }
    container.add(mesh);
    created.push(mesh);
  }
  return created;
}
