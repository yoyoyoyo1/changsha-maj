import * as THREE from 'three/webgpu';

/**
 * 猫骨架的蒙皮工具：唐装衣身、后腿和尾巴需要随关节连续弯曲，用骨骼蒙皮代替刚体分段，
 * 关节处不会裂开或出现折痕。
 */

/** 按每个顶点对各骨骼的权重写入蒙皮属性；只保留最大的 4 个并归一化 */
export function writeSkinWeights(
  geo: THREE.BufferGeometry,
  weightsAt: (p: THREE.Vector3, index: number) => number[],
): void {
  const pos = geo.getAttribute('position');
  const indices = new Uint16Array(pos.count * 4);
  const weights = new Float32Array(pos.count * 4);
  const p = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i);
    const top = weightsAt(p, i)
      .map((w, bone) => [Math.max(0, w), bone] as const)
      .sort((a, b) => b[0] - a[0])
      .slice(0, 4);
    const sum = top.reduce((s, [w]) => s + w, 0) || 1;
    top.forEach(([w, bone], k) => {
      indices[i * 4 + k] = bone;
      weights[i * 4 + k] = w / sum;
    });
  }
  geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(indices, 4));
  geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));
}

/** 挂到 parent 下并按当前（静止）姿势绑定骨骼 */
export function createSkinnedMesh(
  geo: THREE.BufferGeometry,
  material: THREE.Material,
  bones: THREE.Bone[],
  parent: THREE.Object3D,
): THREE.SkinnedMesh {
  const mesh = new THREE.SkinnedMesh(geo, material);
  parent.add(mesh);
  // 骨骼逆矩阵和绑定矩阵必须在同一参考系下算出
  let top: THREE.Object3D = parent;
  while (top.parent) top = top.parent;
  top.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton(bones));
  // 弯曲后的外形会超出静止包围球，避免关节动起来时被视锥裁掉
  mesh.frustumCulled = false;
  return mesh;
}

const _ab = new THREE.Vector3();
const _ap = new THREE.Vector3();
/** 点到线段 ab 的距离 */
export function segmentDistance(p: THREE.Vector3, a: THREE.Vector3, b: THREE.Vector3): number {
  _ab.subVectors(b, a);
  _ap.subVectors(p, a);
  const t = THREE.MathUtils.clamp(_ap.dot(_ab) / Math.max(1e-9, _ab.lengthSq()), 0, 1);
  return _ap.addScaledVector(_ab, -t).length();
}
