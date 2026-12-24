import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three/webgpu';
import { CAT_BREEDS } from '../shared/catBreeds';
import { buildCatLimbs } from './catLimbs';
import { compactStaticChildren } from './geometryBatch';

for (const { id, morphology } of CAT_BREEDS) {
  test(`${id}：合批后四爪落在同一座面，前爪内收，尾巴从身后绕回`, () => {
    const body = new THREE.Group();
    const torso = new THREE.Group();
    body.add(torso);
    torso.position.y = 0.43;
    const mat = new THREE.MeshBasicMaterial();
    const pawMat = new THREE.MeshBasicMaterial();
    const track = <G extends THREE.BufferGeometry>(geo: G) => geo;
    const { leftArm, rightArm, leftLeg, rightLeg, tailTube } = buildCatLimbs(
      morphology, torso, body,
      { pawMat, padMat: mat, limbMat: mat, tailMat: mat, outfitMat: mat, trimMat: mat }, track,
    );

    body.updateMatrixWorld(true);
    const paws = [leftArm, rightArm, leftLeg, rightLeg].map(limb => {
      // 后掌挂在趾关节骨骼上，不参与合批，直接在腿里找
      let paw: THREE.Object3D | undefined = compactStaticChildren(limb, track).find(mesh => mesh.material === pawMat);
      limb.traverse(o => { if (!paw && (o as THREE.Mesh).material === pawMat) paw = o; });
      assert.ok(paw);
      const bounds = new THREE.Box3().setFromObject(paw, true);
      // 前掌由肉垫接触座面，后掌由掌底接触。
      const bottom = limb === leftArm || limb === rightArm
        ? new THREE.Box3().setFromObject(limb, true).min.y : bounds.min.y;
      assert.ok(Math.abs(bottom) < 1e-5);
      return bounds.getCenter(new THREE.Vector3());
    });
    const [lf, rf, lh, rh] = paws;
    assert.ok(lh.x < lf.x && lf.x < 0 && rf.x > 0 && rf.x < rh.x);
    assert.ok(lf.z > lh.z && rf.z > rh.z);

    tailTube.updateWorldMatrix(true, false);
    const { uv, position } = tailTube.geometry.attributes;
    const point = new THREE.Vector3();
    for (let i = 0; i < position.count; i++) {
      point.fromBufferAttribute(position, i).applyMatrix4(tailTube.matrixWorld);
      if (uv.getX(i) === 0) assert.ok(point.z < 0);
      if (uv.getX(i) === 1) assert.ok(point.z > rf.z);
    }
  });
}
