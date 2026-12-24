import assert from 'node:assert/strict';
import test from 'node:test';
import { Group } from 'three/webgpu';
import { CAT_BREEDS, createDefaultCatConfig } from '../shared/catBreeds';
import { createMouth, sculptHead } from './catFace';
import { type CatRig, updateCatIdleAnimation } from './catModel';

for (const breed of CAT_BREEDS) {
  test(`${breed.id}：轻点后抬爪眯眼，回应完毕恢复，出牌时让出前爪`, () => {
    const head = sculptHead(breed);
    const mouth = createMouth(head, breed.id === 'ragdoll');
    const position = mouth.geometry.attributes.position;
    const rest = position.array.slice();
    let lids = 0;
    const rig = {
      config: createDefaultCatConfig(breed.id),
      headGroup: new Group(), torsoGroup: new Group(),
      leftEar: new Group(), rightEar: new Group(), baseEarZ: 0.26,
      leftArm: new Group(), rightArm: new Group(), leftLeg: new Group(), rightLeg: new Group(),
      leftElbow: new Group(), rightElbow: new Group(), leftWrist: new Group(), rightWrist: new Group(),
      tailPivot: new Group(), tailTip: new Group(), tailBones: [], chest: new Group(), neck: new Group(),
      leftHind: { hip: new Group(), knee: new Group(), hock: new Group(), toes: new Group() },
      rightHind: { hip: new Group(), knee: new Group(), hock: new Group(), toes: new Group() },
      express(closed: number, smile: number, open: number) {
        lids = closed;
        mouth.pose(open, smile);
      },
    } as unknown as CatRig;
    updateCatIdleAnimation(rig, 1, 0, false, 0, 'neutral', 0.58);
    assert.ok(rig.leftArm.rotation.x < -1);
    assert.ok(lids > 0.9);
    assert.notDeepEqual(position.array, rest);
    for (let i = 0; i < position.count; i++) {
      assert.ok(position.getZ(i) > head.surfaceZ(position.getX(i), position.getY(i)));
    }
    updateCatIdleAnimation(rig, 3, 0, false, 0, 'neutral', 2);
    assert.equal(rig.leftArm.rotation.x, -0.26);
    assert.deepEqual(position.array, rest);
    updateCatIdleAnimation(rig, 6.5, 0, true, 0, 'neutral', Infinity, 'discard');
    assert.equal(rig.leftArm.rotation.x, -0.26);
    assert.equal(rig.rightArm.rotation.x, -0.26);
    assert.deepEqual(position.array, rest);
  });
}
