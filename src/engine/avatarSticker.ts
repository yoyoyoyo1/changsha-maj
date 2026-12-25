import * as THREE from 'three/webgpu';

/** 将原头部网格按前后分组。毛色、涂鸦继续使用原 UV，头像使用正面投影。 */
export function avatarGeometry(head: THREE.BufferGeometry) {
  const geo = head.clone();
  const index = geo.getIndex()!;
  const p = geo.attributes.position;
  const front: number[] = [];
  const back: number[] = [];
  for (let i = 0; i < index.count; i += 3) {
    const a = index.getX(i), b = index.getX(i + 1), c = index.getX(i + 2);
    const side = p.getZ(a) + p.getZ(b) + p.getZ(c) > 0 ? front : back;
    side.push(a, b, c);
  }
  geo.setIndex([...back, ...front]);
  geo.clearGroups();
  geo.addGroup(0, back.length, 0);
  geo.addGroup(back.length, front.length, 1);

  geo.computeBoundingBox();
  const { min, max } = geo.boundingBox!;
  const uv = new THREE.BufferAttribute(new Float32Array(p.count * 2), 2);
  const shade = new THREE.BufferAttribute(new Float32Array(p.count * 3), 3);
  const width = max.x - min.x;
  const height = max.y - min.y;
  for (let i = 0; i < p.count; i++) {
    const x = (p.getX(i) - min.x) / width;
    const y = (p.getY(i) - min.y) / height;
    // 正中保持原图比例，上下边缘逐渐收进画面，避免把五官横向拉宽。
    const v = y * 2 - 1;
    uv.setXY(i, x, 0.5 + 0.5 * v * THREE.MathUtils.lerp(height / width, 1, v * v));
    const light = 0.66 + 0.34 * Math.max(0, geo.attributes.normal.getZ(i));
    shade.setXYZ(i, light, light, light);
  }
  geo.setAttribute('uv1', uv);
  geo.setAttribute('color', shade);
  return geo;
}

/** 头像解码成功后同时切换脸部材质和五官。换图复用网格，移除时还原整张猫脸。 */
export function createAvatarSticker(head: THREE.Mesh, features: THREE.Group) {
  const original = head.geometry;
  const fur = head.material as THREE.Material;
  let current: string | HTMLCanvasElement | undefined;
  let face: THREE.MeshBasicMaterial | undefined;

  function restore() {
    if (!face) return;
    head.geometry.dispose();
    head.geometry = original;
    head.material = fur;
    features.visible = true;
    face.map?.dispose();
    face.dispose();
    face = undefined;
  }

  function apply(image: HTMLImageElement | HTMLCanvasElement) {
    const map = new THREE.Texture(image);
    map.colorSpace = THREE.SRGBColorSpace;
    map.channel = 1;
    map.needsUpdate = true;
    if (!face) {
      face = new THREE.MeshBasicMaterial({ map, vertexColors: true, toneMapped: false });
      head.geometry = avatarGeometry(original);
      head.material = [fur, face];
      features.visible = false;
    } else {
      face.map?.dispose();
      face.map = map;
    }
  }

  return (avatar?: string | HTMLCanvasElement) => {
    if (current === avatar) {
      // 工坊拖动时只上传同一张画布的新内容，避免逐帧编码、解码和重建纹理。
      if (typeof avatar === 'object' && face?.map) face.map.needsUpdate = true;
      return;
    }
    current = avatar;
    if (!avatar) return restore();
    if (typeof avatar !== 'string') return apply(avatar);
    const image = new Image();
    image.onerror = () => {
      if (current === avatar) restore();
    };
    image.onload = () => {
      if (current === avatar) apply(image);
    };
    image.src = avatar;
  };
}
