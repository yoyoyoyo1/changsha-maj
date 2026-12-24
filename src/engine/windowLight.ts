import * as THREE from 'three/webgpu';

/** 将格窗透进来的漫射光烘在地板光照贴图上，低画质下也能保留窗格与斜射方向。 */
export function createWindowLightMap() {
  const canvas = document.createElement('canvas');
  const size = 1024;
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, size, size);
  // 地板为 18 米见方，北墙在 z = -5。光线从西北侧的窗户照向东南。
  ctx.translate(size / 2, size / 2);
  ctx.scale(size / 18, size / 18);
  ctx.globalCompositeOperation = 'lighter';
  function project(x: number, z: number, angle: number, columns: number, width: number,
    depth: number, shear: number, brightness: number) {
    ctx.save();
    ctx.translate(x, z);
    ctx.rotate(angle);
    ctx.transform(1, 0, shear, 1, 0, 0);
    const light = ctx.createRadialGradient(0, 0, 0.02, 0, 0, width * 0.63);
    light.addColorStop(0, '#ffddb4');
    light.addColorStop(0.6, '#f6bd81');
    light.addColorStop(1, '#68300e');
    ctx.fillStyle = light;
    // 宽散射光和略清楚的格栅斑叠在一起，避免在板缝上出现生硬的直线。
    for (const blur of [15, 2.1]) {
      ctx.filter = 'blur(' + blur + 'px)';
      ctx.globalAlpha = brightness * (blur > 3 ? 0.46 : 0.54);
      ctx.beginPath();
      for (let col = 0; col < columns; col++) {
        for (let row = 0; row < 4; row++) {
          ctx.rect(width * (col / columns - 0.5) + 0.038, depth * (row / 4 - 0.5) + 0.038,
            width / columns - 0.076, depth / 4 - 0.076);
        }
      }
      ctx.fill();
    }
    ctx.restore();
  }
  project(1.18, -2.95, 0, 8, 5.2, 2.1, 0.57, 1);
  for (const z of [-2.6, 2.6]) {
    project(-3.54, z + 0.75, -Math.PI / 2, 4, 2.1, 1.45, -0.55, 0.74);
    project(3.68, z - 0.25, Math.PI / 2, 4, 2.1, 1.35, -0.25, 0.31);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
