import { AVATAR_SIZES, isCatAvatar } from '../shared/avatar';

type Photo = Pick<HTMLImageElement, 'naturalWidth' | 'naturalHeight'>;
export type Point = { x: number; y: number };
export type Crop = Point & { side: number };
export const MAX_ZOOM = 6;
const CENTER = { x: 0.5, y: 0.5 };

export function centerCrop(image: Photo): Crop {
  const { naturalWidth: w, naturalHeight: h } = image;
  const side = Math.min(w, h);
  return { x: (w - side) / 2, y: (h - side) / 2, side };
}

/** 裁剪框用原图像素，手势位置用框内的相对坐标。保持手指下的像素不动，直到触及边界。 */
export function transformCrop(
  image: Photo, crop: Crop, scale: number, from = CENTER, to = from,
): Crop {
  const { naturalWidth: w, naturalHeight: h } = image;
  const maxSide = Math.min(w, h);
  const side = Math.min(maxSide, Math.max(maxSide / MAX_ZOOM, crop.side / scale));
  return {
    x: Math.max(0, Math.min(w - side, crop.x + from.x * crop.side - to.x * side)),
    y: Math.max(0, Math.min(h - side, crop.y + from.y * crop.side - to.y * side)),
    side,
  };
}

export function drawCrop(canvas: HTMLCanvasElement, image: HTMLImageElement, { x, y, side }: Crop) {
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#fff4dc';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, x, y, side, side, 0, 0, canvas.width, canvas.height);
}

export function encodeAvatar(image: HTMLImageElement, crop: Crop): string {
  const canvas = document.createElement('canvas');
  for (const size of AVATAR_SIZES) {
    if (size > crop.side && size !== AVATAR_SIZES.at(-1)) continue;
    canvas.width = canvas.height = size;
    drawCrop(canvas, image, crop);
    for (const quality of [0.86, 0.68, 0.5]) {
      const avatar = canvas.toDataURL('image/jpeg', quality);
      if (isCatAvatar(avatar)) return avatar;
    }
  }
  throw new Error('头像压缩失败，请换一张重试');
}
