/** 房间快照也会携带头像，仅允许小尺寸 JPEG，不接受外部 URL。 */
export const AVATAR_SIZES = [256, 192, 144, 96] as const;
export const MAX_AVATAR_LENGTH = 8192;
const JPEG_PREFIX = 'data:image/jpeg;base64,';

export function isCatAvatar(value: unknown): value is string {
  if (typeof value !== 'string' || value.length > MAX_AVATAR_LENGTH ||
      !value.startsWith(JPEG_PREFIX + '/9j/') || !/^[A-Za-z0-9+/]+={0,2}$/.test(value.slice(JPEG_PREFIX.length))) {
    return false;
  }
  const encoded = value.slice(JPEG_PREFIX.length);
  if (encoded.length % 4) return false;
  const bytes = atob(encoded);
  if (!bytes.endsWith('\xff\xd9')) return false;
  // 浏览器 Canvas 输出基线 JPEG。检查 SOF0 的宽高，防止很小的文件解码成大图。
  const word = (i: number) => bytes.charCodeAt(i) * 256 + bytes.charCodeAt(i + 1);
  for (let i = 2; i + 9 < bytes.length && bytes.charCodeAt(i) === 0xff;) {
    const marker = bytes.charCodeAt(i + 1);
    const length = word(i + 2);
    if (length < 2 || i + 2 + length > bytes.length) return false;
    if (marker === 0xc0) {
      const height = word(i + 5);
      return height === word(i + 7) && AVATAR_SIZES.some(size => height === size);
    }
    if (marker === 0xda || marker === 0xc2) return false;
    i += length + 2;
  }
  return false;
}
