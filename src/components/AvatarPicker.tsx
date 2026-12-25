import React, { useEffect, useRef, useState } from 'react';
import type { CatConfig } from '../shared/types';
import { AvatarCropper } from './AvatarCropper';
import { centerCrop, encodeAvatar, type Crop } from './avatarCrop';
import { CatAvatar } from './CatAvatar';

async function readPhoto(file: File) {
  if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || file.size > 8 * 1024 * 1024) {
    throw new Error('请选择 8 MB 以内的 JPG、PNG 或 WebP 图片');
  }
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return image;
  } catch {
    throw new Error('图片无法读取，请换一张重试');
  } finally {
    URL.revokeObjectURL(url);
  }
}

type Selection = { image: HTMLImageElement; crop: Crop };

export function AvatarPicker({ cat, disabled, onBusy, onChange, onPreview }: {
  cat: CatConfig;
  disabled: boolean;
  onBusy: (busy: boolean) => void;
  onChange: (avatar?: string) => void;
  onPreview: (canvas: HTMLCanvasElement | null) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [error, setError] = useState('');
  const [editing, setEditing] = useState<Selection | null>(null);
  // 仅在本次工坊会话内保留原图，重新裁剪时不从已压缩的头像取样。
  const [confirmed, setConfirmed] = useState<Selection | null>(null);

  function finish() {
    setEditing(null);
    onBusy(false);
  }

  useEffect(() => {
    if (!editing) return;
    function escape(e: KeyboardEvent) {
      if (e.key !== 'Escape') return;
      e.stopPropagation();
      if (!e.repeat) finish();
    }
    window.addEventListener('keydown', escape, true);
    return () => window.removeEventListener('keydown', escape, true);
  }, [editing, onBusy]);

  async function selectFile(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setError('');
    onBusy(true);
    try {
      const image = await readPhoto(file);
      setEditing({ image, crop: centerCrop(image) });
    } catch (e) {
      setError(e instanceof Error ? e.message : '处理头像失败');
      onBusy(false);
    }
  }

  if (editing) {
    return (
      <AvatarCropper
        image={editing.image}
        initialCrop={editing.crop}
        onPreview={onPreview}
        onCancel={finish}
        onConfirm={crop => {
          try {
            onChange(encodeAvatar(editing.image, crop));
            setConfirmed({ image: editing.image, crop });
          } catch (e) {
            setError(e instanceof Error ? e.message : '处理头像失败');
          }
          finish();
        }}
      />
    );
  }

  return (
    <div className="rounded-lg border border-[#624426] bg-[#24160d] p-3">
      <div className="flex items-center gap-3">
        <CatAvatar cat={cat} size={48} highlight />
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-bold text-[#f7e4be]">整脸头像</span>
            <input ref={input} hidden type="file" accept="image/jpeg,image/png,image/webp" onChange={selectFile} />
            <button type="button" className="th-btn-secondary rounded-md px-2 py-1" disabled={disabled} onClick={() => input.current?.click()}>
              {cat.avatar ? '更换头像' : '上传头像'}
            </button>
            {confirmed && (
              <button type="button" disabled={disabled} className="py-1 text-[#ecc977]"
                onClick={() => { setError(''); onBusy(true); setEditing(confirmed); }}>重新裁剪</button>
            )}
            {cat.avatar && (
              <button type="button" disabled={disabled} className="py-1 text-[#ffb5a5]"
                onClick={() => { setError(''); setConfirmed(null); onChange(); }}>移除</button>
            )}
          </div>
          <p className="mt-1 text-[11px] text-[#cbb697]">JPG、PNG、WebP · 最大 8 MB · 可缩放裁剪</p>
        </div>
      </div>
      <p className="mt-2 text-[11px] text-[#cbb697]">头像会覆盖整张猫脸，同桌玩家和观众可在牌桌和牌谱中看到。</p>
      {error && <p role="alert" className="mt-1 text-xs text-[#ffb8b4]">{error}</p>}
    </div>
  );
}
