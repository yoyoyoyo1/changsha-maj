import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { centerCrop, drawCrop, MAX_ZOOM, transformCrop, type Crop, type Point } from './avatarCrop';
import { Check, Plus, RotateCcw } from './icons';

interface Props {
  image: HTMLImageElement;
  initialCrop: Crop;
  onPreview: (canvas: HTMLCanvasElement | null) => void;
  onCancel: () => void;
  onConfirm: (crop: Crop) => void;
}

function position(event: MouseEvent, canvas: HTMLCanvasElement): Point {
  const rect = canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height };
}

function gesture(pointers: Map<number, Point>) {
  const [a, b] = pointers.values();
  if (!b) return { anchor: a, span: 1 };
  return {
    anchor: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
    span: Math.max(0.01, Math.hypot(a.x - b.x, a.y - b.y)),
  };
}

export function AvatarCropper({ image, initialCrop, onPreview, onCancel, onConfirm }: Props) {
  const [crop, setCrop] = useState(initialCrop);
  const canvas = useRef<HTMLCanvasElement>(null);
  const pointers = useRef(new Map<number, Point>());
  const maxSide = Math.min(image.naturalWidth, image.naturalHeight);
  const zoom = maxSide / crop.side;
  const percent = Math.round(zoom * 100);

  useLayoutEffect(() => {
    const target = canvas.current!;
    drawCrop(target, image, crop);
    onPreview(target);
  }, [crop, image, onPreview]);

  useLayoutEffect(() => () => onPreview(null), [onPreview]);

  useEffect(() => {
    const target = canvas.current!;
    target.focus({ preventScroll: true });
    function wheel(event: WheelEvent) {
      event.preventDefault();
      const anchor = position(event, target);
      const delta = event.deltaY * (event.deltaMode === 0 ? 1 : 16);
      const scale = Math.exp(-Math.max(-250, Math.min(250, delta)) * 0.002);
      setCrop(prev => transformCrop(image, prev, scale, anchor));
    }
    target.addEventListener('wheel', wheel, { passive: false });
    return () => target.removeEventListener('wheel', wheel);
  }, [image]);

  function move(event: React.PointerEvent<HTMLCanvasElement>) {
    const active = pointers.current;
    if (!active.has(event.pointerId)) return;
    const before = gesture(active);
    active.set(event.pointerId, position(event.nativeEvent, event.currentTarget));
    const after = gesture(active);
    setCrop(prev => transformCrop(image, prev, after.span / before.span, before.anchor, after.anchor));
  }

  function setZoom(value: number) {
    setCrop(prev => transformCrop(image, prev, value * prev.side / maxSide));
  }

  return (
    <section aria-label="裁剪头像" className="my-auto flex h-full max-h-[540px] shrink-0 flex-col gap-2 [@media(max-height:600px)]:gap-1">
      <div className="flex items-center justify-between">
        <h3 className="font-display text-base font-bold text-[#f5dca2]">裁剪头像</h3>
        <button type="button" className="flex items-center gap-1 py-1 text-xs text-[#e5bf74]" onClick={() => setCrop(centerCrop(image))}>
          <RotateCcw className="h-3.5 w-3.5" />重置
        </button>
      </div>
      <div className="grid min-h-[104px] flex-1 place-items-center [container-type:size]">
        <div className="relative size-[min(100cqw,100cqh)] overflow-hidden rounded-xl ring-1 ring-[#b69258]">
          <canvas ref={canvas} width={512} height={512} tabIndex={0}
            aria-label="拖动图片调整头像位置，也可用方向键微调"
            className="block h-full w-full cursor-grab touch-none focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-[#ffe19a] active:cursor-grabbing"
            onPointerDown={e => {
              if (e.button !== 0 || pointers.current.size >= 2) return;
              e.currentTarget.setPointerCapture(e.pointerId);
              pointers.current.set(e.pointerId, position(e.nativeEvent, e.currentTarget));
            }}
            onPointerMove={move}
            onLostPointerCapture={e => pointers.current.delete(e.pointerId)}
            onKeyDown={e => {
              const dx = Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft');
              const dy = Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp');
              if (!dx && !dy) return;
              e.preventDefault();
              const step = e.shiftKey ? 0.05 : 0.01;
              setCrop(prev => transformCrop(image, prev, 1, { x: 0, y: 0 }, { x: dx * step, y: dy * step }));
            }}
          />
          <div aria-hidden="true" className="pointer-events-none absolute inset-0 rounded-full border border-white/70 shadow-[0_0_0_400px_rgba(15,8,4,0.55)]" />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-1/3 inset-y-0 border-x border-white/30" />
          <div aria-hidden="true" className="pointer-events-none absolute inset-y-1/3 inset-x-0 border-y border-white/30" />
        </div>
      </div>
      <p className="text-center text-xs text-[#cbb697] [@media(max-height:600px)]:hidden">拖动调整位置 · 滚轮或双指缩放</p>
      <div className="flex items-center gap-2">
        <button type="button" aria-label="缩小头像" disabled={zoom <= 1} onClick={() => setZoom(zoom - 0.1)}
          className="th-btn-secondary size-8 shrink-0 rounded-lg disabled:opacity-40">−</button>
        <input aria-label="头像缩放" type="range" min={100} max={MAX_ZOOM * 100} step={1} value={percent}
          onChange={e => setZoom(Number(e.target.value) / 100)}
          className="h-8 min-w-0 flex-1 cursor-pointer accent-[#e6bc68]" />
        <button type="button" aria-label="放大头像" disabled={zoom >= MAX_ZOOM} onClick={() => setZoom(zoom + 0.1)}
          className="th-btn-secondary grid size-8 shrink-0 place-items-center rounded-lg disabled:opacity-40">
          <Plus className="size-4" />
        </button>
        <output className="w-10 text-right text-xs tabular-nums text-[#ecc977]">{percent}%</output>
      </div>
      <div className="flex gap-2 text-sm font-semibold">
        <button type="button" className="th-btn-secondary min-h-9 flex-1 rounded-lg" onClick={onCancel}>取消</button>
        <button type="button" className="th-btn-primary flex min-h-9 flex-[2] items-center justify-center gap-1 rounded-lg"
          onClick={() => onConfirm(crop)}><Check className="size-4" />确认裁剪</button>
      </div>
    </section>
  );
}
