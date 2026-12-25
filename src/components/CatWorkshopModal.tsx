import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CAT_BREEDS,
  applyCoreColorChange,
  createDefaultCatConfig,
  createWhiteMoldConfig,
  getBreedSpec,
  normalizeCatConfig,
  type CoreColorKey,
} from '../shared/catBreeds';
import { AvatarPicker } from './AvatarPicker';
import { CatWorkshopScene } from '../engine/catWorkshopScene';
import type { CatConfig, CatPaintStroke, CatPattern } from '../shared/types';
import { Brush, RotateCcw, Save, Sparkles, Undo2, Trash2, Orbit, X, Palette } from './icons';

interface CatWorkshopModalProps {
  initialConfig: CatConfig;
  onSave: (config: CatConfig) => Promise<void>;
  onClose: () => void;
}

const CORE_COLOR_CONTROLS: { key: CoreColorKey; label: string; hint: string }[] = [
  { key: 'body', label: '身体主色', hint: '躯干与头部' },
  { key: 'accent', label: '局部辅色', hint: '腹·耳·四肢·尾' },
  { key: 'eyes', label: '瞳孔颜色', hint: '眼眸虹膜' },
  { key: 'outfitPrimary', label: '唐装主色', hint: '锦袍与金边' },
];

const PATTERNS: { id: CatPattern; label: string }[] = [
  { id: 'solid', label: '纯色' },
  { id: 'tabby', label: '虎斑纹' },
  { id: 'calico', label: '三花块' },
  { id: 'cow', label: '奶牛斑' },
  { id: 'point', label: '重点色' },
  { id: 'tuxedo', label: '礼服白腹' },
];

const BRUSH_SWATCHES = ['#242226', '#d87a2c', '#f7f3ea', '#c93832', '#3a78b5', '#788492', '#f29ea3', '#d4a644'];

export const CatWorkshopModal: React.FC<CatWorkshopModalProps> = ({
  initialConfig,
  onSave,
  onClose,
}) => {
  const [config, setConfig] = useState<CatConfig>(() => normalizeCatConfig(initialConfig));
  const [toolMode, setToolMode] = useState<'orbit' | 'paint'>('orbit');
  const [brushColor, setBrushColor] = useState('#d87a2c');
  const [brushRadius, setBrushRadius] = useState(0.055);
  const [processingAvatar, setProcessingAvatar] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const studioRef = useRef<CatWorkshopScene | null>(null);
  const onStrokeRef = useRef<(s: CatPaintStroke) => void>(() => {});

  onStrokeRef.current = (stroke: CatPaintStroke) => {
    setConfig((prev) => ({
      ...prev,
      isWhiteMold: false,
      paintStrokes: [...prev.paintStrokes.slice(-210), stroke],
    }));
  };

  useEffect(() => {
    if (!canvasMountRef.current) return;
    const studio = new CatWorkshopScene(canvasMountRef.current, config, (s) =>
      onStrokeRef.current(s),
    );
    studioRef.current = studio;
    return () => {
      studio.dispose();
      studioRef.current = null;
    };
    // Mount WebGL canvas once
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    studioRef.current?.setCatConfig(config);
  }, [config]);

  useEffect(() => {
    studioRef.current?.setToolMode(processingAvatar ? 'orbit' : toolMode);
  }, [toolMode, processingAvatar]);

  const previewAvatar = useCallback((canvas: HTMLCanvasElement | null) => {
    studioRef.current?.previewAvatar(canvas);
  }, []);

  useEffect(() => {
    studioRef.current?.setBrush(brushColor, brushRadius);
  }, [brushColor, brushRadius]);

  const activeBreedSpec = getBreedSpec(config.breed);

  const handleSelectBreed = (breedId: CatConfig['breed']) => {
    const next = config.isWhiteMold
      ? createWhiteMoldConfig(breedId, config.name)
      : createDefaultCatConfig(breedId, config.name);
    setConfig({ ...next, avatar: config.avatar });
  };

  const handleApplyWhiteMold = () => {
    setConfig({ ...createWhiteMoldConfig(config.breed, config.name), avatar: config.avatar });
  };

  const handleApplyDefaultPalette = () => {
    setConfig({ ...createDefaultCatConfig(config.breed, config.name), avatar: config.avatar });
  };

  const getCoreColorValue = (key: CoreColorKey): string => {
    if (key === 'accent') return config.colors.belly;
    return config.colors[key];
  };

  const handleCoreColorChange = (key: CoreColorKey, value: string) => {
    setConfig((prev) => ({
      ...prev,
      isWhiteMold: false,
      colors: applyCoreColorChange(prev.colors, prev.breed, key, value),
    }));
  };

  const handleSave = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      await onSave({
        ...config,
        name: config.name.trim() || activeBreedSpec.name,
      });
      onClose();
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : '保存失败，请检查登录状态或网络连接后重试');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 md:p-5">
      <div className="flex h-[90dvh] max-h-[820px] w-full max-w-6xl flex-col overflow-hidden rounded-xl border border-[#c9a25c]/50 bg-[#1e130c] shadow-2xl">
        {/* Header */}
        <div className="flex shrink-0 items-center justify-between border-b border-[#4a3221] bg-[#160d08] px-3 py-2 sm:px-5 sm:py-3">
          <div className="flex items-center gap-3">
            <Palette className="h-5 w-5 text-[#e4be70]" />
            <h2 className="font-display text-lg font-bold text-[#f7ebd4]">
              <span className="hidden sm:inline">3D 猫咪白模与涂装工坊</span>
              <span className="sm:hidden">猫咪工坊</span>
            </h2>
            <span className="hidden text-xs text-[#b59c7b] lg:inline">
              {toolMode === 'orbit' ? '拖动旋转 · 滚轮或双指缩放 · 轻点猫咪互动' : '拖动涂鸦 · 切回旋转视角可与猫咪互动'}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleSave}
              disabled={saving || processingAvatar}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#9e2922] px-4 py-1.5 text-sm font-bold text-[#fff5e4] hover:bg-[#b8322a] disabled:opacity-50 whitespace-nowrap"
            >
              <Save className="h-4 w-4" />
              {saving ? '保存中...' : processingAvatar ? '裁剪中…' : '保存猫猫配置'}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="关闭猫咪工坊"
              className="rounded-lg p-1.5 text-[#bda584] hover:bg-[#322014] hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* Main split body */}
        <div className="flex min-h-0 flex-1 flex-col lg:flex-row [@media(max-height:540px)_and_(min-width:480px)]:flex-row">
          {/* Left: 3D Turntable Studio Viewport */}
          <div className="relative flex min-w-0 min-h-[min(32dvh,280px)] flex-1 flex-col bg-[#231710]">
            <div ref={canvasMountRef} data-testid="workshop-canvas" className="h-full w-full" />

            {/* Top-left Breed title overlay */}
            <div className="pointer-events-none absolute left-4 top-4 hidden lg:block rounded-lg border border-[#c9a25c]/30 bg-[#170e09]/85 px-3.5 py-2">
              <div className="font-display text-base font-bold text-[#f8ebd4]">
                {config.name || activeBreedSpec.name}
              </div>
              <div className="text-xs text-[#cfb48c]">
                {activeBreedSpec.name} · <span className="hidden sm:inline">{activeBreedSpec.subtitle}</span>
                <span className="sm:hidden">{toolMode === 'orbit' ? '轻点猫咪互动' : activeBreedSpec.subtitle}</span>
              </div>
            </div>

            {/* Bottom studio toolbar */}
            <div hidden={processingAvatar} className="absolute bottom-4 left-1/2 flex w-max max-w-[calc(100%-2rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-2 rounded-lg border border-[#c9a25c]/35 bg-[#160d08]/92 px-3 py-2">
              <button
                type="button"
                onClick={() => setToolMode('orbit')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold whitespace-nowrap ${
                  toolMode === 'orbit'
                    ? 'bg-[#c99b44] text-[#1a1008]'
                    : 'bg-[#2a1b11] text-[#dfd0b8] hover:bg-[#3a2619]'
                }`}
              >
                <Orbit className="h-3.5 w-3.5" />
                360°旋转视角
              </button>
              <button
                type="button"
                onClick={() => setToolMode('paint')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold whitespace-nowrap ${
                  toolMode === 'paint'
                    ? 'bg-[#c99b44] text-[#1a1008]'
                    : 'bg-[#2a1b11] text-[#dfd0b8] hover:bg-[#3a2619]'
                }`}
              >
                <Brush className="h-3.5 w-3.5" />
                画笔自由涂鸦
              </button>
              <button
                type="button"
                onClick={handleApplyWhiteMold}
                className="inline-flex items-center gap-1 rounded-md bg-[#342419] px-2.5 py-1.5 text-xs text-[#f0e6d6] hover:bg-[#493222] whitespace-nowrap"
              >
                纯白模
              </button>
              <button
                type="button"
                onClick={handleApplyDefaultPalette}
                className="inline-flex items-center gap-1 rounded-md bg-[#342419] px-2.5 py-1.5 text-xs text-[#f2d084] hover:bg-[#493222] whitespace-nowrap"
              >
                <Sparkles className="h-3.5 w-3.5" />
                默认配色
              </button>
              <button
                type="button"
                onClick={() => studioRef.current?.resetCamera()}
                aria-label="重置视角"
                className="rounded-md bg-[#2a1b11] p-1.5 text-[#cbb38e] hover:bg-[#3e291b]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Right: Compact Single-Screen Configuration Panel */}
          <div className="teahouse-scroll flex h-full min-h-0 w-full flex-col gap-3.5 overflow-y-auto overscroll-contain [@media(max-height:540px)_and_(min-width:480px)]:w-1/2 border-t border-[#4a3221] bg-[#1a100a] p-4 [@media(max-height:600px)]:p-2 lg:w-[420px] lg:border-l lg:border-t-0">
            {saveError && !processingAvatar && (
              <div
                role="alert"
                className="rounded-lg border border-[#c94a44]/60 bg-[#3a1615] px-3 py-2 text-xs text-[#ffb8b4]"
              >
                {saveError}
              </div>
            )}
            <AvatarPicker
              cat={config}
              disabled={saving || processingAvatar}
              onBusy={setProcessingAvatar}
              onPreview={previewAvatar}
              onChange={(avatar) => setConfig((prev) => ({ ...prev, avatar }))}
            />
            <div hidden={processingAvatar} className="contents">
            {/* 1. Custom Cat Name */}
            <div>
              <label htmlFor="cat-custom-name" className="mb-1.5 block text-xs font-semibold text-[#e6c37a]">
                猫咪名字（实时展示在牌桌头顶与结算榜）
              </label>
              <input
                id="cat-custom-name"
                type="text"
                maxLength={14}
                value={config.name}
                onChange={(e) => setConfig((prev) => ({ ...prev, name: e.target.value }))}
                placeholder="给你的猫起个霸气的名字"
                className="w-full rounded-lg border border-[#6e4c2e] bg-[#120a06] px-3 py-1.5 text-sm font-medium text-[#fff5e4] focus:border-[#e0b85e] focus:outline-none"
              />
            </div>

            {/* 2. 5 Cat Breeds Selector (Compact 2-col grid with balanced 5th card) */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-semibold text-[#e6c37a]">选择 3D 猫咪品种（5 款独立白模）</span>
                <span className="text-[#9e8669]">{activeBreedSpec.name}</span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {CAT_BREEDS.map((b, idx) => {
                  const selected = b.id === config.breed;
                  const isSpanFull = CAT_BREEDS.length % 2 === 1 && idx === CAT_BREEDS.length - 1;
                  return (
                    <button
                      key={b.id}
                      type="button"
                      onClick={() => handleSelectBreed(b.id)}
                      className={`rounded-lg border px-2.5 py-2 text-left transition-colors ${
                        isSpanFull ? 'col-span-2 flex items-center justify-between gap-2' : ''
                      } ${
                        selected
                          ? 'border-[#e0b85e] bg-[#3a2214] text-[#fff3dd]'
                          : 'border-[#3d281a] bg-[#140c07] text-[#cbb698] hover:border-[#6e4c2e]'
                      }`}
                    >
                      <div className="text-xs font-bold">{b.name}</div>
                      <div className="truncate text-[11px] text-[#9e8669]">{b.subtitle}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 3. Brush Controls when in Paint Mode */}
            {toolMode === 'paint' && (
              <div className="rounded-lg border border-[#c99b44]/40 bg-[#26180f] p-2.5">
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="font-semibold text-[#f3cf80]">画笔涂鸦（直接涂抹左侧 3D 模型）</span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        setConfig((prev) => ({
                          ...prev,
                          paintStrokes: prev.paintStrokes.slice(0, -1),
                        }))
                      }
                      className="inline-flex items-center gap-1 rounded bg-[#3a2417] px-2 py-1 text-[11px] text-[#e5d0b3] hover:bg-[#4e3221]"
                    >
                      <Undo2 className="h-3 w-3" />
                      撤销
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfig((prev) => ({ ...prev, paintStrokes: [] }))}
                      className="inline-flex items-center gap-1 rounded bg-[#4a1c19] px-2 py-1 text-[11px] text-[#ffb9b4] hover:bg-[#612521]"
                    >
                      <Trash2 className="h-3 w-3" />
                      清空
                    </button>
                  </div>
                </div>
                <div className="mb-2 flex flex-wrap items-center gap-1.5">
                  {BRUSH_SWATCHES.map((sw) => (
                    <button
                      key={sw}
                      type="button"
                      aria-label={`画笔颜色 ${sw}`}
                      onClick={() => setBrushColor(sw)}
                      style={{ backgroundColor: sw }}
                      className={`h-5 w-5 rounded-full border-2 ${
                        brushColor === sw ? 'border-[#ffd875] scale-110' : 'border-[#4a3221]'
                      }`}
                    />
                  ))}
                  <input
                    type="color"
                    aria-label="自定义画笔颜色"
                    value={brushColor}
                    onChange={(e) => setBrushColor(e.target.value)}
                    className="h-5 w-7 cursor-pointer rounded border border-[#6e4c2e] bg-transparent"
                  />
                </div>
                <label className="flex items-center gap-2 text-xs text-[#cbb38e]">
                  <span>笔刷粗细</span>
                  <input
                    type="range"
                    min={0.02}
                    max={0.12}
                    step={0.005}
                    value={brushRadius}
                    onChange={(e) => setBrushRadius(Number(e.target.value))}
                    className="flex-1 accent-[#d9a648]"
                  />
                </label>
              </div>
            )}

            {/* 4. Coat Pattern & Blush */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-xs font-semibold text-[#e6c37a]">花纹叠加与腮红</span>
                <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-[#ebd8bc]">
                  <input
                    type="checkbox"
                    checked={config.blush}
                    onChange={(e) =>
                      setConfig((prev) => ({ ...prev, isWhiteMold: false, blush: e.target.checked }))
                    }
                    className="accent-[#e07a85]"
                  />
                  可爱腮红
                </label>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {PATTERNS.map((pat) => (
                  <button
                    key={pat.id}
                    type="button"
                    onClick={() =>
                      setConfig((prev) => ({ ...prev, isWhiteMold: false, pattern: pat.id }))
                    }
                    className={`rounded-md border py-1.5 text-xs font-medium transition-colors ${
                      config.pattern === pat.id && !config.isWhiteMold
                        ? 'border-[#e0b85e] bg-[#3a2315] text-[#fff4e0]'
                        : 'border-[#3d281a] bg-[#140c07] text-[#bfa786] hover:border-[#6e4c2e]'
                    }`}
                  >
                    {pat.id === 'calico' && config.breed === 'ragdoll' ? '狸花加白' : pat.label}
                  </button>
                ))}
              </div>
            </div>

            {/* 5. Streamlined 4-Core Color Pickers (2x2 Grid with Auto-Derived Details) */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-semibold text-[#e6c37a]">核心部位调色</span>
                <span className="text-[11px] text-[#9e8669]">爪垫与金边自动协调</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                {CORE_COLOR_CONTROLS.map((ctrl) => (
                  <label
                    key={ctrl.key}
                    className="flex cursor-pointer items-center justify-between rounded-lg border border-[#3d281a] bg-[#140c07] px-2.5 py-2 transition-colors hover:border-[#6e4c2e]"
                  >
                    <div className="min-w-0 pr-2">
                      <div className="text-xs font-semibold text-[#eee0c8]">{ctrl.label}</div>
                      <div className="truncate text-[10px] text-[#9c8468]">{ctrl.hint}</div>
                    </div>
                    <input
                      type="color"
                      aria-label={ctrl.label}
                      value={getCoreColorValue(ctrl.key)}
                      onChange={(e) => handleCoreColorChange(ctrl.key, e.target.value)}
                      className="h-6 w-8 shrink-0 cursor-pointer rounded border-0 bg-transparent"
                    />
                  </label>
                ))}
              </div>
            </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
