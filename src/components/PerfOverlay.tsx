import React, { useEffect, useState } from 'react';
import { Activity, ChevronDown, ChevronUp, X } from 'lucide-react';
import type { SceneRenderStats } from '../engine/mahjongSceneController';

interface PerfOverlayProps {
  getStats: () => SceneRenderStats | null;
  positionClass?: string;
  onClose: () => void;
}

function formatMemoryMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '--';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const PerfOverlay: React.FC<PerfOverlayProps> = ({
  getStats,
  positionClass = 'bottom-3 left-3',
  onClose,
}) => {
  const [expanded, setExpanded] = useState(true);
  const [stats, setStats] = useState<SceneRenderStats | null>(() => getStats());

  useEffect(() => {
    const sample = () => setStats(getStats());
    sample();
    const timer = window.setInterval(sample, 400);
    return () => window.clearInterval(timer);
  }, [getStats]);

  const backend = stats?.backend ?? 'initializing';
  const backendLabel =
    backend === 'webgpu'
      ? 'WebGPU'
      : backend === 'webgl2'
        ? 'WebGL 2 (回退)'
        : '初始化中';
  const backendShort =
    backend === 'webgpu' ? 'WebGPU' : backend === 'webgl2' ? 'WebGL 2' : 'Init';
  const backendBadgeClass =
    backend === 'webgpu'
      ? 'border-[#4cb58a]/60 bg-[#153528] text-[#8ef0c3]'
      : backend === 'webgl2'
        ? 'border-[#d6a34f]/60 bg-[#382712] text-[#ffd78a]'
        : 'border-[#6d5844]/60 bg-[#231912] text-[#cbb697]';

  const fps = stats?.fps ?? 0;
  const fpsColor =
    fps >= 50 ? 'text-[#8ef0c3]' : fps >= 30 ? 'text-[#ffd78a]' : 'text-[#ff9b95]';

  if (!expanded) {
    return (
      <div className={`pointer-events-auto fixed z-40 ${positionClass}`}>
        <button
          type="button"
          onClick={() => setExpanded(true)}
          title="展开性能监控浮层"
          className="flex items-center gap-1.5 rounded-lg border border-[#c9a45c]/45 bg-[#140c08]/90 px-2.5 py-1 font-mono text-[11px] text-[#f3e3c3] shadow-lg backdrop-blur-sm transition-colors hover:border-[#e6c46d]"
        >
          <Activity className="h-3 w-3 text-[#dfc070]" />
          <span className={`rounded border px-1 py-0.2 text-[10px] font-bold ${backendBadgeClass}`}>
            {backendShort}
          </span>
          <span className={`font-bold tabular-nums ${fpsColor}`}>{fps} FPS</span>
          <ChevronUp className="h-3 w-3 text-[#b59c7b]" />
        </button>
      </div>
    );
  }

  return (
    <div className={`pointer-events-auto fixed z-40 w-[224px] select-none ${positionClass}`}>
      <div className="rounded-lg border border-[#c9a45c]/45 bg-[#140c08]/92 p-2.5 font-mono text-[11px] text-[#ebdab9] shadow-2xl backdrop-blur-sm">
        <div className="mb-1.5 flex items-center justify-between gap-1.5 border-b border-[#3e2a1b] pb-1.5">
          <div className="flex items-center gap-1.5">
            <Activity className="h-3.5 w-3.5 text-[#dfc070]" />
            <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${backendBadgeClass}`}>
              {backendLabel}
            </span>
          </div>
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              onClick={() => setExpanded(false)}
              aria-label="收起性能浮层"
              title="收起"
              className="rounded p-0.5 text-[#b59c7b] hover:bg-[#2a1a10] hover:text-white"
            >
              <ChevronDown className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="关闭性能浮层"
              title="关闭（可在设置中重新开启）"
              className="rounded p-0.5 text-[#b59c7b] hover:bg-[#2a1a10] hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-x-2.5 gap-y-1 text-[11px] tabular-nums">
          <div className="flex items-center justify-between">
            <span className="text-[#9e876c]">FPS</span>
            <span className={`font-bold ${fpsColor}`}>{fps}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#9e876c]">峰值帧</span>
            <span className="font-semibold text-[#f3e3c3]">
              {(stats?.maxFrameMs ?? 0).toFixed(1)} ms
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#9e876c]">Draw</span>
            <span className="font-semibold text-[#f3e3c3]">{stats?.calls ?? 0}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#9e876c]">三角面</span>
            <span className="font-semibold text-[#f3e3c3]">
              {((stats?.triangles ?? 0) / 1000).toFixed(1)}k
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#9e876c]">几何体</span>
            <span className="font-semibold text-[#f3e3c3]">{stats?.geometries ?? 0}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#9e876c]">纹理数</span>
            <span className="font-semibold text-[#f3e3c3]">{stats?.textures ?? 0}</span>
          </div>
        </div>

        {(stats?.texturesSizeBytes ?? 0) > 0 && (
          <div className="mt-1.5 flex items-center justify-between border-t border-[#3e2a1b]/80 pt-1 text-[10px] tabular-nums text-[#b49c7c]">
            <span>纹理 / 总显存</span>
            <span className="text-[#dfc070]">
              {formatMemoryMb(stats?.texturesSizeBytes ?? 0)} / {formatMemoryMb(stats?.totalMemoryBytes ?? 0)}
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
