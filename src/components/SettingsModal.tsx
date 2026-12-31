import React from 'react';
import type {
  GameSettings,
  GraphicsQuality,
  HandScalePreset,
  VoiceDialect,
} from '../shared/gameSettings';
import type { CameraPreset, TileBackStyle } from '../shared/types';
import {
  CAMERA_25D_PRESET_STOPS,
  clampCamera25dHeight,
  formatCamera25dHeightLabel,
} from '../shared/camera25d';
import { ArrowUpDown, Sliders, Volume2, VolumeX, Eye, Sparkles, Camera, X } from './icons';

interface SettingsModalProps {
  settings: GameSettings;
  isSpectator?: boolean;
  onChange: (patch: Partial<GameSettings>) => void;
  onClose: () => void;
}

const BACK_STYLES: { id: TileBackStyle; label: string; color: string }[] = [
  { id: 'jade', label: '翡翠绿', color: '#247353' },
  { id: 'amber', label: '琥珀金', color: '#b87d28' },
  { id: 'azure', label: '霁蓝青', color: '#28578a' },
];

const QUALITY_OPTS: { id: GraphicsQuality; label: string }[] = [
  { id: 'low', label: '流畅' },
  { id: 'medium', label: '均衡' },
  { id: 'high', label: '高清' },
];

const HAND_SCALE_OPTS: { id: HandScalePreset; label: string }[] = [
  { id: 'compact', label: '紧凑' },
  { id: 'standard', label: '标准' },
  { id: 'large', label: '加大' },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  settings,
  isSpectator = false,
  onChange,
  onClose,
}) => {
  const cameraOptions: { id: CameraPreset; label: string }[] = isSpectator
    ? [
        { id: 'spectator_follow', label: '侧后观战' },
        { id: 'table25d', label: '2.5D 雀桌' },
      ]
    : [
        { id: 'table25d', label: '2.5D 雀桌' },
        { id: 'classic', label: '经典 3D' },
      ];

  const ToggleRow: React.FC<{
    label: string;
    desc: string;
    checked: boolean;
    onToggle: () => void;
  }> = ({ label, desc, checked, onToggle }) => (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-[#452e1e]/75 bg-[#160e09] px-3 py-2">
      <div className="min-w-0">
        <div className="text-xs font-semibold text-[#f3e5cc]">{label}</div>
        <div className="text-[11px] text-[#9b856b]">{desc}</div>
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={onToggle}
        className={`relative h-5 w-9 shrink-0 rounded-full border transition-colors ${
          checked
            ? 'border-[#e0be6d] bg-[#2a6d53]'
            : 'border-[#5a402c] bg-[#291b12]'
        }`}
      >
        <span
          className={`block h-3.5 w-3.5 rounded-full bg-[#fff5e2] shadow transition-transform ${
            checked ? 'translate-x-4' : 'translate-x-0.5'
          }`}
        />
      </button>
    </div>
  );

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div className="th-panel th-animate-modal flex max-h-[90vh] w-full max-w-xl flex-col overflow-hidden rounded-xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[#4a3221] bg-[#170e09] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-[#dfc070]" />
            <h2 className="font-display text-lg font-bold text-[#f7ecd7]">茶馆游戏设置</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭设置"
            className="rounded-md p-1 text-[#bfa88a] hover:bg-[#322014] hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="teahouse-scroll space-y-4 overflow-y-auto p-5">
          {/* 1. 音频与方言 */}
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="inline-flex items-center gap-1.5 text-xs font-bold tracking-wider text-[#dfc070]">
                {settings.muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                声音与语音报牌
              </h3>
              <button
                type="button"
                onClick={() => onChange({ muted: !settings.muted })}
                className={`rounded-md border px-2.5 py-0.5 text-[11px] font-semibold ${
                  settings.muted
                    ? 'border-[#c95b53] bg-[#3d1816] text-[#ffb9b4]'
                    : 'border-[#5a402c] bg-[#24160e] text-[#dfd0b8] hover:border-[#c9a45c]'
                }`}
              >
                {settings.muted ? '已静音（点击恢复）' : '静音'}
              </button>
            </div>

            <div className="space-y-2 rounded-lg border border-[#452e1e]/75 bg-[#160e09] p-3">
              {[
                { key: 'masterVolume' as const, label: '总音量', val: settings.masterVolume },
                { key: 'sfxVolume' as const, label: '牌桌音效', val: settings.sfxVolume },
                { key: 'voiceVolume' as const, label: '语音报牌', val: settings.voiceVolume },
              ].map((row) => (
                <label key={row.key} className="flex items-center gap-3 text-xs">
                  <span className="w-16 shrink-0 text-[#d5c1a3]">{row.label}</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={row.val}
                    disabled={settings.muted}
                    onChange={(e) => onChange({ [row.key]: Number(e.target.value) })}
                    className="flex-1 accent-[#d6ad58] disabled:opacity-45"
                  />
                  <span className="font-num w-9 text-right text-[11px] text-[#e6c982]">
                    {Math.round(row.val * 100)}%
                  </span>
                </label>
              ))}

              <div className="flex items-center justify-between border-t border-[#362316] pt-2.5 text-xs">
                <span className="text-[#d5c1a3]">报牌与嘲讽方言</span>
                <div className="flex gap-1.5">
                  {(
                    [
                      { id: 'changsha', label: '长沙话' },
                      { id: 'mandarin', label: '普通话' },
                    ] as { id: VoiceDialect; label: string }[]
                  ).map((d) => (
                    <button
                      key={d.id}
                      type="button"
                      onClick={() => onChange({ dialect: d.id })}
                      className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
                        settings.dialect === d.id
                          ? 'bg-[#c99b44] text-[#1a1008]'
                          : 'bg-[#25170f] text-[#bca587] hover:bg-[#362216]'
                      }`}
                    >
                      {d.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* 2. 牌面与对局辅助 */}
          <section className="space-y-2">
            <h3 className="inline-flex items-center gap-1.5 text-xs font-bold tracking-wider text-[#dfc070]">
              <Eye className="h-3.5 w-3.5" />
              牌面可读性与辅助
            </h3>
            <div className="space-y-2">
              <ToggleRow
                label="同牌联动高亮"
                desc="悬停自己手牌时，柔和高亮场上已公开的相同麻将牌"
                checked={settings.sameTileHighlight}
                onToggle={() => onChange({ sameTileHighlight: !settings.sameTileHighlight })}
              />
              <ToggleRow
                label="听牌辅助提示"
                desc="可听牌时在手牌上方标记可打牌张，并显示灯泡按钮点击查看完整听口"
                checked={settings.showTingHelper}
                onToggle={() => onChange({ showTingHelper: !settings.showTingHelper })}
              />
              <ToggleRow
                label="AI 训练模式（出牌教练）"
                desc="仅单人练习局生效，好友开黑自动禁用；轮到行动时显示 AI 推荐动作与净分"
                checked={settings.trainingMode}
                onToggle={() => onChange({ trainingMode: !settings.trainingMode })}
              />
              <ToggleRow
                label="单人练习显示对手手牌"
                desc="仅单人练习局生效，好友开黑强制禁用；开启后可在牌桌上直接明牌查看三家 AI 手牌"
                checked={settings.revealOpponentHands}
                onToggle={() => onChange({ revealOpponentHands: !settings.revealOpponentHands })}
              />
              <ToggleRow
                label="出牌牌面提示"
                desc="对手或自己出牌时在中央骰子区弹出精简方形牌面提示"
                checked={settings.showDiscardPreview}
                onToggle={() => onChange({ showDiscardPreview: !settings.showDiscardPreview })}
              />
              <div className="flex items-center justify-between gap-3 rounded-lg border border-[#452e1e]/75 bg-[#160e09] px-3 py-2">
                <div>
                  <div className="text-xs font-semibold text-[#f3e5cc]">手牌显示尺寸</div>
                  <div className="text-[11px] text-[#9b856b]">按个人习惯微调底部手牌缩放比例</div>
                </div>
                <div className="flex gap-1">
                  {HAND_SCALE_OPTS.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onChange({ handScale: opt.id })}
                      className={`rounded-md px-2.5 py-1 text-xs font-semibold ${
                        settings.handScale === opt.id
                          ? 'bg-[#c99b44] text-[#1a1008]'
                          : 'bg-[#26180f] text-[#bca587] hover:bg-[#382316]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* 3. 画面品质、牌背与摄像机视角 */}
          <section className="space-y-2">
            <h3 className="inline-flex items-center gap-1.5 text-xs font-bold tracking-wider text-[#dfc070]">
              <Sparkles className="h-3.5 w-3.5" />
              画面品质与牌桌外观
            </h3>
            <div className="space-y-2 rounded-lg border border-[#452e1e]/75 bg-[#160e09] p-3">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="text-[#d5c1a3]">麻将牌背颜色</span>
                <div className="flex gap-1.5">
                  {BACK_STYLES.map((b) => (
                    <button
                      key={b.id}
                      type="button"
                      onClick={() => onChange({ tileBackStyle: b.id })}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-semibold transition-colors ${
                        settings.tileBackStyle === b.id
                          ? 'border-[#e6c46d] bg-[#c99b44] text-[#1a1008]'
                          : 'border-[#3f2a1c] bg-[#22150d] text-[#b8a082] hover:border-[#6e4f32]'
                      }`}
                    >
                      <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: b.color }} />
                      {b.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="text-[#d5c1a3]">渲染画质（优先保证手牌清晰）</span>
                <div className="flex gap-1">
                  {QUALITY_OPTS.map((q) => (
                    <button
                      key={q.id}
                      type="button"
                      onClick={() => onChange({ quality: q.id })}
                      className={`rounded-md px-3 py-1 text-xs font-semibold ${
                        settings.quality === q.id
                          ? 'bg-[#c99b44] text-[#1a1008]'
                          : 'bg-[#26180f] text-[#bca587] hover:bg-[#382316]'
                      }`}
                    >
                      {q.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="inline-flex items-center gap-1 text-[#d5c1a3]">
                  <Camera className="h-3.5 w-3.5 text-[#c9a45c]" />
                  默认摄像机视角
                </span>
                <div className="flex flex-wrap justify-end gap-1">
                  {cameraOptions.map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => onChange({ cameraPreset: c.id })}
                      className={`rounded-md px-2 py-1 text-[11px] font-semibold ${
                        settings.cameraPreset === c.id
                          ? 'bg-[#c99b44] text-[#1a1008]'
                          : 'bg-[#26180f] text-[#bca587] hover:bg-[#382316]'
                      }`}
                    >
                      {c.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5 border-t border-[#362316] pt-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1 text-[#d5c1a3]">
                    <ArrowUpDown className="h-3.5 w-3.5 text-[#c9a45c]" />
                    2.5D 镜头高度
                  </span>
                  <span className="font-num text-[11px] text-[#e6c982]">
                    {formatCamera25dHeightLabel(settings.camera25dHeight)} · {Math.round(settings.camera25dHeight * 100)}%
                  </span>
                </div>
                <div className="flex items-center gap-2.5">
                  <span className="text-[10px] text-[#9b856b]">近桌</span>
                  <input
                    type="range"
                    aria-label="2.5D 镜头高度"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.camera25dHeight}
                    onChange={(e) =>
                      onChange({
                        cameraPreset: 'table25d',
                        camera25dHeight: clampCamera25dHeight(Number(e.target.value)),
                      })
                    }
                    className="flex-1 accent-[#d6ad58]"
                  />
                  <span className="text-[10px] text-[#9b856b]">高空</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] text-[#8d765c]">牌局中也可直接用鼠标滚轮或顶栏滑条微调</span>
                  <div className="flex gap-1">
                    {CAMERA_25D_PRESET_STOPS.map((stop) => {
                      const active = Math.abs(settings.camera25dHeight - stop.height) <= 0.08;
                      return (
                        <button
                          key={stop.id}
                          type="button"
                          onClick={() =>
                            onChange({
                              cameraPreset: 'table25d',
                              camera25dHeight: stop.height,
                            })
                          }
                          className={`rounded-md px-2 py-0.5 text-[11px] font-semibold transition-colors ${
                            active
                              ? 'bg-[#c99b44] text-[#1a1008]'
                              : 'bg-[#26180f] text-[#bca587] hover:bg-[#382316]'
                          }`}
                        >
                          {stop.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>

            <ToggleRow
              label="牌桌动效与茶气氛围"
              desc="开启摸牌出牌抛物线、灯笼轻摆与热茶袅袅热气"
              checked={settings.animationsEnabled}
              onToggle={() => onChange({ animationsEnabled: !settings.animationsEnabled })}
            />
            <ToggleRow
              label="性能监控浮层"
              desc="在屏幕角落显示 WebGPU/WebGL 2 后端、FPS、Draw Calls 与显存统计"
              checked={settings.showPerfOverlay}
              onToggle={() => onChange({ showPerfOverlay: !settings.showPerfOverlay })}
            />
          </section>
        </div>

        <div className="flex items-center justify-between border-t border-[#4a3221] bg-[#170e09] px-5 py-3">
          <span className="text-[11px] text-[#9b856b]">所有偏好设置已自动保存在本地</span>
          <button
            type="button"
            onClick={onClose}
            className="th-btn-primary rounded-lg px-5 py-1.5 text-xs font-bold"
          >
            完成
          </button>
        </div>
      </div>
    </div>
  );
};
