import React, { useMemo } from 'react';
import { getTileBackDataUrl, getTileFaceDataUrl } from '../engine/tileFace2d';
import { tileLabel } from '../shared/mahjongRules';
import type { Bird, Meld, TileBackStyle, TileCode } from '../shared/types';

export type MahjongTileSize = 'xxs' | 'xs' | 'sm' | 'md' | 'lg' | 'xl';

const SIZE_MAP: Record<MahjongTileSize, { w: number; h: number; lip: number; radius: number }> = {
  xxs: { w: 22, h: 29, lip: 2, radius: 3 },
  xs: { w: 28, h: 37, lip: 3, radius: 4 },
  sm: { w: 36, h: 48, lip: 4, radius: 5 },
  md: { w: 44, h: 58, lip: 5, radius: 6 },
  lg: { w: 56, h: 74, lip: 6, radius: 7 },
  xl: { w: 70, h: 92, lip: 7, radius: 8 },
};

const BACK_LIP_COLOR: Record<TileBackStyle, string> = {
  jade: '#1f674a',
  amber: '#9c681d',
  azure: '#224c78',
};

export interface MahjongTileProps {
  code?: TileCode | null;
  faceDown?: boolean;
  backStyle?: TileBackStyle;
  size?: MahjongTileSize;
  /** 是否横放（用于副露标记来源座位或加杠叠放） */
  rotated?: boolean;
  selected?: boolean;
  highlighted?: boolean;
  disabled?: boolean;
  badge?: string;
  badgeTone?: 'gold' | 'red' | 'jade';
  className?: string;
}

/**
 * 统一 2D 高清实体感麻将牌组件：
 * 与 3D WebGL 共用 1024×1344 牌面图案与牌码映射。
 */
export const MahjongTile: React.FC<MahjongTileProps> = React.memo(
  ({
    code = null,
    faceDown = false,
    backStyle = 'jade',
    size = 'md',
    rotated = false,
    selected = false,
    highlighted = false,
    disabled = false,
    badge,
    badgeTone = 'gold',
    className = '',
  }) => {
    const dim = SIZE_MAP[size];
    const isBack = faceDown || code === null || code === undefined || code < 0 || code > 26;
    const imgSrc = useMemo(
      () => (isBack ? getTileBackDataUrl(backStyle) : getTileFaceDataUrl(code!)),
      [isBack, backStyle, code],
    );
    const label = isBack ? '麻将背面' : tileLabel(code!);

    const badgeClasses =
      badgeTone === 'red'
        ? 'bg-[#a82720] text-[#fff6e2] border-[#f2cd72]/90'
        : badgeTone === 'jade'
          ? 'bg-[#1f5d47] text-[#ecfff6] border-[#96d8bc]/80'
          : 'bg-[#c59638] text-[#1a1008] border-[#fae4a5]/90';

    const outerW = rotated ? dim.h : dim.w;
    const outerH = rotated ? dim.w + dim.lip : dim.h + dim.lip;

    return (
      <div
        role="img"
        aria-label={label}
        title={label}
        style={{ width: outerW, height: outerH }}
        className={`relative inline-flex shrink-0 select-none items-end justify-center ${
          selected ? '-translate-y-1.5' : ''
        } ${disabled ? 'opacity-65 saturate-75' : ''} ${className}`}
      >
        <div
          style={{
            width: rotated ? dim.h : dim.w,
            height: rotated ? dim.w : dim.h,
            borderRadius: dim.radius,
            boxShadow: highlighted
              ? `0 ${dim.lip}px 0 ${BACK_LIP_COLOR[backStyle]}, 0 0 0 2.5px #f0c95a, 0 5px 12px rgba(0,0,0,0.5)`
              : `0 ${dim.lip}px 0 ${BACK_LIP_COLOR[backStyle]}, 0 ${dim.lip + 2}px 6px rgba(0,0,0,0.42)`,
          }}
          className="relative overflow-hidden border border-[#d6c9ae] bg-[#f4eee0]"
        >
          {rotated ? (
            <div className="flex h-full w-full items-center justify-center">
              <img
                src={imgSrc}
                alt={label}
                draggable={false}
                style={{ width: dim.w, height: dim.h, maxWidth: 'none' }}
                className="-rotate-90 object-cover"
              />
            </div>
          ) : (
            <img
              src={imgSrc}
              alt={label}
              draggable={false}
              className="h-full w-full object-cover"
            />
          )}
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 h-[1.5px] bg-white/55"
          />
        </div>

        {badge && (
          <span
            className={`pointer-events-none absolute -right-1 -top-1.5 z-10 rounded border px-1 py-[1px] text-[9px] font-black leading-none shadow-md whitespace-nowrap ${badgeClasses}`}
          >
            {badge}
          </span>
        )}
      </div>
    );
  },
);
MahjongTile.displayName = 'MahjongTile';

export const MahjongWinningTile: React.FC<{
  code: TileCode;
  size?: MahjongTileSize;
  backStyle?: TileBackStyle;
  label?: string;
}> = ({ code, size = 'md', backStyle = 'jade', label = '胡' }) => (
  <div className="relative inline-flex items-end pt-1">
    <MahjongTile
      code={code}
      size={size}
      backStyle={backStyle}
      highlighted
      badge={label}
      badgeTone="red"
    />
  </div>
);

function formatMeldCaption(meld: Meld): string {
  switch (meld.type) {
    case 'chi':
      return '吃';
    case 'peng':
      return '碰';
    case 'an_gang':
      return meld.actionTag === 'kai_shai'
        ? '暗杠·开骰'
        : meld.actionTag === 'bu_zhang'
          ? '暗杠·补张'
          : '暗杠';
    case 'bu_gang':
      return meld.actionTag === 'kai_shai'
        ? '加杠·开骰'
        : meld.actionTag === 'bu_zhang'
          ? '加杠·补张'
          : '加杠';
    case 'ming_gang':
      return meld.actionTag === 'kai_shai'
        ? '明杠·开骰'
        : meld.actionTag === 'bu_zhang'
          ? '明杠·补张'
          : '明杠';
  }
}

/**
 * 独立副露 Sub Group 组件：
 * - 吃 / 碰：3 张牌清晰平排，来源座位对应的牌横放标记来源；
 * - 暗杠：4 张牌清晰平排 [暗, 明, 明, 暗]，一眼可数 4 张且符合结算揭牌习惯；
 * - 明杠：4 张牌清晰平排，来源位横放，绝不丢失第 4 张；
 * - 加杠：在原碰牌来源位上下双横叠放第 4 张，高度自然齐平、与真实麻将完全一致！
 */
export const MahjongMeld: React.FC<{
  meld: Meld;
  ownerSeat?: number;
  size?: MahjongTileSize;
  backStyle?: TileBackStyle;
  revealAnGang?: boolean;
}> = ({ meld, ownerSeat, size = 'xs', backStyle = 'jade', revealAnGang = true }) => {
  const isAnGang = meld.type === 'an_gang';
  const isBuGang = meld.type === 'bu_gang';
  const isMingGang = meld.type === 'ming_gang';
  const tiles = meld.tiles;

  // 根据来源座位计算横放索引（上家左、对家中、下家右）
  let sidewaysIdx = -1;
  if (
    !isAnGang &&
    ownerSeat !== undefined &&
    meld.fromSeat !== undefined &&
    meld.fromSeat !== ownerSeat
  ) {
    const rel = (meld.fromSeat - ownerSeat + 4) % 4; // 1=下家, 2=对家, 3=上家
    if (isMingGang) {
      sidewaysIdx = rel === 3 ? 0 : rel === 2 ? 1 : 3;
    } else {
      sidewaysIdx = rel === 3 ? 0 : rel === 2 ? 1 : 2;
    }
  } else if (isBuGang) {
    sidewaysIdx = 1;
  }

  return (
    <div className="inline-flex flex-col items-center gap-0.5">
      <div className="flex items-end gap-[2px]">
        {isAnGang ? (
          // 暗杠 4 张平排：[盖, 亮, 亮, 盖]；未揭牌时（tiles=[]）兜底渲染 4 张盖牌
          Array.from({ length: 4 }, (_, idx) => {
            const tileCode = tiles[idx] ?? null;
            const faceDown = tileCode === null || !revealAnGang || idx === 0 || idx === 3;
            return (
              <MahjongTile
                key={idx}
                code={faceDown ? null : tileCode}
                faceDown={faceDown}
                size={size}
                backStyle={backStyle}
              />
            );
          })
        ) : isBuGang && tiles.length >= 4 ? (
          // 加杠：原碰牌来源位双横叠放第 4 张（与相邻竖牌自然等高！）
          tiles.slice(0, 3).map((t, idx) =>
            idx === sidewaysIdx ? (
              <div key={idx} className="inline-flex flex-col items-center gap-[1px]">
                <MahjongTile code={tiles[3]} size={size} backStyle={backStyle} rotated />
                <MahjongTile code={t} size={size} backStyle={backStyle} rotated />
              </div>
            ) : (
              <MahjongTile key={idx} code={t} size={size} backStyle={backStyle} />
            ),
          )
        ) : (
          // 吃 / 碰 / 明杠：3 或 4 张清晰平排，来源牌横放
          tiles.map((t, idx) => (
            <MahjongTile
              key={idx}
              code={t}
              size={size}
              backStyle={backStyle}
              rotated={idx === sidewaysIdx}
            />
          ))
        )}
      </div>
      <span className="text-[10px] font-medium leading-none tracking-wide text-[#c3ae8e] whitespace-nowrap">
        {formatMeldCaption(meld)}
      </span>
    </div>
  );
};

export const MahjongHand: React.FC<{
  tiles: TileCode[];
  winningTile?: TileCode | null;
  winningLabel?: string;
  size?: MahjongTileSize;
  backStyle?: TileBackStyle;
}> = ({ tiles, winningTile = null, winningLabel = '胡', size = 'sm', backStyle = 'jade' }) => (
  <div className="flex flex-wrap items-end gap-[2.5px]">
    {tiles.map((code, idx) => (
      <MahjongTile key={`${code}_${idx}`} code={code} size={size} backStyle={backStyle} />
    ))}
    {winningTile !== null && (
      <div className="ml-2 sm:ml-3 inline-flex items-end">
        <MahjongWinningTile
          code={winningTile}
          size={size}
          backStyle={backStyle}
          label={winningLabel}
        />
      </div>
    )}
  </div>
);

/**
 * 完整玩家牌型总览组件：主手牌区域 + 独立 Sub 副露区域。
 * 宽屏空间充足时自动与主手牌分列左右独立展示，窄屏或复杂牌型自动换行到主手牌下方；
 * 无副露时自动隐藏，不留无意义空白占位。
 */
export const MahjongHandSummary: React.FC<{
  concealedHand: TileCode[];
  melds: Meld[];
  ownerSeat?: number;
  winningTile?: TileCode | null;
  winningLabel?: string;
  handSize?: MahjongTileSize;
  meldSize?: MahjongTileSize;
  backStyle?: TileBackStyle;
  layout?: 'stacked' | 'responsive';
}> = ({
  concealedHand,
  melds,
  ownerSeat,
  winningTile = null,
  winningLabel = '胡',
  handSize = 'sm',
  meldSize = 'xs',
  backStyle = 'jade',
  layout = 'responsive',
}) => (
  <div
    className={
      layout === 'responsive'
        ? 'flex flex-col gap-2 md:flex-row md:flex-wrap md:items-end md:justify-between md:gap-x-5 md:gap-y-2'
        : 'flex flex-col gap-2'
    }
  >
    <MahjongHand
      tiles={concealedHand}
      winningTile={winningTile}
      winningLabel={winningLabel}
      size={handSize}
      backStyle={backStyle}
    />
    {melds.length > 0 && (
      <div aria-label="副露分组" className="flex flex-wrap items-end gap-3 sm:gap-3.5">
        {melds.map((meld, idx) => (
          <MahjongMeld
            key={`${meld.type}_${meld.tiles.join('-')}_${idx}`}
            meld={meld}
            ownerSeat={ownerSeat}
            size={meldSize}
            backStyle={backStyle}
          />
        ))}
      </div>
    )}
  </div>
);

const REL_SEAT_LABELS = ['本家', '下家', '对家', '上家'];

/** 抓鸟开奖单张真实麻将牌组件 */
export const MahjongBirdTile: React.FC<{
  bird: Bird;
  winnerSeat: number;
  targetName: string;
  hit: boolean;
  isHaiDiBird?: boolean;
  backStyle?: TileBackStyle;
}> = ({ bird, winnerSeat, targetName, hit, isHaiDiBird = false, backStyle = 'jade' }) => {
  const relIdx = (bird.targetSeat - winnerSeat + 4) % 4;
  const relLabel = relIdx === 0 ? '全家' : REL_SEAT_LABELS[relIdx];
  const mult = 2 ** bird.times;
  const badgeText = isHaiDiBird ? '双鸟' : hit ? `×${mult}` : undefined;

  return (
    <div
      className={`th-animate-tile flex items-center gap-2 rounded-lg border px-2.5 py-1.5 ${
        hit
          ? 'border-[#dfc070]/75 bg-[#331a11]/90'
          : 'border-[#4a3423]/65 bg-[#19100a]/80 opacity-75'
      }`}
    >
      <div className="pt-1 pr-0.5">
        <MahjongTile
          code={bird.tile}
          size="sm"
          backStyle={backStyle}
          highlighted={hit}
          badge={badgeText}
          badgeTone={isHaiDiBird ? 'red' : 'gold'}
        />
      </div>
      <div className="leading-tight">
        <div className={`text-[11px] font-bold ${hit ? 'text-[#f8e4b0]' : 'text-[#a38e73]'}`}>
          {tileLabel(bird.tile)}{isHaiDiBird && ' · 海底双鸟'}
        </div>
        <div className="text-[10px] text-[#cbb697] whitespace-nowrap">
          {relLabel} · {targetName}
        </div>
        <div className={`font-num text-[11px] font-bold ${hit ? 'text-[#f2c45e]' : 'text-[#847058]'}`}>
          {hit ? `中${bird.times}次 ×${mult}` : '未中'}
        </div>
      </div>
    </div>
  );
};
