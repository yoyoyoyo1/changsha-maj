import React from 'react';
import { getBreedSpec } from '../shared/catBreeds';
import type { CatConfig } from '../shared/types';

interface CatAvatarProps {
  cat: CatConfig;
  size?: number;
  highlight?: boolean;
  className?: string;
}

/**
 * 精致国风矢量猫咪头像：直接读取 CatConfig 毛色、花纹、唐装领色与配饰（瓜皮帽/金丝眼镜），
 * 让名牌、房间等待、抓鸟归属与结算面板中的头像与 3D 牌桌猫咪一眼对应，不使用 Emoji。
 */
export const CatAvatar: React.FC<CatAvatarProps> = ({
  cat,
  size = 36,
  highlight = false,
  className = '',
}) => {
  const spec = getBreedSpec(cat.breed);
  const body = cat.colors.body;
  const ear = cat.colors.ears;
  const innerEar = cat.colors.innerEars;
  const belly = cat.colors.belly;
  const eye = cat.colors.eyes;
  const outfit = cat.colors.outfitPrimary;
  const trim = spec.collarColor ?? cat.colors.outfitTrim;
  const hasCap = !cat.isWhiteMold && (spec.hasMandarinCap || cat.pattern === 'calico');
  const hasGlasses = !cat.isWhiteMold && (spec.hasGlasses || cat.breed === 'siamese');

  return (
    <div
      style={{ width: size, height: size }}
      className={`relative shrink-0 overflow-hidden rounded-full border ${
        highlight
          ? 'border-[#e8c673] shadow-[0_0_0_2px_rgba(232,198,115,0.28)]'
          : 'border-[#c9a45c]/45'
      } bg-[#22150e] ${className}`}
      aria-hidden="true"
    >
      <svg viewBox="0 0 64 64" className="h-full w-full">
        {/* 背景微暖径向底色 */}
        <defs>
          <radialGradient id={`av-${cat.breed}-${cat.pattern}`} cx="50%" cy="38%" r="65%">
            <stop offset="0%" stopColor="#3c2618" />
            <stop offset="100%" stopColor="#1b110b" />
          </radialGradient>
        </defs>
        <rect width="64" height="64" fill={`url(#av-${cat.breed}-${cat.pattern})`} />

        {/* 唐装肩部与立领 */}
        <path d="M10 64 C12 49, 52 49, 54 64 Z" fill={outfit} />
        <path d="M22 50 Q32 55 42 50" fill="none" stroke={trim} strokeWidth="3" strokeLinecap="round" />

        {/* 左右猫耳 */}
        <polygon points="15,29 19,10 29,21" fill={cat.pattern === 'calico' ? '#2a282c' : ear} />
        <polygon points="18,26 20,15 26,22" fill={innerEar} />
        <polygon points="49,29 45,10 35,21" fill={ear} />
        <polygon points="46,26 44,15 38,22" fill={innerEar} />

        {/* 圆润猫头 */}
        <ellipse cx="32" cy="34" rx="18" ry="15.5" fill={body} />

        {/* 花纹特征 */}
        {cat.pattern === 'calico' && !cat.isWhiteMold && (
          <>
            <ellipse cx="22" cy="26" rx="8.5" ry="7" fill="#2a282c" />
            <ellipse cx="44" cy="37" rx="7.5" ry="6" fill="#eb9a3e" />
          </>
        )}
        {cat.pattern === 'point' && !cat.isWhiteMold && (
          <ellipse cx="32" cy="35" rx="11.5" ry="9" fill={ear} opacity="0.88" />
        )}
        {cat.pattern === 'tuxedo' && !cat.isWhiteMold && (
          <path d="M32 34 C25 36, 20 42, 22 47 C27 50, 37 50, 42 47 C44 42, 39 36, 32 34 Z" fill={belly} />
        )}
        {cat.pattern === 'tabby' && !cat.isWhiteMold && (
          <g fill="#a45418" opacity="0.45">
            <rect x="30.5" y="20" width="3" height="6" rx="1.5" />
            <rect x="26" y="21" width="2.5" height="5" rx="1.2" />
            <rect x="35.5" y="21" width="2.5" height="5" rx="1.2" />
          </g>
        )}

        {/* 三花款瓜皮小帽 */}
        {hasCap && (
          <g>
            <path d="M23 20 Q32 13 41 20 Z" fill="#252834" />
            <line x1="23" y1="20" x2="41" y2="20" stroke="#e4c26b" strokeWidth="1.4" />
            <circle cx="32" cy="14.5" r="2.2" fill="#c93126" />
          </g>
        )}

        {/* 柔和腮红 */}
        {cat.blush && !cat.isWhiteMold && (
          <>
            <circle cx="21" cy="38.5" r="3.2" fill="#f0838d" opacity="0.38" />
            <circle cx="43" cy="38.5" r="3.2" fill="#f0838d" opacity="0.38" />
          </>
        )}

        {/* 圆润眼眸与高光 */}
        <circle cx="25" cy="33.5" r="3.6" fill="#fcfaf5" />
        <circle cx="25" cy="33.5" r="2.6" fill={eye} />
        <circle cx="25" cy="33.5" r="1.5" fill="#171418" />
        <circle cx="26" cy="32.5" r="0.85" fill="#ffffff" />

        <circle cx="39" cy="33.5" r="3.6" fill="#fcfaf5" />
        <circle cx="39" cy="33.5" r="2.6" fill={eye} />
        <circle cx="39" cy="33.5" r="1.5" fill="#171418" />
        <circle cx="40" cy="32.5" r="0.85" fill="#ffffff" />

        {/* 暹罗金丝圆框眼镜 */}
        {hasGlasses && (
          <g fill="none" stroke="#e0b85c" strokeWidth="1.25">
            <circle cx="25" cy="33.5" r="5" />
            <circle cx="39" cy="33.5" r="5" />
            <path d="M30 33.5 Q32 32.3 34 33.5" />
          </g>
        )}

        {/* 鼻尖与猫嘴 */}
        <polygon points="30.2,37 33.8,37 32,39.2" fill={cat.colors.pads} />
        <path
          d="M28.5 40.5 Q30.5 42.2 32 40.2 Q33.5 42.2 35.5 40.5"
          fill="none"
          stroke="#2d201a"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
      </svg>
    </div>
  );
};
