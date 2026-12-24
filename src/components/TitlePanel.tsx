import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronUp, LogIn, Play } from './icons';

interface TitlePanelProps {
  loggedIn: boolean;
  onCollapse: (collapsed: boolean) => void;
  children: React.ReactNode;
}

/** 登录与开局共用收放按钮，保留已输入的账号、房号及选中的牌局配置。 */
export function TitlePanel({ loggedIn, onCollapse, children }: TitlePanelProps) {
  const [expanded, setExpanded] = useState(true);
  const toggle = useRef<HTMLButtonElement>(null);
  const label = loggedIn ? '面板' : '登录';
  const Icon = loggedIn ? Play : LogIn;

  function togglePanel() {
    setExpanded(!expanded);
    onCollapse(expanded);
  }

  return (
    <section
      className={expanded ? 'th-panel th-animate-modal rounded-xl' : 'th-title-compact th-animate-callout'}
      onKeyDown={(e) => {
        if (!expanded || e.key !== 'Escape' || e.nativeEvent.isComposing || e.defaultPrevented) return;
        e.preventDefault();
        e.stopPropagation();
        toggle.current?.focus({ preventScroll: true });
        togglePanel();
      }}
    >
      <header className={expanded ? 'sticky top-0 z-10 flex items-center justify-between rounded-t-xl border-b border-[#c9a45c]/20 bg-[#21150e] px-4 py-2' : undefined}>
        {expanded && (
          <h2 className="font-display text-base font-bold tracking-wider text-[#f5dca2]">
            {loggedIn ? '牌局设置' : '茶客入馆'}
          </h2>
        )}
        <button
          ref={toggle}
          type="button"
          aria-expanded={expanded}
          aria-controls="title-options"
          onClick={togglePanel}
          className={`flex cursor-pointer items-center gap-1.5 rounded-lg font-bold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#ffe19a] ${
            expanded ? 'th-btn-secondary min-h-9 px-3 text-xs' : 'th-btn-primary min-h-11 px-3.5 text-sm'
          }`}
        >
          {expanded ? (
            <>{loggedIn ? '收起面板' : '收起登录'}<ChevronDown className="h-4 w-4" /></>
          ) : (
            <><Icon className="h-4 w-4" />展开{label}<ChevronUp className="h-4 w-4" /></>
          )}
        </button>
      </header>
      <div id="title-options" hidden={!expanded}>{children}</div>
    </section>
  );
}
