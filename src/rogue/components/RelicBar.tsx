import { useState } from 'react';
import { Gem } from '../../components/icons';
import { RULES } from '../config';
import { RELICS, type RelicId } from '../relics';
import type { RunState } from '../types';

/** 按持有顺序展示五个槽，支持触屏查看效果与本关消耗状态。 */
export function RelicBar({ run }: { run: RunState }) {
  const [open, setOpen] = useState<RelicId | null>(null);
  return <section className="tm-relics" aria-label="遗物">
    <span>遗物</span>
    {Array.from({ length: RULES.maxRelics }, (_, index) => {
      const id = run.relics[index];
      return id ? <button key={id} title={id + ' · ' + RELICS[id].effect}
        aria-label={id} aria-pressed={id === open} onClick={() => setOpen(open === id ? null : id)}>
        {id.slice(0, 2)}
      </button> : <span key={index} className="tm-empty"><Gem size={16} /></span>;
    })}
    {run.redeals > 0 && <b>×{1 + run.redeals}</b>}
    {open && <button className="tm-tip" onClick={() => setOpen(null)}>
      {open} · {RELICS[open].effect}{run.protectedOnce && open === '防弹背心' ? '（本关已用）' : ''}
    </button>}
  </section>;
}
