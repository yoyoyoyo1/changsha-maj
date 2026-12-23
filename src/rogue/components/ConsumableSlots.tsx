import { Droplet, Mail, PenLine, Plus } from '../../components/icons';
import { ITEMS, RULES } from '../config';
import { canUse } from '../consumables';
import type { Action, RogueTile, RunState } from '../types';

const icons = { marker: PenLine, wild: Droplet, envelope: Mail };

/** 先点选实体牌，再对该编号执行道具动作。相同道具也按槽位分别消耗。 */
export function ConsumableSlots({ run, chosen, send }: {
  run: RunState; chosen?: RogueTile; send: (action: Action) => void;
}) {
  return <aside className="tm-items">
    <small>道具 · {run.consumables.length} / {RULES.maxItems}</small>
    {Array.from({ length: RULES.maxItems }, (_, slot) => {
      const item = run.consumables[slot];
      if (!item) return <div className="tm-slot empty" key={slot}><Plus size={16} />空槽</div>;
      const Icon = icons[item];
      return <div className={'tm-slot ' + item} key={slot} title={ITEMS[item].effect}>
        <span><Icon size={16} /> {ITEMS[item].name}</span>
        {item === 'marker' && <div>
          {([-1, 1] as const).map(change => <button key={change}
            disabled={!canUse(run, item, chosen, change)}
            onClick={() => chosen && send({ type: 'item', id: chosen.id, slot, change })}>{change > 0 ? '+1' : '−1'}</button>)}
        </div>}
        {item === 'wild' && <button disabled={!canUse(run, item, chosen)}
          onClick={() => chosen && send({ type: 'item', id: chosen.id, slot })}>变赖子</button>}
        {item === 'envelope' && <em>失败自动生效</em>}
      </div>;
    })}
    <p>牌库 {run.masterDeck.length} · 余牌 {run.pile.length}</p>
  </aside>;
}
