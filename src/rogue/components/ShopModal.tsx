import { useState } from 'react';
import { ChevronRight, Coins, Gem, Package, Scissors } from '../../components/icons';
import { MahjongTile } from '../../components/MahjongTile';
import { countTiles, tileLabel } from '../../shared/mahjongRules';
import { ITEMS, RULES } from '../config';
import { RELICS } from '../relics';
import { MIN_DECK } from '../shop';
import type { Action, RunState } from '../types';

/** 过关后统一展示购买、道具槽替换与指定牌面删除。 */
export function ShopModal({ run, send }: { run: RunState; send: (action: Action) => void }) {
  const [suit, setSuit] = useState(0);
  const [chosen, choose] = useState<number | null>(null);
  const counts = countTiles(run.masterDeck.map(t => t.code));
  const price = run.freeDeletes ? 0 : RULES.deletePrice;
  const full = run.consumables.length >= RULES.maxItems;
  const atLimit = run.masterDeck.length <= MIN_DECK;
  const relicFull = run.relics.length >= RULES.maxRelics;

  /** 每次删牌后取消选中，避免重复扣款。 */
  function remove() {
    if (chosen === null) return;
    send({ type: 'removeTile', code: chosen });
    choose(null);
  }

  return <div className="tm-overlay">
    <section role="dialog" aria-modal="true" aria-label="过关商店" className="tm-modal tm-shop">
      <div className="tm-shop-title">
        <h2>过关商店</h2>
        <span>第 {run.stage} 关 · {run.currentScore} 分 · 剩 {run.drawsLeft} 摸 +{run.reward} 金币</span>
        <div className="tm-money"><Coins size={19} />{run.gold}</div>
      </div>
      <h3><Gem size={16} /> 遗物 {run.relics.length}/5 {relicFull && '· 已满'}</h3>
      <div className="tm-goods">
        {run.offers.map(id => <button key={id} disabled={relicFull || RELICS[id].price > run.gold}
          onClick={() => send({ type: 'buyRelic', relic: id })}>
          <strong>{id} <span>{RELICS[id].price} 金</span></strong>
          <span>{RELICS[id].effect}</span>
        </button>)}
        {!run.offers.length && <span>本关遗物已售罄</span>}
      </div>
      {!!run.relics.length && <div className="tm-owned">已装备 · {run.relics.join('  /  ')}</div>}
      <h3><Package size={16} /> 道具 {run.consumables.length}/3 {full && '· 已满，可先丢弃'}</h3>
      <div className="tm-goods">
        {run.stock.map(item => <button key={item} disabled={full || ITEMS[item].price > run.gold}
          onClick={() => send({ type: 'buyItem', item })}>
          <strong>{ITEMS[item].name}<span>{ITEMS[item].price} 金</span></strong>
          <span>{ITEMS[item].effect}</span>
        </button>)}
        {!run.stock.length && <span>本关道具已售罄</span>}
      </div>
      <div className="tm-inventory">
        {run.consumables.map((item, slot) => <button key={slot}
          onClick={() => send({ type: 'dropItem', slot })}>{ITEMS[item].name} × 丢弃</button>)}
        {run.giftPending && <span>腾出一格自动领取涂改液</span>}
      </div>
      <h3><Scissors size={16} /> 删牌 · 牌库 {run.masterDeck.length} 张
        <span>{atLimit ? '已达下限' : run.freeDeletes ? '剩余免费 ' + run.freeDeletes + ' 次' : '每张 ' + price + ' 金'}</span>
      </h3>
      <div className="tm-removal">
        <div>{['万', '条', '筒'].map((s, i) => <button key={s} aria-pressed={suit === i}
          onClick={() => { setSuit(i); choose(null); }}>{s}</button>)}</div>
        <div>{counts.slice(suit * 9, suit * 9 + 9).map((n, i) => {
          const code = suit * 9 + i;
          return <button key={code} disabled={!n || atLimit} aria-pressed={chosen === code}
            aria-label={tileLabel(code) + '剩' + n + '张'} onClick={() => choose(code)}>
            <MahjongTile code={code} size="sm" highlighted={chosen === code} /> ×{n}
          </button>;
        })}</div>
        <button disabled={chosen === null || run.gold < price || atLimit} onClick={remove}>
          删{chosen === null ? '一张' : tileLabel(chosen)} · {price} 金
        </button>
      </div>
      <button className="tm-primary" onClick={() => send({ type: 'next' })}>进入第 {run.stage + 1} 关 <ChevronRight size={17} /></button>
    </section>
  </div>;
}
