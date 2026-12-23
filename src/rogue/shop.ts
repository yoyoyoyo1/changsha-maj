import { ITEMS, RULES } from './config.ts';
import { RELICS, runHooks, type RelicId } from './relics.ts';
import type { Action, Item, Rng, RunState } from './types.ts';

// 保留起手、常规摸牌、四次补张，以及三次改牌可能跳过的牌。
export const MIN_DECK = 13 + RULES.draws + 4 + RULES.maxItems;

/** 每次过关抽取三件未持有遗物，道具各上架一次。 */
export function openShop(run: RunState, rng: Rng) {
  run.freeDeletes = 0;
  run.giftPending = false;
  runHooks('onScore', { run, phase: 'pass' });
  const options = (Object.keys(RELICS) as RelicId[]).filter(id => !run.relics.includes(id));
  run.offers = [];
  while (options.length && run.offers.length < 3) {
    run.offers.push(...options.splice(Math.floor(rng() * options.length), 1));
  }
  run.stock = Object.keys(ITEMS) as Item[];
}

/** 商店校验库存、余额、容量及删牌下限，所有交易只在本轮挑战内生效。 */
export function trade(run: RunState, action: Action): boolean {
  if (run.phase !== 'shop') return false;
  switch (action.type) {
    case 'buyRelic': {
      const id = action.relic;
      if (!run.offers.includes(id) || run.relics.includes(id) || run.relics.length >= RULES.maxRelics) return false;
      if (run.gold < RELICS[id].price) return false;
      run.gold -= RELICS[id].price;
      run.relics.push(id);
      run.offers.splice(run.offers.indexOf(id), 1);
      return true;
    }
    case 'buyItem': {
      const item = action.item;
      if (!run.stock.includes(item) || run.consumables.length >= RULES.maxItems) return false;
      if (run.gold < ITEMS[item].price) return false;
      run.gold -= ITEMS[item].price;
      run.consumables.push(item);
      run.stock.splice(run.stock.indexOf(item), 1);
      return true;
    }
    case 'dropItem': {
      if (!run.consumables[action.slot]) return false;
      run.consumables.splice(action.slot, 1);
      if (run.giftPending) {
        run.giftPending = false;
        run.consumables.push('wild');
      }
      return true;
    }
    case 'removeTile': {
      const index = run.masterDeck.findIndex(t => t.code === action.code);
      if (index < 0 || run.masterDeck.length <= MIN_DECK) return false;
      if (run.freeDeletes) run.freeDeletes--;
      else if (run.gold >= RULES.deletePrice) run.gold -= RULES.deletePrice;
      else return false;
      run.masterDeck.splice(index, 1);
      return true;
    }
    default: return false;
  }
}
