import type { Boss, Stage } from './types.ts';

export const TARGETS = [300, 800, 2000, 3500, 6000, 9000] as const;
export const RULES = {
  draws: 15, initialGold: 20, drawGold: 2, base: 50, big: 200, opening: 30,
  trueHuMultiplier: 4, glassesMaxMultiplier: 3,
  maxWild: 3, maxRelics: 5, maxItems: 3, maxRedeals: 5,
  bluffReward: 5, minFine: 5, envelopeFee: 15,
  deletePrice: 5,
};

export const ITEMS = {
  marker: { name: '马克笔', price: 5, effect: '选中手牌，点数加一或减一' },
  wild: { name: '涂改液', price: 12, effect: '选中手牌变为万能牌，每手最多三张' },
  envelope: { name: '大红包', price: 8, effect: '诈胡失败时自动扣 15 金币并改判成功' },
};

export const BOSSES: Partial<Record<Stage, Boss>> = {
  2: { name: '严打审计', effect: '诈胡成功率降低 20%', chance: -20 },
  4: { name: '高压牌墙', effect: '限摸 10 次，目标分降低 15%', draws: 10, targetRate: .85 },
  6: { name: '毒鸟巢穴', effect: '3 鸟 3 雷，每中一鸟 ×3', pool: { birds: 3, mines: 3, factor: 3 } },
};
