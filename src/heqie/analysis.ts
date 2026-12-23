import { HandDistance } from '../shared/handDistance.ts';
import { calculateTingInfo, countTiles, TOTAL_TILE_TYPES } from '../shared/mahjongRules.ts';
import type { TileCode } from '../shared/types.ts';

export interface DiscardScore {
  discardTile: TileCode;
  shanten: number;
  totalRemaining: number;
}

export interface ImprovingTile {
  tile: TileCode;
  remaining: number;
  fanNames?: string[]; // 仅听牌时提供摸入该牌能胡的牌型。
}

export interface HeqieQuestion {
  id: string;
  difficulty: '入门' | '进阶' | '挑战';
  topic: '唯一听牌' | '二五八将' | '听口取舍' | '大胡听牌' | '一向听' | '二向听' | '牌河取舍';
  prompt: string;
  hand: TileCode[]; // 摸牌前的 13 张手牌。
  drawnTile: TileCode;
  visibleTiles: TileCode[]; // 牌河题计入弃牌和公开副露，其余题只看手牌。
  source: { gameId: number; step: number; seat: number }; // 步骤从 1 开始，座位从 0 开始。
  answer: TileCode;
  shanten: number;
  totalRemaining: number;
  improvingTiles: ImprovingTile[];
  choices: DiscardScore[];
  explanation: string;
}

const distance = new HandDistance([]);

/** 枚举门清手牌的不同打张，先比结构向听，再比能降低向听的未见牌总张数。 */
export function analyzeDiscards(fullHand: TileCode[], visibleTiles: TileCode[]) {
  const counts = countTiles(fullHand);
  // 刚打的牌也已知，所有选项都从完整的 14 张手牌和已见牌扣减。
  const known = countTiles([...fullHand, ...visibleTiles]);
  const options: (DiscardScore & { improvingTiles: ImprovingTile[] })[] = [];
  for (const discardTile of new Set(fullHand)) {
    counts[discardTile]--;
    const { shanten } = distance.evaluate(counts);
    const improvingTiles: ImprovingTile[] = [];

    if (shanten === 0) {
      // 听牌直接用实战验胡规则，保留每个听口对应的胡法。
      const hand = fullHand.slice();
      hand.splice(hand.indexOf(discardTile), 1);
      const waits = calculateTingInfo(hand, [], [...visibleTiles, discardTile], false);
      for (const { tile, remaining, fanNames } of waits) {
        if (remaining > 0) improvingTiles.push({ tile, remaining, fanNames });
      }
    } else {
      // 摸牌后的 14 张允许再舍一张，能降低向听才计入有效进张。
      for (let tile = 0; tile < TOTAL_TILE_TYPES; tile++) {
        if (known[tile] >= 4) continue;
        counts[tile]++;
        if (distance.evaluate(counts).shanten < shanten) {
          improvingTiles.push({ tile, remaining: 4 - known[tile] });
        }
        counts[tile]--;
      }
    }
    counts[discardTile]++;

    const totalRemaining = improvingTiles.reduce((sum, item) => sum + item.remaining, 0);
    options.push({ discardTile, shanten, totalRemaining, improvingTiles });
  }

  // 同分只按牌码稳定展示，出题时另外排除并列第一。
  return options.sort((a, b) =>
    a.shanten - b.shanten || b.totalRemaining - a.totalRemaining || a.discardTile - b.discardTile);
}
