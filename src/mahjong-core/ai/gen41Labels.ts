import { chooseGen0 } from './gen0.ts';
import { determinizeFromView } from './monteCarlo.ts';
import { collectReactions } from '../engine/roundRules.ts';
import { ACTION_COUNT, decodeAction, type RuleAdapter } from '../engine/RuleAdapter.ts';
import type { PlayerView } from '../features/encoder.ts';
import type { SuitTable } from '../lookup/suitTable.ts';

// 追加训练标签，原始特征、合法掩码及 Critic 张量均不变。
export const LABEL_WIDTH = 1 + 27 + ACTION_COUNT + 1;

/** 从独立随机流生成抽样索引，避免以原始牌墙种子直接重建未知牌。 */
function mixSeed(x: number): number {
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}

/** 标注真实副露、每张合法打牌能否被胡，以及小批关键局面的共享世界分支净分。 */
export function labelGen41(
  row: Float32Array, game: RuleAdapter, view: PlayerView, table: SuitTable,
  seed: number, step: number, stride: number, worlds: number,
  reward: (state: ReturnType<RuleAdapter['peekOracleState']>) => number[],
): void {
  const seat = view.seatIndex;
  const meld = view.players[seat].melds.at(-1);
  const post = view.turnPhase === 'discard' && view.drawnTile === null &&
    !view.players[seat].gangRevealTiles.length && (meld?.type === 'chi' || meld?.type === 'peng');
  row.fill(0);
  row[0] = Number(post);
  row.fill(NaN, 28, 28 + ACTION_COUNT); // 未评估的动作不参与分支监督。
  for (const act of view.legalActions) {
    if (act.type !== 'discard') continue;
    const reactions = collectReactions(game.peekOracleState(), seat, 'discard', [act.tile]);
    row[1 + act.tile] = Number([...reactions.values()].some(r => r.canHu));
  }

  const sample = mixSeed(seed ^ Math.imul(step + 1, 0x9e3779b9));
  if (stride <= 0 || sample % stride || view.legal_action_mask[167]) return;
  const ids = view.legalActionIds.filter(id => post ? id < 54 : (id >= 162 && id <= 165) || id === 168);
  if (ids.length < 2 || (!post && view.turnPhase !== 'react')) return;

  // 仅用公开观测重采样。所有分支共享同一世界，任一分支无效则整组舍弃。
  const sums = new Float64Array(ids.length);
  const centeredSquares = new Float64Array(ids.length);
  let count = 0;
  for (let w = 0; w < worlds; w++) {
    const base = determinizeFromView(view, table, mixSeed(sample + 100003 * (w + 1)));
    if (!base) continue;
    const scores: number[] = [];
    for (const id of ids) {
      const sim = base.clone();
      if (!sim.getLegalActionMask(seat)[id]) break;
      sim.step(decodeAction(view, id));
      // 固定轻量续打策略。每位模拟玩家只使用本人的可见信息。
      for (let n = 0; n < 240 && !sim.isTerminal(); n++) {
        const obs = sim.getPublicState(sim.getDecisionSeat());
        sim.step(decodeAction(obs, chooseGen0(obs, table, (w + obs.seatIndex) % 5)));
      }
      if (!sim.isTerminal()) break;
      scores.push(reward(sim.peekOracleState())[seat]);
    }
    if (scores.length !== ids.length) continue;
    // 减去同一世界各动作的均值，只度量动作差异的波动，消除牌墙好坏的共同影响。
    const mean = scores.reduce((a, b) => a + b, 0) / ids.length;
    for (let k = 0; k < ids.length; k++) {
      sums[k] += scores[k];
      centeredSquares[k] += (scores[k] - mean) ** 2;
    }
    count++;
  }
  if (count >= Math.max(2, Math.ceil(worlds / 2))) {
    const center = sums.reduce((a, b) => a + b, 0) / (count * ids.length);
    let effect = 0;
    let noise = 0;
    for (let k = 0; k < ids.length; k++) {
      row[28 + ids[k]] = sums[k] / count;
      const square = (sums[k] / count - center) ** 2;
      effect += square;
      noise += Math.max(0, centeredSquares[k] / count - square) / (count - 1);
    }
    // 信号收缩系数仅用于训练降权。单个异常世界造成的分差不给策略头作示范。
    row[28 + ACTION_COUNT] = Math.max(0, effect - noise) / (effect + noise + 1e-8);
  }
}
