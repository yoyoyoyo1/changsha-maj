import { closeSync, openSync, statSync, writeFileSync, writeSync } from 'node:fs';
import { HandDistance } from '../../src/shared/handDistance.ts';
import { countTiles, sortTiles } from '../../src/shared/mahjongRules.ts';
import { batch, directory, readBatch, replay, total } from './replay.ts';

export interface Position {
  source: { gameId: number; step: number; seat: number };
  hand: number[];
  drawnTile: number;
  visibleTiles: number[];
}

const summary = {
  games: 0, uniqueDecks: 0, bytes: 0, batches: Math.ceil(total / batch), gamesPerBatch: batch,
  kamoGames: 0, actions: 0, discards: 0, closedDiscards: 0, multipleWinners: 0,
  results: {} as Record<string, number>, fans: {} as Record<string, number>,
  eligible: [0, 0, 0, 0], sampled: 0,
};
const distance = new HandDistance([]);
const decks = new Set<string>();
const limits = [90, 40, 50, 40];
let state = 20261223;

/** 按片、按向听分层做蓄水池抽样，避免只从前几局选题。 */
function scan(start: number) {
  const games = readBatch(start);
  if (games.length !== Math.min(batch, total - start + 1)) throw new Error('分片局数错误 ' + start);
  const pools: Position[][] = [[], [], [], []];
  const counts = [0, 0, 0, 0];
  for (const game of games) {
    const { id, actions, wins, winSource } = game;
    if (id !== ++summary.games) throw new Error('局号不连续 ' + id);
    decks.add(String.fromCharCode(...game.deck));
    summary.kamoGames += Number(game.kamoMode);
    summary.actions += actions.length;
    for (const action of actions) {
      if (action.type === 'discard') summary.discards++;
    }
    summary.multipleWinners += Number(wins.length > 1);
    summary.results[winSource] = (summary.results[winSource] ?? 0) + 1;
    for (const win of wins) {
      for (const fan of win.fanNames) summary.fans[fan] = (summary.fans[fan] ?? 0) + 1;
    }

    // 只从普通门清摸牌后提取局面，排除可暗杠的选择。留出独立的大胡听牌样本。
    replay(game, (index, full, drawnTile, visible) => {
      summary.closedDiscards++;
      const tiles = countTiles(full);
      if (tiles.includes(4)) return;
      const { shanten, big } = distance.evaluate(tiles);
      if (shanten < 0 || shanten > 2) return;
      const group = shanten === 0 ? Number(big === 0) : shanten + 1;
      summary.eligible[group]++;
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      const n = ++counts[group];
      const pick = n <= limits[group] ? n - 1 : Math.floor(state / 4294967296 * n);
      if (pick >= limits[group]) return;

      if (full[13] !== drawnTile) throw new Error('摸牌位置错误 ' + id);
      pools[group][pick] = {
        source: { gameId: id, step: index + 1, seat: actions[index].seat },
        hand: sortTiles(full.slice(0, 13)), drawnTile, visibleTiles: sortTiles(visible),
      };
    });
  }
  return pools.flat();
}

// 校验全量时同时产出选题样本。保留第 1 局的展开版，方便查看记录格式。
const file = openSync(directory + '/candidates.jsonl', 'w');
for (let start = 1; start <= total; start += batch) {
  const positions = scan(start);
  summary.sampled += positions.length;
  summary.bytes += statSync(directory + '/' + String(start).padStart(7, '0') + '.jsonl.gz').size;
  if (positions.length) writeSync(file, positions.map(position => JSON.stringify(position)).join('\n') + '\n');
  if (summary.games % 50000 === 0) console.log('已复核', summary.games, '局');
}
closeSync(file);
summary.uniqueDecks = decks.size;
if (decks.size !== total) throw new Error('发现重复牌墙');
writeFileSync(directory + '/example.json', JSON.stringify(readBatch(1)[0], null, 2) + '\n');
writeFileSync(directory + '/summary.json', JSON.stringify(summary, null, 2) + '\n');
console.log(summary);
