/** 汇总三模型轮换赛。只把不同种子当作独立样本，相同牌局的所有座次归为同一组。 */
import { strict as assert } from 'node:assert';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';

const dir = 'build/nanikiru/trio-50000-884500000';
const config = JSON.parse(readFileSync(dir + '/config.json', 'utf8'));
const names = config.weights.map(w => w.name);
const partial = process.argv.includes('--partial');
const scenarios = ['全部', '开卡摸', '关卡摸', '单席', '双席', ...names.map(n => n + '加席')];

/** 每个版本按实际坐过的席数统计，同桌出现两次时两家各算自己的得分。 */
function empty() {
  return {
    n: 0, net: 0, wins: 0, big: 0, self: 0, dealIn: 0, positive: 0, negative: 0, zero: 0,
    wonPoints: 0, lostPoints: 0, winGameNet: 0, dealer: 0, seats: [0, 0, 0, 0],
  };
}

/** 同时记录总分和各独立牌组分数，用于计算按牌组聚类的标准误。 */
function count(group, row, seat, model) {
  const stat = group.stats[model];
  const score = row.scores[seat];
  stat.n++;
  stat.net += score;
  stat.seats[seat]++;
  stat.dealer += Number((row.seed - config.first) % 4 === seat);
  stat.positive += Number(score > 0);
  stat.negative += Number(score < 0);
  stat.zero += Number(score === 0);
  stat.wonPoints += Math.max(0, score);
  stat.lostPoints -= Math.min(0, score);
  if (row.winners.includes(seat)) {
    stat.wins++;
    stat.winGameNet += score;
    if (row.big.includes(seat)) stat.big++;
    if (row.loserSeat === null) stat.self++;
  }
  if (row.loserSeat === seat) stat.dealIn++;

  if (!group.clusters.has(row.seed)) group.clusters.set(row.seed, names.map(() => ({ n: 0, net: 0 })));
  const entry = group.clusters.get(row.seed)[model];
  entry.n++;
  entry.net += score;
}

/** 估计单一均分或两版本配对均分差的近似 95% 区间，允许末组座次数不同。 */
function interval(group, a, b = null) {
  const stats = group.stats;
  const mean = stats[a].net / stats[a].n - (b === null ? 0 : stats[b].net / stats[b].n);
  let ss = 0;
  for (const cluster of group.clusters.values()) {
    const x = (cluster[a].net - cluster[a].n * stats[a].net / stats[a].n) / stats[a].n;
    const y = b === null ? 0 : (cluster[b].net - cluster[b].n * stats[b].net / stats[b].n) / stats[b].n;
    ss += (x - y) ** 2;
  }
  const k = group.clusters.size;
  const half = 1.96 * Math.sqrt(ss * k / (k - 1));
  return { mean, low: mean - half, high: mean + half };
}

/** 导出对局概况、胜负、收益与配对差值。 */
function summarize(group) {
  const stats = group.stats.map((s, i) => ({
    name: names[i], ...s, average: interval(group, i), winRate: s.wins / s.n, bigRate: s.big / s.n,
    selfRate: s.self / s.n, dealInRate: s.dealIn / s.n, winGameAverage: s.winGameNet / s.wins,
  }));
  const pairs = [[2, 0], [2, 1], [1, 0]].map(([a, b]) => ({
    pair: names[a] + ' − ' + names[b], ...interval(group, a, b),
  }));
  return { seeds: group.clusters.size, stats, pairs };
}

/** 复算每一行的局序、阵容及结算约束，拒绝任何重复场次或少算的座位。 */
function verify(row, index) {
  const d = Math.floor(index / 12), a = Math.floor(index / 4) % 3, turn = index % 4;
  assert.equal(row.seed, config.first + d);
  assert.equal(row.extra, a);
  assert.equal(row.turn, turn);
  const b = (a + 1) % 3, c = (a + 2) % 3;
  const layout = [[a, a, b, c], [a, a, c, b], [a, b, a, c]][d % 3];
  for (let s = 0; s < 4; s++) assert.equal(row.roles[s], layout[(s + turn) % 4]);
  assert.ok(row.scores.length === 4 && row.scores.every(Number.isSafeInteger));
  assert.equal(row.scores.reduce((x, y) => x + y, 0), 0);
  assert.equal(row.winSource === 'draw', !row.winners.length);
  assert.equal(row.loserSeat === null, ['draw', 'self', 'flower', 'haidi_self'].includes(row.winSource));
  assert.ok(row.loserSeat === null || [0, 1, 2, 3].includes(row.loserSeat));
  assert.equal(new Set(row.winners).size, row.winners.length);
  assert.ok(row.winners.every(s => [0, 1, 2, 3].includes(s) && s !== row.loserSeat));
  assert.ok(row.big.every(s => row.winners.includes(s)));
  assert.ok(row.steps > 0 && row.steps <= 256);
}

const groups = scenarios.map(() => ({ stats: names.map(empty), clusters: new Map() }));
const csv = ['局序,牌局种子,庄位,卡摸,抓鸟,额外席位,轮转,0号位,1号位,2号位,3号位,0号净分,1号净分,2号净分,3号净分,胡牌座位,大胡座位,放铳位,结束类型,决策数'];
const counts = { games: 0, draws: 0, multi: 0, winners: 0, self: 0, dealIns: 0, steps: 0, evaluated: 0, forced: 0, reused: 0 };
const trend = [];
for (let i = 0; i < config.total; i++) {
  const file = dir + '/batches/' + i + '.json';
  if (partial && !existsSync(file)) continue;
  const batch = JSON.parse(readFileSync(file, 'utf8'));
  const start = i * config.perBatch * 12;
  assert.equal(batch.batch, i);
  assert.equal(batch.rows.length, Math.min(config.games - start, 12 * config.perBatch));
  for (const field of ['evaluated', 'forced', 'reused']) counts[field] += batch[field];
  for (const [offset, row] of batch.rows.entries()) {
    verify(row, start + offset);
    const d = row.seed - config.first;
    const kamo = d % 8 < 4;
    counts.games++;
    counts.steps += row.steps;
    counts.draws += Number(row.winSource === 'draw');
    counts.multi += Number(row.winners.length > 1);
    counts.winners += row.winners.length;
    counts.self += Number(row.loserSeat === null && row.winners.length > 0);
    counts.dealIns += Number(row.loserSeat !== null);
    for (let s = 0; s < 4; s++) {
      const model = row.roles[s];
      for (const key of [0, kamo ? 1 : 2, row.extra === model ? 4 : 3, 5 + row.extra]) {
        count(groups[key], row, s, model);
      }
    }
    if (!partial) {
      csv.push([start + offset + 1, row.seed, d % 4, Number(kamo), 4, names[row.extra], row.turn,
        ...row.roles.map(m => names[m]), ...row.scores, row.winners.join('|'), row.big.join('|'),
        row.loserSeat ?? '', row.winSource, row.steps].join(','));
      if (counts.games % 300 === 0 || counts.games === config.games) {
        trend.push([counts.games, ...groups[0].stats.map(s => s.net)]);
      }
    }
  }
}
assert.equal(counts.steps, counts.evaluated + counts.forced + counts.reused);
assert.equal(counts.draws + counts.self + counts.dealIns, counts.games);
const all = groups[0].stats;
assert.equal(all.reduce((sum, s) => sum + s.n, 0), 4 * counts.games);
assert.equal(all.reduce((sum, s) => sum + s.net, 0), 0);
assert.equal(all.reduce((sum, s) => sum + s.wins, 0), counts.winners);
assert.equal(all.reduce((sum, s) => sum + s.dealIn, 0), counts.dealIns);
for (const s of all) {
  assert.equal(s.positive + s.negative + s.zero, s.n);
  assert.equal(s.wonPoints - s.lostPoints, s.net);
  assert.equal(s.dealer, s.n / 4);
  assert.ok(s.seats.every(n => n === s.n / 4));
}
const results = Object.fromEntries(groups.map((group, i) => [scenarios[i], summarize(group)]));
console.log(counts);
for (const key of scenarios.slice(0, 3)) {
  console.log(key, results[key].stats.map(s =>
    [s.name, s.n, s.net, s.average.mean.toFixed(4), s.wins, s.big, s.dealIn, s.winGameAverage.toFixed(2)]));
}
console.log(results['全部'].pairs);
if (!partial) {
  assert.equal(counts.games, config.games);
  assert.equal(groups[0].clusters.size, Math.ceil(config.games / 12));
  assert.deepEqual(all.map(s => s.n), [66668, 66668, 66664]);
  writeFileSync(dir + '/summary.json', JSON.stringify({ config, counts, results, trend }, null, 2) + '\n');
  writeFileSync(dir + '/games.csv', csv.join('\n') + '\n');
}
