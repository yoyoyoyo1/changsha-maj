import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { analyzeDiscards, type HeqieQuestion, type ImprovingTile } from '../../src/heqie/analysis.ts';
import { HandDistance } from '../../src/shared/handDistance.ts';
import {
  countTiles, evaluateHu, findStandardDecompositions, is258, sortTiles, tileLabel,
} from '../../src/shared/mahjongRules.ts';
import { directory, total } from './replay.ts';
import type { Position } from './scan.ts';

type Options = ReturnType<typeof analyzeDiscards>;
type Topic = HeqieQuestion['topic'];
const distance = new HandDistance([]);
const targets = {
  唯一听牌: 120, 二五八将: 80, 听口取舍: 180, 一向听: 220, 二向听: 150,
  七小对: 40, 碰碰胡: 25, 清一色: 25, 将将胡: 10,
  听牌破同分: 55, 听牌反转: 25, 一向听破同分: 45, 一向听反转: 25,
};
type Group = keyof typeof targets;

/** 牌面换花色或同门一九镜像后仍视作同题，摸牌位置和牌河不参与去重。 */
function shape(full: number[]) {
  const counts = countTiles(full);
  const suits: string[] = [];
  for (let base = 0; base < 27; base += 9) {
    const suit = counts.slice(base, base + 9);
    suits.push([suit.join(''), suit.reverse().join('')].sort()[0]);
  }
  return suits.sort().join('/');
}

/** 按万、条、筒分组显示牌面。 */
function notation(tiles: number[]) {
  const suits = ['', '', ''];
  for (const tile of sortTiles(tiles)) suits[Math.floor(tile / 9)] += String(tile % 9 + 1);
  return suits.map((digits, i) => digits && digits + '万条筒'[i]).filter(Boolean).join(' ');
}

/** 说明看似能凑四副面子、实际用错将牌的一种错打。 */
function wrongPair(full: number[], answer: number) {
  const counts = countTiles(full);
  for (const discard of new Set(full)) {
    if (discard === answer) continue;
    const test = full.slice();
    const index = test.indexOf(discard);
    for (let tile = 0; tile < 27; tile++) {
      if (tile === discard || counts[tile] === 4) continue;
      test[index] = tile;
      const forms = findStandardDecompositions(test);
      if (forms.length !== 1 || is258(forms[0].pair)) continue;
      if (evaluateHu(test, [], { isSelfDraw: true, kamoMode: false }).canHu) continue;
      return '若打' + tileLabel(discard) + '再摸' + tileLabel(tile) + '，虽有四组面子，却只能用' +
        tileLabel(forms[0].pair) + '作将。平胡须用二、五或八作将。';
    }
  }
  return '';
}

/** 展示两种打张之间新得到和放弃的有效进张。 */
function difference(a: ImprovingTile[], b: ImprovingTile[]) {
  const extra = a.filter(x => !b.some(y => x.tile === y.tile));
  if (!extra.length) return '';
  return extra.map(t => tileLabel(t.tile)).join('、') + '共' + extra.reduce((sum, t) => sum + t.remaining, 0) + '张';
}

/** 解析只引用题面上的牌，给出具体听口、将牌或次优打法的进张损失。 */
function explain(full: number[], options: Options, base: Options, topic: Topic, trap: string) {
  const [best, second] = options;
  const { discardTile, improvingTiles, totalRemaining } = best;
  const name = tileLabel(discardTile);
  const waits = improvingTiles.map(t => tileLabel(t.tile) + '（' + t.remaining + '张）').join('、');
  let reason = '打' + name + '，';
  if (best.shanten === 0) {
    reason += '听' + waits + '，共' + totalRemaining + '张。';
  } else {
    reason += '保留' + (best.shanten === 1 ? '一' : '二') + '向听，有效进张' + improvingTiles.length + '种' + totalRemaining + '张。';
  }

  if (topic === '牌河取舍') {
    const other = base.find(o => o.discardTile !== discardTile)!;
    const before = base.find(o => o.discardTile === discardTile)!;
    const after = options.find(o => o.discardTile === other.discardTile)!;
    const rival = tileLabel(other.discardTile);
    return reason + '只看手牌，打' + name + '有' + before.totalRemaining + '张，打' + rival + '有' + other.totalRemaining +
      '张。扣掉已见牌后，前者少' + (before.totalRemaining - totalRemaining) + '张，后者少' +
      (other.totalRemaining - after.totalRemaining) + '张，打' + rival + '只剩' + after.totalRemaining + '张。';
  }
  if (topic === '二五八将') return reason + trap;

  if (topic === '大胡听牌') {
    const example = improvingTiles.find(t => t.fanNames!.some(f => f !== '平胡'))!;
    reason += '摸' + tileLabel(example.tile) + '能胡' + example.fanNames!.join('、') + '。';
  }
  if (second.shanten !== best.shanten) {
    if (topic === '唯一听牌') {
      const test = full.slice();
      test[test.indexOf(discardTile)] = improvingTiles[0].tile;
      const pair = findStandardDecompositions(test).find(form => is258(form.pair))!.pair;
      reason += '以摸' + tileLabel(improvingTiles[0].tile) + '为例，可用一对' + tileLabel(pair) + '作将。';
    }
    return reason + '其他打张都不能立即听牌。';
  }

  const rival = tileLabel(second.discardTile);
  if (best.shanten === 0) {
    return reason + '打' + rival + '也能听' + second.improvingTiles.map(t => tileLabel(t.tile)).join('、') +
      '，共' + second.totalRemaining + '张，少' + (totalRemaining - second.totalRemaining) + '张。';
  }
  const plus = difference(improvingTiles, second.improvingTiles);
  const minus = difference(second.improvingTiles, improvingTiles);
  return reason + '与打' + rival + '相比，多接' + plus + (minus ? '，少接' + minus : '') +
    '，净增' + (totalRemaining - second.totalRemaining) + '张。';
}

/** 抽样顺序与牌谱编号无关，以便各难度覆盖不同批次的牌局。 */
function shuffle<T>(items: T[]) {
  let state = 230017;
  for (let i = items.length - 1; i > 0; i--) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const j = Math.floor(state / 4294967296 * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
}

/** 所有打张都要比较，禁止用牌码或牌型给同分打张强行排出唯一正解。 */
function tied([a, b]: Options) {
  return a.shanten === b.shanten && a.totalRemaining === b.totalRemaining;
}

/** 先确认整批已验证，再从门清摸打局面选题。每局最多入选一次。 */
function selectQuestions() {
  const summary = JSON.parse(readFileSync(directory + '/summary.json', 'utf8'));
  const positions: Position[] = readFileSync(directory + '/candidates.jsonl', 'utf8').trim().split('\n').map(line => JSON.parse(line));
  if (summary.uniqueDecks !== total || positions.length !== summary.sampled) throw new Error('请先完成牌谱校验');
  shuffle(positions);

  const left = { ...targets };
  const questions: HeqieQuestion[] = [];
  const shapes = new Set<string>();
  const games = new Set<number>();
  for (const { source, hand, drawnTile, visibleTiles } of positions) {
    if (games.has(source.gameId)) continue;
    const full = [...hand, drawnTile];
    const { shanten, big } = distance.evaluate(countTiles(full));
    if (shanten === 2 && !left.二向听) continue;
    if (shanten === 1 && !left.一向听 && !left.一向听破同分 && !left.一向听反转) continue;
    if (shanten === 0 && big > 0 && !left.唯一听牌 && !left.二五八将 && !left.听口取舍 && !left.听牌破同分 && !left.听牌反转) continue;
    const key = shape(full);
    if (shapes.has(key)) continue;

    // 纯手牌题也要求计入牌河后仍然唯一最优。看到牌河才改变选择的题独立归类。
    const base = analyzeDiscards(full, []);
    const actual = analyzeDiscards(full, visibleTiles);
    const [best, second] = base;
    if (tied(actual) || !actual[0].totalRemaining) continue;
    let options = base;
    let group: Group;
    let topic: Topic;
    let trap = '';
    if (tied(base) || best.discardTile !== actual[0].discardTile) {
      if (shanten > 1 || visibleTiles.length > 28 || actual[1].totalRemaining === 0) continue;
      topic = '牌河取舍';
      options = actual;
      if (shanten === 0) group = tied(base) ? '听牌破同分' : '听牌反转';
      else group = tied(base) ? '一向听破同分' : '一向听反转';
    } else if (shanten > 0) {
      if (base[2].shanten !== shanten || best.improvingTiles.length < 3) continue;
      if (best.totalRemaining - second.totalRemaining > 8) continue;
      group = topic = shanten === 1 ? '一向听' : '二向听';
    } else if (big === 0) {
      const fans = best.improvingTiles.flatMap(t => t.fanNames!);
      topic = '大胡听牌';
      if (fans.includes('将将胡')) group = '将将胡';
      else if (fans.includes('碰碰胡')) group = '碰碰胡';
      else if (fans.includes('清一色')) group = '清一色';
      else if (fans.some(f => f.includes('七小对'))) group = '七小对';
      else continue;
    } else if (second.shanten === 0) {
      if (best.improvingTiles.length < 2) continue;
      group = topic = '听口取舍';
    } else {
      if (left.二五八将) trap = wrongPair(full, best.discardTile);
      if (!trap && (best.discardTile === drawnTile || best.improvingTiles.length < 2)) continue;
      group = topic = trap ? '二五八将' : '唯一听牌';
    }
    if (!left[group]) continue;
    left[group]--;
    games.add(source.gameId);
    shapes.add(key);

    const visible = topic === '牌河取舍' ? visibleTiles : [];
    const difficulty = topic === '唯一听牌' || topic === '二五八将' ? '入门' :
      topic === '牌河取舍' || topic === '二向听' ? '挑战' : '进阶';
    const prompt = '手牌 ' + notation(hand) + '，摸到' + tileLabel(drawnTile) + '。' +
      (visible.length ? '另有已见牌 ' + notation(visible) + '。' : '只看手牌，') + '按牌效打哪张？';
    questions.push({
      id: '', difficulty, topic, prompt, hand, drawnTile, visibleTiles: visible, source,
      answer: options[0].discardTile, shanten, totalRemaining: options[0].totalRemaining,
      improvingTiles: options[0].improvingTiles,
      choices: options.map(({ discardTile, shanten, totalRemaining }) => ({ discardTile, shanten, totalRemaining })),
      explanation: explain(full, options, base, topic, trap),
    });
    if (questions.length === 1000) break;
  }

  if (questions.length !== 1000) throw new Error('尚缺题目 ' + JSON.stringify(left));
  const levels = ['入门', '进阶', '挑战'];
  shuffle(questions);
  questions.sort((a, b) => levels.indexOf(a.difficulty) - levels.indexOf(b.difficulty));
  questions.forEach((question, i) => { question.id = 'HQ' + String(i + 1).padStart(4, '0'); });
  return questions;
}

const questions = selectQuestions();
mkdirSync('public/heqie', { recursive: true });
writeFileSync('public/heqie/questions.json', '[\n' + questions.map(q => JSON.stringify(q)).join(',\n') + '\n]\n');
console.log('何切题库已生成', questions.length, '道', targets);
