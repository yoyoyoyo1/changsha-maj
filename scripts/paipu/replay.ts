import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import {
  evaluateHu, evaluateQishouHu, evaluateZhaNiao, scoreBirds, scoreQishouDice, sortTiles, validateTileConservation,
} from '../../src/shared/mahjongRules.ts';
import { dealOpening, drawGangReplacementTiles, openWall } from '../../src/shared/wall.ts';
import type { Meld, TileCode } from '../../src/shared/types.ts';
import type { GameRecord } from './simulate.ts';

export const total = Number(process.env.PAIPU_GAMES ?? 1_000_000);
if (!Number.isSafeInteger(total) || total < 1 || total > 0xffffffff) throw new Error('PAIPU_GAMES 须为正整数且小于 2³²');
export const directory = 'build/paipu-v1' + (total === 1_000_000 ? '' : '-' + total);
export const batch = 2500;

/** 分片以首局编号命名，每行一局。 */
export function readBatch(start: number): GameRecord[] {
  const file = directory + '/' + String(start).padStart(7, '0') + '.jsonl.gz';
  const text = gunzipSync(readFileSync(file)).toString('utf8');
  return text.trimEnd().split('\n').map(line => JSON.parse(line));
}

export type OnDiscard = (
  index: number, full: TileCode[], drawn: TileCode, visible: TileCode[],
) => void;

/** 根据牌墙和动作独立重放。回调只获得门清玩家此刻可见的信息，不暴露未来摸牌。 */
export function replay(game: GameRecord, onDiscard: OnDiscard) {
  const { id, deck, dealerSeat, dice, actions, kamoMode, winSource, wins } = game;
  if (!validateTileConservation([deck]).valid) throw new Error('非法牌墙 ' + id);
  const { hands, drawnTile, wall } = dealOpening(deck, dealerSeat);
  const slots = openWall(dealerSeat, dice).slice(53);
  const melds: Meld[][] = [[], [], [], []];
  const visible: number[] = [];
  const scores = [0, 0, 0, 0];
  const played = [false, false, false, false];
  let drawn: number | undefined;
  let previousDiscard: number | undefined;
  let fromSeat = -1;
  let seaTile: number | undefined;
  let reveal: number[] = [];
  let huCount = 0;
  let index = 0;

  /** 将不一致定位到原牌谱中的具体动作。 */
  function fail(reason: string): never {
    throw new Error('第 ' + id + ' 局第 ' + (index + 1) + ' 步异常，' + reason);
  }

  /** 从手牌或牌河中取走一张，不能凭空造牌。 */
  function take(tiles: number[], tile: number) {
    const i = tiles.lastIndexOf(tile);
    if (i < 0) fail('缺少牌码 ' + tile);
    tiles.splice(i, 1);
  }

  for (let seat = 0; seat < 4; seat++) {
    if (sortTiles(hands[seat]).join() !== game.openingHands[seat].join()) fail('发牌');
  }
  for (; index < actions.length; index++) {
    const action = actions[index];
    const { seat, type } = action;
    const tile = action.tile!;
    const hand = hands[seat];
    const groups = melds[seat];
    const prior = actions[index - 1];
    const afterKong = prior && ['an_gang', 'ming_gang', 'bu_gang'].includes(prior.type);

    if (type === 'draw' || type === 'haidi' || type === 'kai_shai') {
      if (afterKong) {
        const extra = drawGangReplacementTiles(wall, type === 'kai_shai', action.dice, slots)!;
        wall.splice(0, wall.length, ...extra.remainingWall);
        slots.splice(0, slots.length, ...extra.remainingSlots);
        if (type === 'kai_shai') {
          reveal = extra.tiles;
          if (reveal.join() !== action.tiles!.join()) fail('开骰亮牌');
          visible.push(...reveal);
          continue;
        }
        drawn = extra.tiles[0];
      } else {
        drawn = index === 0 ? drawnTile : wall.shift();
        if (index !== 0) slots.shift();
        if (type === 'haidi') seaTile = drawn;
      }
      if (drawn !== tile || tile === undefined) fail('摸牌');
      hand.push(tile);
    } else if (type === 'qishou' || type === 'sixi') {
      const types = type === 'qishou' ? evaluateQishouHu(hand) : [action.label!];
      if (types.join('·') !== action.label || (type === 'sixi' && hand.filter(t => t === tile).length !== 4)) fail('起手或四喜');
      const { deltas } = scoreQishouDice(seat, action.dice!, types.length);
      for (let i = 0; i < 4; i++) scores[i] += deltas[i];
    } else if (type === 'discard' || type === 'robbed') {
      if (hand.length + groups.length * 3 !== 14) fail('出牌张数');
      if (type === 'discard' && groups.length === 0 && drawn !== undefined && seaTile === undefined) {
        onDiscard(index, hand, drawn, visible);
      }
      take(hand, tile);
      visible.push(tile);
      previousDiscard = tile;
      fromSeat = seat;
      played[seat] = true;
      drawn = undefined;
    } else if (type === 'hu') {
      // 按实际手牌复核每位赢家的胡型、扎鸟和各家收支。
      const win = wins[huCount++];
      const self = game.loserSeat === null;
      if (!win || win.winnerSeat !== seat || win.winningTile !== tile) fail('赢家');
      if (winSource === 'flower' || winSource === 'gang_pao') {
        if (!reveal.includes(tile)) fail('开骰胡牌');
      } else if (!self && (tile !== previousDiscard || game.loserSeat !== fromSeat)) fail('点炮');
      const full = self && winSource !== 'flower' ? hand : [...hand, tile];
      const hu = evaluateHu(full, groups, {
        isSelfDraw: self, kamoMode, isHaiDi: seaTile !== undefined,
        isTianHu: winSource === 'self' && seat === dealerSeat && !played[seat],
        isDiHu: winSource === 'discard' && !played[seat] && wall.length >= 52,
        isGangShangKaiHua: winSource === 'flower', isGangShangPao: winSource === 'gang_pao',
        isQiangGangHu: winSource === 'rob',
      });
      if (!hu.canHu || hu.multiplier !== win.basePoints || hu.fanNames.join() !== win.fanNames.join()) fail('胡牌牌型');
      const birds = evaluateZhaNiao(wall, game.birdCount, seat, seaTile);
      const deltas = scoreBirds(hu.multiplier, seat, game.loserSeat, birds);
      if (JSON.stringify(birds) !== JSON.stringify(win.birds) || deltas.join() !== win.scoreDeltas.join()) fail('扎鸟');
      for (let i = 0; i < 4; i++) scores[i] += deltas[i];
    } else {
      // 吃碰和明杠取走牌河最后一张。暗杠不公开牌码，补杠只多公开一张。
      if (type === 'bu_gang') {
        const peng = groups.find(m => m.type === 'peng' && m.tiles[0] === tile);
        if (!peng) fail('补杠');
        take(hand, tile);
        peng.type = 'bu_gang';
        peng.tiles.push(tile);
        visible.push(tile);
      } else {
        const tiles = action.tiles?.slice() ?? [tile, tile, tile, tile];
        groups.push({ type, tiles: tiles.slice() });
        if (type !== 'an_gang') {
          if (prior.type !== 'discard' || prior.tile !== tile || prior.seat !== action.fromSeat) fail('副露来源');
          take(tiles, tile);
          visible.push(...tiles);
        }
        for (const t of tiles) take(hand, t);
      }
      drawn = undefined;
      played[seat] = true;
    }
  }
  if (huCount !== wins.length || (winSource === 'draw') !== (huCount === 0) ||
      (!huCount && wall.length > 1) || scores.join() !== game.scoreDeltas.join()) fail('结算');
}
