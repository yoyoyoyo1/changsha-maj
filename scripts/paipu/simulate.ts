import { HandDistance } from '../../src/shared/handDistance.ts';
import {
  canMingGang, canPeng, countTiles, createShuffledDeck, evaluateHu, evaluateQishouHu,
  evaluateZhaNiao, getChiOptions, getSelfGangOptions, is258, isTing, scoreBirds,
  scoreQishouDice, sortTiles, validateTileConservation,
} from '../../src/shared/mahjongRules.ts';
import { dealOpening, drawGangReplacementTiles, openWall } from '../../src/shared/wall.ts';
import type { Meld, PaipuActionEvent, SettlementWinSource, TileCode, WinDetail } from '../../src/shared/types.ts';

type Dice = [number, number];
type Scores = [number, number, number, number];
type Action = Omit<PaipuActionEvent, 'type' | 'seq'> & {
  type: PaipuActionEvent['type'] | 'draw' | 'robbed';
};

export interface GameRecord {
  id: number;
  dealerSeat: number;
  dice: Dice;
  kamoMode: boolean;
  birdCount: number;
  deck: TileCode[];
  openingHands: TileCode[][];
  actions: Action[];
  winSource: SettlementWinSource;
  loserSeat: number | null;
  wins: WinDetail[];
  scoreDeltas: Scores;
}

/** 每局独立初始化随机流，批次顺序和并发数不影响重跑。 */
function roundRandom(id: number) {
  let state = Math.imul(id, 0x9e3779b1) ^ 20261223;
  // Mulberry32 只用于离线洗牌、骰子和模拟策略选择。
  return function random() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 两颗六面骰独立取值。 */
function roll(random: () => number): Dice {
  return [1 + Math.floor(random() * 6), 1 + Math.floor(random() * 6)];
}

/** 模拟玩家只看本家牌。先保向听，再按大胡距离、对子和相邻搭子估算保留价值。 */
function chooseDiscard(hand: TileCode[], melds: Meld[], random: () => number) {
  const distance = new HandDistance(melds);
  const counts = countTiles(hand);
  let best = -Infinity;
  let discard = -1;
  for (let tile = 0; tile < 27; tile++) {
    if (!counts[tile]) continue;
    counts[tile]--;
    const { shanten, big } = distance.evaluate(counts);
    const rank = tile % 9;
    let keep = counts[tile] * 4 + (is258(tile) ? 1.5 : 0);
    if (rank > 0 && counts[tile - 1]) keep += 3;
    if (rank < 8 && counts[tile + 1]) keep += 3;
    if (rank > 1 && counts[tile - 2]) keep += 1;
    if (rank < 7 && counts[tile + 2]) keep += 1;
    const score = -100 * shanten - Math.min(4, big) * 2 - keep + random() * 2;
    counts[tile]++;
    if (score > best) {
      best = score;
      discard = tile;
    }
  }
  return discard;
}

/** 只在能推进向听时吃碰，优先碰。用不同的副露意愿保留部分门清路线。 */
function chooseMeld(hand: TileCode[], melds: Meld[], tile: number, fromSeat: number, canChi: boolean) {
  const pairs = canChi ? getChiOptions(hand, tile) : [];
  if (canPeng(hand, tile)) pairs.unshift([tile, tile]);
  if (!pairs.length) return;

  const counts = countTiles(hand);
  const before = new HandDistance(melds).evaluate(counts).shanten;
  for (const [a, b] of pairs) {
    const meld: Meld = { type: a === b ? 'peng' : 'chi', tiles: sortTiles([a, b, tile]), fromSeat };
    counts[a]--;
    counts[b]--;
    const after = new HandDistance([...melds, meld]).evaluate(counts).shanten;
    counts[a]++;
    counts[b]++;
    if (after < before) return { meld, a, b };
  }
}

/** 移除一张实体牌，遇到无牌可打或非法副露立即停止本批。 */
function remove(hand: TileCode[], tile: TileCode) {
  const index = hand.indexOf(tile);
  if (index === -1) throw new Error('手中没有指定牌 ' + tile);
  hand.splice(index, 1);
}

/** 模拟一局四人长沙麻将，沿用项目发牌、验胡、开骰和计分规则，不接入玩家存档。 */
export function simulate(id: number): GameRecord {
  const random = roundRandom(id);
  const dealerSeat = (id - 1) % 4;
  const kamoMode = (id - 1) % 8 < 4;
  const dice = roll(random);
  const deck = createShuffledDeck(random);
  const { hands, drawnTile, wall } = dealOpening(deck, dealerSeat);
  const slots = openWall(dealerSeat, dice).slice(53);
  const game: GameRecord = {
    id, dealerSeat, dice, kamoMode, birdCount: 4, deck, openingHands: hands.map(sortTiles),
    actions: [], winSource: 'draw', loserSeat: null, wins: [], scoreDeltas: [0, 0, 0, 0],
  };
  const melds: Meld[][] = [[], [], [], []];
  const river: TileCode[] = [];
  const played = [false, false, false, false];
  const locked = [false, false, false, false];
  const declared = [new Set<number>(), new Set<number>(), new Set<number>(), new Set<number>()];
  const eagerness = hands.map(() => 0.35 + random() * 0.65);
  let seat = dealerSeat;
  let drawn: number | null = drawnTile;
  let seaTile: number | undefined;

  /** 局内即时奖同时记入动作与总收支。 */
  function bonus(actor: number, types: string[], tile?: number) {
    const dice = roll(random);
    const { deltas } = scoreQishouDice(actor, dice, types.length);
    for (let i = 0; i < 4; i++) game.scoreDeltas[i] += deltas[i];
    game.actions.push({ type: tile === undefined ? 'qishou' : 'sixi', seat: actor, tile, label: types.join('·'), dice });
  }

  /** 摸牌或响应时逐家验胡，同一次开骰取各自最高的可胡牌，一炮多响分别结算。 */
  function checkWin(source: SettlementWinSource, tiles: number[]) {
    const self = source === 'self' || source === 'haidi_self' || source === 'flower';
    for (let offset = self ? 0 : 1; offset <= (self ? 0 : 3); offset++) {
      const actor = (seat + offset) % 4;
      let best: WinDetail | undefined;
      for (const tile of tiles) {
        const full = self && source !== 'flower' ? hands[actor] : [...hands[actor], tile];
        const hu = evaluateHu(full, melds[actor], {
          isSelfDraw: self, kamoMode, isHaiDi: seaTile !== undefined,
          isTianHu: source === 'self' && actor === dealerSeat && !played[actor],
          isDiHu: source === 'discard' && !played[actor] && wall.length >= 52,
          isGangShangKaiHua: source === 'flower', isGangShangPao: source === 'gang_pao',
          isQiangGangHu: source === 'rob',
        });
        if (!hu.canHu || (best && best.basePoints >= hu.multiplier)) continue;
        const birds = evaluateZhaNiao(wall, game.birdCount, actor, seaTile);
        const scoreDeltas = scoreBirds(hu.multiplier, actor, self ? null : seat, birds);
        best = { winnerSeat: actor, winningTile: tile, fanNames: hu.fanNames, basePoints: hu.multiplier, birds, scoreDeltas };
      }
      if (best) {
        game.winSource = source;
        game.loserSeat = self ? null : seat;
        game.wins.push(best);
        game.actions.push({ type: 'hu', seat: actor, tile: best.winningTile, fromSeat: self ? undefined : seat, label: best.fanNames.join('·') });
        for (let i = 0; i < 4; i++) game.scoreDeltas[i] += best.scoreDeltas[i];
      }
    }
    return game.wins.length > 0;
  }

  // 起手记录四家各 13 张，庄家的跳抓作为第一个摸牌动作。
  hands[seat].push(drawnTile);
  game.actions.push({ type: 'draw', seat, tile: drawnTile });
  for (let offset = 0; offset < 4; offset++) {
    const actor = (seat + offset) % 4;
    const types = evaluateQishouHu(hands[actor]);
    if (types.length) bonus(actor, types);
    if (types.includes('大四喜')) {
      countTiles(hands[actor]).forEach((n, tile) => { if (n === 4) declared[actor].add(tile); });
    }
  }

  // 每次循环从已摸牌、已吃碰或已明杠的状态开始。明杠先补张再判断自摸。
  let openKong: Meld | undefined;
  while (game.actions.length < 256) {
    const hand = hands[seat];
    const groups = melds[seat];
    if (!openKong) {
      if (drawn !== null && checkWin(seaTile === undefined ? 'self' : 'haidi_self', [drawn])) break;
      if (drawn === null && hand.every(is258) && groups.every(m => m.tiles.every(is258)) &&
          checkWin('self', [hand[hand.length - 1]])) break;
    }

    // 暗杠或加杠。被抢的第四张单独移出，原碰牌不升级。
    let kong = openKong;
    openKong = undefined;
    if (!kong && !locked[seat] && seaTile === undefined) {
      const { anGang, buGang } = getSelfGangOptions(hand, groups);
      for (const tile of anGang) {
        if (!declared[seat].has(tile)) {
          bonus(seat, [played[seat] ? '中途四喜' : '大四喜'], tile);
          declared[seat].add(tile);
        }
      }
      if (wall.length > 1 && (anGang.length || buGang.length)) {
        const tile = anGang[0] ?? buGang[0];
        if (anGang.length) {
          for (let n = 0; n < 4; n++) remove(hand, tile);
          kong = { type: 'an_gang', tiles: [tile, tile, tile, tile] };
          groups.push(kong);
        } else {
          remove(hand, tile);
          const index = game.actions.length;
          if (checkWin('rob', [tile])) {
            game.actions.splice(index, 0, { type: 'robbed', seat, tile });
            river.push(tile);
            break;
          }
          kong = groups.find(m => m.type === 'peng' && m.tiles[0] === tile)!;
          kong.type = 'bu_gang';
          kong.tiles.push(tile);
        }
      }
    }

    if (kong) {
      played[seat] = true;
      const kai = isTing(hand, groups);
      const dice = kai ? roll(random) : undefined;
      const extra = drawGangReplacementTiles(wall, kai, dice, slots)!;
      wall.splice(0, wall.length, ...extra.remainingWall);
      slots.splice(0, slots.length, ...extra.remainingSlots);
      game.actions.push({ type: kong.type, seat, tile: kong.tiles[0], fromSeat: kong.fromSeat });
      if (!kai) {
        drawn = extra.tiles[0];
        hand.push(drawn);
        game.actions.push({ type: 'draw', seat, tile: drawn });
        continue;
      }

      // 开骰后不能再换牌。未胡的亮牌整批入河，其他座位只能胡。
      locked[seat] = true;
      game.actions.push({ type: 'kai_shai', seat, tiles: extra.tiles, dice });
      river.push(...extra.tiles);
      if (checkWin('flower', extra.tiles) || checkWin('gang_pao', extra.tiles)) break;
    } else {
      const tile = locked[seat] || seaTile !== undefined ? drawn! : chooseDiscard(hand, groups, random);
      remove(hand, tile);
      played[seat] = true;
      river.push(tile);
      game.actions.push({ type: 'discard', seat, tile });
      if (checkWin(seaTile === undefined ? 'discard' : 'haidi_pao', [tile])) break;
      if (seaTile !== undefined) break;

      // 先判断所有胡牌，再按杠、碰、吃的顺序处理同一张弃牌。
      let claim: { actor: number; meld: Meld; a: number; b: number } | undefined;
      for (let offset = 1; offset <= 3; offset++) {
        const actor = (seat + offset) % 4;
        if (locked[actor]) continue;
        if (wall.length > 1 && canMingGang(hands[actor], tile)) {
          openKong = { type: 'ming_gang', tiles: [tile, tile, tile, tile], fromSeat: seat };
          claim = { actor, meld: openKong, a: tile, b: tile };
          break;
        }
        if (random() > eagerness[actor]) continue;
        const option = chooseMeld(hands[actor], melds[actor], tile, seat, offset === 1);
        if (option && (!claim || option.meld.type === 'peng')) claim = { actor, ...option };
      }
      if (claim) {
        const { actor, meld, a, b } = claim;
        river.pop();
        remove(hands[actor], a);
        remove(hands[actor], b);
        if (openKong) remove(hands[actor], tile);
        else game.actions.push({ type: meld.type, seat: actor, tile, tiles: meld.tiles.slice(), fromSeat: seat });
        melds[actor].push(meld);
        seat = actor;
        played[seat] = true;
        drawn = null;
        continue;
      }
    }

    // 海底只交给按顺序首位听牌者，无人听牌则荒庄。
    seat = (seat + 1) % 4;
    if (wall.length === 1) {
      let skipped = 0;
      while (skipped < 4 && !isTing(hands[seat], melds[seat])) {
        skipped++;
        seat = (seat + 1) % 4;
      }
      if (skipped === 4) break;
      seaTile = wall[0];
    }
    drawn = wall.shift()!;
    slots.shift();
    hands[seat].push(drawn);
    game.actions.push({ type: seaTile === undefined ? 'draw' : 'haidi', seat, tile: drawn });
  }

  // 逐局校验实体牌、结束条件和分数守恒，异常局不写入牌谱。
  const audit = validateTileConservation([wall, river, ...hands, ...melds.flat().map(m => m.tiles)]);
  if (!audit.valid || (!game.wins.length && wall.length > 1) || game.scoreDeltas.reduce((a, b) => a + b) !== 0) {
    throw new Error('牌局校验失败 ' + id);
  }
  return game;
}
