import {
  canKaiShai, canMingGang, canPeng, countTiles, evaluateHu, evaluateZhaNiao, getChiOptions,
  getSelfGangOptions, hasJiangJiangHu, scoreBirds, sortTiles,
} from '../../shared/mahjongRules.ts';
import type {
  Meld, PendingReaction, RoomSettings, SelfActionOptions, TileCode, WinDetail,
} from '../../shared/types.ts';

/** 房间与离线引擎共享的最小牌局信息，排除账号、动画、网络和计时器。 */
export interface RuleSeat {
  seatIndex: number;
  hand: TileCode[];
  drawnTile: TileCode | null;
  melds: Meld[];
  discards: TileCode[];
  hadFirstTurn: boolean;
  isKaiShaiLocked: boolean;
  gangRevealTiles: TileCode[];
  sixiDeclaredTiles: TileCode[];
}

export interface RuleContext {
  seats: RuleSeat[];
  settings: Pick<RoomSettings, 'birdCount' | 'kamoMode'>;
  dealerSeat: number;
  wall: TileCode[];
  seaTile?: TileCode;
  passedSelfHu: boolean;
}

export type ClaimSource = 'self' | 'flower' | 'discard' | 'gang_pao' | 'rob';

/** 摸牌槽和暗手合并参与判型，开骰亮牌单独处理。 */
export function fullHand(seat: RuleSeat): TileCode[] {
  return seat.drawnTile === null ? seat.hand.slice() : [...seat.hand, seat.drawnTile];
}

/** 从摸牌槽或暗手取走一张实体牌，供出牌、加杠及被抢杠共用。 */
export function takeTile(seat: RuleSeat, tile: TileCode): void {
  if (seat.drawnTile !== tile) {
    const index = seat.hand.indexOf(tile);
    if (index < 0) throw new Error('手中没有牌码 ' + tile);
    seat.hand.splice(index, 1);
    if (seat.drawnTile !== null) seat.hand.push(seat.drawnTile);
    seat.hand = sortTiles(seat.hand);
  }
  seat.drawnTile = null;
}

/** 多张亮牌分别验胡，按倍数取最高一张，同倍数保留第一张。 */
export function bestReveal(room: RuleContext, seat: RuleSeat, tiles: TileCode[], self: boolean) {
  let best: { tile: TileCode; fanNames: string[]; multiplier: number } | undefined;
  for (const tile of tiles) {
    const hu = evaluateHu([...seat.hand, tile], seat.melds, {
      isSelfDraw: self, kamoMode: room.settings.kamoMode, isGangShangKaiHua: self, isGangShangPao: !self,
    });
    if (hu.canHu && (!best || hu.multiplier > best.multiplier)) {
      best = { tile, fanNames: hu.fanNames, multiplier: hu.multiplier };
    }
  }
  return best;
}

/** 计算当前操作者可确认的自摸、补张、开骰和中途四喜。 */
export function selfActions(room: RuleContext, seat: RuleSeat): SelfActionOptions {
  if (seat.gangRevealTiles.length) {
    const best = bestReveal(room, seat, seat.gangRevealTiles, true);
    return {
      canHu: Boolean(best), huFans: best?.fanNames, gangHuTile: best?.tile,
      anGangTiles: [], buGangTiles: [], canMidwaySiXi: false, kaiShaiTiles: [],
    };
  }

  // 吃碰后只允许立即确认将将胡，普通自摸必须有摸牌。
  const full = fullHand(seat);
  const draw = seat.drawnTile !== null;
  const hu = draw || hasJiangJiangHu(full, seat.melds)
    ? evaluateHu(full, seat.melds, {
        isSelfDraw: true, kamoMode: room.settings.kamoMode, isHaiDi: draw && room.seaTile !== undefined,
        isTianHu: draw && !seat.hadFirstTurn && seat.seatIndex === room.dealerSeat && !seat.melds.length,
      })
    : null;
  const canHu = !room.passedSelfHu && !!hu?.canHu;
  const free = !seat.isKaiShaiLocked && room.seaTile === undefined;
  const { anGang, buGang } = free && !canHu && room.wall.length > 1
    ? getSelfGangOptions(full, seat.melds) : { anGang: [], buGang: [] };
  return {
    canHu, huFans: canHu ? hu!.fanNames : undefined, anGangTiles: anGang, buGangTiles: buGang,
    canMidwaySiXi: free && countTiles(full).some((n, t) => n === 4 && !seat.sixiDeclaredTiles.includes(t)),
    kaiShaiTiles: [
      ...anGang.filter(t => canKaiShai(seat.hand, seat.drawnTile, seat.melds, t, 'an_gang')),
      ...buGang.filter(t => canKaiShai(seat.hand, seat.drawnTile, seat.melds, t, 'bu_gang')),
    ],
  };
}

/** 按座次枚举响应，抢加杠和开骰亮牌只允许胡或过，普通弃牌仅下家可吃。 */
export function collectReactions(
  room: RuleContext, fromSeat: number, source: 'discard' | 'gang_pao' | 'rob', tiles: TileCode[],
): Map<number, PendingReaction> {
  const pending = new Map<number, PendingReaction>();
  for (let offset = 1; offset <= 3; offset++) {
    const index = (fromSeat + offset) % 4;
    const other = room.seats[index];
    const tile = tiles[0];
    let huFans: string[] | undefined;
    let discardedTile = tile;
    if (source === 'gang_pao') {
      const best = bestReveal(room, other, tiles, false);
      if (!best) continue;
      huFans = best.fanNames;
      discardedTile = best.tile;
    } else {
      const hu = evaluateHu([...other.hand, tile], other.melds, {
        isSelfDraw: false, kamoMode: room.settings.kamoMode, isQiangGangHu: source === 'rob',
        isHaiDi: room.seaTile !== undefined,
        isDiHu: source === 'discard' && !other.hadFirstTurn && !other.melds.length && room.wall.length >= 52,
      });
      if (hu.canHu) huFans = hu.fanNames;
    }

    const free = source === 'discard' && !other.isKaiShaiLocked && room.seaTile === undefined;
    const peng = free && canPeng(other.hand, tile);
    const gang = free && room.wall.length > 1 && canMingGang(other.hand, tile);
    const chiOptions = free && offset === 1 ? getChiOptions(other.hand, tile) : [];
    if (huFans || peng || gang || chiOptions.length) {
      pending.set(index, {
        canHu: !!huFans, huFans, canPeng: peng, canGang: gang,
        ...(source === 'discard' ? { canKaiShai: gang && canKaiShai(other.hand, null, other.melds, tile, 'ming_gang') } : {}),
        chiOptions, discardedTile, fromSeat,
      });
    }
  }
  return pending;
}

/** 结算时独立复核每个赢家的胡牌、扎鸟及收支，一炮多响只引用同一张实体牌。 */
export function scoreClaims(
  room: RuleContext, claims: { seat: number; tile: TileCode }[], loser: number | null, source: ClaimSource,
) {
  const wins: WinDetail[] = [];
  const deltas: WinDetail['scoreDeltas'] = [0, 0, 0, 0];
  for (const { seat, tile } of claims) {
    const player = room.seats[seat];
    const full = source === 'self' ? fullHand(player) : [...player.hand, tile];
    const first = !player.hadFirstTurn && !player.melds.length;
    const hu = evaluateHu(full, player.melds, {
      isSelfDraw: loser === null, kamoMode: room.settings.kamoMode, isHaiDi: room.seaTile !== undefined,
      isGangShangKaiHua: source === 'flower', isGangShangPao: source === 'gang_pao', isQiangGangHu: source === 'rob',
      isTianHu: source === 'self' && first && seat === room.dealerSeat,
      isDiHu: source === 'discard' && first && room.wall.length >= 52,
    });
    if (!hu.canHu) throw new Error('胡牌请求与结算牌型不一致');
    const birds = evaluateZhaNiao(room.wall, room.settings.birdCount, seat, room.seaTile);
    const scoreDeltas = scoreBirds(hu.multiplier, seat, loser, birds);
    wins.push({ winnerSeat: seat, winningTile: tile, fanNames: hu.fanNames, basePoints: hu.multiplier, birds, scoreDeltas });
    for (let i = 0; i < 4; i++) deltas[i] += scoreDeltas[i];
  }
  return { wins, deltas };
}
