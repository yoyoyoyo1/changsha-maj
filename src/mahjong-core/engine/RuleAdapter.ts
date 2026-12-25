import { countTiles, getQishouRevealTiles, isTing, scoreQishouDice, sortTiles } from '../../shared/mahjongRules.ts';
import { buildActionSpace, decodeAction, enumerateActions, sameAction, type ActionSpace } from './actionSpace.ts';
import type { Meld, TileCode } from '../../shared/types.ts';
import { drawGangReplacementTiles } from '../../shared/wall.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import {
  bestReveal, collectReactions, fullHand, scoreClaims, takeTile, type ClaimSource,
} from './roundRules.ts';
import {
  auditState, collectSeatRevealedTiles, openRound, rollDice, type Action, type OracleState, type RoundOptions, type RoundResult, type Scores,
} from './state.ts';

export type { Action, OracleState, RoundOptions, RoundResult } from './state.ts';
export { ACTION_COUNT, ACTION_ID, ACTION_SPACE_VERSION, encodeAction, decodeAction, type ActionSpace } from './actionSpace.ts';

/** 无头单局引擎。每次 step 只接收一个座位的决定，自动推进到下一次询问或结算。 */
export class RuleAdapter {
  private state: OracleState;
  private readonly table?: SuitTable;

  /** 支持按种子开局，或从可信的完整快照独立恢复一个分支。 */
  constructor(seed: number | OracleState = 0, options: RoundOptions = {}, table?: SuitTable) {
    this.table = table;
    if (typeof seed === 'number') {
      this.state = openRound(seed, options);
    } else {
      auditState(seed);
      this.state = structuredClone(seed);
    }
  }

  /** 沿用初始庄位、规则与起分，显式参数可覆盖。 */
  reset(seed: number, options: RoundOptions = {}): void {
    const { dealerSeat, settings, startScores } = this.state;
    this.state = openRound(seed, { dealerSeat, scores: startScores, ...settings, ...options });
  }

  /** 独立复制所有可变状态，包括等待中的响应和后续骰子序列。 */
  clone(): RuleAdapter {
    return new RuleAdapter(this.state, {}, this.table);
  }

  /** 获取全量快照，不向策略层暴露内部可变引用。 */
  getOracleState(): OracleState {
    return structuredClone(this.state);
  }

  /** 零拷贝只读视图，仅供高速训练桥与离线导出器读取，调用方不得修改内部数组。 */
  peekOracleState(): Readonly<OracleState> {
    return this.state;
  }

  /** 无须先构造一份完整动作集就能定位下一位玩家。 */
  getDecisionSeat(): number {
    const s = this.state;
    if (s.result) throw new Error('本局已结束');
    if (s.turnPhase !== 'react') return s.currentTurnSeat;
    for (const seat of s.pendingReactions.keys()) if (!s.submittedReactions.has(seat)) return seat;
    throw new Error('响应阶段没有待决策者');
  }

  /** 获取单个玩家的观测。逐字段复制可变数据，避免重复深拷贝新生成的动作与掩码。 */
  getPublicState(viewer: number) {
    const s = this.state;
    const me = s.seats[viewer];
    if (!Number.isInteger(viewer) || !me) throw new RangeError('无效座位');
    const canRespond = !s.result && s.turnPhase === 'react' && !s.submittedReactions.has(viewer);
    const r = canRespond ? s.pendingReactions.get(viewer) : null;
    const last = s.lastDiscard;
    return {
      seatIndex: viewer, settings: { ...s.settings }, dealerSeat: s.dealerSeat, dice: [...s.dice],
      turnPhase: s.result ? 'end' : s.turnPhase, currentTurnSeat: s.currentTurnSeat,
      wallRemaining: s.wall.length, seaTile: s.seaTile,
      lastDiscard: last ? { ...last, tiles: last.tiles.slice(), dice: last.dice?.slice() } : null,
      hand: me.hand.slice(), drawnTile: me.drawnTile, ...this.getActionSpace(viewer),
      discardHistory: s.discardHistory.map(e => ({ ...e })),
      myReaction: r ? { ...r, chiOptions: r.chiOptions.map(pair => pair.slice()), huFans: r.huFans?.slice() } : null,
      myQishouTypes: s.turnPhase === 'qishou' && s.currentTurnSeat === viewer ? s.qishouQueue[0].types.slice() : [],
      players: s.seats.map(p => ({
        seatIndex: p.seatIndex, score: p.score, handCount: p.hand.length + Number(p.drawnTile !== null),
        melds: p.melds.map(m => ({ ...m, tiles: p.seatIndex !== viewer && m.type === 'an_gang' ? [] : m.tiles.slice() })),
        discards: p.discards.slice(), discardTedashi: p.discardTedashi.slice(),
        isKaiShaiLocked: p.isKaiShaiLocked, gangRevealTiles: p.gangRevealTiles.slice(),
        qishouDeclared: p.qishouDeclared.slice(),
        revealedTiles: collectSeatRevealedTiles(s.qishouRecords, p.seatIndex),
      })),
    };
  }

  /** 判断本局是否结束。 */
  isTerminal(): boolean {
    return this.state.result !== null;
  }

  /** 返回包含即时奖、胡牌分数和下一庄位的独立结算快照。 */
  getResult(): RoundResult | null {
    return structuredClone(this.state.result);
  }

  /** 调度器和规则玩家可直接使用房间协议中的动作。 */
  getLegalActions(seat?: number): Action[] {
    return enumerateActions(this.isTerminal() ? null : this.state, seat);
  }

  /** 模型玩家和训练数据共用一份固定宽度的策略动作空间。 */
  getActionSpace(seat?: number): ActionSpace {
    return buildActionSpace(this.isTerminal() ? null : this.state, seat, this.table);
  }

  /** 非行动座位、已响应座位和终局均返回全零掩码。 */
  getLegalActionMask(seat?: number): Uint8Array {
    return this.getActionSpace(seat).legal_action_mask;
  }

  /** 按当前局面重新生成合法掩码，拒绝越权或过期后已不合法的模型输出。 */
  stepById(id: number, seat?: number): void {
    this.applyAction(decodeAction(this.getActionSpace(seat), id));
  }

  /** 只保存引擎生成的合法动作，调用方不能事后修改响应。 */
  step(input: Action): void {
    const action = this.getLegalActions(input.seat).find(candidate => sameAction(candidate, input));
    if (!action) throw new Error('非法动作或当前座位无权操作');
    this.applyAction(action);
  }

  /** 传统房间动作和模型编号在此汇合，每个决定只推进一次。 */
  private applyAction(action: Action): void {
    const s = this.state;
    const player = s.seats[action.seat];
    if (s.turnPhase === 'react') return this.respond(action);
    if (s.turnPhase === 'qishou') {
      const { types } = s.qishouQueue.shift()!;
      const full = fullHand(player);
      // 起手大四喜选择过，同一组牌也不能在首巡再次申报。
      if (types.includes('大四喜')) {
        const counts = countTiles(full);
        for (let t = 0; t < counts.length; t++) if (counts[t] === 4) player.sixiDeclaredTiles.push(t);
      }
      if (action.type === 'qishou_hu') {
        const tiles = getQishouRevealTiles(full, types);
        this.award(types, tiles);
      }
      if (s.qishouQueue.length) s.currentTurnSeat = s.qishouQueue[0].seat;
      else this.beginTurn(s.dealerSeat);
      return;
    }
    if (s.turnPhase === 'haidi') {
      s.seaQueue.shift();
      if (action.type === 'haidi') {
        s.seaTile = s.wall[0];
        this.draw(action.seat);
      } else if (s.seaQueue.length) s.currentTurnSeat = s.seaQueue[0];
      else this.finish('draw', null, []);
      return;
    }

    switch (action.type) {
      case 'midway_sixi':
        player.sixiDeclaredTiles.push(action.tile);
        this.award([!player.hadFirstTurn && !player.melds.length ? '大四喜' : '中途四喜'], Array(4).fill(action.tile));
        break;
      case 'hu': {
        const best = player.gangRevealTiles.length ? bestReveal(s, player, player.gangRevealTiles, true) : null;
        const tile = best?.tile ?? player.drawnTile ?? player.hand[player.hand.length - 1];
        this.finish(best ? 'flower' : 'self', null, [{ seat: action.seat, tile }]);
        break;
      }
      case 'pass':
        if (player.gangRevealTiles.length) this.discard(player.gangRevealTiles);
        else if (player.isKaiShaiLocked || s.seaTile !== undefined) this.discard([player.drawnTile!]);
        else s.passedSelfHu = true;
        break;
      case 'discard':
        this.discard([action.tile]);
        break;
      case 'an_gang':
      case 'bu_gang':
      case 'kai_shai': {
        const { tile, seat } = action;
        const kai = action.type === 'kai_shai';
        const peng = player.melds.find(m => m.type === 'peng' && m.tiles[0] === tile);
        if (peng) {
          // 被抢时原碰保持不变，所有人过才真正升级。
          s.pendingBuGang = { seat, tile, kaiShai: kai };
          s.pendingReactions = collectReactions(s, seat, 'rob', [tile]);
          if (s.pendingReactions.size) s.turnPhase = 'react';
          else this.completeBuGang();
        } else {
          player.hand = sortTiles(fullHand(player).filter(t => t !== tile));
          player.drawnTile = null;
          player.melds.push({ type: 'an_gang', tiles: Array(4).fill(tile), actionTag: kai ? 'kai_shai' : 'bu_zhang' });
          this.afterGang(seat, kai);
        }
        break;
      }
    }
  }

  /** 起手胡、四喜即时计分，并保留独立记录。 */
  private award(types: string[], tiles: TileCode[]): void {
    const s = this.state;
    const seat = s.currentTurnSeat;
    const player = s.seats[seat];
    s.dice = rollDice(s);
    const { deltas } = scoreQishouDice(seat, s.dice, types.length);
    for (let i = 0; i < 4; i++) s.seats[i].score += deltas[i];
    player.qishouDeclared = [...new Set([...player.qishouDeclared, ...types])];
    s.qishouRecords.push({ seat, types, tiles, dice: s.dice, scoreDeltas: deltas });
  }

  /** 同一玩家新摸、杠后补张、吃碰后重新进入出牌阶段，过胡限制重置。 */
  private beginTurn(seat: number): void {
    const s = this.state;
    s.currentTurnSeat = seat;
    s.turnPhase = 'discard';
    s.passedSelfHu = false;
    s.pendingReactions.clear();
    s.submittedReactions.clear();
  }

  /** 从墙头同步取走牌及对应槽位。 */
  private draw(seat: number): void {
    const s = this.state;
    s.seats[seat].drawnTile = s.wall.shift()!;
    s.wallSlots.shift();
    this.beginTurn(seat);
  }

  /** 弃牌响应完毕后再判断海底。仅剩一张时按座次逐个询问听牌玩家。 */
  private advance(from: number): void {
    const s = this.state;
    if (s.wall.length > 1) return this.draw((from + 1) % 4);
    if (s.wall.length) {
      s.seaQueue = [];
      for (let offset = 1; offset <= 4; offset++) {
        const index = (from + offset) % 4;
        const other = s.seats[index];
        if (isTing(other.hand, other.melds)) s.seaQueue.push(index);
      }
      if (s.seaQueue.length) {
        s.currentTurnSeat = s.seaQueue[0];
        s.turnPhase = 'haidi';
        return;
      }
    }
    this.finish('draw', null, []);
  }

  /** 普通出牌只移除一张，开骰过胡整批入河并锁听。 */
  private discard(tiles: number[]): void {
    const s = this.state;
    const seat = s.currentTurnSeat;
    const player = s.seats[seat];
    const batch = player.gangRevealTiles.length > 0;
    const isTedashi = !batch && player.drawnTile !== tiles[0];
    const isAfterMeld = !batch && player.drawnTile === null;
    if (batch) {
      player.isKaiShaiLocked = true;
      player.gangRevealTiles = [];
    } else takeTile(player, tiles[0]);
    player.hadFirstTurn = true;
    player.discards.push(...tiles);
    for (let i = 0; i < tiles.length; i++) {
      const ted = batch ? false : isTedashi;
      player.discardTedashi.push(ted);
      s.discardHistory.push({ seat, tile: tiles[i], tedashi: ted, afterMeld: isAfterMeld });
    }
    s.lastDiscard = { seat, tile: tiles[tiles.length - 1], tiles, ...(batch ? { dice: s.dice } : {}) };
    s.pendingReactions = collectReactions(s, seat, batch ? 'gang_pao' : 'discard', tiles);
    if (s.pendingReactions.size) s.turnPhase = 'react';
    else this.advance(seat);
  }

  /** 收齐响应，或确认所有能胡者都已作答后，按胡、杠、碰、吃的优先级结算。 */
  private respond(action: Action): void {
    const s = this.state;
    s.submittedReactions.set(action.seat, action);
    const claims: { seat: number; tile: number }[] = [];
    let waitingForHu = false;
    let choice: Action | undefined;
    // 固定从下家开始比较，提交顺序不改变一炮多响的赢家顺序。
    for (const [seat, pending] of s.pendingReactions) {
      const a = s.submittedReactions.get(seat);
      if (!a) {
        if (pending.canHu) waitingForHu = true;
      } else if (a.type === 'hu') claims.push({ seat, tile: pending.discardedTile });
      else if (a.type === 'gang' || a.type === 'kai_shai') choice = a;
      else if (a.type === 'peng' && (!choice || choice.type === 'chi')) choice = a;
      else if (a.type === 'chi' && !choice) choice = a;
    }
    if (waitingForHu || (!claims.length && s.pendingReactions.size > s.submittedReactions.size)) return;
    s.pendingReactions.clear();
    s.submittedReactions.clear();

    const from = s.pendingBuGang?.seat ?? s.lastDiscard!.seat;
    if (claims.length) {
      const source = s.pendingBuGang ? 'rob' : s.lastDiscard?.dice ? 'gang_pao' : 'discard';
      return this.finish(source, from, claims);
    }
    if (s.pendingBuGang) return this.completeBuGang();
    if (!choice) return this.advance(from);

    // 移出牌河末张，副露中的每张实体牌只记一次。
    const tile = s.seats[from].discards.pop()!;
    s.seats[from].discardTedashi.pop();
    s.lastDiscard = null;
    const actor = s.seats[choice.seat];
    const gang = choice.type === 'gang' || choice.type === 'kai_shai';
    const tiles = choice.type === 'chi' ? choice.chiPair : Array<number>(gang ? 3 : 2).fill(tile);
    for (const t of tiles) takeTile(actor, t);
    const meld: Meld = {
      type: gang ? 'ming_gang' : choice.type === 'peng' ? 'peng' : 'chi',
      tiles: sortTiles([...tiles, tile]), fromSeat: from, calledTile: tile,
    };
    actor.melds.push(meld);
    actor.hadFirstTurn = true;
    if (gang) {
      meld.actionTag = choice.type === 'kai_shai' ? 'kai_shai' : 'bu_zhang';
      this.afterGang(choice.seat, choice.type === 'kai_shai');
    } else this.beginTurn(choice.seat);
  }

  /** 无人抢杠，从暗手或摸牌槽取出第四张牌，升级原碰。 */
  private completeBuGang(): void {
    const s = this.state;
    const { seat, tile, kaiShai } = s.pendingBuGang!;
    s.pendingBuGang = null;
    const player = s.seats[seat];
    takeTile(player, tile);
    const meld = player.melds.find(m => m.type === 'peng' && m.tiles[0] === tile)!;
    meld.type = 'bu_gang';
    meld.tiles.push(tile);
    meld.actionTag = kaiShai ? 'kai_shai' : 'bu_zhang';
    this.afterGang(seat, kaiShai);
  }

  /** 补张可自由出牌；开骰保留海底，允许短墙开出零张。 */
  private afterGang(seat: number, kai: boolean): void {
    const s = this.state;
    const player = s.seats[seat];
    player.hadFirstTurn = true;
    const dice = kai ? rollDice(s) : undefined;
    const draw = drawGangReplacementTiles(s.wall, kai, dice, s.wallSlots);
    if (!draw) throw new Error('杠后牌墙异常');
    s.wall = draw.remainingWall;
    s.wallSlots = draw.remainingSlots;
    this.beginTurn(seat);
    if (!dice) {
      player.drawnTile = draw.tiles[0];
      return;
    }
    s.dice = dice;
    player.gangRevealTiles = draw.tiles;
    if (!draw.tiles.length) {
      player.isKaiShaiLocked = true;
      this.advance(seat);
    } else if (!bestReveal(s, player, draw.tiles, true)) this.discard(draw.tiles);
  }

  /** 汇总本局得失。抢杠只把一张实体牌转交给结算，多位赢家引用同一张。 */
  private finish(source: ClaimSource | 'draw', loser: number | null, claims: { seat: number; tile: number }[]): void {
    const s = this.state;
    const { wins, deltas } = source === 'draw'
      ? { wins: [], deltas: [0, 0, 0, 0] as Scores } : scoreClaims(s, claims, loser, source);
    if (source === 'rob') takeTile(s.seats[loser!], s.pendingBuGang!.tile);
    s.pendingBuGang = null;
    s.lastDiscard = null;
    const bonusScoreDeltas: Scores = [0, 0, 0, 0];
    const scoreDeltas: Scores = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      bonusScoreDeltas[i] = s.seats[i].score - s.startScores[i];
      s.seats[i].score += deltas[i];
      scoreDeltas[i] = s.seats[i].score - s.startScores[i];
    }
    const sea = s.seaTile !== undefined && source !== 'draw';
    s.result = {
      winSource: sea ? (loser === null ? 'haidi_self' : 'haidi_pao') : source, wins,
      loserSeat: loser, scoreDeltas, winScoreDeltas: deltas, bonusScoreDeltas,
      nextDealerSeat: wins[0]?.winnerSeat ?? (s.dealerSeat + 1) % 4,
    };
  }
}
