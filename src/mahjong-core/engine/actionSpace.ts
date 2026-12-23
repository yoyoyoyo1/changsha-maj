import { countTiles, isTing, TOTAL_TILE_TYPES } from '../../shared/mahjongRules.ts';
import { HandDistance } from '../../shared/handDistance.ts';
import { FastHand } from '../lookup/fastHand.ts';
import type { SuitTable } from '../lookup/suitTable.ts';
import { fullHand, selfActions, type RuleContext } from './roundRules.ts';
import type { Action, OracleState } from './state.ts';

/** 固定的策略输出顺序。编号变化时同步升级版本，禁止按当局选项顺序训练。 */
export const ACTION_SPACE_VERSION = 1;
export const ACTION_ID = Object.freeze({
  discard: 0, ting: 27, an_gang: 54, bu_gang: 81, kai_shai: 108, midway_sixi: 135,
  chi_low: 162, chi_middle: 163, chi_high: 164,
  peng: 165, gang: 166, hu: 167, pass: 168, qishou_hu: 169, haidi: 170,
});
export const ACTION_COUNT = ACTION_ID.haidi + 1;

export interface ActionSpace {
  action_space_version: typeof ACTION_SPACE_VERSION;
  legal_action_mask: Uint8Array;
  legalActions: Action[];
  legalActionIds: number[]; // 与 legalActions 一一对应，座位和牌局阶段由本次观测确定。
}

/** 只需知道各家是否已提交，无须读取其他座位的选择。终局和未开局由调用者传 null。 */
type DecisionState = RuleContext & Pick<OracleState, 'currentTurnSeat' | 'turnPhase' | 'pendingReactions'> & {
  submittedReactions: Pick<Map<number, unknown>, 'has'>;
};

/** 按房间动作协议枚举选择，默认取下一位待决策玩家。多人响应时可指定任一未提交的座位。 */
export function enumerateActions(s: DecisionState | null, seat?: number): Action[] {
  if (!s) return [];
  if (s.turnPhase === 'react') {
    if (seat === undefined) {
      for (const index of s.pendingReactions.keys()) {
        if (!s.submittedReactions.has(index)) {
          seat = index;
          break;
        }
      }
    }
    if (seat === undefined || s.submittedReactions.has(seat)) return [];
    const r = s.pendingReactions.get(seat);
    if (!r) return [];
    const result: Action[] = [{ seat, type: 'pass' }];
    if (r.canHu) result.push({ seat, type: 'hu' });
    if (r.canGang) result.push({ seat, type: 'gang' });
    if (r.canKaiShai) result.push({ seat, type: 'kai_shai', tile: r.discardedTile });
    if (r.canPeng) result.push({ seat, type: 'peng' });
    for (const pair of r.chiOptions) result.push({ seat, type: 'chi', chiPair: [...pair] });
    return result;
  }

  seat ??= s.currentTurnSeat;
  if (seat !== s.currentTurnSeat) return [];
  if (s.turnPhase === 'qishou') return [{ seat, type: 'qishou_hu' }, { seat, type: 'pass' }];
  if (s.turnPhase === 'haidi') return [{ seat, type: 'haidi' }, { seat, type: 'pass' }];

  // 有自摸先胡或过，海底和锁听只允许摸切。四喜按牌码逐组处理。
  const player = s.seats[seat];
  const opts = selfActions(s, player);
  const result: Action[] = [];
  if (opts.canMidwaySiXi) {
    const counts = countTiles(fullHand(player));
    for (let tile = 0; tile < counts.length; tile++) {
      if (counts[tile] === 4 && !player.sixiDeclaredTiles.includes(tile)) {
        result.push({ seat, type: 'midway_sixi', tile });
      }
    }
  }
  if (opts.canHu) return [...result, { seat, type: 'hu' }, { seat, type: 'pass' }];
  if (player.isKaiShaiLocked || s.seaTile !== undefined) return [{ seat, type: 'discard', tile: player.drawnTile! }];
  for (const tile of opts.anGangTiles) result.push({ seat, type: 'an_gang', tile });
  for (const tile of opts.buGangTiles) result.push({ seat, type: 'bu_gang', tile });
  for (const tile of opts.kaiShaiTiles) result.push({ seat, type: 'kai_shai', tile });
  for (const tile of new Set(fullHand(player))) result.push({ seat, type: 'discard', tile });
  return result;
}

/** 根据本人手牌和已授权的操作编码。吃牌按被吃牌在顺子中的位置区分。 */
export function buildActionSpace(state: DecisionState | null, seat?: number, table?: SuitTable): ActionSpace {
  const actions = enumerateActions(state, seat);
  const space: ActionSpace = {
    action_space_version: ACTION_SPACE_VERSION,
    legal_action_mask: new Uint8Array(ACTION_COUNT),
    legalActions: actions,
    legalActionIds: [],
  };
  if (!state || !actions.length) return space;

  const player = state.seats[actions[0].seat];
  const offered = state.pendingReactions.get(player.seatIndex)?.discardedTile;
  let full: number[] | undefined;
  let fast: FastHand | undefined;
  let counts: number[] | undefined;
  let owned: number[] | undefined;
  // 只有自由选打时才区分普通切牌和打后听牌。先按结构向听预筛，再用实战听牌规则核验。
  if (actions.some(a => a.type === 'discard') && !player.isKaiShaiLocked && state.seaTile === undefined) {
    const tiles = fullHand(player);
    counts = countTiles(tiles);
    if (table) {
      fast = new FastHand(table, player.melds);
      if (fast.evaluate(counts).shanten <= 0) {
        full = tiles;
        owned = counts.slice();
        for (const meld of player.melds) for (const tile of meld.tiles) owned[tile]++;
      }
    } else if (new HandDistance(player.melds).evaluate(counts).shanten <= 0) full = tiles;
  }

  for (const action of actions) {
    let id: number;
    if (action.type === 'chi') {
      const [a, b] = action.chiPair;
      if (offered === undefined) throw new Error('缺少可吃的弃牌');
      id = offered < a && offered < b ? ACTION_ID.chi_low :
        offered > a && offered > b ? ACTION_ID.chi_high : ACTION_ID.chi_middle;
    } else if ('tile' in action) {
      if (!Number.isInteger(action.tile) || action.tile < 0 || action.tile >= TOTAL_TILE_TYPES) {
        throw new RangeError('动作牌码越界');
      }
      id = ACTION_ID[action.type] + action.tile;
      if (action.type === 'discard' && full) {
        if (fast && counts && owned) {
          // 结构听牌只排除自己已持有四张的牌，已落河的死张仍保留听牌资格。
          counts[action.tile]--;
          const distance = fast.evaluate(counts);
          counts[action.tile]++;
          let waits = distance.shanten === 0 ? distance.mask : 0;
          while (waits) {
            const t = 31 - Math.clz32(waits);
            if (t === action.tile || owned[t] < 4) {
              id = ACTION_ID.ting + action.tile;
              break;
            }
            waits ^= 1 << t;
          }
        } else {
          const after = full.slice();
          after.splice(after.indexOf(action.tile), 1);
          if (isTing(after, player.melds)) id = ACTION_ID.ting + action.tile;
        }
      }
    } else {
      id = ACTION_ID[action.type];
    }
    if (space.legal_action_mask[id]) throw new Error('同一座位的动作编号冲突 ' + id);
    space.legal_action_mask[id] = 1;
    space.legalActionIds.push(id);
  }
  return space;
}

/** 对照当前座位的合法动作。吃牌手中两张的传入次序不影响选择。 */
export function sameAction(candidate: Action, input: Action): boolean {
  if (candidate.seat !== input.seat || candidate.type !== input.type) return false;
  if ('tile' in candidate) return 'tile' in input && candidate.tile === input.tile;
  if (candidate.type !== 'chi' || input.type !== 'chi') return true;
  const [a, b] = candidate.chiPair;
  const pair = input.chiPair;
  return pair?.length === 2 && ((a === pair[0] && b === pair[1]) || (a === pair[1] && b === pair[0]));
}

/** 将真人协议或规则专家给出的合法动作映射为训练标签。 */
export function encodeAction(space: ActionSpace, action: Action): number {
  const index = space.legalActions.findIndex(candidate => sameAction(candidate, action));
  if (index < 0) throw new Error('当前座位没有该合法动作');
  return space.legalActionIds[index];
}

/** 只解码本次观测允许的编号，恢复牌码、吃搭和响应座位。 */
export function decodeAction(space: ActionSpace, id: number): Action {
  if (!Number.isInteger(id) || id < 0 || id >= ACTION_COUNT || space.legal_action_mask[id] !== 1) {
    throw new RangeError('动作编号越界或已被掩码禁用');
  }
  const index = space.legalActionIds.indexOf(id);
  if (index < 0) throw new Error('动作编号与合法动作集不一致');
  return space.legalActions[index];
}
