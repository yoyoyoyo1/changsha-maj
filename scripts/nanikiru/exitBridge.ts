import { strict as assert } from 'node:assert';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import { LABEL6_WIDTH, labelGen6 } from '../../src/mahjong-core/ai/gen6Labels.ts';
import { ACTION_COUNT, ACTION_ID, RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import {
  auditState,
  computeDenoisedScoreDeltas,
  computePastQishouDenoised,
  expectedBirdMultiplier,
  nextRandom,
} from '../../src/mahjong-core/engine/state.ts';
import {
  CHANNELS_V6,
  CHANNELS_V7,
  PUBLIC_BYTES_V6,
  PUBLIC_BYTES_V7,
  packPublicV6,
  packPublicV7,
  unpackPublicV6,
  unpackPublicV7,
  type PlayerView,
} from '../../src/mahjong-core/features/encoder.ts';
import { loadOrBuildSuitTable } from '../../src/mahjong-core/inference/nodePolicy.ts';
import { FastHand } from '../../src/mahjong-core/lookup/fastHand.ts';
import type { SuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';

const ORACLE_CHANNELS = 19;
const OP_RESET = 1;
const OP_STEP = 2;
const OP_SHUTDOWN = 3;
const OP_CRN_START = 4;
const OP_CRN_STEP = 5;

type AgentRole = 0 | 1 | 2; // 0=active/student, 1=opponent_nn, 2=gen0(native)
type BirdOption = 0 | 2 | 4 | 6;

interface ResetConfig {
  numEnvs: number;
  seed: number;
  featureVersion?: 6 | 7;
  birdCount?: BirdOption;
  birdCounts?: BirdOption[];
  autoReset?: boolean;
  saveSnapshots?: boolean;
  maxSnapshots?: number;
  modes?: AgentRole[][];
  seeds?: number[];
  dealers?: number[];
  kamoModes?: boolean[];
}

interface SnapshotEntry {
  game: RuleAdapter;
  seat: number;
  roles: [AgentRole, AgentRole, AgentRole, AgentRole];
  pastQishou: number;
}

interface CrnJobSpec {
  snapId: number;
  actions: number[];
  wallShuffles: number;
  seed: number;
  maxSteps?: number;
  /** 'inherit'=保留原桌各座角色; 'self'=全4座用role 0; 'gen0'=非本座用gen0快进。 */
  rolloutMode?: 'inherit' | 'self' | 'gen0';
}

interface CrnStartRequest {
  featureVersion?: 6 | 7;
  jobs: CrnJobSpec[];
}

interface CrnBranchSlot {
  branchIdx: number;
  game: RuleAdapter;
  originSeat: number;
  snapPastQishou: number;
  roles: [AgentRole, AgentRole, AgentRole, AgentRole];
  steps: number;
  maxSteps: number;
  active: boolean;
  pendingSeat: number;
  pendingRole: 0 | 1;
  pendingView: PlayerView | null;
}

interface CrnLeaf {
  branchIdx: number;
  doneType: 1 | 2; // 1=terminal exact future denoised score, 2=non-terminal leaf for OracleFutureValueNet
  stepsTaken: number;
  scoreX1000: number;
  leafGame?: RuleAdapter;
  leafView?: PlayerView;
  originSeat: number;
}

interface EnvSlot {
  envId: number;
  game: RuleAdapter;
  seed: number;
  dealIndex: number;
  roles: [AgentRole, AgentRole, AgentRole, AgentRole];
  steps: number;
  active: boolean;
}

interface PendingQuery {
  envId: number;
  seat: number;
  role: 0 | 1;
  forced: 0 | 1;
  view: PlayerView;
  slot: EnvSlot;
}

interface FinishedRound {
  envId: number;
  seed: number;
  scoreDeltas: [number, number, number, number];
  trainDeltasX1000: [number, number, number, number];
  winMask: number;
  dahuMask: number;
  loserSeat: number;
  isDraw: number;
  steps: number;
}

const SCRATCH_COUNTS = new Uint8Array(27);
const SCRATCH_NUM = new Array<number>(27).fill(0);
const SCRATCH_ANGANG = new Uint8Array(27);
const SCRATCH_WALL = new Uint8Array(27);
const ENABLE_AUDIT = process.env.EXIT_AUDIT === '1';

/** 19 通道上帝视角编码（三家暗手/对子/刻子/暗杠 + 余墙 + 三家精确听口位图），仅训练期使用。 */
export function encodeOracle19(
  game: RuleAdapter,
  seat: number,
  out: Float32Array,
  offset: number,
  table: SuitTable,
): void {
  const state = game.peekOracleState();
  const base = offset * ORACLE_CHANNELS * 27;
  out.fill(0, base, base + ORACLE_CHANNELS * 27);

  for (let k = 1; k < 4; k++) {
    const p = state.seats[(seat + k) % 4];
    SCRATCH_COUNTS.fill(0);
    SCRATCH_ANGANG.fill(0);
    for (const t of p.hand) SCRATCH_COUNTS[t]++;
    if (p.drawnTile !== null) SCRATCH_COUNTS[p.drawnTile]++;
    for (const meld of p.melds) {
      if (meld.type === 'an_gang') SCRATCH_ANGANG[meld.tiles[0]] = 1;
    }
    const chBase = base + (k - 1) * 4 * 27;
    for (let t = 0; t < 27; t++) {
      const c = SCRATCH_COUNTS[t];
      out[chBase + t] = c * 0.25;
      out[chBase + 27 + t] = c >= 2 ? 1 : 0;
      out[chBase + 54 + t] = c >= 3 ? 1 : 0;
      out[chBase + 81 + t] = SCRATCH_ANGANG[t];
    }
    const handLen = p.hand.length + (p.drawnTile !== null ? 1 : 0);
    if (handLen % 3 === 1) {
      for (let t = 0; t < 27; t++) SCRATCH_NUM[t] = SCRATCH_COUNTS[t];
      const ev = new FastHand(table, p.melds).evaluate(SCRATCH_NUM);
      if (ev.shanten === 0) {
        const waitMask = (ev.mask & 0x7ffffff) >>> 0;
        const wBase = base + (15 + k) * 27;
        for (let t = 0; t < 27; t++) {
          if ((waitMask >>> t) & 1) out[wBase + t] = 1;
        }
      }
    }
  }

  SCRATCH_WALL.fill(0);
  for (const t of state.wall) SCRATCH_WALL[t]++;
  const wallBase = base + 12 * 27;
  for (let t = 0; t < 27; t++) {
    const w = SCRATCH_WALL[t];
    out[wallBase + t] = w >= 1 ? 1 : 0;
    out[wallBase + 27 + t] = w >= 2 ? 1 : 0;
    out[wallBase + 54 + t] = w >= 3 ? 1 : 0;
    out[wallBase + 81 + t] = w >= 4 ? 1 : 0;
  }
}

function shuffleWallCopy(wall: readonly number[], rng: { rng: number }): number[] {
  const arr = wall.slice();
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(nextRandom(rng) * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

class ExitBridgeSession {
  private readonly table: SuitTable;
  private envs: EnvSlot[] = [];
  private pending: PendingQuery[] = [];
  private snapshots: SnapshotEntry[] = [];
  private crnBranches: CrnBranchSlot[] = [];
  private activeCrn: CrnBranchSlot[] = [];
  private autoReset = false;
  private saveSnapshots = false;
  private maxSnapshots = 4096;
  private featureVersion: 6 | 7 = 7;
  private crnFeatureVersion: 6 | 7 = 7;
  private birdCounts: BirdOption[] = [2];
  private nextSeed = 20261230;
  private nextDealIndex = 0;
  private readonly rowScratchV6 = new Uint8Array(PUBLIC_BYTES_V6);
  private readonly rowScratchV7 = new Uint8Array(PUBLIC_BYTES_V7);

  constructor(table: SuitTable) {
    this.table = table;
  }

  private pickBirds(dealIndex: number): BirdOption {
    return this.birdCounts[dealIndex % this.birdCounts.length];
  }

  private encodeView(view: PlayerView, ver: 6 | 7, dstFeat: Float32Array, featOff: number, dstMask?: Float32Array, maskOff = 0): void {
    if (ver === 7) {
      packPublicV7(view, this.table, this.rowScratchV7);
      const u = unpackPublicV7(this.rowScratchV7);
      dstFeat.set(u.features, featOff);
      if (dstMask) dstMask.set(u.legal_action_mask, maskOff);
    } else {
      packPublicV6(view, this.table, this.rowScratchV6);
      const u = unpackPublicV6(this.rowScratchV6);
      dstFeat.set(u.features, featOff);
      if (dstMask) dstMask.set(u.legal_action_mask, maskOff);
    }
  }

  reset(cfg: ResetConfig): Buffer {
    assert.ok(Number.isInteger(cfg.numEnvs) && cfg.numEnvs >= 1 && cfg.numEnvs <= 1024, 'numEnvs 越界');
    this.autoReset = cfg.autoReset ?? false;
    this.saveSnapshots = cfg.saveSnapshots ?? false;
    this.maxSnapshots = Math.max(0, Math.min(32768, cfg.maxSnapshots ?? 4096));
    this.featureVersion = cfg.featureVersion === 6 ? 6 : 7;
    this.birdCounts = cfg.birdCounts?.length ? cfg.birdCounts : [cfg.birdCount ?? 2];
    this.nextSeed = cfg.seed >>> 0;
    this.nextDealIndex = 0;
    this.envs = [];
    this.pending = [];
    this.snapshots = [];
    this.crnBranches = [];
    this.activeCrn = [];

    for (let i = 0; i < cfg.numEnvs; i++) {
      const seed = cfg.seeds ? (cfg.seeds[i] >>> 0) : this.nextSeed++;
      const dealIndex = this.nextDealIndex++;
      const dealerSeat = cfg.dealers ? cfg.dealers[i] : dealIndex % 4;
      const kamoMode = cfg.kamoModes ? cfg.kamoModes[i] : dealIndex % 8 < 4;
      const rawRoles = cfg.modes?.[i];
      const roles: [AgentRole, AgentRole, AgentRole, AgentRole] = rawRoles
        ? [rawRoles[0], rawRoles[1], rawRoles[2], rawRoles[3]]
        : [0, 0, 0, 0];
      const game = new RuleAdapter(
        seed,
        { dealerSeat, kamoMode, birdCount: this.pickBirds(dealIndex) },
        this.table,
      );
      this.envs.push({ envId: i, game, seed, dealIndex, roles, steps: 0, active: true });
    }
    return this.advanceAll();
  }

  step(actions: Int32Array): Buffer {
    if (actions.length !== this.pending.length) {
      throw new Error(`动作数量不匹配: expected=${this.pending.length} got=${actions.length}`);
    }
    for (let i = 0; i < this.pending.length; i++) {
      const q = this.pending[i];
      const actionId = actions[i];
      if (actionId < 0 || actionId >= ACTION_COUNT || !q.view.legal_action_mask[actionId]) {
        throw new Error(`收到非法动作: env=${q.envId} seat=${q.seat} actionId=${actionId}`);
      }
      q.slot.game.step(decodeAction(q.view, actionId));
      q.slot.steps++;
    }
    this.pending = [];
    return this.advanceAll();
  }

  private advanceAll(): Buffer {
    const finished: FinishedRound[] = [];
    const queries: PendingQuery[] = [];
    let stepTotal = 0;

    for (const slot of this.envs) {
      if (!slot.active) continue;
      while (true) {
        if (slot.game.isTerminal()) {
          const end = slot.game.peekOracleState();
          if (ENABLE_AUDIT) auditState(end);
          const res = end.result!;
          const denoised = computeDenoisedScoreDeltas(end);
          let winMask = 0;
          let dahuMask = 0;
          for (const w of res.wins) {
            winMask |= 1 << w.winnerSeat;
            if (w.fanNames.some((f) => f !== '平胡')) dahuMask |= 1 << w.winnerSeat;
          }
          finished.push({
            envId: slot.envId,
            seed: slot.seed,
            scoreDeltas: res.scoreDeltas,
            trainDeltasX1000: [
              Math.round(denoised[0] * 1000),
              Math.round(denoised[1] * 1000),
              Math.round(denoised[2] * 1000),
              Math.round(denoised[3] * 1000),
            ],
            winMask,
            dahuMask,
            loserSeat: res.loserSeat ?? -1,
            isDraw: res.wins.length === 0 ? 1 : 0,
            steps: slot.steps,
          });

          if (!this.autoReset) {
            slot.active = false;
            break;
          }
          const seed = this.nextSeed++;
          const dealIndex = this.nextDealIndex++;
          slot.seed = seed;
          slot.dealIndex = dealIndex;
          slot.steps = 0;
          slot.game.reset(seed, {
            dealerSeat: dealIndex % 4,
            kamoMode: dealIndex % 8 < 4,
            birdCount: this.pickBirds(dealIndex),
          });
          continue;
        }

        const seat = slot.game.getDecisionSeat();
        const role = slot.roles[seat];
        const view = slot.game.getPublicState(seat);
        stepTotal++;
        if (role === 2) {
          const style = (slot.seed + seat) % 5;
          const id = chooseGen0(view, this.table, style);
          slot.game.step(decodeAction(view, id));
          slot.steps++;
          continue;
        }

        queries.push({
          envId: slot.envId,
          seat,
          role,
          forced: view.legalActions.length === 1 ? 1 : 0,
          view,
          slot,
        });
        break;
      }
    }

    this.pending = queries;
    return this.packResponse(queries, finished, stepTotal);
  }

  private packResponse(queries: PendingQuery[], finished: FinishedRound[], stepTotal: number): Buffer {
    const M = queries.length;
    const F = finished.length;
    const ch = this.featureVersion === 7 ? CHANNELS_V7 : CHANNELS_V6;
    const emitLabels = process.env.MAJ_GEN6_LABELS === '1';
    const headerBytes = 16;
    const finishedBytes = F * 64;
    const metaBytes = M * 16;
    const featBytes = M * ch * 27 * 4;
    const maskBytes = M * ACTION_COUNT * 4;
    const oracleBytes = M * ORACLE_CHANNELS * 27 * 4;
    const labelBytes = emitLabels ? M * LABEL6_WIDTH * 4 : 0;
    const total = headerBytes + finishedBytes + metaBytes + featBytes + maskBytes + oracleBytes + labelBytes;
    const buf = Buffer.allocUnsafe(total);

    buf.writeUInt32LE(M, 0);
    buf.writeUInt32LE(F, 4);
    buf.writeUInt32LE(stepTotal >>> 0, 8);
    buf.writeUInt32LE(ch, 12);

    let off = headerBytes;
    for (const r of finished) {
      buf.writeInt32LE(r.envId, off);
      buf.writeUInt32LE(r.seed >>> 0, off + 4);
      buf.writeInt32LE(r.scoreDeltas[0], off + 8);
      buf.writeInt32LE(r.scoreDeltas[1], off + 12);
      buf.writeInt32LE(r.scoreDeltas[2], off + 16);
      buf.writeInt32LE(r.scoreDeltas[3], off + 20);
      buf.writeInt32LE(r.winMask, off + 24);
      buf.writeInt32LE(r.dahuMask, off + 28);
      buf.writeInt32LE(r.loserSeat, off + 32);
      buf.writeInt32LE(r.isDraw, off + 36);
      buf.writeInt32LE(r.steps, off + 40);
      buf.writeInt32LE(r.trainDeltasX1000[0], off + 44);
      buf.writeInt32LE(r.trainDeltasX1000[1], off + 48);
      buf.writeInt32LE(r.trainDeltasX1000[2], off + 52);
      buf.writeInt32LE(r.trainDeltasX1000[3], off + 56);
      buf.writeInt32LE(0, off + 60);
      off += 64;
    }

    for (const q of queries) {
      buf.writeInt32LE(q.envId, off);
      buf.writeInt32LE(q.seat, off + 4);
      buf.writeInt32LE(q.role, off + 8);
      buf.writeInt32LE(q.forced, off + 12);
      off += 16;
    }

    const features = new Float32Array(buf.buffer, buf.byteOffset + off, M * ch * 27);
    off += featBytes;
    const masks = new Float32Array(buf.buffer, buf.byteOffset + off, M * ACTION_COUNT);
    off += maskBytes;
    const oracle = new Float32Array(buf.buffer, buf.byteOffset + off, M * ORACLE_CHANNELS * 27);
    off += oracleBytes;

    for (let i = 0; i < M; i++) {
      const q = queries[i];
      this.encodeView(q.view, this.featureVersion, features, i * ch * 27, masks, i * ACTION_COUNT);
      encodeOracle19(q.slot.game, q.seat, oracle, i, this.table);

      if (emitLabels) {
        let snapId = -1;
        if (
          this.saveSnapshots &&
          q.role === 0 &&
          q.forced === 0 &&
          !q.view.legal_action_mask[ACTION_ID.hu] &&
          (q.view.turnPhase === 'discard' || q.view.turnPhase === 'react' || q.view.turnPhase === 'haidi') &&
          this.snapshots.length < this.maxSnapshots
        ) {
          snapId = this.snapshots.length;
          const pastQ = computePastQishouDenoised(q.slot.game.peekOracleState())[q.seat];
          this.snapshots.push({
            game: q.slot.game.clone(),
            seat: q.seat,
            roles: [...q.slot.roles] as [AgentRole, AgentRole, AgentRole, AgentRole],
            pastQishou: pastQ,
          });
        }
        const lbl = new Float32Array(buf.buffer, buf.byteOffset + off + i * LABEL6_WIDTH * 4, LABEL6_WIDTH);
        labelGen6(lbl, q.slot.game, q.view, this.table, expectedBirdMultiplier, snapId, snapId >= 0);
      }
    }

    return buf;
  }

  /**
   * 启动一批同随机数 (CRN) 反事实分支推演：
   * - 每个 job 对同一快照生成 wallShuffles 份确定性剩余牌墙洗牌；
   * - 该快照下所有候选动作共享完全相同的这组牌墙洗牌和三家真实暗手，彻底消除动作间发牌/摸牌方差；
   * - 终局分严格扣除快照时刻已结算的起手胡去噪分，只回报纯未来期望净分；
   * - 活跃推演步完全不计算 gen6Labels 与 oracle，最大化吞吐。
   */
  crnStart(req: CrnStartRequest): Buffer {
    this.crnBranches = [];
    this.activeCrn = [];
    this.crnFeatureVersion = req.featureVersion === 6 ? 6 : 7;
    const leaves: CrnLeaf[] = [];
    let branchIdx = 0;

    for (const job of req.jobs) {
      const snap = this.snapshots[job.snapId];
      assert.ok(snap, `无效快照 ID: ${job.snapId}`);
      const baseState = snap.game.peekOracleState();
      const originView = snap.game.getPublicState(snap.seat);
      const mShuffles = Math.max(1, Math.min(32, job.wallShuffles));
      const maxSteps = Math.max(4, Math.min(80, job.maxSteps ?? 36));
      const rng = { rng: (job.seed >>> 0) || 1 };

      // 先生成 M 份共享牌墙置换与随机流（CRN：同快照全部候选动作共享！）
      const walls: number[][] = [];
      const rngSeeds: number[] = [];
      for (let m = 0; m < mShuffles; m++) {
        walls.push(shuffleWallCopy(baseState.wall, rng));
        rngSeeds.push(((nextRandom(rng) * 0xffffffff) >>> 0) || (m + 17));
      }

      const rolloutRoles: [AgentRole, AgentRole, AgentRole, AgentRole] =
        job.rolloutMode === 'self'
          ? [0, 0, 0, 0]
          : job.rolloutMode === 'gen0'
            ? ([0, 1, 2, 3].map((s) => (s === snap.seat ? 0 : 2)) as [AgentRole, AgentRole, AgentRole, AgentRole])
            : ([...snap.roles] as [AgentRole, AgentRole, AgentRole, AgentRole]);

      for (const actionId of job.actions) {
        assert.ok(
          actionId >= 0 && actionId < ACTION_COUNT && originView.legal_action_mask[actionId],
          `CRN 候选动作非法: snap=${job.snapId} action=${actionId}`,
        );
        const decoded = decodeAction(originView, actionId);
        for (let m = 0; m < mShuffles; m++) {
          const cloned = snap.game.getOracleState();
          cloned.wall = walls[m].slice();
          cloned.rng = rngSeeds[m];
          const sim = new RuleAdapter(cloned, {}, this.table);
          sim.step(decoded);

          const slot: CrnBranchSlot = {
            branchIdx: branchIdx++,
            game: sim,
            originSeat: snap.seat,
            snapPastQishou: snap.pastQishou,
            roles: rolloutRoles,
            steps: 1,
            maxSteps,
            active: true,
            pendingSeat: -1,
            pendingRole: 0,
            pendingView: null,
          };
          this.crnBranches.push(slot);
          this.advanceCrnSlot(slot, leaves);
        }
      }
    }

    return this.packCrnResponse(leaves);
  }

  crnStep(actions: Int32Array): Buffer {
    if (actions.length !== this.activeCrn.length) {
      throw new Error(`CRN 分支动作数不匹配: expected=${this.activeCrn.length} got=${actions.length}`);
    }
    const leaves: CrnLeaf[] = [];
    const prev = this.activeCrn;
    this.activeCrn = [];
    for (let i = 0; i < prev.length; i++) {
      const slot = prev[i];
      const actId = actions[i];
      const view = slot.pendingView!;
      if (actId < 0 || actId >= ACTION_COUNT || !view.legal_action_mask[actId]) {
        throw new Error(`CRN 分支收到非法动作: branch=${slot.branchIdx} seat=${slot.pendingSeat} act=${actId}`);
      }
      slot.game.step(decodeAction(view, actId));
      slot.steps++;
      slot.pendingView = null;
      this.advanceCrnSlot(slot, leaves);
    }
    return this.packCrnResponse(leaves);
  }

  private advanceCrnSlot(slot: CrnBranchSlot, leaves: CrnLeaf[]): void {
    while (slot.active) {
      if (slot.game.isTerminal()) {
        const end = slot.game.peekOracleState();
        if (ENABLE_AUDIT) auditState(end);
        const denoised = computeDenoisedScoreDeltas(end)[slot.originSeat];
        const futureNet = denoised - slot.snapPastQishou;
        slot.active = false;
        leaves.push({
          branchIdx: slot.branchIdx,
          doneType: 1,
          stepsTaken: slot.steps,
          scoreX1000: Math.round(futureNet * 1000),
          originSeat: slot.originSeat,
        });
        return;
      }

      const seat = slot.game.getDecisionSeat();
      // 达到推演步数上限且回到本座（或超时）时截断交由 OracleFutureValueNet 估值
      if (slot.steps >= slot.maxSteps && seat === slot.originSeat) {
        const leafView = slot.game.getPublicState(slot.originSeat);
        if (leafView.legalActions.length > 0) {
          const leafPastQ = computePastQishouDenoised(slot.game.peekOracleState())[slot.originSeat];
          slot.active = false;
          leaves.push({
            branchIdx: slot.branchIdx,
            doneType: 2,
            stepsTaken: slot.steps,
            scoreX1000: Math.round((leafPastQ - slot.snapPastQishou) * 1000),
            leafGame: slot.game,
            leafView,
            originSeat: slot.originSeat,
          });
          return;
        }
      }

      const view = slot.game.getPublicState(seat);
      // 强制唯一动作、能胡必胡（167）、或 gen0 座位直接内核零 IPC 快进
      if (view.legalActions.length === 1) {
        slot.game.step(decodeAction(view, view.legalActionIds[0]));
        slot.steps++;
        continue;
      }
      if (view.legal_action_mask[ACTION_ID.hu] > 0.5) {
        slot.game.step(decodeAction(view, ACTION_ID.hu));
        slot.steps++;
        continue;
      }
      const role = slot.roles[seat];
      if (role === 2 || (slot.steps >= slot.maxSteps + 12)) {
        const id = chooseGen0(view, this.table, (slot.branchIdx + seat) % 5);
        slot.game.step(decodeAction(view, id));
        slot.steps++;
        continue;
      }

      slot.pendingSeat = seat;
      slot.pendingRole = role;
      slot.pendingView = view;
      this.activeCrn.push(slot);
      return;
    }
  }

  private packCrnResponse(leaves: CrnLeaf[]): Buffer {
    const M = this.activeCrn.length;
    const L = leaves.length;
    const oracleLeaves = leaves.filter((lf) => lf.doneType === 2);
    const C = oracleLeaves.length;
    const ch = this.crnFeatureVersion === 7 ? CHANNELS_V7 : CHANNELS_V6;
    const headerBytes = 16;
    const activeMetaBytes = M * 12; // (branchIdx, seat, role)
    const activeFeatBytes = M * ch * 27 * 4;
    const activeMaskBytes = M * ACTION_COUNT * 4;
    const leafMetaBytes = L * 16;   // (branchIdx, doneType, stepsTaken, scoreX1000)
    const leafFeatBytes = C * ch * 27 * 4;
    const leafOracleBytes = C * ORACLE_CHANNELS * 27 * 4;
    const total =
      headerBytes + activeMetaBytes + activeFeatBytes + activeMaskBytes +
      leafMetaBytes + leafFeatBytes + leafOracleBytes;
    const buf = Buffer.allocUnsafe(total);

    buf.writeUInt32LE(M, 0);
    buf.writeUInt32LE(L, 4);
    buf.writeUInt32LE(C, 8);
    buf.writeUInt32LE(ch, 12);

    let off = headerBytes;
    for (const s of this.activeCrn) {
      buf.writeInt32LE(s.branchIdx, off);
      buf.writeInt32LE(s.pendingSeat, off + 4);
      buf.writeInt32LE(s.pendingRole, off + 8);
      off += 12;
    }

    const activeFeats = new Float32Array(buf.buffer, buf.byteOffset + off, M * ch * 27);
    off += activeFeatBytes;
    const activeMasks = new Float32Array(buf.buffer, buf.byteOffset + off, M * ACTION_COUNT);
    off += activeMaskBytes;

    for (let i = 0; i < M; i++) {
      this.encodeView(this.activeCrn[i].pendingView!, this.crnFeatureVersion, activeFeats, i * ch * 27, activeMasks, i * ACTION_COUNT);
    }

    for (const lf of leaves) {
      buf.writeInt32LE(lf.branchIdx, off);
      buf.writeInt32LE(lf.doneType, off + 4);
      buf.writeInt32LE(lf.stepsTaken, off + 8);
      buf.writeInt32LE(lf.scoreX1000, off + 12);
      off += 16;
    }

    const leafFeats = new Float32Array(buf.buffer, buf.byteOffset + off, C * ch * 27);
    off += leafFeatBytes;
    const leafOracles = new Float32Array(buf.buffer, buf.byteOffset + off, C * ORACLE_CHANNELS * 27);

    for (let i = 0; i < C; i++) {
      const lf = oracleLeaves[i];
      this.encodeView(lf.leafView!, this.crnFeatureVersion, leafFeats, i * ch * 27);
      encodeOracle19(lf.leafGame!, lf.originSeat, leafOracles, i, this.table);
    }

    return buf;
  }
}

function writeFrame(payload: Buffer): void {
  const lenBuf = Buffer.allocUnsafe(4);
  lenBuf.writeUInt32LE(payload.length, 0);
  process.stdout.write(lenBuf);
  process.stdout.write(payload);
}

async function runStdioLoop() {
  const tablePath = process.argv.find((a) => a.startsWith('--table='))?.slice(8);
  const table = loadOrBuildSuitTable(tablePath);
  const session = new ExitBridgeSession(table);

  let pendingBuf = Buffer.alloc(0);
  for await (const chunk of process.stdin) {
    const incoming = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    pendingBuf = pendingBuf.length ? Buffer.concat([pendingBuf, incoming]) : incoming;

    while (pendingBuf.length >= 4) {
      const frameLen = pendingBuf.readUInt32LE(0);
      if (pendingBuf.length < 4 + frameLen) break;
      const frame = pendingBuf.subarray(4, 4 + frameLen);
      pendingBuf = pendingBuf.subarray(4 + frameLen);

      const opcode = frame[0];
      const body = frame.subarray(1);
      if (opcode === OP_SHUTDOWN) {
        process.exit(0);
      } else if (opcode === OP_RESET) {
        const cfg = JSON.parse(body.toString('utf8')) as ResetConfig;
        writeFrame(session.reset(cfg));
      } else if (opcode === OP_STEP) {
        const actions = new Int32Array(body.byteLength / 4);
        for (let i = 0; i < actions.length; i++) actions[i] = body.readInt32LE(i * 4);
        writeFrame(session.step(actions));
      } else if (opcode === OP_CRN_START) {
        const req = JSON.parse(body.toString('utf8')) as CrnStartRequest;
        writeFrame(session.crnStart(req));
      } else if (opcode === OP_CRN_STEP) {
        const actions = new Int32Array(body.byteLength / 4);
        for (let i = 0; i < actions.length; i++) actions[i] = body.readInt32LE(i * 4);
        writeFrame(session.crnStep(actions));
      } else {
        throw new Error(`未知 opcode: ${opcode}`);
      }
    }
  }
}

const isEntrypoint =
  Boolean(process.argv[1]) &&
  import.meta.url.endsWith(process.argv[1].replace(/\\/g, '/').split('/').pop()!);

if (isEntrypoint) {
  runStdioLoop().catch((err) => {
    console.error('[exitBridge] fatal:', err);
    process.exit(1);
  });
}
