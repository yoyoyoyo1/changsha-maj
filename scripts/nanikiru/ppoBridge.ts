import { strict as assert } from 'node:assert';
import { LABEL_WIDTH, labelGen41 } from '../../src/mahjong-core/ai/gen41Labels.ts';
import { LABEL5_WIDTH, labelGen5 } from '../../src/mahjong-core/ai/gen5Labels.ts';
import { chooseGen0 } from '../../src/mahjong-core/ai/gen0.ts';
import { determinizeFromView } from '../../src/mahjong-core/ai/monteCarlo.ts';
import { ACTION_COUNT, RuleAdapter, decodeAction } from '../../src/mahjong-core/engine/RuleAdapter.ts';
import { auditState, type OracleState } from '../../src/mahjong-core/engine/state.ts';
import {
  CHANNELS, CHANNELS_V2, CHANNELS_V3, CHANNELS_V4, CHANNELS_V5,
  ORACLE_BYTES, ORACLE_BYTES_V4,
  PUBLIC_BYTES, PUBLIC_BYTES_V2, PUBLIC_BYTES_V3, PUBLIC_BYTES_V4, PUBLIC_BYTES_V5,
  SEQ_DIM_V5, SEQ_LEN_V5,
  encodeEventSequenceV5,
  packOracleRow, packPublic, packPublicV2, packPublicV3, packPublicV4, packPublicV5,
  unpackPublic, unpackPublicV2, unpackPublicV3, unpackPublicV4, unpackPublicV5,
  type PlayerView,
} from '../../src/mahjong-core/features/encoder.ts';
import { loadOrBuildSuitTable } from '../../src/mahjong-core/inference/nodePolicy.ts';
import { FastHand } from '../../src/mahjong-core/lookup/fastHand.ts';
import type { SuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';
import { scoreQishouDice, tileRank } from '../../src/shared/mahjongRules.ts';

const ORACLE_CHANNELS = 16;
const ORACLE_CHANNELS_V4 = 19;
const OP_RESET = 1;
const OP_STEP = 2;
const OP_SHUTDOWN = 3;
const OP_BRANCH_START = 4;
const OP_BRANCH_STEP = 5;

type AgentRole = 0 | 1 | 2; // 0=learner, 1=opponent_nn, 2=gen0(native)
type BirdOption = 0 | 2 | 4 | 6;

interface ResetConfig {
  numEnvs: number;
  seed: number;
  featureVersion?: 1 | 2 | 3 | 4 | 5;
  birdCount?: BirdOption;
  birdCounts?: BirdOption[];
  autoReset?: boolean;
  includeRaw?: boolean;
  modes?: AgentRole[][];
  seeds?: number[];
  dealers?: number[];
  kamoModes?: boolean[];
}

interface SnapshotEntry {
  game: RuleAdapter;
  seat: number;
}

interface BranchStartRequest {
  branches: Array<{
    snapId: number;
    actionId: number;
    maxSteps?: number;
    /** 可选：提供非负种子时改用无透视 determinizeFromView 构造公开假设世界（供 Gen 5.1 在线搜索标定）。 */
    determinizeSeed?: number;
    /** 可选：'gen0' 表示对手在 Node 内快进模拟，'nn' 表示由 Python 端神经网策略推演。 */
    oppMode?: 'nn' | 'gen0';
  }>;
  /** 可选：按 snapId 映射的公开读牌后验 hand_estimate[81]，供 determinizeFromView 信念引导采样（零透视）。 */
  handEstimates?: Record<string, number[]>;
}

interface BranchSlot {
  branchIdx: number;
  game: RuleAdapter;
  originSeat: number;
  steps: number;
  oppSteps: number;
  maxSteps: number;
  oppMode: 'nn' | 'gen0';
  active: boolean;
  pendingSeat: number;
  pendingView: PlayerView | null;
}

interface BranchLeaf {
  branchIdx: number;
  doneType: 1 | 2; // 1=terminal exact denoised score, 2=non-terminal leaf for OracleCritic
  stepsTaken: number;
  termScoreX1000: number;
  leafGame?: RuleAdapter;
  leafView?: PlayerView;
  originSeat: number;
}

interface EnvSlot {
  envId: number;
  game: RuleAdapter;
  seed: number;
  dealIndex: number;
  roles: AgentRole[];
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

/** 精确计算从 N 张余墙（含 H 张命中牌）中无放回抓 k 张鸟时的期望倍率 E[2^hits]。 */
export function expectedBirdMultiplier(n: number, h: number, k: number): number {
  if (k <= 0 || n <= 0) return 1;
  const draws = Math.min(k, n);
  let dist = [1];
  for (let step = 0; step < draws; step++) {
    const next = new Array<number>(dist.length + 1).fill(0);
    const remN = n - step;
    for (let hits = 0; hits < dist.length; hits++) {
      const p = dist[hits];
      if (!p) continue;
      const remH = h - hits;
      const hitProb = remH > 0 ? remH / remN : 0;
      next[hits] += p * (1 - hitProb);
      next[hits + 1] += p * hitProb;
    }
    dist = next;
  }
  let expected = 0;
  for (let hits = 0; hits < dist.length; hits++) expected += dist[hits] * (1 << hits);
  return expected;
}

/** 起手胡/中途四喜 36 种双骰组合的精确解析期望（按相对庄家的偏移 0..3，严格零和无偏）。 */
const EXPECTED_QISHOU_BY_OFFSET: readonly [number, number, number, number] = (() => {
  const sums = [0, 0, 0, 0];
  for (let d1 = 1; d1 <= 6; d1++) {
    for (let d2 = 1; d2 <= 6; d2++) {
      const { deltas } = scoreQishouDice(0, [d1, d2], 1);
      for (let i = 0; i < 4; i++) sums[i] += deltas[i];
    }
  }
  return [sums[0] / 36, sums[1] / 36, sums[2] / 36, sums[3] / 36];
})();

/**
 * Rao-Blackwell 期望抓鸟 + 骰子去噪净分（严格无偏且保持零和）：
 * - 起手胡 / 中途四喜即时奖将随机骰子替换为 36 组合精确解析期望；
 * - 海底胡鸟牌已确定，沿用实际分；
 * - 普通胡牌将随机抓鸟倍率替换为余墙超几何期望倍率。
 */
export function computeDenoisedScoreDeltas(end: OracleState): [number, number, number, number] {
  const res = end.result!;
  const out: [number, number, number, number] = [0, 0, 0, 0];
  for (const rec of end.qishouRecords) {
    const units = Math.max(1, rec.types.length);
    for (let s = 0; s < 4; s++) {
      out[s] += units * EXPECTED_QISHOU_BY_OFFSET[(s - rec.seat + 4) % 4];
    }
  }
  if (res.wins.length === 0 || end.seaTile !== undefined) {
    for (let s = 0; s < 4; s++) out[s] += res.winScoreDeltas[s];
    return out;
  }
  const wall = end.wall;
  const birdCount = end.settings.birdCount;
  for (const w of res.wins) {
    for (let seat = 0; seat < 4; seat++) {
      if (seat === w.winnerSeat || (res.loserSeat !== null && res.loserSeat !== seat)) continue;
      let hitTiles = 0;
      for (const tile of wall) {
        const target = (w.winnerSeat + tileRank(tile) - 1) % 4;
        if (target === w.winnerSeat || target === seat) hitTiles++;
      }
      const mult = expectedBirdMultiplier(wall.length, hitTiles, birdCount);
      const loss = w.basePoints * mult;
      out[seat] -= loss;
      out[w.winnerSeat] += loss;
    }
  }
  return out;
}

const ORACLE_SCRATCH_COUNTS = new Uint8Array(27);
const ORACLE_SCRATCH_NUM = new Array<number>(27).fill(0);
const ORACLE_SCRATCH_ANGANG = new Uint8Array(27);
const ORACLE_SCRATCH_WALL = new Uint8Array(27);
const ENABLE_AUDIT = process.env.PPO_AUDIT === '1';

/** 与 training/colab/dataset.py:unpack_oracle 逐位一致的 16/19 通道 Oracle 编码（零拷贝，仅训练期 Critic/辅助头使用）。 */
export function encodeOracleFeatures(
  game: RuleAdapter,
  seat: number,
  out: Float32Array,
  offset: number,
  table?: SuitTable,
  includeWaits = false,
): void {
  const state = game.peekOracleState();
  const oracleCh = includeWaits ? ORACLE_CHANNELS_V4 : ORACLE_CHANNELS;
  const base = offset * oracleCh * 27;
  out.fill(0, base, base + oracleCh * 27);

  for (let k = 1; k < 4; k++) {
    const p = state.seats[(seat + k) % 4];
    ORACLE_SCRATCH_COUNTS.fill(0);
    ORACLE_SCRATCH_ANGANG.fill(0);
    for (const t of p.hand) ORACLE_SCRATCH_COUNTS[t]++;
    if (p.drawnTile !== null) ORACLE_SCRATCH_COUNTS[p.drawnTile]++;
    for (const meld of p.melds) {
      if (meld.type === 'an_gang') ORACLE_SCRATCH_ANGANG[meld.tiles[0]] = 1;
    }
    const chBase = base + (k - 1) * 4 * 27;
    for (let t = 0; t < 27; t++) {
      const c = ORACLE_SCRATCH_COUNTS[t];
      out[chBase + t] = c * 0.25;
      out[chBase + 27 + t] = c >= 2 ? 1 : 0;
      out[chBase + 54 + t] = c >= 3 ? 1 : 0;
      out[chBase + 81 + t] = ORACLE_SCRATCH_ANGANG[t];
    }
    if (includeWaits && table) {
      const handLen = p.hand.length + (p.drawnTile !== null ? 1 : 0);
      if (handLen % 3 === 1) {
        for (let t = 0; t < 27; t++) ORACLE_SCRATCH_NUM[t] = ORACLE_SCRATCH_COUNTS[t];
        const ev = new FastHand(table, p.melds).evaluate(ORACLE_SCRATCH_NUM);
        if (ev.shanten === 0) {
          const waitMask = (ev.mask & 0x7ffffff) >>> 0;
          const wBase = base + (15 + k) * 27;
          for (let t = 0; t < 27; t++) {
            if ((waitMask >>> t) & 1) out[wBase + t] = 1;
          }
        }
      }
    }
  }

  ORACLE_SCRATCH_WALL.fill(0);
  for (const t of state.wall) ORACLE_SCRATCH_WALL[t]++;
  const wallBase = base + 12 * 27;
  for (let t = 0; t < 27; t++) {
    const w = ORACLE_SCRATCH_WALL[t];
    out[wallBase + t] = w >= 1 ? 1 : 0;
    out[wallBase + 27 + t] = w >= 2 ? 1 : 0;
    out[wallBase + 54 + t] = w >= 3 ? 1 : 0;
    out[wallBase + 81 + t] = w >= 4 ? 1 : 0;
  }
}

class BridgeSession {
  private readonly table: SuitTable;
  private envs: EnvSlot[] = [];
  private pending: PendingQuery[] = [];
  private snapshots: SnapshotEntry[] = [];
  private branches: BranchSlot[] = [];
  private activeBranches: BranchSlot[] = [];
  private autoReset = true;
  private includeRaw = false;
  private featureVersion: 1 | 2 | 3 | 4 | 5 = 1;
  private birdCounts: BirdOption[] = [4];
  private nextSeed = 20261223;
  private nextDealIndex = 0;
  private readonly rowScratchV1 = new Uint8Array(PUBLIC_BYTES);
  private readonly rowScratchV2 = new Uint8Array(PUBLIC_BYTES_V2);
  private readonly rowScratchV3 = new Uint8Array(PUBLIC_BYTES_V3);
  private readonly rowScratchV4 = new Uint8Array(PUBLIC_BYTES_V4);
  private readonly rowScratchV5 = new Uint8Array(PUBLIC_BYTES_V5);

  constructor(table: SuitTable) {
    this.table = table;
  }

  private pickBirds(dealIndex: number): BirdOption {
    return this.birdCounts[dealIndex % this.birdCounts.length];
  }

  reset(cfg: ResetConfig): Buffer {
    assert.ok(Number.isInteger(cfg.numEnvs) && cfg.numEnvs >= 1 && cfg.numEnvs <= 1024, 'numEnvs 越界');
    this.autoReset = cfg.autoReset ?? true;
    this.includeRaw = cfg.includeRaw ?? false;
    this.featureVersion =
      cfg.featureVersion === 5 ? 5 :
      cfg.featureVersion === 4 ? 4 :
      cfg.featureVersion === 3 ? 3 :
      cfg.featureVersion === 2 ? 2 : 1;
    this.birdCounts = cfg.birdCounts?.length ? cfg.birdCounts : [cfg.birdCount ?? 4];
    this.nextSeed = cfg.seed >>> 0;
    this.nextDealIndex = 0;
    this.envs = [];
    this.pending = [];
    this.snapshots = [];
    this.branches = [];
    this.activeBranches = [];

    for (let i = 0; i < cfg.numEnvs; i++) {
      const seed = cfg.seeds ? (cfg.seeds[i] >>> 0) : this.nextSeed++;
      const dealIndex = this.nextDealIndex++;
      const dealerSeat = cfg.dealers ? cfg.dealers[i] : dealIndex % 4;
      const kamoMode = cfg.kamoModes ? cfg.kamoModes[i] : dealIndex % 8 < 4;
      const roles: AgentRole[] = cfg.modes?.[i] ? [...cfg.modes[i]] : [0, 0, 0, 0];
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
    const isV5 = this.featureVersion === 5;
    const isV4 = this.featureVersion === 4;
    const hasV4Oracle = isV4 || isV5;
    const ch =
      isV5 ? CHANNELS_V5 :
      isV4 ? CHANNELS_V4 :
      this.featureVersion === 3 ? CHANNELS_V3 :
      this.featureVersion === 2 ? CHANNELS_V2 : CHANNELS;
    const oracleCh = hasV4Oracle ? ORACLE_CHANNELS_V4 : ORACLE_CHANNELS;
    const headerBytes = 16;
    const finishedBytes = F * 64; // 16 int32 per finished round
    const metaBytes = M * 16;
    const featBytes = M * ch * 27 * 4;
    const eventsBytes = isV5 ? M * SEQ_LEN_V5 * SEQ_DIM_V5 * 4 : 0;
    const maskBytes = M * ACTION_COUNT * 4;
    const oracleBytes = M * oracleCh * 27 * 4;
    const rawRowWidth = isV5 ? PUBLIC_BYTES_V5 : isV4 ? PUBLIC_BYTES_V4 : this.featureVersion === 3 ? PUBLIC_BYTES_V3 : this.featureVersion === 2 ? PUBLIC_BYTES_V2 : PUBLIC_BYTES;
    const rawOracleWidth = hasV4Oracle ? ORACLE_BYTES_V4 : ORACLE_BYTES;
    const rawBytes = this.includeRaw ? M * (rawRowWidth + rawOracleWidth) : 0;
    // 仅供训练子进程启用，旧协议和评测进程不追加任何数据。
    const labels41 = isV4 && process.env.MAJ_GEN41_LABELS === '1';
    const labels5 = isV5 && process.env.MAJ_GEN5_LABELS === '1';
    const extra = labels5 ? M * LABEL5_WIDTH * 4 : labels41 ? M * LABEL_WIDTH * 4 : 0;
    const total = headerBytes + finishedBytes + metaBytes + featBytes + eventsBytes + maskBytes + oracleBytes + rawBytes + extra;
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
    const events = isV5 ? new Float32Array(buf.buffer, buf.byteOffset + off, M * SEQ_LEN_V5 * SEQ_DIM_V5) : null;
    off += eventsBytes;
    const masks = new Float32Array(buf.buffer, buf.byteOffset + off, M * ACTION_COUNT);
    off += maskBytes;
    const oracle = new Float32Array(buf.buffer, buf.byteOffset + off, M * oracleCh * 27);
    off += oracleBytes;
    const rawRows = this.includeRaw ? buf.subarray(off, off + M * rawRowWidth) : null;
    const rawOracles = this.includeRaw ? buf.subarray(off + M * rawRowWidth, off + rawBytes) : null;
    const maxSnaps = Number(process.env.MAJ_GEN5_MAX_SNAPS ?? 4096);

    for (let i = 0; i < M; i++) {
      const q = queries[i];
      let rowRef: Uint8Array;
      if (isV5) {
        packPublicV5(q.view, this.table, this.rowScratchV5);
        const unpacked = unpackPublicV5(this.rowScratchV5);
        features.set(unpacked.features, i * ch * 27);
        masks.set(unpacked.legal_action_mask, i * ACTION_COUNT);
        encodeEventSequenceV5(q.view, events!, i);
        rowRef = this.rowScratchV5;
      } else if (isV4) {
        packPublicV4(q.view, this.table, this.rowScratchV4);
        const unpacked = unpackPublicV4(this.rowScratchV4);
        features.set(unpacked.features, i * ch * 27);
        masks.set(unpacked.legal_action_mask, i * ACTION_COUNT);
        rowRef = this.rowScratchV4;
      } else if (this.featureVersion === 3) {
        packPublicV3(q.view, this.table, this.rowScratchV3);
        const unpacked = unpackPublicV3(this.rowScratchV3);
        features.set(unpacked.features, i * ch * 27);
        masks.set(unpacked.legal_action_mask, i * ACTION_COUNT);
        rowRef = this.rowScratchV3;
      } else if (this.featureVersion === 2) {
        packPublicV2(q.view, this.table, this.rowScratchV2);
        const unpacked = unpackPublicV2(this.rowScratchV2);
        features.set(unpacked.features, i * ch * 27);
        masks.set(unpacked.legal_action_mask, i * ACTION_COUNT);
        rowRef = this.rowScratchV2;
      } else {
        packPublic(q.view, this.table, this.rowScratchV1);
        const unpacked = unpackPublic(this.rowScratchV1);
        features.set(unpacked.features, i * ch * 27);
        masks.set(unpacked.legal_action_mask, i * ACTION_COUNT);
        rowRef = this.rowScratchV1;
      }
      encodeOracleFeatures(q.slot.game, q.seat, oracle, i, this.table, hasV4Oracle);
      if (labels5) {
        let snapId = -1;
        if (
          q.role === 0 &&
          q.forced === 0 &&
          !q.view.legal_action_mask[167] &&
          (q.view.turnPhase === 'discard' || q.view.turnPhase === 'react') &&
          this.snapshots.length < maxSnaps
        ) {
          snapId = this.snapshots.length;
          this.snapshots.push({ game: q.slot.game.clone(), seat: q.seat });
        }
        const row = new Float32Array(buf.buffer, buf.byteOffset + total - extra + i * LABEL5_WIDTH * 4, LABEL5_WIDTH);
        labelGen5(row, q.slot.game, q.view, this.table, expectedBirdMultiplier, snapId);
      } else if (labels41) {
        const row = new Float32Array(buf.buffer, buf.byteOffset + total - extra + i * LABEL_WIDTH * 4, LABEL_WIDTH);
        labelGen41(row, q.slot.game, q.view, this.table, q.slot.seed, q.slot.steps,
          Number(process.env.MAJ_GEN41_STRIDE ?? 192), Number(process.env.MAJ_GEN41_WORLDS ?? 6),
          computeDenoisedScoreDeltas);
      }
      if (rawRows && rawOracles) {
        const dstRow = rawRows.subarray(i * rawRowWidth, (i + 1) * rawRowWidth);
        dstRow.set(rowRef);
        dstRow[0] = q.slot.seed & 0xff;
        dstRow[1] = (q.slot.seed >>> 8) & 0xff;
        dstRow[2] = (q.slot.seed >>> 16) & 0xff;
        dstRow[3] = (q.slot.seed >>> 24) & 0xff;
        dstRow[4] = q.slot.steps & 0xff;
        dstRow[5] = q.seat & 0xff;
        const dstOr = rawOracles.subarray(i * rawOracleWidth, (i + 1) * rawOracleWidth);
        dstOr.set(dstRow.subarray(0, 6), 0);
        packOracleRow(q.slot.game.peekOracleState(), q.seat, dstOr, this.table, hasV4Oracle);
      }
    }

    return buf;
  }

  /** 启动一批 1 圈真实世界分支推演（直接克隆快照池中的精确 RuleAdapter，零重放偏差）。 */
  branchStart(req: BranchStartRequest): Buffer {
    this.branches = [];
    this.activeBranches = [];
    const leaves: BranchLeaf[] = [];
    let handEstMap: Map<number, Float32Array> | undefined;
    if (req.handEstimates) {
      handEstMap = new Map();
      for (const [k, arr] of Object.entries(req.handEstimates)) {
        if (Array.isArray(arr) && arr.length >= 81) {
          handEstMap.set(Number(k), Float32Array.from(arr));
        }
      }
    }

    for (let i = 0; i < req.branches.length; i++) {
      const spec = req.branches[i];
      const snap = this.snapshots[spec.snapId];
      assert.ok(snap, `无效快照 ID: ${spec.snapId}`);
      const originView = snap.game.getPublicState(snap.seat);
      assert.ok(
        spec.actionId >= 0 && spec.actionId < ACTION_COUNT && originView.legal_action_mask[spec.actionId],
        `分支首动作非法: snap=${spec.snapId} action=${spec.actionId}`,
      );
      let sim: RuleAdapter | null = null;
      if (spec.determinizeSeed !== undefined) {
        const handEst = handEstMap?.get(spec.snapId);
        for (let attempt = 0; attempt < 6 && !sim; attempt++) {
          sim = determinizeFromView(
            originView,
            this.table,
            ((spec.determinizeSeed >>> 0) + attempt * 1000003) >>> 0,
            handEst,
          );
        }
      }
      if (!sim) sim = snap.game.clone();
      const simView = sim.getPublicState(snap.seat);
      if (!simView.legal_action_mask[spec.actionId]) {
        sim = snap.game.clone();
      }
      sim.step(decodeAction(sim.getPublicState(snap.seat), spec.actionId));
      const slot: BranchSlot = {
        branchIdx: i,
        game: sim,
        originSeat: snap.seat,
        steps: 1,
        oppSteps: 0,
        maxSteps: Math.max(2, Math.min(24, spec.maxSteps ?? 10)),
        oppMode: spec.oppMode === 'gen0' ? 'gen0' : 'nn',
        active: true,
        pendingSeat: -1,
        pendingView: null,
      };
      this.branches.push(slot);
      this.advanceBranchSlot(slot, leaves);
    }

    return this.packBranchResponse(leaves);
  }

  /** 推进一步当前仍在活跃中的 1 圈分支，遇到终局、回到本座或达到步数上限时结算叶子。 */
  branchStep(actions: Int32Array): Buffer {
    if (actions.length !== this.activeBranches.length) {
      throw new Error(`分支动作数不匹配: expected=${this.activeBranches.length} got=${actions.length}`);
    }
    const leaves: BranchLeaf[] = [];
    const prev = this.activeBranches;
    this.activeBranches = [];
    for (let i = 0; i < prev.length; i++) {
      const slot = prev[i];
      const actId = actions[i];
      const view = slot.pendingView!;
      if (actId < 0 || actId >= ACTION_COUNT || !view.legal_action_mask[actId]) {
        throw new Error(`分支收到非法动作: branch=${slot.branchIdx} seat=${slot.pendingSeat} act=${actId}`);
      }
      slot.game.step(decodeAction(view, actId));
      slot.steps++;
      if (slot.pendingSeat !== slot.originSeat) slot.oppSteps++;
      slot.pendingView = null;
      this.advanceBranchSlot(slot, leaves);
    }
    return this.packBranchResponse(leaves);
  }

  private advanceBranchSlot(slot: BranchSlot, leaves: BranchLeaf[]): void {
    while (slot.active) {
      if (slot.game.isTerminal()) {
        const denoised = computeDenoisedScoreDeltas(slot.game.peekOracleState());
        slot.active = false;
        leaves.push({
          branchIdx: slot.branchIdx,
          doneType: 1,
          stepsTaken: slot.steps,
          termScoreX1000: Math.round(denoised[slot.originSeat] * 1000),
          originSeat: slot.originSeat,
        });
        return;
      }

      const seat = slot.game.getDecisionSeat();
      // 仅在回到本家行动（保证 legalActions 非空且与 OracleCritic 训练分布 100% 一致）时交 Critic 截断
      if (seat === slot.originSeat && (slot.oppSteps > 0 || slot.steps >= slot.maxSteps)) {
        const leafView = slot.game.getPublicState(slot.originSeat);
        if (leafView.legalActions.length > 0) {
          slot.active = false;
          leaves.push({
            branchIdx: slot.branchIdx,
            doneType: 2,
            stepsTaken: slot.steps,
            termScoreX1000: 0,
            leafGame: slot.game,
            leafView,
            originSeat: slot.originSeat,
          });
          return;
        }
      }

      const view = slot.game.getPublicState(seat);
      // 唯一合法动作、oppMode='gen0' 的对手动作、或超时对手动作由引擎直接快进
      if (
        view.legalActions.length === 1 ||
        (seat !== slot.originSeat && (slot.oppMode === 'gen0' || slot.steps >= slot.maxSteps))
      ) {
        const actId = view.legalActions.length === 1
          ? view.legalActionIds[0]
          : chooseGen0(view, this.table, (slot.branchIdx + seat) % 5);
        slot.game.step(decodeAction(view, actId));
        slot.steps++;
        if (seat !== slot.originSeat) slot.oppSteps++;
        continue;
      }

      slot.pendingSeat = seat;
      slot.pendingView = view;
      this.activeBranches.push(slot);
      return;
    }
  }

  private packBranchResponse(leaves: BranchLeaf[]): Buffer {
    const M = this.activeBranches.length;
    const L = leaves.length;
    const criticLeaves = leaves.filter((lf) => lf.doneType === 2);
    const C = criticLeaves.length;
    const ch = CHANNELS_V5;
    const headerBytes = 16;
    const activeMetaBytes = M * 8;
    const activeFeatBytes = M * ch * 27 * 4;
    const activeEvBytes = M * SEQ_LEN_V5 * SEQ_DIM_V5 * 4;
    const activeMaskBytes = M * ACTION_COUNT * 4;
    const leafMetaBytes = L * 16;
    const leafFeatBytes = C * ch * 27 * 4;
    const leafEvBytes = C * SEQ_LEN_V5 * SEQ_DIM_V5 * 4;
    const leafOracleBytes = C * ORACLE_CHANNELS_V4 * 27 * 4;
    const total =
      headerBytes + activeMetaBytes + activeFeatBytes + activeEvBytes + activeMaskBytes +
      leafMetaBytes + leafFeatBytes + leafEvBytes + leafOracleBytes;
    const buf = Buffer.allocUnsafe(total);

    buf.writeUInt32LE(M, 0);
    buf.writeUInt32LE(L, 4);
    buf.writeUInt32LE(C, 8);
    buf.writeUInt32LE(ch, 12);

    let off = headerBytes;
    for (const s of this.activeBranches) {
      buf.writeInt32LE(s.branchIdx, off);
      buf.writeInt32LE(s.pendingSeat, off + 4);
      off += 8;
    }

    const activeFeats = new Float32Array(buf.buffer, buf.byteOffset + off, M * ch * 27);
    off += activeFeatBytes;
    const activeEvs = new Float32Array(buf.buffer, buf.byteOffset + off, M * SEQ_LEN_V5 * SEQ_DIM_V5);
    off += activeEvBytes;
    const activeMasks = new Float32Array(buf.buffer, buf.byteOffset + off, M * ACTION_COUNT);
    off += activeMaskBytes;

    for (let i = 0; i < M; i++) {
      const view = this.activeBranches[i].pendingView!;
      packPublicV5(view, this.table, this.rowScratchV5);
      const unpacked = unpackPublicV5(this.rowScratchV5);
      activeFeats.set(unpacked.features, i * ch * 27);
      activeMasks.set(unpacked.legal_action_mask, i * ACTION_COUNT);
      encodeEventSequenceV5(view, activeEvs, i);
    }

    for (const lf of leaves) {
      buf.writeInt32LE(lf.branchIdx, off);
      buf.writeInt32LE(lf.doneType, off + 4);
      buf.writeInt32LE(lf.stepsTaken, off + 8);
      buf.writeInt32LE(lf.termScoreX1000, off + 12);
      off += 16;
    }

    const leafFeats = new Float32Array(buf.buffer, buf.byteOffset + off, C * ch * 27);
    off += leafFeatBytes;
    const leafEvs = new Float32Array(buf.buffer, buf.byteOffset + off, C * SEQ_LEN_V5 * SEQ_DIM_V5);
    off += leafEvBytes;
    const leafOracles = new Float32Array(buf.buffer, buf.byteOffset + off, C * ORACLE_CHANNELS_V4 * 27);

    for (let i = 0; i < C; i++) {
      const lf = criticLeaves[i];
      packPublicV5(lf.leafView!, this.table, this.rowScratchV5);
      const unpacked = unpackPublicV5(this.rowScratchV5);
      leafFeats.set(unpacked.features, i * ch * 27);
      encodeEventSequenceV5(lf.leafView!, leafEvs, i);
      encodeOracleFeatures(lf.leafGame!, lf.originSeat, leafOracles, i, this.table, true);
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
  const session = new BridgeSession(table);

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
      } else if (opcode === OP_BRANCH_START) {
        const req = JSON.parse(body.toString('utf8')) as BranchStartRequest;
        writeFrame(session.branchStart(req));
      } else if (opcode === OP_BRANCH_STEP) {
        const actions = new Int32Array(body.byteLength / 4);
        for (let i = 0; i < actions.length; i++) actions[i] = body.readInt32LE(i * 4);
        writeFrame(session.branchStep(actions));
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
    console.error('[ppoBridge] fatal:', err);
    process.exit(1);
  });
}
