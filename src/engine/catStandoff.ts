import * as THREE from 'three/webgpu';
import type { CatRig } from './catModel';

/**
 * 丢纸团后的两猫对峙。
 * 姿态参照猫打架前的对峙：飞机耳（耳朵压平向两侧）、身体压低绷紧、
 * 侧身死盯对方、尾巴低垂甩动、炸毛、低沉长嚎“啊——呜”轮流对吼，中间紧张地咽口水。
 * 对峙只叠加在待机之上（头、耳、尾、躯干和表情），不占用座位，摸牌出牌照常进行。
 */
export type StandoffRole = 'accuser' | 'accused';

/** 双方对峙保持的秒数，之后慢慢恢复 */
export const STANDOFF_HOLD = 30;
/** 恢复所需秒数（耳朵最后放松） */
export const STANDOFF_RECOVER = 3.5;
export const STANDOFF_TOTAL = STANDOFF_HOLD + STANDOFF_RECOVER;
const YOWL_LENGTH = 1.3;
const GULP_LENGTH = 0.45;

/** 两只猫轮流嚎，彼此错开不重叠；中间穿插咽口水 */
const YOWLS: Record<StandoffRole, readonly number[]> = {
  accuser: [1.0, 5.2, 10.5, 16, 21.5, 26.4],
  accused: [3.0, 7.6, 13.0, 18.6, 24.0, 28.4],
};
const GULPS: Record<StandoffRole, readonly number[]> = {
  accuser: [3.4, 8.3, 13.6, 19.2, 24.6],
  accused: [5.6, 11.2, 15.4, 22.0, 27.0],
};

const smoother = (x: number, a: number, b: number) => THREE.MathUtils.smootherstep(x, a, b);

/** 在一组起始时刻里找当前正在进行的那一次，返回进行到的秒数 */
function activeEvent(t: number, starts: readonly number[], length: number): number | null {
  for (const s of starts) if (t >= s && t < s + length) return t - s;
  return null;
}

export interface StandoffPose {
  /** 对峙姿态强度 0..1 */
  k: number;
  /** 耳朵压平强度（比身体晚放松） */
  ears: number;
  /** 被冤枉的猫一开始的困惑（歪头 + 问号） */
  confused: number;
  /** 正在嚎叫的进度秒数，不在嚎叫时为 null */
  yowl: number | null;
  mouth: number;
  /** 嚎叫“啊”时抬头 */
  lift: number;
  /** 咽口水点头 */
  gulp: number;
  lids: number;
  smile: number;
}

/** 对峙第 t 秒的姿态参数（纯函数，便于测试） */
export function standoffPose(t: number, role: StandoffRole): StandoffPose {
  const release = 1 - smoother(t, STANDOFF_HOLD, STANDOFF_HOLD + 3);
  const build = role === 'accuser' ? smoother(t, 0, 0.6) : smoother(t, 1.1, 1.7);
  const k = build * release;
  const ears = (role === 'accuser' ? smoother(t, 0, 0.4) : smoother(t, 1.1, 1.5))
    * (1 - smoother(t, STANDOFF_HOLD + 0.8, STANDOFF_TOTAL));
  const confused = role === 'accused' ? smoother(t, 0, 0.25) * (1 - smoother(t, 1.0, 1.4)) : 0;

  const yowl = k > 0.3 ? activeEvent(t, YOWLS[role], YOWL_LENGTH) : null;
  let mouth = 0;
  let lift = 0;
  if (yowl !== null) {
    // “啊”：嘴慢慢张大、头抬起；“呜”：收成小口拖长音
    const aa = smoother(yowl, 0, 0.35) * (1 - smoother(yowl, 0.45, 0.75));
    const uu = smoother(yowl, 0.45, 0.7) * (1 - smoother(yowl, 1.0, YOWL_LENGTH));
    mouth = (0.82 * aa + 0.32 * uu) * k;
    lift = 0.08 * aa * k;
  }
  // 不嚎叫时也咧着一点嘴低吼，露出獠牙尖
  mouth = Math.max(mouth, 0.24 * k);
  const g = activeEvent(t, GULPS[role], GULP_LENGTH);
  const gulp = g === null ? 0 : Math.sin((g / GULP_LENGTH) * Math.PI) ** 2 * k;

  // 死盯：眼睛睁大，偶尔眨一下；咽口水时跟着眯一下
  const blinkPhase = (t + (role === 'accused' ? 1.7 : 0)) % 3.4;
  const blink = blinkPhase > 3.22 ? Math.sin(((blinkPhase - 3.22) / 0.18) * Math.PI) : 0;
  const lids = THREE.MathUtils.lerp(0, -0.12, k) + Math.max(blink, 0.5 * gulp) + 0.2 * confused;
  return { k, ears, confused, yowl, mouth, lift, gulp, lids, smile: -0.75 * k - 0.2 * confused };
}

// ==================== “老吴老吴”贴脸对峙的走位 ====================
// 双爪先搭上桌沿，跳上桌边木扶手，再沿扶手一步一顿挪到两人之间的桌角，脸贴脸歪头互嚎。

/** 圆凳座面高度（猫原点落在支撑面上） */
const SEAT_Y = 0.675 + 0.055 / 2;
/** 桌边红木扶手中心线到桌心的距离与扶手顶面高度 */
const RAIL_R = 1.25;
const RAIL_Y = 1.1;
/** 跳上扶手的落点（离座位正前方往对手一侧偏一点）与最终贴脸位置 */
const RAIL_START = 0.14;
const RAIL_REACH = 0.28;
/** 被冤枉的猫晚 1.1 秒才反应过来 */
const ROLE_DELAY: Record<StandoffRole, number> = { accuser: 0, accused: 1.1 };
/** 沿扶手挪动的步数和起止时刻（相对各自反应时刻） */
const CREEP_STEPS = 5;
const CREEP_START = 1.4;
const CREEP_END = 7.2;

export interface StandoffRoute {
  home: [number, number, number];
  homeYaw: number;
  /** 圆凳前沿（站起来搭爪时挪到这里） */
  stoolFront: [number, number];
  railStart: [number, number];
  railEnd: [number, number];
}

/** 由座位位置和朝向算出这只猫去找对手的路线；对手在对面（不相邻）时只上桌不平移 */
export function standoffRoute(
  home: [number, number, number],
  homeYaw: number,
  opponentHome: [number, number, number],
): StandoffRoute {
  const len = Math.hypot(home[0], home[2]) || 1;
  const ox = home[0] / len, oz = home[2] / len;
  // 扶手方向，取指向对手的那一侧
  let tx = -oz, tz = ox;
  const along = (opponentHome[0] - home[0]) * tx + (opponentHome[2] - home[2]) * tz;
  if (along < 0) { tx = -tx; tz = -tz; }
  const reach = Math.abs(along) > 0.5 ? RAIL_REACH : RAIL_START;
  const rail = (d: number): [number, number] => [ox * RAIL_R + tx * d, oz * RAIL_R + tz * d];
  return {
    home,
    homeYaw,
    stoolFront: [home[0] - ox * 0.2, home[2] - oz * 0.2],
    railStart: rail(RAIL_START),
    railEnd: rail(reach),
  };
}

export interface StandoffPlacement {
  x: number;
  y: number;
  z: number;
  /** 0 在凳上，1 已站上扶手 */
  climb: number;
  /** 沿扶手挪向对手的进度 0..1 */
  along: number;
  /** 起身把双爪搭到桌沿的程度 */
  paws: number;
  /** 当前这一步迈到一半时为 1，用于上下颠和前爪交替 */
  stepLift: number;
  stepSide: number;
}

/** 一步一顿：每步前半段迈出、后半段停住 */
function stepped(u: number, from: number, to: number, steps: number): { p: number; lift: number; side: number } {
  if (u <= from) return { p: 0, lift: 0, side: 1 };
  if (u >= to) return { p: 1, lift: 0, side: 1 };
  const f = ((u - from) / (to - from)) * steps;
  const n = Math.floor(f);
  const frac = f - n;
  const move = smoother(frac, 0, 0.55);
  return { p: (n + move) / steps, lift: Math.sin(Math.min(1, frac / 0.55) * Math.PI), side: n % 2 ? 1 : -1 };
}

/** 对峙第 t 秒这只猫的位置（纯函数，双方都能算出对方此刻站在哪） */
export function standoffPlacement(t: number, role: StandoffRole, route: StandoffRoute): StandoffPlacement {
  const u = t - ROLE_DELAY[role];
  const back = t - STANDOFF_HOLD;
  const rise = smoother(u, 0, 0.6);
  const hop = smoother(u, 0.7, 1.25) * (1 - smoother(back, 2.5, 3.2));
  const step = stepped(u, CREEP_START, CREEP_END, CREEP_STEPS);
  // 回去时不再一步一顿，悻悻地直接退回
  const along = step.p * (1 - smoother(back, 0, 2.4));
  // 上桌前和跳回凳子时，双爪都先搭在桌沿上
  const paws = rise * (1 - smoother(u, 0.75, 1.1)) + smoother(back, 2.3, 2.6) * (1 - smoother(back, 3.0, STANDOFF_RECOVER));
  const [sx, sz] = route.stoolFront, [ax, az] = route.railStart, [bx, bz] = route.railEnd;
  const lean = rise * (1 - hop) * (1 - smoother(back, 3.2, STANDOFF_RECOVER));
  const baseX = route.home[0] + (sx - route.home[0]) * lean;
  const baseZ = route.home[2] + (sz - route.home[2]) * lean;
  const x = baseX + (ax - baseX) * hop + (bx - ax) * along;
  const z = baseZ + (az - baseZ) * hop + (bz - az) * along;
  const lift = along > 0 && along < 1 ? step.lift : 0;
  const y = SEAT_Y + (RAIL_Y - SEAT_Y) * hop + 0.14 * Math.sin(Math.PI * hop);
  return { x, y, z, climb: hop, along, paws, stepLift: lift, stepSide: step.side };
}

/** 两次嚎叫的起始时刻，编排器据此触发音效和“啊呜”字样 */
export function standoffYowlStarts(role: StandoffRole): readonly number[] {
  return YOWLS[role];
}
export function standoffGulpStarts(role: StandoffRole): readonly number[] {
  return GULPS[role];
}

const wrapAngle = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
/** 贴脸时扭头的一侧（两只猫相同，所以脸朝相反方向）和头顶歪开的幅度 */
const AWAY_SIDE = 1;
const ROLL_AWAY = 0.45;

/**
 * 把对峙姿态叠加到已完成待机更新的猫身上。
 * place / opponent：双方此刻的走位；homeYaw：座位朝向。
 */
export function applyStandoffPose(
  rig: CatRig,
  pose: StandoffPose,
  place: StandoffPlacement,
  opponent: StandoffPlacement,
  homeYaw: number,
  t: number,
): void {
  const { k, ears, confused } = pose;
  const { climb, along, paws } = place;
  rig.root.position.set(place.x, place.y, place.z);

  // 站上扶手后整个身子转过去正对对手；在凳上时只侧过去一些
  const toOpponent = wrapAngle(Math.atan2(opponent.x - place.x, opponent.z - place.z) - homeYaw);
  const bodyTurn = Math.max(0.3 * k, 0.15 * confused, 0.45 * climb + 0.55 * along);
  rig.root.rotation.y += toOpponent * bodyTurn;
  const facing = homeYaw + toOpponent * bodyTurn;
  const rel = wrapAngle(toOpponent + homeYaw - facing);
  const side = Math.sign(rel) || 1;
  // 贴脸后两只猫都往自己的同一侧扭头：面对面时两张脸就朝相反方向，各自背着对方，用脸颊和耳朵顶着对方
  const away = AWAY_SIDE;
  const close = smoother(along, 0.55, 1) * k;

  const turn = Math.max(k, confused);
  // 脖子分走一部分转向，头只转剩下的
  const headYaw = rel * 0.5 * (1 - close) + away * 1.05 * close;
  rig.headGroup.rotation.y = THREE.MathUtils.lerp(rig.headGroup.rotation.y, headYaw, turn);
  // 歪头：贴脸时头顶往外侧歪开（两颗头不会顶在一起）；还没贴近时略偏离对手一侧；困惑时歪得更明显
  rig.headGroup.rotation.z += -side * 0.2 * k * (1 - close) + away * ROLL_AWAY * close + side * 0.32 * confused;
  rig.headGroup.rotation.x = THREE.MathUtils.lerp(rig.headGroup.rotation.x, 0.1, k)
    - pose.lift + 0.075 * pose.gulp;

  // 飞机耳：耳朵往后压平、向两侧打开
  rig.leftEar.rotation.x = THREE.MathUtils.lerp(rig.leftEar.rotation.x, -0.55, ears);
  rig.rightEar.rotation.x = THREE.MathUtils.lerp(rig.rightEar.rotation.x, -0.55, ears);
  rig.leftEar.rotation.z += 0.42 * ears;
  rig.rightEar.rotation.z -= 0.42 * ears;

  // 后腿：搭爪时半站起来；对峙时屁股抬起、后腿蓄力（扑击前的伏低姿势）
  const crouch = k * (1 - paws) * Math.max(climb, 0.4);
  const legs = [
    0.25 * paws + 0.2 * crouch, -0.5 * paws - 0.4 * crouch, 0.55 * paws + 0.4 * crouch, -0.3 * paws - 0.2 * crouch,
  ];
  for (const leg of [rig.leftHind, rig.rightHind]) {
    leg.hip.rotation.x += legs[0];
    leg.knee.rotation.x += legs[1];
    leg.hock.rotation.x += legs[2];
    leg.toes.rotation.x += legs[3];
  }

  // 全身绷紧：四只脚踩稳不动，只有上身压低前倾、炸毛、微微发抖。
  // 抬高量按后腿展开后最低点实测，脚掌仍踩在支撑面上；身体整体不再下沉或前后滑。
  rig.bodyPivot.position.y += 0.21 * paws + 0.155 * crouch;
  const torsoPitch = 0.08 * k + 0.2 * paws;
  rig.torsoGroup.rotation.x += torsoPitch;
  // 发抖只在胸椎：两个不成整数比的频率叠加，不会看成规律的摆动；前腿在肩部反向抵消，前爪不跟着晃
  const quiver = k * (1 - paws);
  const shakeZ = quiver * (0.009 * Math.sin(t * 47) + 0.005 * Math.sin(t * 71 + 1.3));
  const shakeX = quiver * 0.006 * Math.sin(t * 59 + 0.7);
  const chestPitch = 0.12 * k + 0.16 * close + 0.18 * paws + shakeX;
  rig.chest.rotation.x += chestPitch;
  rig.chest.rotation.z += shakeZ;
  // 贴脸后脖子往前探，一点一点往里挤；咽口水时喉咙一沉
  rig.neck.rotation.x += close * (0.14 + 0.03 * Math.sin(t * 0.9)) + 0.05 * pose.gulp;
  rig.neck.rotation.y += rel * 0.3 * turn * (1 - close);
  rig.headGroup.rotation.x -= 0.16 * close + 0.08 * k;
  rig.torsoGroup.scale.x *= 1 + 0.05 * k;
  rig.torsoGroup.scale.z *= 1 + 0.05 * k;

  // 起身把双爪搭到桌沿；沿扶手挪步时两只前爪交替抬起
  const reach = THREE.MathUtils.lerp(rig.leftArm.rotation.x, -1.25, paws);
  const stepL = place.stepSide < 0 ? place.stepLift : 0;
  const stepR = place.stepSide > 0 ? place.stepLift : 0;
  // 上身前倾和发抖时前腿在肩部反向转回，前爪仍竖直踩在原处（搭爪时由伸爪接管）
  const plant = (torsoPitch + chestPitch) * (1 - paws);
  rig.leftArm.rotation.x = reach - 0.45 * stepL - plant;
  rig.rightArm.rotation.x = THREE.MathUtils.lerp(rig.rightArm.rotation.x, -1.25, paws) - 0.45 * stepR - plant;
  rig.leftArm.rotation.z -= shakeZ;
  rig.rightArm.rotation.z -= shakeZ;
  rig.leftElbow.rotation.x += 0.5 * stepL;
  rig.rightElbow.rotation.x += 0.5 * stepR;

  // 尾巴低垂左右甩
  rig.tailPivot.rotation.y = THREE.MathUtils.lerp(rig.tailPivot.rotation.y, Math.sin(t * 2.3) * 0.36, k);
  rig.tailTip.rotation.z = THREE.MathUtils.lerp(rig.tailTip.rotation.z, 0.22 + Math.sin(t * 4.6) * 0.3, k);

  if (k > 0.02 || confused > 0.02) rig.express(pose.lids, pose.smile, pose.mouth, k);
  rig.angerMark.visible = k > 0.55;
}