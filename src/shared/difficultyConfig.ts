import type { AIDifficultyId } from './types.ts';

export interface AIDifficultySpec {
  id: AIDifficultyId;
  /** 简洁段位中文名（UI 主展示）：初心 / 雀士 / 雀杰 / 雀豪 */
  label: string;
  /** 牌桌与紧凑徽章短名 */
  shortLabel: string;
  /** 完整定位标题 */
  title: string;
  /** 标签徽章 */
  badge: string;
  /** 面向玩家的体感说明 */
  description: string;
  /** 已关闭 AI 深度思考，四档统一为纯神经网极速决策 */
  enableMC: false;
  /** 基于 action_q 的收益容错带宽（真实分数尺度） */
  qGap: number;
  /** 温度 Softmax 采样温度（0 表示确定性 argmax） */
  temp: number;
  /** 吃碰动作 162..165 的 logit 偏置 */
  callBias: number;
  /** 出牌动作 0..53 的放铳防守偏置（负数表示减弱避铳、敢冲生张；0 为裸网满血基准） */
  defBias: number;
  /** 是否开启红线内骚操作战术层（留绝张单吊、扣下家生张、过水憋大胡、逆序切中张） */
  trickyFlair?: boolean;
}

/** 固定 5 档 AI 风格顺序：初心 -> 雀士 -> 雀杰 -> 雀豪 -> 骚比版。 */
export const AI_DIFFICULTY_ORDER: readonly AIDifficultyId[] = [
  'chuxin',
  'queshi',
  'quejie',
  'quehao',
  'saobi',
] as const;

/** 默认最高档绑定为「雀豪（Gen 4.2 Hakugin 旗舰满血最优解）」。 */
export const DEFAULT_AI_DIFFICULTY: AIDifficultyId = 'quehao';

/**
 * 旗舰单模型（Gen 4.2 Hakugin）5 档难度统一配置表。
 * 后续更换 Model_PPO.onnx 或微调体感时仅需修改此表即可全局生效。
 */
export const AI_DIFFICULTY_CONFIGS: Readonly<Record<AIDifficultyId, AIDifficultySpec>> = {
  chuxin: {
    id: 'chuxin',
    label: '初心',
    shortLabel: '初心',
    title: '初心 · 萌新陪练',
    badge: '萌新',
    description: '轻松上手，爱吃碰且防守很松敢冲生张，不漏胡、赢牌爽感足',
    enableMC: false,
    qGap: 2.5,
    temp: 2.7,
    callBias: 0.9,
    defBias: -3.2,
  },
  queshi: {
    id: 'queshi',
    label: '雀士',
    shortLabel: '雀士',
    title: '雀士 · 休闲牌友',
    badge: '休闲',
    description: '新手友好，爱碰牌、防守偏松敢冲生张，普通人胜率高且不漏胡',
    enableMC: false,
    qGap: 1.55,
    temp: 2.05,
    callBias: 0.55,
    defBias: -1.9,
  },
  quejie: {
    id: 'quejie',
    label: '雀杰',
    shortLabel: '雀杰',
    title: '雀杰 · 牌馆熟手',
    badge: '熟手',
    description: '懂基本牌效与一定进退意识，但防守略松，老牌友有来有回',
    enableMC: false,
    qGap: 0.8,
    temp: 1.45,
    callBias: 0.25,
    defBias: -0.85,
  },
  quehao: {
    id: 'quehao',
    label: '雀豪',
    shortLabel: '雀豪',
    title: '雀豪 · 满血高手',
    badge: '满血',
    description: 'Gen 4.2 Hakugin 旗舰裸网满血最优解，攻守兼备，极速灵动',
    enableMC: false,
    qGap: 0.0,
    temp: 0.0,
    callBias: 0.0,
    defBias: 0.0,
  },
  saobi: {
    id: 'saobi',
    label: '骚比版',
    shortLabel: '骚比',
    title: '骚比版 · 阴间老千',
    badge: '整活',
    description: '满血底子红线内耍骚：留绝张单吊、扣下家生张、过水憋大胡、逆序切中张',
    enableMC: false,
    qGap: 0.35,
    temp: 0.38,
    callBias: -0.15,
    defBias: 0.25,
    trickyFlair: true,
  },
} as const;

export const AI_DIFFICULTY_LIST: readonly AIDifficultySpec[] = AI_DIFFICULTY_ORDER.map(
  (id) => AI_DIFFICULTY_CONFIGS[id],
);

/** 兼容旧版编号（quesheng/gen4/gen3.5/gen2.4/gen1.5/auto），统一映射到当前 5 档纯神经网配置。 */
export function normalizeAIDifficulty(raw: unknown): AIDifficultyId {
  if (raw === 'chuxin' || raw === 'queshi' || raw === 'quejie' || raw === 'quehao' || raw === 'saobi') {
    return raw;
  }
  if (raw === 'gen1.5' || raw === 'gen1') return 'chuxin';
  if (raw === 'gen2.4' || raw === 'gen3.4' || raw === 'gen3.8') return 'queshi';
  if (raw === 'gen3.5') return 'quejie';
  if (raw === 'quesheng' || raw === 'gen42' || raw === 'gen51' || raw === 'gen5' || raw === 'gen4' || raw === 'auto') return 'quehao';
  return DEFAULT_AI_DIFFICULTY;
}

export function getDifficultyConfig(raw: unknown): AIDifficultySpec {
  return AI_DIFFICULTY_CONFIGS[normalizeAIDifficulty(raw)];
}

export function isDifficultyMCEnabledByDefault(_raw: unknown): boolean {
  return false;
}
