import type { BirdState, Rng, RunState } from './types.ts';
import { RULES } from './config.ts';
import { runHooks } from './relics.ts';

/** 暂存本次分数，玩家收手或触雷后才计入关卡。 */
export function beginBird(run: RunState, label: string, base: number, kind: 'small' | 'big' | 'bluff', rng: Rng) {
  const win = { run, phase: 'win' as const, bluff: kind === 'bluff', addition: 0, factor: 1 };
  runHooks('onScore', win);

  // 真胡在遗物计分后加成，免费鸟和手动扎鸟均从这个分数起算。
  const trueHuMultiplier = win.bluff ? 1 : RULES.trueHuMultiplier;
  const birdBase = (base + win.addition) * win.factor * trueHuMultiplier;
  const pool = run.boss?.pool ?? { birds: 4, mines: 2, factor: 2 };
  run.phase = 'bird';
  run.bird = { ...pool, label, trueHuMultiplier, base: birdBase, multiplier: 1, history: [] };

  const setup = { run, phase: 'init' as const, bird: run.bird, small: kind === 'small', free: 0 };
  runHooks('onBirdDraw', setup);
  for (let i = 0; i < setup.free; i++) safeBird(run.bird, rng);
}

/** 安全鸟只展示一、五、九，独立于玩家牌墙。 */
export function safeBird(bird: BirdState, rng: Rng) {
  const index = Math.floor(rng() * 9);
  bird.history.push(Math.floor(index / 3) * 9 + (index % 3) * 4);
  bird.multiplier *= bird.factor;
}

/** 按池中剩余数量无放回翻牌，安全鸟用尽时自动收手。 */
export function hitBird(run: RunState, rng: Rng) {
  const bird = run.bird!;
  if (rng() * (bird.birds + bird.mines) < bird.birds) {
    bird.birds--;
    safeBird(bird, rng);
    if (!bird.birds) bird.end = 'full';
  } else {
    bird.mines--;
    bird.history.push('mine');
    const event = { run, phase: 'mine' as const, bird, saved: false };
    runHooks('onBirdDraw', event);
    if (!event.saved) bird.multiplier = 0;
    bird.end = event.saved ? 'protected' : 'mine';
  }
}
