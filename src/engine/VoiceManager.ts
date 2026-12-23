import { tileLabel } from '../shared/mahjongRules';
import type { LastActionAnim } from '../shared/types';

type Dialect = 'mandarin' | 'changsha';
const lines = {
  mandarin: {
    chi: '吃', peng: '碰', bu: '补张', gang: '杠', kaishai: '开杠，摇骰子', hu: '胡了', self: '自摸', catch: '放炮胡',
    sea: '海底捞月', seaPao: '海底炮', flower: '杠上开花', gangPao: '杠上炮', rob: '抢杠胡',
    sixi: '四喜，摇骰子', qishou: '起手胡，摇骰子', banbanhu: '板板胡，摇骰子', queyise: '缺一色，摇骰子', liuliushun: '六六顺，摇骰子',
  },
  changsha: {
    chi: '吃哒', peng: '碰哒', bu: '补一张咯', gang: '杠哒', kaishai: '杠哒，摇骰子咯', hu: '胡咯', self: '自摸哒', catch: '放炮胡咯',
    sea: '海底捞月咯', seaPao: '海底炮哒', flower: '杠上开花咯', gangPao: '杠上炮咯', rob: '抢杠胡哒',
    sixi: '四喜咯，摇骰子哒', qishou: '起手胡咯，摇骰子哒', banbanhu: '板板胡咯，摇骰子哒', queyise: '缺一色咯，摇骰子哒', liuliushun: '六六顺咯，摇骰子哒',
  },
};
type Cue = keyof typeof lines.mandarin | `tile_${number}`;
const roles = [[1.14, 1.12], [0.85, 1.04], [1.32, 1.16], [0.97, 1.23]];

// 文件放在 public/voices 下。牌码 0~8 万、9~17 条、18~26 筒。
// 例如 mandarin 填入 { tile_15: '/voices/mandarin/7-tiao.mp3', peng: '/voices/mandarin/peng.wav' }。
export const voiceFiles: Record<Dialect, Partial<Record<Cue, string>>> = {
  mandarin: {},
  changsha: {},
};

/** 将公开动作转换成语音，开骰落河的多张牌连读。 */
export function voiceCues(action: LastActionAnim): Cue[] {
  if (action.type === 'discard') {
    const tiles = action.gangTiles ?? (action.tile === undefined ? [] : [action.tile]);
    return tiles.map(t => `tile_${t}` as Cue);
  }
  if (action.type === 'peng' || action.type === 'chi') return [action.type];
  if (action.type === 'gang') return [action.dice ? 'kaishai' : 'bu'];
  if (action.type === 'qishou') {
    const label = action.label ?? '';
    if (label.includes('四喜')) return ['sixi'];
    if (label.includes('板板胡')) return ['banbanhu'];
    if (label.includes('缺一色')) return ['queyise'];
    if (label.includes('六六顺')) return ['liuliushun'];
    return ['qishou'];
  }
  if (action.type !== 'hu') return [];
  for (const key of ['sea', 'seaPao', 'flower', 'gangPao', 'rob'] as const) {
    if (action.label?.includes(lines.mandarin[key])) return [key];
  }
  return [action.fromSeat === undefined ? 'self' : 'catch'];
}

/** 统一串行播放真人录音和合成语音，静音、退房或切换方言立即清空旧队列。 */
export class VoiceManager {
  private dialect: Dialect = 'changsha';
  private volume = 1;
  private muted = false;
  private current?: HTMLAudioElement;
  private speech?: SpeechSynthesisUtterance;
  private currentCue?: Cue;
  private queue: { cue: Cue; seat: number }[] = [];
  private recentActionIds: number[] = [];
  private timeout?: ReturnType<typeof setTimeout>;

  /** 切换词库和录音目录。 */
  setDialect(enabled: boolean) {
    const next = enabled ? 'changsha' : 'mandarin';
    if (next !== this.dialect) this.stop();
    this.dialect = next;
  }

  /** 同步全局静音与音量。 */
  configure(muted: boolean, volume = this.volume) {
    this.muted = muted;
    this.volume = Math.min(1, Math.max(0, volume));
    if (muted || !this.volume) this.stop();
    if (this.current) this.current.volume = this.volume;
  }

  /** 收到的是一次性动作事件，按 action.id 去重并限制排队长度避免积压迟播。 */
  play(action: LastActionAnim) {
    if (this.muted || !this.volume) return;
    if (Number.isFinite(action.id) && this.recentActionIds.includes(action.id)) return;
    const cues = voiceCues(action);
    if (!cues.length) return;
    if (Number.isFinite(action.id)) {
      this.recentActionIds.push(action.id);
      if (this.recentActionIds.length > 24) this.recentActionIds.shift();
    }
    const isPriority =
      action.type === 'hu' ||
      action.type === 'qishou' ||
      action.type === 'chi' ||
      action.type === 'peng' ||
      action.type === 'gang';
    if (isPriority) {
      // 重要操作清掉积压的旧报牌队列；若当前仍在播旧出牌语音则立刻切播，确保动作与语音同步
      this.queue = this.queue.filter((item) => !item.cue.startsWith('tile_'));
      if (this.currentCue?.startsWith('tile_')) {
        clearTimeout(this.timeout);
        const audio = this.current;
        this.current = undefined;
        audio?.pause();
        if (this.speech) {
          this.speech = undefined;
          globalThis.speechSynthesis?.cancel();
        }
        this.currentCue = undefined;
      }
    }
    while (this.queue.length >= 3) {
      this.queue.shift();
    }
    for (const cue of cues) this.queue.push({ cue, seat: action.seat });
    this.next();
  }

  /** 释放当前音轨并使迟到的加载回调失效。 */
  stop() {
    this.queue.length = 0;
    clearTimeout(this.timeout);
    const audio = this.current;
    this.current = undefined;
    this.currentCue = undefined;
    audio?.pause();
    if (this.speech) {
      this.speech = undefined;
      globalThis.speechSynthesis?.cancel();
    }
  }

  /** 文件不存在、解码失败或浏览器拒绝播放时降级到合成语音。 */
  private next(): void {
    if (this.current || this.speech) return;
    const item = this.queue.shift();
    if (!item) {
      this.currentCue = undefined;
      return;
    }
    const { cue, seat } = item;
    this.currentCue = cue;
    const url = voiceFiles[this.dialect][cue];
    if (!url || typeof Audio === 'undefined') return this.speak(cue, seat);
    const audio = this.current = new Audio(url);
    audio.volume = this.volume;
    const fallback = () => {
      if (this.current !== audio) return;
      clearTimeout(this.timeout);
      this.current = undefined;
      audio.pause();
      this.speak(cue, seat);
    };
    audio.onerror = fallback;
    audio.onended = () => {
      if (this.current !== audio) return;
      clearTimeout(this.timeout);
      this.current = undefined;
      this.currentCue = undefined;
      this.next();
    };
    this.timeout = setTimeout(fallback, 4500);
    audio.play().catch(fallback);
  }

  /** 按座位调节四种音色，对缺少语音引擎或不回调的浏览器提供兜底。 */
  private speak(cue: Cue, seat: number): void {
    const synth = globalThis.speechSynthesis;
    if (!synth || typeof SpeechSynthesisUtterance === 'undefined') {
      this.currentCue = undefined;
      return this.next();
    }
    const line = cue in lines[this.dialect]
      ? lines[this.dialect][cue as keyof typeof lines.mandarin]
      : tileLabel(Number(cue.slice(5)));
    const speech = this.speech = new SpeechSynthesisUtterance(line);
    speech.lang = 'zh-CN';
    speech.volume = this.volume;
    [speech.pitch, speech.rate] = roles[seat];
    const done = () => {
      if (this.speech !== speech) return;
      clearTimeout(this.timeout);
      this.speech = undefined;
      this.currentCue = undefined;
      this.next();
    };
    speech.onend = speech.onerror = done;
    this.timeout = setTimeout(() => {
      if (this.speech === speech) synth.cancel();
      done();
    }, 3200);
    try { synth.speak(speech); } catch { done(); }
  }
}

export const voiceManager = new VoiceManager();
