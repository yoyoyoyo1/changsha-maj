import type { TauntId } from '../shared/types';
import { voiceManager } from './VoiceManager';

class TeahouseAudioEngine {
  private ctx: AudioContext | null = null;
  private muted = false;
  private masterVolume = 0.85;
  private sfxVolume = 0.85;
  private voiceVolume = 0.9;
  private master?: GainNode;

  private effectiveSfxGain(): number {
    return this.muted ? 0 : this.masterVolume * this.sfxVolume;
  }

  private effectiveVoiceGain(): number {
    return this.muted ? 0 : this.masterVolume * this.voiceVolume;
  }

  private syncGains(): void {
    if (this.master) this.master.gain.value = this.effectiveSfxGain();
    voiceManager.configure(this.muted, this.effectiveVoiceGain());
  }

  /** 首次播放时建立统一的音效音量节点。 */
  private ensureContext(): AudioContext | null {
    if (this.muted || this.effectiveSfxGain() <= 0.001) return null;
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.effectiveSfxGain();
      this.master.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  /** 同时控制总静音状态。 */
  setMuted(m: boolean): void {
    this.muted = m;
    this.syncGains();
  }

  /** 设置总音量（保持与旧接口 setVolume 兼容）。 */
  setVolume(volume: number): void {
    this.masterVolume = Math.min(1, Math.max(0, volume));
    this.syncGains();
  }

  /** 独立调节总音量、音效音量、语音音量与静音。 */
  setMix(mix: { masterVolume?: number; sfxVolume?: number; voiceVolume?: number; muted?: boolean }): void {
    if (mix.masterVolume !== undefined) this.masterVolume = Math.min(1, Math.max(0, mix.masterVolume));
    if (mix.sfxVolume !== undefined) this.sfxVolume = Math.min(1, Math.max(0, mix.sfxVolume));
    if (mix.voiceVolume !== undefined) this.voiceVolume = Math.min(1, Math.max(0, mix.voiceVolume));
    if (mix.muted !== undefined) this.muted = mix.muted;
    this.syncGains();
  }

  getVolume(): number {
    return this.masterVolume;
  }

  getSfxVolume(): number {
    return this.sfxVolume;
  }

  getVoiceVolume(): number {
    return this.voiceVolume;
  }

  isMuted(): boolean {
    return this.muted;
  }

  private playNoiseBurst(
    duration: number,
    filterFreq: number,
    q: number,
    gainPeak: number,
    delay = 0,
    pan = 0,
  ): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const sampleRate = ctx.sampleRate;
    const len = Math.max(1, Math.floor(sampleRate * duration));
    const buffer = ctx.createBuffer(1, len, sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp((-i / len) * 4.5);
    }
    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.value = filterFreq;
    filter.Q.value = q;

    const gain = ctx.createGain();
    const t = ctx.currentTime + delay;
    gain.gain.setValueAtTime(gainPeak, t);
    gain.gain.exponentialRampToValueAtTime(0.001, t + duration);

    let tail: AudioNode = gain;
    if (Math.abs(pan) > 0.02 && typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, pan));
      gain.connect(panner);
      tail = panner;
    }
    src.connect(filter).connect(gain);
    tail.connect(this.master!);
    src.start(t);
  }

  private playTone(
    freqStart: number,
    freqEnd: number,
    duration: number,
    type: OscillatorType,
    gainPeak: number,
    delay = 0,
    pan = 0,
  ): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const t = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(freqStart, t);
    if (freqEnd !== freqStart) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), t + duration);
    }

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(gainPeak, t + Math.min(0.015, duration * 0.2));
    gain.gain.exponentialRampToValueAtTime(0.0008, t + duration);

    let tail: AudioNode = gain;
    if (Math.abs(pan) > 0.02 && typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, pan));
      gain.connect(panner);
      tail = panner;
    }
    osc.connect(gain);
    tail.connect(this.master!);
    osc.start(t);
    osc.stop(t + duration + 0.02);
  }

  playTileClack(pan = 0): void {
    const pitchVar = 0.92 + Math.random() * 0.16;
    this.playNoiseBurst(0.058, 1980 * pitchVar, 3.0, 0.3, 0, pan);
    this.playTone(960 * pitchVar, 390 * pitchVar, 0.048, 'triangle', 0.17, 0, pan);
    // 轻柔红木桌垫二次木响回弹
    this.playTone(310 * pitchVar, 180, 0.05, 'sine', 0.08, 0.025, pan);
  }

  playTileSlide(pan = 0): void {
    this.playNoiseBurst(0.095, 920, 1.5, 0.13, 0, pan);
    this.playTone(460, 560, 0.06, 'sine', 0.05, 0, pan);
  }

  playDiceShuffle(): void {
    for (let i = 0; i < 6; i++) {
      this.playNoiseBurst(0.04, 1500 + i * 160, 4.0, 0.16, i * 0.055, (i % 2 === 0 ? -0.18 : 0.18));
      this.playTone(620 + i * 70, 320, 0.035, 'triangle', 0.09, i * 0.055);
    }
  }

  /** 猫猫摇骰仪式音效：先双爪捧骰清脆晃动，随后抛落桌面双弹定格并伴清脆金铃收尾。 */
  playDiceRitual(pan = 0): void {
    // 1. 蓄力晃骰声（0.02s ~ 0.46s）
    for (let i = 0; i < 5; i++) {
      const t = 0.02 + i * 0.095;
      this.playNoiseBurst(0.038, 1750 + i * 110, 4.2, 0.14, t, pan * 0.6);
      this.playTone(720 + (i % 2) * 140, 460, 0.032, 'triangle', 0.08, t, pan * 0.6);
    }
    // 2. 抛骰落地连续回弹声（0.56s ~ 1.48s）
    const bounces = [0.56, 0.78, 0.98, 1.18, 1.38];
    bounces.forEach((delay, idx) => {
      const decay = 1 - idx * 0.14;
      this.playNoiseBurst(0.042, 1400 + idx * 140, 3.6, 0.18 * decay, delay, idx % 2 === 0 ? -0.15 : 0.15);
      this.playTone(540 + idx * 80, 290, 0.045, 'triangle', 0.11 * decay, delay);
    });
    // 3. 落定清脆喜庆尾音
    this.playTone(880, 1046.5, 0.24, 'triangle', 0.12, 1.45, pan * 0.3);
    this.playTone(1318.5, 1318.5, 0.28, 'sine', 0.09, 1.54, pan * 0.3);
  }

  playActionCall(kind: 'chi' | 'peng' | 'gang' | 'hu' | 'qishou', pan = 0): void {
    if (kind === 'hu' || kind === 'qishou') {
      const notes = [523.25, 659.25, 783.99, 1046.5, 1318.5];
      notes.forEach((f, idx) => {
        this.playTone(f, f * 1.005, 0.36, 'triangle', 0.16, idx * 0.075, pan * 0.4);
      });
      this.playTone(196, 146, 0.75, 'sine', 0.22, 0.05);
    } else if (kind === 'gang') {
      this.playTileClack(pan);
      this.playTone(392, 587, 0.24, 'triangle', 0.18, 0.04, pan);
      this.playTone(587, 784, 0.28, 'sine', 0.14, 0.12, pan);
    } else {
      this.playTileClack(pan);
      this.playTone(523, 659, 0.18, 'triangle', 0.14, 0.03, pan);
    }
  }

  playCountdownTick(urgent: boolean): void {
    if (urgent) {
      this.playTone(960, 740, 0.06, 'square', 0.08);
      this.playNoiseBurst(0.03, 2400, 4, 0.1);
    } else {
      this.playTone(620, 480, 0.045, 'triangle', 0.05);
    }
  }

  playPawStep(): void {
    this.playTone(220 + Math.random() * 50, 140, 0.045, 'sine', 0.07);
    this.playNoiseBurst(0.035, 600, 1.5, 0.06);
  }

  playMeow(pitch = 620, duration = 0.26, angry = false): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = angry ? 'sawtooth' : 'triangle';
    osc.frequency.setValueAtTime(pitch * 0.85, t);
    osc.frequency.exponentialRampToValueAtTime(pitch * 1.32, t + duration * 0.35);
    osc.frequency.exponentialRampToValueAtTime(pitch * 0.72, t + duration);

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(angry ? 1400 : 1050, t);
    filter.Q.value = angry ? 3.5 : 2.2;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, t);
    gain.gain.linearRampToValueAtTime(angry ? 0.14 : 0.11, t + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.001, t + duration);

    osc.connect(filter).connect(gain).connect(this.master!);
    osc.start(t);
    osc.stop(t + duration + 0.03);
  }

  playSlap(intensity = 1): void {
    this.playNoiseBurst(0.08, 1300, 1.2, 0.36 * intensity);
    this.playTone(280, 90, 0.09, 'triangle', 0.24 * intensity);
    setTimeout(() => this.playMeow(760, 0.22, true), 55);
  }

  playFlurrySlaps(): void {
    for (let i = 0; i < 6; i++) {
      const d = i * 0.11;
      this.playNoiseBurst(0.05, 1450 + i * 90, 1.4, 0.26, d);
      this.playTone(300 + i * 25, 110, 0.06, 'triangle', 0.16, d);
    }
    setTimeout(() => this.playMeow(840, 0.26, true), 260);
  }

  playTeaSplash(): void {
    this.playTone(1450, 1180, 0.08, 'sine', 0.14);
    this.playNoiseBurst(0.32, 950, 0.9, 0.28, 0.06);
    this.playNoiseBurst(0.24, 2100, 1.8, 0.18, 0.12);
    setTimeout(() => this.playMeow(690, 0.28, true), 150);
  }

  playStartleJump(): void {
    this.playTone(260, 940, 0.18, 'sine', 0.18);
    setTimeout(() => this.playMeow(920, 0.26, true), 60);
  }

  playBlockParry(): void {
    this.playTone(680, 1120, 0.09, 'triangle', 0.22);
    this.playNoiseBurst(0.05, 2200, 2.5, 0.2);
    setTimeout(() => this.playMeow(540, 0.18, false), 90);
  }

  /** 纸团砸中：轻飘飘的“噗”加几声纸的窸窣 */
  playPaperBonk(pan = 0): void {
    this.playNoiseBurst(0.06, 1500, 0.9, 0.2, 0, pan);
    this.playTone(240, 150, 0.07, 'sine', 0.09, 0, pan);
    for (let i = 0; i < 3; i++) this.playNoiseBurst(0.03, 3800 + i * 500, 2.4, 0.06, 0.05 + i * 0.045, pan);
  }

  /** 对峙时的低沉长嚎“啊——呜”：先张嘴上扬，再收口压低，带颤音 */
  playYowl(pan = 0, pitch = 1): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const t = ctx.currentTime;
    const dur = 1.25;
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(330 * pitch, t);
    osc.frequency.linearRampToValueAtTime(470 * pitch, t + 0.42);
    osc.frequency.linearRampToValueAtTime(420 * pitch, t + 0.6);
    osc.frequency.linearRampToValueAtTime(300 * pitch, t + dur);
    // 颤音
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 6.5;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = 14 * pitch;
    lfo.connect(lfoGain).connect(osc.frequency);
    // “啊”口型共振峰较高，“呜”收口后变暗
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.value = 2.6;
    filter.frequency.setValueAtTime(1250, t);
    filter.frequency.linearRampToValueAtTime(1350, t + 0.45);
    filter.frequency.linearRampToValueAtTime(620, t + dur);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(0.11, t + 0.12);
    gain.gain.linearRampToValueAtTime(0.09, t + 0.7);
    gain.gain.exponentialRampToValueAtTime(0.001, t + dur);
    let tail: AudioNode = gain;
    if (Math.abs(pan) > 0.02 && typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, pan));
      gain.connect(panner);
      tail = panner;
    }
    osc.connect(filter).connect(gain);
    tail.connect(this.master!);
    osc.start(t);
    lfo.start(t);
    osc.stop(t + dur + 0.05);
    lfo.stop(t + dur + 0.05);
  }

  /** 紧张时咽口水的“咕咚” */
  playGulp(pan = 0): void {
    this.playTone(420, 170, 0.1, 'sine', 0.07, 0, pan);
    this.playNoiseBurst(0.025, 900, 2, 0.04, 0.05, pan);
  }

  /** 狗叫“汪”：锯齿波快速下滑过一个开口共振峰，再叠一口喷气噪声；pitch 越低越凶 */
  playBark(pan = 0, pitch = 1): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const t = ctx.currentTime;
    const dur = 0.2;
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(380 * pitch, t);
    osc.frequency.linearRampToValueAtTime(560 * pitch, t + 0.035);
    osc.frequency.exponentialRampToValueAtTime(230 * pitch, t + dur);
    // “汪”口型：开口时共振峰高，收口变暗
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.Q.value = 1.4;
    filter.frequency.setValueAtTime(1500, t);
    filter.frequency.exponentialRampToValueAtTime(650, t + dur);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(0.2, t + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.001, t + dur);
    let tail: AudioNode = gain;
    if (Math.abs(pan) > 0.02 && typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, pan));
      gain.connect(panner);
      tail = panner;
    }
    osc.connect(filter).connect(gain);
    tail.connect(this.master!);
    osc.start(t);
    osc.stop(t + dur + 0.03);
    this.playNoiseBurst(0.09, 1100 * pitch, 0.8, 0.12, 0, pan);
  }

  playDustBrawl(): void {
    for (let i = 0; i < 8; i++) {
      const d = i * 0.22;
      this.playNoiseBurst(0.18, 320 + (i % 3) * 180, 1.2, 0.25, d);
      this.playTone(130 + (i % 2) * 40, 80, 0.16, 'sawtooth', 0.09, d);
      if (i % 2 === 0) {
        setTimeout(() => this.playMeow(580 + i * 45, 0.24, true), d * 1000);
      } else {
        this.playNoiseBurst(0.12, 2600, 2.5, 0.12, d + 0.05);
      }
    }
  }

  playTauntSound(tauntId: TauntId): void {
    switch (tauntId) {
      case 'tap_table':
        for (let i = 0; i < 3; i++) {
          this.playTone(210, 120, 0.06, 'triangle', 0.18, i * 0.16);
          this.playNoiseBurst(0.03, 700, 2, 0.1, i * 0.16);
        }
        break;
      case 'hiss_arch':
        this.playNoiseBurst(0.36, 3200, 1.5, 0.2);
        this.playMeow(780, 0.28, true);
        break;
      case 'laugh_cover':
        for (let i = 0; i < 4; i++) {
          this.playTone(620 + i * 65, 520 + i * 50, 0.08, 'triangle', 0.1, i * 0.11);
        }
        break;
      case 'whistle_hype':
        this.playTone(1100, 1680, 0.18, 'sine', 0.12);
        this.playTone(1420, 2100, 0.22, 'sine', 0.12, 0.2);
        break;
      case 'cheer_confetti':
      case 'win_spin':
        this.playActionCall('hu');
        break;
      case 'yawn_eyeroll':
        this.playTone(480, 250, 0.42, 'sine', 0.1);
        break;
      case 'sip_tea':
        this.playTone(1250, 1100, 0.08, 'sine', 0.09);
        this.playNoiseBurst(0.14, 1400, 2.2, 0.08, 0.09);
        break;
      case 'cry_crouch':
        this.playMeow(440, 0.38, false);
        break;
      case 'heart_pose':
      case 'lick_innocent':
        this.playTone(660, 880, 0.16, 'sine', 0.1);
        this.playTone(880, 1100, 0.2, 'sine', 0.08, 0.12);
        break;
      default:
        this.playMeow(610, 0.24, false);
        break;
    }
  }
}

export const teahouseAudio = new TeahouseAudioEngine();
