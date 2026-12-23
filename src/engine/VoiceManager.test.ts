import test from 'node:test';
import assert from 'node:assert/strict';
import { VoiceManager, voiceFiles } from './VoiceManager';
import { tileLabel } from '../shared/mahjongRules';
import type { LastActionAnim } from '../shared/types';

/** 记录浏览器播报请求，可手动结束当前句以复现连续操作。 */
class TestSpeech {
  text: string;
  pitch = 0;
  rate = 0;
  volume = 0;
  onend?: () => void;
  constructor(text: string) { this.text = text; }
}

test('报牌全覆盖，普通话和方言随角色、音量、静音切换，连续事件串行播放', async t => {
  const manager = new VoiceManager();
  const heard: TestSpeech[] = [];
  let cancels = 0;
  const files: string[] = [];
  const globals = {
    SpeechSynthesisUtterance: TestSpeech,
    speechSynthesis: {
      speak(speech: TestSpeech) { heard.push(speech); },
      cancel() { cancels++; },
    },
    Audio: class {
      constructor(url: string) { files.push(url); }
      play() { return Promise.reject(new Error('模拟录音缺失')); }
      pause() {}
    },
  };
  const original = Object.getOwnPropertyDescriptors(globalThis);
  Object.assign(globalThis, globals);
  t.after(() => {
    manager.stop();
    delete voiceFiles.changsha.peng;
    for (const key of Object.keys(globals)) {
      if (original[key]) Object.defineProperty(globalThis, key, original[key]);
      else Reflect.deleteProperty(globalThis, key);
    }
  });

  const action: LastActionAnim = {id: 1, seat: 0, type: 'discard', timestamp: 1};
  manager.setDialect(false);
  manager.configure(false, 0.4);
  for (let tile = 0; tile < 27; tile++) {
    manager.play({ ...action, id: 100 + tile, tile, seat: tile % 4 });
    assert.equal(heard[tile].text, tileLabel(tile));
    assert.equal(heard[tile].volume, 0.4);
    heard[tile].onend!();
  }
  // 同一 action.id 重复网络事件不得重复入队播报
  const dupBefore = heard.length;
  manager.play({ ...action, id: 126, tile: 26, seat: 2 });
  assert.equal(heard.length, dupBefore);

  assert.equal(new Set(heard.map(s => s.pitch)).size, 4);
  assert.equal(new Set(heard.map(s => s.rate)).size, 4);
  let seq = 200;
  for (const type of ['chi','peng','gang','hu'] as const) manager.play({...action, id: seq++, type});
  assert.equal(heard.length,28);
  for (const word of ['吃','碰','补张','自摸']) {
    assert.equal(heard.at(-1)?.text,word);
    heard.at(-1)?.onend!();
  }
  manager.play({...action, id: seq++, type:'gang',dice:[3,4]});
  assert.equal(heard.at(-1)?.text,'开杠，摇骰子');
  heard.at(-1)?.onend!();
  manager.play({...action, id: seq++, type:'qishou', label:'大四喜 · 骰子 1+5 · +12分', dice:[1,5]});
  assert.equal(heard.at(-1)?.text,'四喜，摇骰子');
  heard.at(-1)?.onend!();
  manager.play({...action, id: seq++, type:'qishou', label:'起手胡 · 缺一色 · 骰子 2+3 · +5分', dice:[2,3]});
  assert.equal(heard.at(-1)?.text,'缺一色，摇骰子');
  manager.setDialect(true);
  assert.equal(cancels,1);
  voiceFiles.changsha.peng = '/voices/changsha/peng.wav';
  manager.play({...action, id: seq++, type:'peng'});
  await Promise.resolve();
  assert.deepEqual(files,['/voices/changsha/peng.wav']);
  assert.equal(heard.at(-1)?.text,'碰哒');
  heard.at(-1)?.onend!();
  manager.play({...action, id: seq++, type:'qishou', label:'起手胡 · 板板胡 · 骰子 1+2 · +8分', dice:[1,2]});
  assert.equal(heard.at(-1)?.text,'板板胡咯，摇骰子哒');
  heard.at(-1)?.onend!();
  manager.play({...action, id: seq++, type:'hu',label:'海底捞月'});
  assert.equal(heard.at(-1)?.text,'海底捞月咯');
  const before = heard.length;
  manager.configure(true);
  manager.play({...action, id: seq++, tile:15});
  assert.equal(heard.length,before);
  assert.equal(cancels,2);
});
