import { useMemo, useState } from 'react';
import { ArrowLeft, Coins, Layers, RotateCcw, ScrollText, ShieldAlert, Swords, Zap } from '../components/icons';
import { MahjongMeld, MahjongTile } from '../components/MahjongTile';
import { tileLabel } from '../shared/mahjongRules';
import { RULES, TARGETS } from './config';
import { act, newRun } from './runEngine';
import { analyzeHand, gangOptions } from './huAdapter';
import { previewChance } from './bluff';
import { BirdModal } from './components/BirdModal';
import { ConsumableSlots } from './components/ConsumableSlots';
import { RelicBar } from './components/RelicBar';
import { ShopModal } from './components/ShopModal';
import type { Action, RunState } from './types';
import './rogue.css';

/** 左侧显示本关即时进度与下一位首领的规则。 */
function StagePanel({ run }: { run: RunState }) {
  const boss = run.boss ?? run.upcomingBoss;
  return <aside className="tm-overview">
    <div className="tm-score">
      <small>{run.boss ? '首领关' : '普通关'} · 第 {run.stage} 关</small>
      <h2>关卡得分</h2>
      <strong>{run.currentScore.toLocaleString()}</strong>
      <progress value={Math.min(run.currentScore, run.targetScore)} max={run.targetScore} />
      <div>目标 <b>{run.targetScore.toLocaleString()}</b></div>
    </div>
    <div className="tm-draws">
      <Layers size={18} /> 剩余摸牌 <b>{run.drawsLeft}</b>
    </div>
    {boss && <div className="tm-boss">
      <small><ShieldAlert size={16} /> {run.boss ? '本关首领' : '下关预告'}</small>
      <h3>{boss.name}</h3>
      <p>{boss.effect}</p>
    </div>}
  </aside>;
}

/** 居中的六关路线，偶数关单独标出首领图标。 */
function Route({ stage }: { stage: number }) {
  return <ol className="tm-route" aria-label="闯关进度">
    {TARGETS.map((target, i) => <li key={target} className={stage === i + 1 ? 'now' : stage > i ? 'past' : ''}
      title={'第 ' + (i + 1) + ' 关'}>{i % 2 ? <Swords size={17} /> : i + 1}</li>)}
  </ol>;
}

/** 单人牌桌只派发本地动作，不创建房间或上传成绩。 */
export default function TurboMahjong() {
  const [run, setRun] = useState(() => newRun());
  const [selected, select] = useState<number | null>(null);
  const [help, showHelp] = useState(false);
  const playing = run.phase === 'play';
  const { hu, shanten, wilds } = useMemo(() => analyzeHand(run), [run]);
  const chance = previewChance(run, shanten, wilds);
  const gangs = gangOptions(run);
  const chosen = run.hand.find(t => t.id === selected);
  const gang = run.hand.find(t => gangs.includes(t.code) && (gangs.length === 1 || t.code === chosen?.code));
  const ended = run.phase === 'won' || run.phase === 'lost';
  const modal = help || ended || run.phase === 'shop' || run.phase === 'bird';

  /** 每次动作后清空选中，避免新手牌误用旧的选中编号。 */
  function send(action: Action) {
    setRun(act(run, action));
    select(null);
  }

  /** 同一张牌再次点击可直接打出。 */
  function pick(id: number) {
    if (id === selected && playing && !chosen?.isLocked) send({ type: 'discard', id });
    else select(id === selected ? null : id);
  }

  return <main className={run.bird?.end === 'mine' ? 'tm tm-shake' : 'tm'}>
    <header inert={modal}>
      <a href="?" aria-label="返回大厅"><ArrowLeft size={18} /> 大厅</a>
      <h1><Zap size={20} fill="currentColor" /> 单人闯关 <small>TURBO MAHJONG</small></h1>
      <Route stage={run.stage} />
      <div className="tm-money"><Coins size={19} /> {run.gold}</div>
      <button onClick={() => showHelp(true)}><ScrollText size={17} /> 玩法</button>
    </header>

    <section className="tm-table" inert={modal}>
      <StagePanel run={run} />
      <div className="tm-felt">
        <RelicBar run={run} />
        <div className="tm-seal" aria-hidden="true"><span>雀</span></div>
        <section className="tm-river" aria-label="弃牌">
          {run.discards.map(tile => <MahjongTile key={tile.id} code={tile.code} size="md" />)}
        </section>
        <div className="tm-melds">{run.melds.map(meld => <MahjongMeld key={meld.tiles[0]} meld={meld} size="sm" />)}</div>
        <div className="tm-notice" role="status">
          <div>{run.message || '起手十三张 · 摸牌开局'}</div>
          <span>{hu.canHu ? hu.fanNames.join(' · ') + '可胡' : shanten === 0 ? '听牌' : shanten + ' 向听'} · 赖子 {wilds}/3</span>
        </div>
      </div>
      <ConsumableSlots run={run} chosen={chosen} send={send} />
    </section>

    <section className="tm-rack" inert={modal}>
      <div className="tm-hand" aria-label="手牌">
        {run.hand.map((tile, i) => <button key={tile.id} aria-label={tileLabel(tile.code)}
          aria-pressed={tile.id === selected} onClick={() => pick(tile.id)}
          className={playing && i === run.hand.length - 1 ? 'drawn' : ''}>
          <MahjongTile code={tile.code} selected={tile.id === selected} highlighted={tile.id === selected} size="xl"
            className={tile.isWild ? 'tm-wild' : ''} disabled={tile.isLocked}
            badge={tile.isLocked ? tile.isWild ? '锁 · 赖' : '锁' : tile.isWild ? '万能' : undefined}
            badgeTone={tile.isLocked ? 'red' : 'jade'} />
        </button>)}
      </div>
      <div className="tm-actions">
        {playing ? <button className="tm-primary" disabled={!chosen || chosen.isLocked}
          onClick={() => chosen && send({ type: 'discard', id: chosen.id })}>打牌{chosen && ' · ' + tileLabel(chosen.code)}</button>
          : <button className="tm-primary" disabled={run.phase !== 'draw'} onClick={() => send({ type: 'draw' })}>摸牌</button>}
        <button disabled={!gang} onClick={() => gang && send({ type: 'gang', id: gang.id })}>暗杠{gang && ' · ' + tileLabel(gang.code)}</button>
        <button disabled={!playing || !hu.canHu} onClick={() => send({ type: 'hu' })}>胡牌</button>
        <button className="tm-danger" disabled={!playing || run.bluffUsed}
          onClick={() => send({ type: 'bluff' })}>{run.bluffUsed ? '本摸已诈胡' : '强行诈胡 (' + chance + '%)'}</button>
      </div>
    </section>

    {run.bird && <BirdModal bird={run.bird} send={send} />}
    {run.phase === 'shop' && <ShopModal run={run} send={send} />}
    {help && <div className="tm-overlay"><section role="dialog" aria-modal="true" className="tm-modal">
      <small>TURBO MAHJONG</small><h2>闯关玩法</h2>
      <p>每手发 13 张，摸一张再打一张。点选手牌后点击打牌，也可以连点同一张出牌。暗杠免费补一张。</p>
      <p>平胡须用 2、5、8 作将。真胡在遗物计分后、扎鸟前再乘 {RULES.trueHuMultiplier}。无遗物时平胡得 {RULES.base * RULES.trueHuMultiplier} 分，每项普通大胡得 {RULES.big * RULES.trueHuMultiplier} 分。起手胡每项直接加 {RULES.opening} 分。</p>
      <p>选牌后可用马克笔改点或用涂改液变赖子。每摸可诈胡一次，成功按 {RULES.big} 分起算，另得 {RULES.bluffReward} 金币。失败扣一半金币（至少 {RULES.minFine}）并锁一张牌，有大红包时自动花 {RULES.envelopeFee} 金币逆转。</p>
      <p>胡后可直接收分，或继续扎鸟。通常每中一鸟翻倍，踩雷失去本手胡分，之前的分数保留。遗物与首领会改变规则。</p>
      <p>商店删牌会影响本轮后续所有发牌。道具只改变本手，锁牌持续至本关结束。点击已装备的遗物可查看效果。</p>
      <p>同关可多次胡牌，重发时保留得分与剩余摸牌次数。达标后每剩一次摸牌换 {RULES.drawGold} 金币，连过六关即获胜。</p>
      <button className="tm-primary" onClick={() => showHelp(false)}>回到牌桌</button>
    </section></div>}
    {ended && <div className="tm-overlay"><section role="dialog" aria-modal="true" className="tm-modal">
      <small>第 {run.stage} 关 · {run.currentScore} / {run.targetScore} 分</small>
      <h2>{run.phase === 'lost' ? run.drawsLeft ? '挑战结束' : '摸牌次数已用完' : '六关全胜'}</h2>
      <p>{run.message}</p>
      {run.phase !== 'lost' && <p>剩余 {run.drawsLeft} 摸，获得 {run.reward} 金币</p>}
      <button className="tm-primary" onClick={() => { select(null); setRun(newRun()); }}><RotateCcw size={17} /> 再来一局</button>
      <a href="?">返回大厅</a>
    </section></div>}
  </main>;
}
