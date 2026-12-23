import { useEffect } from 'react';
import { Bird, Bomb } from '../../components/icons';
import { MahjongTile } from '../../components/MahjongTile';
import type { Action, BirdState } from '../types';

/** 翻牌结果先展示再强制收手，关卡只在状态机中结算一次。 */
export function BirdModal({ bird, send }: { bird: BirdState; send: (action: Action) => void }) {
  useEffect(() => {
    if (!bird.end) return;
    const timer = window.setTimeout(() => send({ type: 'stand' }), 1150);
    return () => window.clearTimeout(timer);
  }, [bird.end, send]);

  return <div className="tm-overlay">
    <section className="tm-modal tm-bird" role="dialog" aria-modal="true" aria-label="轮盘扎鸟">
      <small>轮盘扎鸟</small>
      <div className="tm-pool"><Bird /> {bird.birds} 鸟 <span>/</span> <Bomb /> {bird.mines} 雷</div>
      <p>{bird.label} · 扎鸟前 {Number(bird.base.toFixed(2))} 分
        {bird.trueHuMultiplier > 1 && <>（已含真胡 ×{bird.trueHuMultiplier}）</>}
      </p>
      <div className="tm-flips">
        {bird.history.map((code, index) => <div key={index} className="tm-flip">
          {code === 'mine' ? <div className="tm-mine"><Bomb size={32} /></div>
            : <MahjongTile code={code} size="lg" highlighted />}
        </div>)}
        {!bird.end && <MahjongTile faceDown size="lg" />}
      </div>
      <h2 key={bird.multiplier} className="tm-mult">×{bird.multiplier} · {Math.round(bird.base * bird.multiplier)} 分</h2>
      {bird.end ? <p role="status">{bird.end === 'mine' ? '爆裂雷！本次得分归零' :
        bird.end === 'protected' ? '防弹背心挡下爆裂雷，保留得分' : '安全鸟已全部命中'}</p>
        : <>
          <p>中鸟 ×{bird.factor}，踩雷本次归零</p>
          <div className="tm-actions">
            <button className="tm-danger" onClick={() => send({ type: 'hit' })}>再扎一只<small>HIT</small></button>
            <button className="tm-primary" onClick={() => send({ type: 'stand' })}>见好就收<small>STAND</small></button>
          </div>
        </>}
    </section>
  </div>;
}
