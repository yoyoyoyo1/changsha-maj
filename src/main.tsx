import { createRoot } from 'react-dom/client';
import { FirebaseErrorBoundary } from './components/FirebaseErrorBoundary.tsx';
import './index.css';

/** 按入口加载游戏，让本地闯关跳过账号、联机和茶馆场景的初始化。 */
async function startGame() {
  const root = createRoot(document.getElementById('root')!);
  if (new URLSearchParams(window.location.search).get('mode') === 'turbo') {
    document.title = '单人闯关 · Turbo Mahjong';
    const { default: TurboMahjong } = await import('./rogue/TurboMahjong');
    root.render(<TurboMahjong />);
    return;
  }

  const { default: App } = await import('./App.tsx');
  root.render(<FirebaseErrorBoundary><App /></FirebaseErrorBoundary>);
}

void startGame();
