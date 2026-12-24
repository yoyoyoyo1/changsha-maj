import { createRoot } from 'react-dom/client';
import { FirebaseErrorBoundary } from './components/FirebaseErrorBoundary.tsx';
import './index.css';

const RELOAD_GUARD_KEY = 'yuelu_chunk_reload_at';

function isDynamicImportError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  return (
    msg.includes('Failed to fetch dynamically imported module') ||
    msg.includes('Importing a module script failed') ||
    msg.includes('error loading dynamically imported module')
  );
}

async function importWithRetry<T>(loader: () => Promise<T>, retries = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await loader();
    } catch (err) {
      lastError = err;
      if (!isDynamicImportError(err) || attempt === retries) {
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 400 * (attempt + 1)));
    }
  }
  throw lastError;
}

/** 按入口加载游戏，让本地闯关跳过账号、联机和茶馆场景的初始化。 */
async function startGame() {
  const root = createRoot(document.getElementById('root')!);
  const isTurbo = new URLSearchParams(window.location.search).get('mode') === 'turbo';

  try {
    if (isTurbo) {
      document.title = '单人闯关 · Turbo Mahjong';
      const { default: TurboMahjong } = await importWithRetry(
        () => import('./rogue/TurboMahjong'),
      );
      root.render(<TurboMahjong />);
      return;
    }

    const { default: App } = await importWithRetry(() => import('./App.tsx'));
    root.render(
      <FirebaseErrorBoundary>
        <App />
      </FirebaseErrorBoundary>,
    );
  } catch (err) {
    // 服务刚重启或构建更新后，自动执行一次防死循环刷新恢复最新资源。
    if (isDynamicImportError(err)) {
      try {
        const lastReload = Number(sessionStorage.getItem(RELOAD_GUARD_KEY) || '0');
        if (!Number.isFinite(lastReload) || Date.now() - lastReload > 15_000) {
          sessionStorage.setItem(RELOAD_GUARD_KEY, String(Date.now()));
          window.location.reload();
          return;
        }
      } catch {
        // 忽略受限环境下的 sessionStorage 异常
      }
    }

    console.error('[Boot] Failed to start app:', err);
    root.render(
      <div className="flex min-h-screen items-center justify-center bg-[#140d08] p-6 text-[#f5e6cc]">
        <div className="w-full max-w-md rounded-xl border border-[#4a321f] bg-[#1e130c] p-6 text-center shadow-2xl">
          <h1 className="text-lg font-bold text-[#e6c37a]">岳麓茶馆资源加载中断</h1>
          <p className="mt-2 text-sm text-[#c4ad8e]">
            服务刚刚完成更新或网络短暂波动，点击下方按钮重新加载即可恢复。
          </p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="mt-5 rounded-lg bg-[#c99b44] px-5 py-2 text-sm font-bold text-[#1a1008] transition-colors hover:bg-[#d9ad56]"
          >
            重新加载
          </button>
        </div>
      </div>,
    );
  }
}

void startGame();
