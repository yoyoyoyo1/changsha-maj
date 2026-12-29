/**
 * 云端会话提示标记。
 *
 * Firebase SDK 体积不小，而绝大多数茶客只用本地账号或「快捷茶客体验」入馆。
 * 这里用一个不依赖 Firebase 的轻量标记，记录「本浏览器曾建立过 Google 云端会话」，
 * 只有存在标记时才按需加载 Firebase SDK 恢复云端存档，避免每次进馆都下载整个云端 SDK。
 *
 * 本模块刻意不 import 任何 Firebase 模块，否则它会被打进首屏依赖图，标记本身反而拖慢启动。
 */

const CLOUD_SESSION_HINT_KEY = 'yuelu_cloud_session_hint';

function safeStorage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    // 隐私模式或存储被禁用时访问 localStorage 可能抛错
    return null;
  }
}

/** 本浏览器是否曾建立过云端（Google）会话。 */
export function hasCloudSessionHint(): boolean {
  try {
    return safeStorage()?.getItem(CLOUD_SESSION_HINT_KEY) === '1';
  } catch {
    return false;
  }
}

/** 记录或清除云端会话提示。 */
export function setCloudSessionHint(value: boolean): void {
  try {
    const storage = safeStorage();
    if (!storage) return;
    if (value) storage.setItem(CLOUD_SESSION_HINT_KEY, '1');
    else storage.removeItem(CLOUD_SESSION_HINT_KEY);
  } catch {
    // 存储不可用时忽略：最坏情况只是下次进馆不自动恢复云端会话
  }
}
