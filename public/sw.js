const CACHE_NAME = 'yuelu-teahouse-shell-v4';
const MAX_ASSET_CACHE_ENTRIES = 48;
const SHELL_ASSETS = ['/manifest.webmanifest', '/icon.svg', '/pwa-192x192.png', '/pwa-512x512.png'];
/** 内容哈希的构建产物与体积较大的 3D 模型走缓存优先，二次进桌零网络等待。 */
const CACHE_FIRST_PREFIXES = ['/assets/', '/models/'];

async function pruneAssetCache(cache) {
  const keys = await cache.keys();
  const assetKeys = keys.filter((k) => new URL(k.url).pathname.startsWith('/assets/'));
  if (assetKeys.length <= MAX_ASSET_CACHE_ENTRIES) return;
  const overflow = assetKeys.length - MAX_ASSET_CACHE_ENTRIES;
  await Promise.all(assetKeys.slice(0, overflow).map((k) => cache.delete(k)));
}

/**
 * 是否可以写入 Cache Storage。
 *
 * 带 Content-Encoding 的响应在部分浏览器上会出现「已解压缩正文 + 仍带编码头」的组合，
 * 回放时触发解码错误。此类响应交由浏览器 HTTP 缓存处理（构建产物本身是 immutable 长缓存），
 * Service Worker 不再重复存一份，既避免解码异常，也省下一份磁盘占用。
 */
function isCacheable(response) {
  const encoding = response.headers.get('content-encoding');
  return !encoding;
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(SHELL_ASSETS).catch(() => undefined))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/') || url.pathname.startsWith('/ws')) return;

  // 带内容哈希的构建产物（/assets/*）、3D 模型（/models/*）与静态图标采用缓存优先
  if (
    CACHE_FIRST_PREFIXES.some((prefix) => url.pathname.startsWith(prefix)) ||
    SHELL_ASSETS.includes(url.pathname)
  ) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((res) => {
          const ct = (res.headers.get('content-type') || '').toLowerCase();
          if (res.status === 200 && res.type === 'basic' && !ct.includes('text/html') && isCacheable(res)) {
            const copy = res.clone();
            void caches
              .open(CACHE_NAME)
              .then((cache) => cache.put(req, copy).then(() => pruneAssetCache(cache)))
              .catch(() => undefined);
          }
          return res;
        });
      }),
    );
    return;
  }

  // HTML 导航走网络优先并缓存最新首页供离线兜底
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.status === 200 && res.type === 'basic') {
            const copy = res.clone();
            void caches
              .open(CACHE_NAME)
              .then((cache) => cache.put('/', copy))
              .catch(() => undefined);
          }
          return res;
        })
        .catch(() => caches.match('/')),
    );
  }
});
