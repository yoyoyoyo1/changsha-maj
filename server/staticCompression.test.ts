import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync, brotliCompressSync } from 'node:zlib';
import express from 'express';
import type { AddressInfo } from 'node:net';
import {
  negotiateEncoding,
  parseAcceptEncoding,
  precompressedStatic,
  trySendPrecompressed,
} from './staticCompression.ts';

test('parseAcceptEncoding 按 RFC 9110 解析质量值', () => {
  // 缺省视为仅接受 identity
  assert.deepEqual(parseAcceptEncoding(undefined), { br: 0, gzip: 0, identity: 1 });
  assert.deepEqual(parseAcceptEncoding(''), { br: 0, gzip: 0, identity: 1 });

  // 显式列出时，未列出的编码不接受
  const explicit = parseAcceptEncoding('gzip, deflate, br');
  assert.equal(explicit.br, 1);
  assert.equal(explicit.gzip, 1);

  // 显式 q=0 表示完全拒绝
  const rejected = parseAcceptEncoding('gzip;q=0, br');
  assert.equal(rejected.gzip, 0);
  assert.equal(rejected.br, 1);

  // * 为未列出的编码兜底
  const wildcard = parseAcceptEncoding('*');
  assert.equal(wildcard.br, 1);
  assert.equal(wildcard.gzip, 1);

  // 显式声明优先于通配符
  const mixed = parseAcceptEncoding('*;q=0.5, br;q=0.9');
  assert.equal(mixed.br, 0.9);
  assert.equal(mixed.gzip, 0.5);

  // identity 默认接受，显式置 0 时拒绝
  assert.equal(parseAcceptEncoding('gzip').identity, 1);
  assert.equal(parseAcceptEncoding('gzip, identity;q=0').identity, 0);
});

test('negotiateEncoding 在同等质量下优先 Brotli，质量更高者优先', () => {
  assert.equal(negotiateEncoding('br, gzip', ['br', 'gzip']), 'br');
  assert.equal(negotiateEncoding('gzip, br', ['br', 'gzip']), 'br');
  assert.equal(negotiateEncoding('gzip', ['br', 'gzip']), 'gzip');
  assert.equal(negotiateEncoding('br', ['br', 'gzip']), 'br');

  // gzip 质量高于 br 时必须选 gzip，不能因为体积偏好牺牲质量语义
  assert.equal(negotiateEncoding('br;q=0.5, gzip;q=1.0', ['br', 'gzip']), 'gzip');

  // 客户端拒绝的编码不得被选中
  assert.equal(negotiateEncoding('br;q=0, gzip', ['br', 'gzip']), 'gzip');
  assert.equal(negotiateEncoding('gzip;q=0, br;q=0', ['br', 'gzip']), null);

  // 服务端没有该变体时回退：客户端只接受 br 而服务端只有 gzip，必须回落到原始文件
  assert.equal(negotiateEncoding('br', ['gzip']), null);
  assert.equal(negotiateEncoding('gzip', ['gzip']), 'gzip');

  // 缺省 Accept-Encoding 时不压缩
  assert.equal(negotiateEncoding(undefined, ['br', 'gzip']), null);
});

const ORIGINAL_JS = 'console.log("yuelu teahouse");\n'.repeat(400);
const ORIGINAL_GLB = Buffer.from(Array.from({ length: 4096 }, (_, i) => i % 251));

/** 起一个临时静态服务，返回请求辅助函数与清理函数。 */
async function startServer(rootDir: string) {
  const app = express();
  app.use(
    precompressedStatic({
      rootDir,
      skipPrefixes: ['/api'],
      resolveCacheControl: (filePath) =>
        filePath.endsWith('index.html') ? 'no-cache' : 'public, max-age=31536000, immutable',
    }),
  );
  app.use(express.static(rootDir));
  app.use((_req, res) => {
    res.status(404).end();
  });

  const server = app.listen(0);
  await new Promise<void>((resolve) => server.once('listening', () => resolve()));
  const { port } = server.address() as AddressInfo;
  return {
    get: (path: string, headers: Record<string, string> = {}) =>
      fetch(`http://127.0.0.1:${port}${path}`, { headers }),
    close: () =>
      new Promise<void>((resolve) => {
        // fetch 默认使用 keep-alive 连接，必须主动断开否则 close() 会一直等待。
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

test('预压缩中间件按 Accept-Encoding 下发对应编码且内容可完整还原', async () => {
  const root = mkdtempSync(join(tmpdir(), 'static-compression-'));
  try {
    mkdirSync(join(root, 'assets'), { recursive: true });
    mkdirSync(join(root, 'models'), { recursive: true });

    writeFileSync(join(root, 'assets', 'app.js'), ORIGINAL_JS);
    writeFileSync(join(root, 'assets', 'app.js.br'), brotliCompressSync(Buffer.from(ORIGINAL_JS)));
    writeFileSync(join(root, 'assets', 'app.js.gz'), gzipSync(Buffer.from(ORIGINAL_JS)));

    writeFileSync(join(root, 'models', 'husky.glb'), ORIGINAL_GLB);
    writeFileSync(join(root, 'models', 'husky.glb.br'), brotliCompressSync(ORIGINAL_GLB));

    writeFileSync(join(root, 'index.html'), '<html></html>');
    writeFileSync(join(root, 'index.html.br'), brotliCompressSync(Buffer.from('<html></html>')));

    const srv = await startServer(root);
    try {

    // Brotli：fetch 会自动解压，必须还原出原始内容
    const br = await srv.get('/assets/app.js', { 'Accept-Encoding': 'br, gzip' });
    assert.equal(br.status, 200);
    assert.equal(br.headers.get('content-encoding'), 'br');
    assert.match(br.headers.get('content-type') ?? '', /application\/javascript/);
    assert.equal(br.headers.get('vary'), 'Accept-Encoding');
    // 线上传输的是压缩体，长度必须小于原始文件
    assert.equal(Number(br.headers.get('content-length')), brotliCompressSync(Buffer.from(ORIGINAL_JS)).length);
    assert.ok(Number(br.headers.get('content-length')) < ORIGINAL_JS.length);
    assert.equal(await br.text(), ORIGINAL_JS);

    // Gzip
    const gz = await srv.get('/assets/app.js', { 'Accept-Encoding': 'gzip' });
    assert.equal(gz.headers.get('content-encoding'), 'gzip');
    assert.equal(Number(gz.headers.get('content-length')), gzipSync(Buffer.from(ORIGINAL_JS)).length);
    assert.equal(await gz.text(), ORIGINAL_JS);

    // 明确拒绝压缩时回落到原始文件
    const identity = await srv.get('/assets/app.js', { 'Accept-Encoding': 'identity' });
    assert.equal(identity.headers.get('content-encoding'), null);
    assert.equal(await identity.text(), ORIGINAL_JS);

    // 二进制资源同样按协商下发，且 MIME 正确
    const glb = await srv.get('/models/husky.glb', { 'Accept-Encoding': 'br, gzip' });
    assert.equal(glb.headers.get('content-encoding'), 'br');
    assert.equal(glb.headers.get('content-type'), 'model/gltf-binary');
    assert.deepEqual(Buffer.from(await glb.arrayBuffer()), ORIGINAL_GLB);

    // index.html 命中预压缩变体时，必须沿用注入的 no-cache 策略而不是长缓存
    const html = await srv.get('/index.html', { 'Accept-Encoding': 'br, gzip' });
    assert.equal(html.status, 200);
    assert.equal(html.headers.get('content-encoding'), 'br');
    assert.equal(html.headers.get('cache-control'), 'no-cache');

    // 目录穿越必须被拒绝
    const traversal = await srv.get('/../../package.json', { 'Accept-Encoding': 'br' });
    assert.notEqual(traversal.status, 200);

    // 目录请求解析到其下的 index.html，首页也能命中预压缩产物
    const root_ = await srv.get('/', { 'Accept-Encoding': 'br' });
    assert.equal(root_.status, 200);
    assert.equal(root_.headers.get('content-encoding'), 'br');
    assert.equal(await root_.text(), '<html></html>');

    // /api 前缀被跳过
    const api = await srv.get('/api/thing', { 'Accept-Encoding': 'br' });
    assert.equal(api.status, 404);
    } finally {
      await srv.close();
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('trySendPrecompressed 供 SPA 回退复用：命中压缩体则接管，否则交还调用方', async () => {
  const root = mkdtempSync(join(tmpdir(), 'static-compression-spa-'));
  try {
    const html = '<html>岳麓茶馆</html>';
    writeFileSync(join(root, 'index.html'), html);
    writeFileSync(join(root, 'index.html.br'), brotliCompressSync(Buffer.from(html)));

    const app = express();
    app.use((req, res) => {
      const indexPath = join(root, 'index.html');
      if (trySendPrecompressed(req, res, indexPath, 'no-cache')) return;
      res.setHeader('Cache-Control', 'no-cache');
      res.sendFile(indexPath);
    });

    const server = app.listen(0);
    await new Promise<void>((resolve) => server.once('listening', () => resolve()));
    const { port } = server.address() as AddressInfo;
    try {
      const res = await fetch(`http://127.0.0.1:${port}/room/ABC123`, {
        headers: { 'Accept-Encoding': 'br, gzip' },
      });
      assert.equal(res.status, 200);
      assert.equal(res.headers.get('content-encoding'), 'br');
      assert.equal(res.headers.get('cache-control'), 'no-cache');
      assert.equal(await res.text(), html);

      // 客户端拒绝压缩时交还调用方，由 sendFile 原样下发
      const identity = await fetch(`http://127.0.0.1:${port}/room/ABC123`, {
        headers: { 'Accept-Encoding': 'identity' },
      });
      assert.equal(identity.headers.get('content-encoding'), null);
      assert.equal(await identity.text(), html);
    } finally {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
