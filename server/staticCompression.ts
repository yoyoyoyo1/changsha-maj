/**
 * 按客户端 Accept-Encoding 协商下发预压缩静态资源。
 *
 * 构建期由 scripts/compress-assets.ts 生成 `.br` / `.gz` 兄弟文件；
 * 本中间件在命中这些兄弟文件时直接以对应 Content-Encoding 回应，
 * 线上不再做任何压缩运算，CPU 开销为零。
 */
import { createReadStream, existsSync, statSync } from 'node:fs';
import { extname, join, normalize, resolve, sep } from 'node:path';
import type { Request, RequestHandler, Response } from 'express';

/** 预压缩文件扩展名到 Content-Encoding 的映射，按优先级从高到低。 */
const ENCODING_VARIANTS: ReadonlyArray<{ ext: '.br' | '.gz'; encoding: 'br' | 'gzip' }> = [
  { ext: '.br', encoding: 'br' },
  { ext: '.gz', encoding: 'gzip' },
];

export interface EncodingPreference {
  br: number;
  gzip: number;
  identity: number;
}

/**
 * 解析 Accept-Encoding，返回各编码的质量值（0 表示不可接受）。
 *
 * 规则遵循 RFC 9110：
 *   - 缺省或无法解析时视为仅接受 identity；
 *   - `*` 为未列出的编码兜底，但显式列出的编码优先；
 *   - 显式 q=0 表示完全不接受该编码。
 */
export function parseAcceptEncoding(header: string | undefined): EncodingPreference {
  const none: EncodingPreference = { br: 0, gzip: 0, identity: 0 };
  if (!header || !header.trim()) {
    none.identity = 1;
    return none;
  }

  const weights = new Map<string, number>();
  let wildcard: number | null = null;
  let identity: number | null = null;

  for (const part of header.split(',')) {
    const token = part.trim();
    if (!token) continue;
    const [rawName, ...params] = token.split(';');
    const name = rawName.trim().toLowerCase();
    if (!name) continue;

    let q = 1;
    for (const param of params) {
      const [pk, pv] = param.split('=').map((s) => s?.trim().toLowerCase() ?? '');
      if (pk === 'q') {
        const parsed = Number.parseFloat(pv);
        q = Number.isFinite(parsed) ? Math.min(1, Math.max(0, parsed)) : 0;
      }
    }

    if (name === '*') wildcard = q;
    else if (name === 'identity') identity = q;
    else weights.set(name, q);
  }

  const br = weights.has('br') ? weights.get('br')! : (wildcard ?? 0);
  const gzip = weights.has('gzip') ? weights.get('gzip')! : (wildcard ?? 0);
  // identity 未显式声明时按 RFC 默认可接受（q=1），除非被显式置 0。
  const idQuality = identity ?? (wildcard ?? 1);
  return { br, gzip, identity: idQuality };
}

/**
 * 依据客户端偏好挑选预压缩变体。
 *
 * 返回 null 表示客户端不接受任何压缩编码，应回退到原始文件。
 * 同等质量时优先 Brotli（体积更小）。
 */
export function negotiateEncoding(
  header: string | undefined,
  available: ReadonlyArray<'br' | 'gzip'>,
): 'br' | 'gzip' | null {
  const pref = parseAcceptEncoding(header);
  if (pref.br <= 0 && pref.gzip <= 0) return null;

  const candidates: Array<'br' | 'gzip'> = [];
  if (pref.br > 0 && available.includes('br')) candidates.push('br');
  if (pref.gzip > 0 && available.includes('gzip')) candidates.push('gzip');
  if (!candidates.length) return null;

  // 只有在 quality 相同时才让 Brotli 优先，避免低质量 Brotli 反超高质量 Gzip。
  if (candidates.length === 2 && pref.gzip > pref.br) return 'gzip';
  return candidates[0];
}

/** 常见静态资源的 MIME 映射；未命中时交由 Express 推断。 */
const MIME_TYPES: Record<string, string> = {
  '.js': 'application/javascript; charset=UTF-8',
  '.mjs': 'application/javascript; charset=UTF-8',
  '.css': 'text/css; charset=UTF-8',
  '.html': 'text/html; charset=UTF-8',
  '.json': 'application/json; charset=UTF-8',
  '.svg': 'image/svg+xml',
  '.webmanifest': 'application/manifest+json',
  '.wasm': 'application/wasm',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.txt': 'text/plain; charset=UTF-8',
  '.map': 'application/json; charset=UTF-8',
  '.ico': 'image/x-icon',
  '.png': 'image/png',
};

export interface PrecompressedStaticOptions {
  /** 静态资源根目录（通常是 dist/）。 */
  rootDir: string;
  /** 额外跳过压缩协商的路径前缀，例如 ['/api', '/ws']。 */
  skipPrefixes?: readonly string[];
  /**
   * 缓存策略回调。返回 null 表示不设置 Cache-Control，由下游或浏览器默认处理。
   * 必须与 express.static 的规则保持一致，避免 index.html / sw.js 被误设成长缓存。
   */
  resolveCacheControl?: (filePath: string) => string | null;
}

/**
 * 若目标文件存在预压缩变体且客户端接受，则直接下发压缩体并返回 true。
 *
 * 供中间件与 SPA 回退共用，保证「首页 HTML」等非静态路径也能命中预压缩产物。
 */
export function trySendPrecompressed(
  req: Request,
  res: Response,
  filePath: string,
  cacheControl: string | null,
): boolean {
  const available: Array<'br' | 'gzip'> = [];
  for (const variant of ENCODING_VARIANTS) {
    if (existsSync(filePath + variant.ext)) available.push(variant.encoding);
  }
  if (!available.length) return false;

  const chosen = negotiateEncoding(req.headers['accept-encoding'], available);
  if (!chosen) return false;

  const variant = ENCODING_VARIANTS.find((v) => v.encoding === chosen)!;
  const compressedPath = filePath + variant.ext;
  let stats: ReturnType<typeof statSync>;
  try {
    stats = statSync(compressedPath);
  } catch {
    return false;
  }
  if (!stats.isFile()) return false;

  const mime = MIME_TYPES[extname(filePath).toLowerCase()];
  res.setHeader('Content-Encoding', chosen);
  res.setHeader('Vary', 'Accept-Encoding');
  res.setHeader('Content-Length', String(stats.size));
  if (cacheControl) res.setHeader('Cache-Control', cacheControl);
  if (mime) res.setHeader('Content-Type', mime);
  // 预压缩响应按整份下发，不提供 Range 语义。
  res.removeHeader('Accept-Ranges');
  res.setHeader('ETag', `W/"${stats.size.toString(16)}-${stats.mtimeMs.toString(16)}"`);

  if (req.method === 'HEAD') {
    res.status(200).end();
    return true;
  }

  res.status(200);
  const stream = createReadStream(compressedPath);
  stream.on('error', () => {
    if (!res.headersSent) res.destroy();
    else res.destroy();
  });
  stream.pipe(res);
  return true;
}

/**
 * 构造预压缩静态资源中间件。
 *
 * 仅在同名 `.br` / `.gz` 兄弟文件存在时接管响应；其余请求直接放行，
 * 由后续的 express.static 处理，因此不会改变既有路由行为。
 */
export function precompressedStatic(options: PrecompressedStaticOptions): RequestHandler {
  const root = resolve(options.rootDir);
  const rootPrefix = root.endsWith(sep) ? root : root + sep;
  const skipPrefixes = options.skipPrefixes ?? [];

  return (req: Request, res: Response, next: () => void) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      next();
      return;
    }
    if (skipPrefixes.some((prefix) => req.path.startsWith(prefix))) {
      next();
      return;
    }

    // 只取查询串之前的路径部分，避免 ?v=xxx 参与文件解析。
    const rawPath = req.path.split('?')[0];
    let decoded: string;
    try {
      decoded = decodeURIComponent(rawPath);
    } catch {
      next();
      return;
    }
    if (decoded.includes('\0')) {
      next();
      return;
    }

    const target = resolve(join(root, normalize(decoded)));
    // 防目录穿越：目标必须落在 root 之内。
    if (target !== root && !target.startsWith(rootPrefix)) {
      next();
      return;
    }

    // 目录请求解析到其下的 index.html，使首页也能命中预压缩产物。
    let filePath = target;
    if (existsSync(filePath) && statSync(filePath).isDirectory()) {
      filePath = join(filePath, 'index.html');
    }

    const sent = trySendPrecompressed(
      req,
      res,
      filePath,
      options.resolveCacheControl?.(filePath) ?? null,
    );
    if (!sent) {
      next();
      return;
    }
  };
}
