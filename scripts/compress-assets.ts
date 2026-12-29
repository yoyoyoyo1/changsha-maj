/**
 * 构建期预压缩静态资源。
 *
 * 为 dist/ 下可压缩的文件生成 `.br`（Brotli）与 `.gz`（Gzip）兄弟文件，
 * 由 server/staticCompression.ts 在运行时按客户端 Accept-Encoding 协商下发。
 *
 * 相比运行时压缩，预压缩有三个优势：
 *   1. CPU 成本在构建期一次性付清，线上零压缩开销；
 *   2. 内容哈希产物本身不可变，压缩结果也可以放心长缓存；
 *   3. 二进制资源（GLB 等）压缩一次即可，避免每次请求重复压缩大文件。
 */
import { readFileSync, writeFileSync, statSync, readdirSync, existsSync } from 'node:fs';
import { join, extname, relative, resolve } from 'node:path';
import { gzipSync, brotliCompressSync, constants } from 'node:zlib';

/** 文本类资源：Brotli 质量 11 压缩比最好，构建耗时可接受。 */
const TEXT_EXTENSIONS = new Set([
  '.js', '.mjs', '.css', '.html', '.json', '.svg', '.webmanifest', '.txt', '.map', '.wasm',
]);
/** 二进制类资源：质量 9 在压缩率与构建耗时之间取平衡。 */
const BINARY_EXTENSIONS = new Set(['.glb', '.gltf']);
/** 本身已压缩的格式，压缩收益极低，直接跳过。 */
const SKIP_EXTENSIONS = new Set([
  '.png', '.jpg', '.jpeg', '.gif', '.webp', '.avif', '.ico', '.woff', '.woff2', '.ttf', '.eot',
  '.br', '.gz', '.zip', '.mp3', '.mp4', '.webm',
]);
/** 压缩后至少要省下这个比例才值得落盘。 */
const MIN_SAVING_RATIO = 0.03;

const DIST_DIR = resolve(process.argv[2] ?? 'dist');
const BROTLI_QUALITY_TEXT = 11;
const BROTLI_QUALITY_BINARY = 9;
const GZIP_LEVEL = 9;

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(full));
    else if (entry.isFile()) out.push(full);
  }
  return out;
}

interface Result {
  file: string;
  original: number;
  br: number;
  gz: number;
}

function compressFile(path: string): Result | null {
  const ext = extname(path).toLowerCase();
  if (SKIP_EXTENSIONS.has(ext)) return null;
  const isText = TEXT_EXTENSIONS.has(ext);
  const isBinary = BINARY_EXTENSIONS.has(ext);
  if (!isText && !isBinary) return null;

  const original = readFileSync(path);
  if (original.length === 0) return null;

  const brQuality = isText ? BROTLI_QUALITY_TEXT : BROTLI_QUALITY_BINARY;
  const br = brotliCompressSync(original, {
    params: {
      [constants.BROTLI_PARAM_QUALITY]: brQuality,
      [constants.BROTLI_PARAM_SIZE_HINT]: original.length,
    },
  });
  const gz = gzipSync(original, { level: GZIP_LEVEL });

  // 任一格式收益不足则不落盘，避免为几乎不可压缩的文件增加体积与复杂度。
  const worthBr = br.length <= original.length * (1 - MIN_SAVING_RATIO);
  const worthGz = gz.length <= original.length * (1 - MIN_SAVING_RATIO);
  if (!worthBr && !worthGz) return null;

  if (worthBr) writeFileSync(`${path}.br`, br);
  if (worthGz) writeFileSync(`${path}.gz`, gz);

  return {
    file: relative(DIST_DIR, path),
    original: original.length,
    br: worthBr ? br.length : original.length,
    gz: worthGz ? gz.length : original.length,
  };
}

if (!existsSync(DIST_DIR)) {
  console.error(`找不到构建产物目录: ${DIST_DIR}，请先执行 npm run build`);
  process.exit(1);
}

const started = Date.now();
const results: Result[] = [];
for (const file of walk(DIST_DIR)) {
  const r = compressFile(file);
  if (r) results.push(r);
}

results.sort((a, b) => b.original - a.original);
const totalOriginal = results.reduce((s, r) => s + r.original, 0);
const totalBr = results.reduce((s, r) => s + r.br, 0);
const totalGz = results.reduce((s, r) => s + r.gz, 0);

console.log('预压缩产物:');
for (const r of results) {
  const brSaved = r.original > 0 ? ((1 - r.br / r.original) * 100).toFixed(1) : '0.0';
  console.log(
    `  ${r.file.padEnd(46)} ${(r.original / 1024).toFixed(1).padStart(8)} KB` +
      ` -> br ${(r.br / 1024).toFixed(1).padStart(8)} KB (${brSaved}%)` +
      ` | gz ${(r.gz / 1024).toFixed(1).padStart(8)} KB`,
  );
}
console.log(
  `合计 ${(totalOriginal / 1024).toFixed(1)} KB -> br ${(totalBr / 1024).toFixed(1)} KB` +
    ` | gz ${(totalGz / 1024).toFixed(1)} KB，耗时 ${((Date.now() - started) / 1000).toFixed(1)}s`,
);
