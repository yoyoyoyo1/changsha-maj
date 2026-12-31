/**
 * 岳麓茶馆 · 长沙麻将「精简畅玩版」一键打包器：
 * - 剔除所有重复与研发冗余（不打 build/ 4.5GB、node_modules/ 240MB、.git/、hardware/、training/、public/ 重复资源、前端源码与单测）；
 * - 使用 esbuild 将服务端 + express + ws + mahjong-core 编译为独立 server.mjs + policyWorker.mjs（零 npm install）；
 * - 仅保留 dist/ + models/gen42/ (+ 未来 models/gen6/) + pureOnnxKernel.wasm + 一键启动脚本；
 * - 产出 build/release/changsha-maj-playable.zip (~15MB)，朋友电脑有 Node.js 20+ 解压双击即可开玩。
 */
import { createHash } from 'node:crypto';
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { deflateRawSync } from 'node:zlib';
import * as esbuild from 'esbuild';

const ROOT = resolve(process.cwd());
const RELEASE_DIR = resolve(process.argv[2] ?? 'build/release');
const STAGE_DIR = join(RELEASE_DIR, 'changsha-maj');
const ZIP_PATH = join(RELEASE_DIR, 'changsha-maj-playable.zip');

// IEEE 802.3 CRC-32
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[i] = c >>> 0;
}
function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

interface ZipEntry {
  name: string;
  data: Buffer;
  store?: boolean;
}

function buildZip(entries: ZipEntry[]): Buffer {
  const localParts: Buffer[] = [];
  const centralParts: Buffer[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name.replace(/\\/g, '/'), 'utf8');
    const raw = entry.data;
    const crc = crc32(raw);
    const useStore = Boolean(entry.store) || raw.length < 64;
    const comp = useStore ? raw : deflateRawSync(raw, { level: 6 });
    const method = useStore ? 0 : 8;

    const lfh = Buffer.alloc(30);
    lfh.writeUInt32LE(0x04034b50, 0);
    lfh.writeUInt16LE(20, 4);
    lfh.writeUInt16LE(0x0800, 6);
    lfh.writeUInt16LE(method, 8);
    lfh.writeUInt16LE(0, 10);
    lfh.writeUInt16LE(0x599e, 12);
    lfh.writeUInt32LE(crc, 14);
    lfh.writeUInt32LE(comp.length, 18);
    lfh.writeUInt32LE(raw.length, 22);
    lfh.writeUInt16LE(nameBuf.length, 26);
    lfh.writeUInt16LE(0, 28);
    localParts.push(lfh, nameBuf, comp);

    const cdh = Buffer.alloc(46);
    cdh.writeUInt32LE(0x02014b50, 0);
    cdh.writeUInt16LE(20, 4);
    cdh.writeUInt16LE(20, 6);
    cdh.writeUInt16LE(0x0800, 8);
    cdh.writeUInt16LE(method, 10);
    cdh.writeUInt16LE(0, 12);
    cdh.writeUInt16LE(0x599e, 14);
    cdh.writeUInt32LE(crc, 16);
    cdh.writeUInt32LE(comp.length, 20);
    cdh.writeUInt32LE(raw.length, 24);
    cdh.writeUInt16LE(nameBuf.length, 28);
    cdh.writeUInt16LE(0, 30);
    cdh.writeUInt16LE(0, 32);
    cdh.writeUInt16LE(0, 34);
    cdh.writeUInt16LE(0, 36);
    cdh.writeUInt32LE(0, 38);
    cdh.writeUInt32LE(offset, 42);
    centralParts.push(cdh, nameBuf);

    offset += lfh.length + nameBuf.length + comp.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);
  return Buffer.concat([...localParts, centralBuf, eocd]);
}

function walkAllFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) {
      out.push(...walkAllFiles(full));
    } else {
      out.push(full);
    }
  }
  return out.sort();
}

const LOCAL_ONLY_STUBS_PLUGIN: esbuild.Plugin = {
  name: 'local-playable-stubs',
  setup(build) {
    // 本地单机/局域网畅玩版不依赖云端 Postgres / Firebase Admin / Vite 开发服务
    build.onResolve(
      { filter: /^(firebase-admin(\/.*)?|drizzle-orm(\/.*)?|pg|vite)$/ },
      (args) => ({ path: args.path, namespace: 'local-stub' }),
    );
    build.onResolve({ filter: /src\/db\/(index|teahouseDb|schema)\.ts$/ }, (args) => ({
      path: args.path,
      namespace: 'local-db-stub',
    }));
    build.onLoad({ filter: /.*/, namespace: 'local-db-stub' }, () => ({
      contents: `
export const isSqlConfigured = () => false;
export const getDb = () => { throw new Error('本地畅玩版使用本地 JSON 存档'); };
export const createPool = getDb;
export const findUserById = async () => null;
export const findUserByUsername = async () => null;
export const listUsers = async () => [];
export const insertUser = async () => {};
export const updateUserProfile = async () => {};
export const updateUserStats = async () => {};
export const deleteUserById = async () => {};
export const insertSession = async () => {};
export const findSession = async () => null;
export const deleteSession = async () => {};
export const deleteExpiredSessions = async () => {};
export const listInviteCodes = async () => [];
export const findInviteCode = async () => null;
export const upsertInviteCode = async () => {};
export const insertPaipu = async () => {};
export const listPaipuByUser = async () => [];
export const prunePaipuForUser = async () => {};
export const resetAllUsersData = async () => {};
export const seedPresetInviteCodes = async () => {};
export const getSessionWithUser = async () => null;
export const upsertUser = async () => {};
export const findUnusedInviteCode = async () => null;
export const markInviteCodeUsed = async () => {};
export const countAdminUsers = async () => 0;
export const listAllUsers = async () => [];
export const insertPaipuRecord = async () => {};
export const listUserPaipuRecords = async () => [];
export const clearAllData = async () => {};
`,
      loader: 'js',
    }));
    build.onLoad({ filter: /.*/, namespace: 'local-stub' }, (args) => {
      if (args.path.startsWith('firebase-admin')) {
        return {
          contents: `
export const getApps = () => [{}];
export const getApp = () => ({});
export const initializeApp = () => ({});
export const getAuth = () => ({
  verifyIdToken: async () => { throw new Error('本地畅玩版未启用云端 Firebase 登录，请使用游客/账号登录'); },
});
`,
          loader: 'js',
        };
      }
      if (args.path === 'vite') {
        return {
          contents: `export const createServer = async () => { throw new Error('production static mode'); };`,
          loader: 'js',
        };
      }
      return {
        contents: `
const noop = () => ({
  primaryKey: () => noop(),
  notNull: () => noop(),
  unique: () => noop(),
  default: () => noop(),
  defaultNow: () => noop(),
  $type: () => noop(),
  references: () => noop(),
});
export const pgTable = () => ({});
export const text = noop;
export const integer = noop;
export const bigint = noop;
export const boolean = noop;
export const timestamp = noop;
export const jsonb = noop;
export const serial = noop;
export const varchar = noop;
export const primaryKey = noop;
export const index = noop;
export const uniqueIndex = noop;
export const eq = noop;
export const and = noop;
export const asc = noop;
export const desc = noop;
export const gt = noop;
export const lte = noop;
export const inArray = noop;
export const sql = () => ({});
export const drizzle = () => { throw new Error('本地畅玩版使用本地 JSON 存档，未启用 PostgreSQL'); };
export class Pool { constructor() { throw new Error('本地畅玩版未启用 PostgreSQL'); } }
`,
        loader: 'js',
      };
    });

    // 重写 Worker 脚本扩展名：./policyWorker.ts -> ./policyWorker.mjs
    build.onLoad({ filter: /nodePolicy\.ts$/ }, (args) => {
      const src = readFileSync(args.path, 'utf8').replaceAll(
        "new URL('./policyWorker.ts', import.meta.url)",
        "new URL('./policyWorker.mjs', import.meta.url)",
      );
      return { contents: src, loader: 'ts' };
    });
  },
};

const START_BAT = `@echo off
chcp 65001 >nul
title 岳麓茶馆 · 3D 长沙麻将
cd /d "%~dp0"

where node >nul 2>nul
if errorlevel 1 (
  echo [错误] 未检测到 Node.js！请先安装 Node.js 20 或更高版本：https://nodejs.org/
  pause
  exit /b 1
)

set NODE_ENV=production
if "%PORT%"=="" set PORT=3000

echo ==================================================
echo   岳麓茶馆 · 3D 长沙麻将（精简畅玩版）正在启动...
echo   本机访问：http://localhost:%PORT%
echo   局域网联机：发 http://你的局域网IP:%PORT% 给同 Wi-Fi 朋友
echo   关闭本窗口即退出游戏服务
echo ==================================================
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:%PORT%"
node server.mjs
pause
`;

const START_SH = `#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if ! command -v node >/dev/null 2>&1; then
  echo "[错误] 未检测到 Node.js，请先安装 Node.js 20+ (https://nodejs.org/)"
  exit 1
fi
export NODE_ENV=production
export PORT="\${PORT:-3000}"
echo "岳麓茶馆 · 3D 长沙麻将启动中: http://localhost:\${PORT}"
(sleep 2 && (open "http://localhost:\${PORT}" 2>/dev/null || xdg-open "http://localhost:\${PORT}" 2>/dev/null || true)) &
exec node server.mjs
`;

const README_TXT = `岳麓茶馆 · 3D 长沙麻将（精简畅玩版）
========================================

1. 环境要求
   - 安装 Node.js 20 / 22 / 24（官网 https://nodejs.org/ 下载 LTS 一路下一步即可）
   - 无需 npm install，无需配置数据库，解压即玩！

2. 启动方式
   - Windows：双击「启动游戏.bat」，自动打开浏览器 http://localhost:3000
   - macOS / Linux：终端执行 ./start.sh 或 NODE_ENV=production node server.mjs

3. 登录与邀请码
   - 可直接点「游客/快速试玩」进局，或使用预设邀请码注册本地账号：
     YUELU-2026 / CHANGSHA-888 / MAHJONG-CAT1 / MAHJONG-CAT2 / TEAHOUSE-VIP

4. 局域网和朋友一起打
   - 只要在同一个 Wi-Fi / 局域网下，把 http://<你的电脑局域网IP>:3000 发给朋友手机或电脑浏览器即可联机开房。

5. 内置 AI 与复盘说明
   - 默认内置 2 鸟实测最强模型 Gen 4.1 (u574) + 满血 AI 牌谱复盘教练（支持点炮率、预期分差、对手听牌/大胡威胁、保 258 将与全求人提醒）。
   - 如需切换模型，可替换 models/ 下的模型目录并重启生效。
`;

async function main() {
  const distIndex = join(ROOT, 'dist', 'index.html');
  if (!existsSync(distIndex)) {
    throw new Error('缺少 dist/index.html，请先执行 npm run build');
  }

  rmSync(STAGE_DIR, { recursive: true, force: true });
  mkdirSync(STAGE_DIR, { recursive: true });

  const cjsBanner = [
    "import { createRequire as __cr } from 'node:module';",
    "import { fileURLToPath as __fup } from 'node:url';",
    "import { dirname as __dn } from 'node:path';",
    'const require = __cr(import.meta.url);',
    'const __filename = __fup(import.meta.url);',
    'const __dirname = __dn(__filename);',
  ].join('\n');

  // 1) 编译打包独立 server.mjs（含 express + ws + mahjong-core，零 node_modules）
  await esbuild.build({
    entryPoints: [join(ROOT, 'server.ts')],
    outfile: join(STAGE_DIR, 'server.mjs'),
    bundle: true,
    platform: 'node',
    format: 'esm',
    target: 'node20',
    minify: true,
    banner: { js: cjsBanner },
    plugins: [LOCAL_ONLY_STUBS_PLUGIN],
  });

  // 2) 编译打包独立 policyWorker.mjs（AI 推理 + 查表构建独立线程）
  await esbuild.build({
    entryPoints: [join(ROOT, 'src', 'mahjong-core', 'inference', 'policyWorker.ts')],
    outfile: join(STAGE_DIR, 'policyWorker.mjs'),
    bundle: true,
    platform: 'node',
    format: 'esm',
    target: 'node20',
    minify: true,
  });

  // 3) 拷贝 Wasm SIMD128 内核（1.8 KB）
  cpSync(
    join(ROOT, 'src', 'mahjong-core', 'inference', 'pureOnnxKernel.wasm'),
    join(STAGE_DIR, 'pureOnnxKernel.wasm'),
  );

  // 4) 拷贝前端构建产物 dist/（已内含 public/ 全部静态资源，无重复）
  cpSync(join(ROOT, 'dist'), join(STAGE_DIR, 'dist'), { recursive: true });

  // 5) 拷贝当前启用的最优 AI 模型权重（按 gen41 -> gen6 -> gen42 优先级单选，零重复占用空间）
  const activeModelDir =
    (['gen41', 'gen6', 'gen42'] as const).find((d) => existsSync(join(ROOT, 'models', d, 'model.json'))) ?? 'gen42';
  const srcModelDir = join(ROOT, 'models', activeModelDir);
  if (existsSync(srcModelDir)) {
    const dstModelDir = join(STAGE_DIR, 'models', activeModelDir);
    mkdirSync(dstModelDir, { recursive: true });
    for (const f of readdirSync(srcModelDir)) {
      if (f === 'model.json' || f.startsWith('Model_PPO.onnx')) {
        cpSync(join(srcModelDir, f), join(dstModelDir, f));
      }
    }
  }

  // 6) 写入一键启动脚本与游玩说明
  writeFileSync(join(STAGE_DIR, '启动游戏.bat'), START_BAT.replace(/\r?\n/g, '\r\n'), 'utf8');
  writeFileSync(join(STAGE_DIR, 'start.sh'), START_SH.replace(/\r?\n/g, '\n'), 'utf8');
  writeFileSync(join(STAGE_DIR, '游玩说明.txt'), README_TXT.replace(/\r?\n/g, '\r\n'), 'utf8');

  // 7) 打包为干净单层目录 ZIP
  const allFiles = walkAllFiles(STAGE_DIR);
  const entries: ZipEntry[] = allFiles.map((full) => {
    const rel = 'changsha-maj/' + relative(STAGE_DIR, full).replace(/\\/g, '/');
    const data = readFileSync(full);
    const store = rel.includes('Model_PPO.onnx') || rel.endsWith('.wasm') || rel.endsWith('.png') || rel.endsWith('.glb');
    return { name: rel, data, store };
  });

  const zipBuf = buildZip(entries);
  writeFileSync(ZIP_PATH, zipBuf);
  const sha = createHash('sha256').update(zipBuf).digest('hex');

  const rawTotal = allFiles.reduce((s, f) => s + statSync(f).size, 0);
  console.log(`已生成精简畅玩版: ${ZIP_PATH}`);
  console.log(`  文件数: ${entries.length} | 解压体积: ${(rawTotal / 1048576).toFixed(2)} MB | ZIP 体积: ${(zipBuf.length / 1048576).toFixed(2)} MB`);
  console.log(`  SHA-256: ${sha}`);
}

main().catch((err) => {
  console.error('[packPlayable] failed:', err);
  process.exit(1);
});
