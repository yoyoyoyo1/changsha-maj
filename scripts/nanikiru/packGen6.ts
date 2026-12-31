/**
 * Gen 6 ExIt 零 PPO Colab 纯 Node 打包器（无需本地 Python，直接产出即传即跑压缩包 + 一键 Colab 脚本）：
 * - 打包内容：src/mahjong-core、src/shared、scripts/nanikiru/{exitBridge,table}.ts、training/gen6/*.py、models/gen42/ FP16 三片；
 * - 生成文件：
 *   1) build/nanikiru/colab/gen6/Gen6-ExIt-Bundle.zip (~14.8 MB，内置 Gen 4.2 基准权重，零云盘找权重)；
 *   2) build/nanikiru/colab/gen6/run_gen6_colab.py（贴进 Colab 单单元格即可跑完 4 门禁 + 冒烟 + 3 代零 PPO 专家迭代 + 导出回传包）。
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { deflateRawSync } from 'node:zlib';

const ROOT = resolve(process.cwd());
const OUT_DIR = resolve(process.argv[2] ?? 'build/nanikiru/colab/gen6');

// 标准 IEEE 802.3 CRC-32 表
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

/** 构造标准 PKZIP（支持 DEFLATE 与 STORED，完全兼容 Python zipfile 与各平台解压器）。 */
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
    lfh.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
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

function walkFiles(dir: string, predicate: (relPosix: string) => boolean): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      if (name === '__pycache__' || name === 'node_modules') continue;
      out.push(...walkFiles(full, predicate));
    } else {
      const rel = relative(ROOT, full).replace(/\\/g, '/');
      if (predicate(rel)) out.push(rel);
    }
  }
  return out.sort();
}

const COLAB_SCRIPT_TEMPLATE = `#@title Gen 6.1 ExIt 零 PPO 全闭环训练（解耦盲打 Q 拟合 + ValTrueGain 无偏门控 + 自动复用云盘 Stage 0）
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 可选参数（保持 0 即自动按 L4 / A100 显存匹配最佳档位）
ITERS = 1                  # Gen 6.3 (4.1底座+高杠杆M=6)：1代总耗时 ~45-50 分钟并自动出 4,096 局终检；若明显涨分可改 2 续跑
CF_STATES_PER_ITER = 0     # 0=自动（L4: 28,000 纯高杠杆关键态/代；A100: 42,000/代）
WALL_SHUFFLES = 0          # 0=自动（M=6 同牌墙 6 次洗牌，方差砍半，配合 K<=6 与 44 步 ~83% 终局比）
GEN6_BUNDLE_HASH = "@HASH@"

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
_gpu = torch.cuda.get_device_name(0)
_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"设备: {_gpu} ({_vram:.1f} GB) | PyTorch: {torch.__version__}")

_drive = Path("/content/drive/MyDrive")
if not _drive.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

_src_zip = _drive / "Gen6-ExIt-Bundle.zip"
if not _src_zip.is_file():
    raise FileNotFoundError(f"请先将 Gen6-ExIt-Bundle.zip 上传到 Google Drive 根目录: {_src_zip}")

_work = Path("/content/gen6") / GEN6_BUNDLE_HASH[:12]
_work.mkdir(parents=True, exist_ok=True)
_local_zip = _work / _src_zip.name
shutil.copyfile(_src_zip, _local_zip)
_actual = hashlib.sha256(_local_zip.read_bytes()).hexdigest()
if _actual != GEN6_BUNDLE_HASH:
    raise ValueError(f"Gen6-ExIt-Bundle.zip SHA-256 不匹配: got={_actual} expected={GEN6_BUNDLE_HASH}")
with zipfile.ZipFile(_local_zip) as _zf:
    _zf.extractall(_work)

# 安装 Node 24 与 ONNX / ONNXRuntime（优先 GPU 版，若驱动不匹配则无缝回退标准版）
_node_ver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(_node_ver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17"], check=True)
try:
    import onnxruntime as _ort
    if "CUDAExecutionProvider" not in _ort.get_available_providers():
        raise ImportError("need gpu ort")
except ImportError:
    _rc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu>=1.20"]).returncode
    if _rc != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime>=1.20"], check=True)

# 预构建 88MB 单色查表，供全部 Node 工作进程零拷贝共享
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=_work, check=True)

_env = os.environ.copy()
_env["PYTHONPATH"] = f"{_work}/training/gen6"
_is_a100 = _vram >= 35
_workers = max(4, min(12 if _is_a100 else 10, (os.cpu_count() or 8) - 2))
_cf_n = CF_STATES_PER_ITER if CF_STATES_PER_ITER > 0 else (42000 if _is_a100 else 28000)
_shuf = WALL_SHUFFLES if WALL_SHUFFLES > 0 else 6
_batch = 2048 if _is_a100 else 1024
_max_steps = 44
_out = _drive / "changsha-maj" / ("gen63-41base-" + GEN6_BUNDLE_HASH[:12])

# 仅复用同源 4.1 底座的 Stage 0（绝不误用旧版 4.2 底座与缓存！）
_s0_reuse = None
_maj_root = _drive / "changsha-maj"
if _maj_root.is_dir():
    _cands = sorted(
        [p for p in _maj_root.glob("gen63-41base-*/stage0_best.pt") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if _cands:
        _s0_reuse = _cands[0]
        print(f"自动命中同源 4.1 底座 Stage 0（零等待直入 Iter 1）: {_s0_reuse}")

def _run(cmd):
    with subprocess.Popen(
        cmd, cwd=_work, env=_env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    ) as _p:
        for _line in _p.stdout:
            print(_line, end="", flush=True)
        if _p.wait():
            raise subprocess.CalledProcessError(_p.returncode, cmd)

print(
    f"=== 启动 Gen 6.3 (Gen 4.1底座 + 高杠杆 M={_shuf}) 零 PPO 训练 | 2 鸟 | iters={ITERS} × {_cf_n:,} 高杠杆态 | "
    f"workers={_workers} batch={_batch} | 输出={_out} ==="
)

# 0) 首次启动先跑 4 道硬门禁 + 25 秒全链路冒烟（断连续跑自动跳过）
if not (_out / "stage0_best.pt").is_file() and not (_out / "train_state.json").is_file():
    _run([sys.executable, "-u", "training/gen6/test_gates.py"])
    with tempfile.TemporaryDirectory(dir=_work) as _sm:
        _run([
            sys.executable, "-u", "training/gen6/train.py",
            "--teacher-dir", str(_work / "models" / "gen41"),
            "--out", _sm + "/smoke",
            "--high-leverage",
            "--smoke",
        ])
else:
    print(f"检测到云盘断点 ({_out})，跳过门禁与冒烟无缝续训！")

# 1) 正式 Stage 0 (从 Gen 4.1 u574 迁入 V7 Target-Aware) + 高杠杆 M=6 无偏反事实迭代 + 4096 局盲测
_train_cmd = [
    sys.executable, "-u", "training/gen6/train.py",
    "--teacher-dir", str(_work / "models" / "gen41"),
    "--out", str(_out),
    "--s0-updates", "24",
    "--s0-games", "1024",
    "--s0-epochs", "2",
    "--s0-eval-deals", "256",
    "--iters", str(ITERS),
    "--ov-games", "20480",
    "--cf-states-per-iter", str(_cf_n),
    "--chunk-games", "320",
    "--wall-shuffles", str(_shuf),
    "--crn-max-steps", str(_max_steps),
    "--high-leverage",
    "--sl-epochs", "6",
    "--sl-lr", "1.8e-4",
    "--batch", str(_batch),
    "--fast-deals", "128",
    "--eval-deals", "384",
    "--holdout-deals", "512",
    "--workers", str(_workers),
    "--resume",
]
if _s0_reuse is not None:
    _train_cmd += ["--stage0-from", str(_s0_reuse)]
_run(_train_cmd)
print("=== Gen 6.3 (4.1底座 + 高杠杆 M=6) 全闭环完成！终极回传包（解压至项目根目录即启用 models/gen6/）:", _out / "Gen6-return.zip")
`;

function main() {
  mkdirSync(OUT_DIR, { recursive: true });

  const relFiles = [
    ...walkFiles(join(ROOT, 'src', 'mahjong-core'), (r) => (r.endsWith('.ts') && !r.endsWith('.test.ts')) || r.endsWith('.wasm')),
    ...walkFiles(join(ROOT, 'src', 'shared'), (r) => r.endsWith('.ts') && !r.endsWith('.test.ts')),
    'scripts/nanikiru/exitBridge.ts',
    'scripts/nanikiru/table.ts',
    ...walkFiles(join(ROOT, 'training', 'gen6'), (r) => r.endsWith('.py')),
  ];

  const uniq = Array.from(new Set(relFiles)).sort();
  const entries: ZipEntry[] = [
    { name: 'package.json', data: Buffer.from('{"name":"changsha-gen6-exit","type":"module"}\n', 'utf8') },
  ];
  for (const rel of uniq) {
    const data = readFileSync(join(ROOT, rel));
    // 已压缩/二进制 ONNX 分片与 Wasm 不重复压缩，秒打秒解
    const store = rel.includes('Model_PPO.onnx') || rel.endsWith('.wasm');
    entries.push({ name: rel, data, store });
  }

  // 打入 Gen 4.1 (u574) 三片 ONNX 权重至包内 models/gen41/ 作为冷启老师与盲测基准
  const gen41Files = walkFiles(join(ROOT, 'build', 'models-backup', 'gen4'), (r) => r.includes('Model_PPO.onnx') || r.endsWith('model.json'));
  if (gen41Files.length < 2) {
    throw new Error('找不到 build/models-backup/gen4/ 下的 Gen 4.1 权重文件');
  }
  for (const rel of gen41Files) {
    const data = readFileSync(join(ROOT, rel));
    const fname = rel.split('/').pop()!;
    entries.push({
      name: `models/gen41/${fname}`,
      data,
      store: fname.includes('Model_PPO.onnx'),
    });
  }

  const zipBuf = buildZip(entries);
  const zipPath = join(OUT_DIR, 'Gen6-ExIt-Bundle.zip');
  writeFileSync(zipPath, zipBuf);

  const sha256 = createHash('sha256').update(zipBuf).digest('hex');
  const scriptPath = join(OUT_DIR, 'run_gen6_colab.py');
  writeFileSync(scriptPath, COLAB_SCRIPT_TEMPLATE.replace('@HASH@', sha256), 'utf8');

  console.log(`已生成 Gen 6 ExIt 零 PPO 训练包: ${zipPath}`);
  console.log(`  文件数: ${entries.length} | 体积: ${(zipBuf.length / (1024 * 1024)).toFixed(2)} MB | SHA-256: ${sha256}`);
  console.log(`已生成一键 Colab 脚本: ${scriptPath}`);
}

main();
