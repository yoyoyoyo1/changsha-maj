"""打包 Gen 5.1 元认知自适应搜索标定 Colab 纯代码包（自动检索云盘 Gen 5.0 best_ppo.pt / Gen5.0-return.zip）。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pack_v4 import INCLUDE_DIRS, INCLUDE_FILES

SETUP = '''#@title 单元格 1：解压 Gen 5.1 代码包 + 自动检索云盘 Gen 5.0 旗舰权重
from pathlib import Path
from google.colab import drive
import hashlib, os, shutil, subprocess, sys, zipfile, torch

# 留空自动检索云盘最新 Gen 5.0 best_ppo.pt / Gen5.0-return.zip；也可手动指定路径
GEN5_WEIGHT_ON_DRIVE = ""

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
print("设备:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive")
source = drive_root / "Gen5.1-MetaCog-Bundle.zip"
expected = "@HASH@"
work = Path("/content/gen51") / expected[:12]
work.mkdir(parents=True, exist_ok=True)
local = work / source.name
shutil.copyfile(source, local)
if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
    raise ValueError("训练包 SHA-256 不匹配")
with zipfile.ZipFile(local) as archive:
    archive.extractall(work)

gen5_local = work / "weights" / "gen5_best.pt"
gen5_local.parent.mkdir(parents=True, exist_ok=True)
chosen = Path(GEN5_WEIGHT_ON_DRIVE) if GEN5_WEIGHT_ON_DRIVE.strip() else None
if chosen is None:
    search_root = drive_root / "changsha-maj"
    cands = []
    if search_root.is_dir():
        for p in search_root.rglob("best_ppo.pt"):
            try:
                m = torch.load(p, map_location="cpu", weights_only=True)
                if not m.get("smoke", False) and m.get("arch") == "gen5":
                    cands.append((int(m.get("update", 0)), p.stat().st_mtime, "pt", p))
            except Exception:
                pass
        for zp in search_root.rglob("Gen5.0-return.zip"):
            try:
                with zipfile.ZipFile(zp) as zf:
                    if "best_ppo.pt" in zf.namelist():
                        cands.append((0, zp.stat().st_mtime, "zip", zp))
            except Exception:
                pass
    if not cands:
        raise FileNotFoundError("未找到 Gen 5.0 的 best_ppo.pt 或 Gen5.0-return.zip，请等 Gen 5.0 跑出首个检查点或手动填写 GEN5_WEIGHT_ON_DRIVE")
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, kind, chosen = cands[0]
else:
    kind = "zip" if chosen.suffix.lower() == ".zip" else "pt"

print(f"加载 Gen 5.0 底座 ({kind}): {chosen}")
if kind == "zip":
    with zipfile.ZipFile(chosen) as zf:
        with zf.open("best_ppo.pt") as src_f, gen5_local.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
else:
    shutil.copyfile(chosen, gen5_local)

if shutil.which("node"):
    version = subprocess.check_output(["node", "-v"], text=True).strip()
else:
    version = "v0"
if int(version[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=work, check=True)

os.environ["PYTHONPATH"] = f"{work}/training/colab:{work}/training/ppo:" + os.environ.get("PYTHONPATH", "")
workers_auto = max(4, min(8, (os.cpu_count() or 6) - 2))
out = drive_root / "changsha-maj" / ("gen51-metacog-" + expected[:12])
cmd_base = [sys.executable, "-u", "training/ppo/gen51_metacog.py", "--gen5", str(gen5_local)]
print("输出目录:", out)

def run_live(command):
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
'''

RUN = '''#@title 单元格 2：一步到位闭环（Gen 5.1 阶段A+B -> Gen 5.1 蒸馏 Gen 2.5 -> Gen 2.5 重标 Gen 5.1 元认知）
import tempfile

# 1) 端到端冒烟（依次验证 Gen 5.1 + Gen 2.5 蒸馏 + pureOnnx.ts 校验）
with tempfile.TemporaryDirectory(dir=work) as smoke:
    run_live(cmd_base + ["--smoke", "--out", smoke + "/g51", "--opp-mode", "nn", "--opp-onnx", "models/gen2.4/Model_PPO.onnx"])
    run_live([sys.executable, "-u", "training/ppo/distill_gen25.py", "--teacher", smoke + "/g51/best_gen51.pt", "--out", smoke + "/g25", "--smoke"])

# 2) Step 1：用 gen2.4 跑 Gen 5.1 阶段 A+B（产出难例反哺强化后的主干 best_gen51.pt）
out_stage1 = out / "step1_gen51_with_gen24"
run_live(cmd_base + [
    "--out", str(out_stage1),
    "--games", "4000",
    "--recal-games", "2000",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", "models/gen2.4/Model_PPO.onnx",
    "--workers", str(workers_auto),
    "--epochs", "24",
    "--refine-hard",
    "--hard-gain-thr", "0.50",
    "--refine-epochs", "4",
    "--refine-eval-deals", "256",
])

# 3) Step 2：用强化后的 Gen 5.1 蒸馏极速推演对手 Gen 2.5（~10 万局 V5 对局 + 6×花色等变，约 12–16 分钟）
out_gen25 = out / "gen25"
run_live([
    sys.executable, "-u", "training/ppo/distill_gen25.py",
    "--teacher", str(out_stage1 / "best_gen51.pt"),
    "--out", str(out_gen25),
    "--updates", "30",
    "--rollout-steps", "100000",
    "--num-envs", "512",
    "--env-workers", str(workers_auto),
    "--eval-deals", "128",
    "--resume",
])

# 4) Step 3：固定强化后的 Gen 5.1 主干，用新鲜出炉的 Gen 2.5 重新精准标定 35 KB 元认知开关头（约 10 分钟）
gen25_onnx = out_gen25 / "models" / "gen2.5" / "Model_PPO.onnx"
run_live([
    sys.executable, "-u", "training/ppo/gen51_metacog.py",
    "--gen5", str(out_stage1 / "best_gen51.pt"),
    "--out", str(out),
    "--games", "2400",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(gen25_onnx),
    "--workers", str(workers_auto),
    "--epochs", "24",
    "--no-refine-hard",
])
print("全闭环完成！")
print("  1) Gen 5.1 最终包（已按 Gen 2.5 精准标定）:", out / "Gen5.1-return.zip")
print("  2) Gen 2.5 推演对手包（解压放 models/gen2.5/）:", out_gen25 / "Gen2.5-return.zip")
'''

ATTACH_AFTER_GEN5 = '''#@title 单元格 4（直接挂在 Gen 5.0 后面接力全闭环）：Gen 5.1 -> 蒸馏 Gen 2.5 -> Gen 2.5 重标 Gen 5.1
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 留空优先直接接力当前会话刚练完的 Gen 5.0 `out/best_ppo.pt`，否则自动搜索云盘最新 Gen 5.0 权重
GEN5_WEIGHT_ON_DRIVE = ""
GEN51_BUNDLE_HASH = "@HASH@"

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")

_g51_drive = Path("/content/drive/MyDrive")
if not _g51_drive.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

_g51_src = _g51_drive / "Gen5.1-MetaCog-Bundle.zip"
if not _g51_src.is_file():
    raise FileNotFoundError(f"请先将 Gen5.1-MetaCog-Bundle.zip 上传到云盘根目录: {_g51_src}")

_g51_work = Path("/content/gen51") / GEN51_BUNDLE_HASH[:12]
_g51_work.mkdir(parents=True, exist_ok=True)
_g51_zip = _g51_work / _g51_src.name
shutil.copyfile(_g51_src, _g51_zip)
_actual_hash = hashlib.sha256(_g51_zip.read_bytes()).hexdigest()
if _actual_hash != GEN51_BUNDLE_HASH:
    raise ValueError(f"Gen5.1-MetaCog-Bundle.zip SHA-256 不匹配: got={_actual_hash} expected={GEN51_BUNDLE_HASH}")
with zipfile.ZipFile(_g51_zip) as _zf:
    _zf.extractall(_g51_work)

# 自动定位 Gen 5.0 底座：1) 手动指定 -> 2) 当前 Gen 5.0 会话的 out/best_ppo.pt -> 3) 云盘最新 best_ppo.pt / Gen5.0-return.zip
_g51_base = _g51_work / "weights" / "gen5_best.pt"
_g51_base.parent.mkdir(parents=True, exist_ok=True)
_chosen = Path(GEN5_WEIGHT_ON_DRIVE) if GEN5_WEIGHT_ON_DRIVE.strip() else None
_kind = "pt"
if _chosen is None:
    _session_out = globals().get("out")
    if isinstance(_session_out, (str, Path)):
        _cand = Path(_session_out) / "best_ppo.pt"
        if _cand.is_file():
            try:
                _m = torch.load(_cand, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") == "gen5":
                    _chosen, _kind = _cand, "pt"
                    print(f"直接接力当前 Gen 5.0 会话权重 (update={_m.get('update')}): {_chosen}")
            except Exception:
                pass
if _chosen is None:
    _cands = []
    _root = _g51_drive / "changsha-maj"
    if _root.is_dir():
        for _p in _root.rglob("best_ppo.pt"):
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") == "gen5":
                    _cands.append((int(_m.get("update", 0)), _p.stat().st_mtime, "pt", _p))
            except Exception:
                pass
        for _zp in _root.rglob("Gen5.0-return.zip"):
            try:
                with zipfile.ZipFile(_zp) as _zf:
                    if "best_ppo.pt" in _zf.namelist():
                        _cands.append((0, _zp.stat().st_mtime, "zip", _zp))
            except Exception:
                pass
    if not _cands:
        raise FileNotFoundError("未找到 Gen 5.0 的 best_ppo.pt 或 Gen5.0-return.zip")
    _cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, _kind, _chosen = _cands[0]
    print(f"自动命中云盘 Gen 5.0 权重 ({_kind}): {_chosen}")
else:
    _kind = "zip" if _chosen.suffix.lower() == ".zip" else "pt"

if _kind == "zip":
    with zipfile.ZipFile(_chosen) as _zf:
        with _zf.open("best_ppo.pt") as _sf, _g51_base.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen, _g51_base)

# 确认 Node 24 与 ONNX 依赖（若 Gen 5.0 单元格 1 已装好则秒过）
_node_ver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(_node_ver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx, onnxruntime  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)

subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=_g51_work, check=True)

# 独立子进程环境，将 Gen 5.1 的 training/ppo 置顶，避免和 Gen 5.0 的 PYTHONPATH 冲突
_g51_env = os.environ.copy()
_g51_env["PYTHONPATH"] = f"{_g51_work}/training/colab:{_g51_work}/training/ppo"
_g51_workers = max(4, min(8, (os.cpu_count() or 6) - 2))
_g51_out = _g51_drive / "changsha-maj" / ("gen51-metacog-" + GEN51_BUNDLE_HASH[:12])
_g51_step1 = _g51_out / "step1_gen51_with_gen24"
_g25_out = _g51_out / "gen25"

def _run_g51(command):
    with subprocess.Popen(
        command, cwd=_g51_work, env=_g51_env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    ) as _proc:
        for _line in _proc.stdout:
            print(_line, end="", flush=True)
        if _proc.wait():
            raise subprocess.CalledProcessError(_proc.returncode, command)

print(f"=== 开始接力全闭环 | workers={_g51_workers} | 输出={_g51_out} ===")
# 0) 快速端到端冒烟（Gen 5.1 + Gen 2.5 双链路 + pureOnnx.ts）
with tempfile.TemporaryDirectory(dir=_g51_work) as _smoke:
    _run_g51([
        sys.executable, "-u", "training/ppo/gen51_metacog.py",
        "--gen5", str(_g51_base), "--out", _smoke + "/g51",
        "--opp-mode", "nn", "--opp-onnx", "models/gen2.4/Model_PPO.onnx", "--smoke",
    ])
    _run_g51([
        sys.executable, "-u", "training/ppo/distill_gen25.py",
        "--teacher", _smoke + "/g51/best_gen51.pt", "--out", _smoke + "/g25", "--smoke",
    ])

# 1) Step 1：Gen 5.1 阶段 A+B（16 信念世界 + gen2.4 对手 + 难例反哺 + 256 种子镜像防退化）
if not (_g51_step1 / "best_gen51.pt").is_file():
    _run_g51([
        sys.executable, "-u", "training/ppo/gen51_metacog.py",
        "--gen5", str(_g51_base),
        "--out", str(_g51_step1),
        "--games", "4000",
        "--recal-games", "2000",
        "--chunk-games", "200",
        "--states-per-chunk", "320",
        "--mc-worlds", "16",
        "--opp-mode", "nn",
        "--opp-onnx", "models/gen2.4/Model_PPO.onnx",
        "--workers", str(_g51_workers),
        "--epochs", "24",
        "--refine-hard",
        "--hard-gain-thr", "0.50",
        "--refine-epochs", "4",
        "--refine-eval-deals", "256",
    ])
else:
    print(f"检测到已完成 Step 1 权重，直接复用: {_g51_step1 / 'best_gen51.pt'}")

# 2) Step 2：用强化后的 Gen 5.1 蒸馏极速推演对手 Gen 2.5（~10 万局 V5 对局 + 6×花色等变）
_g25_onnx = _g25_out / "models" / "gen2.5" / "Model_PPO.onnx"
if not _g25_onnx.is_file():
    _run_g51([
        sys.executable, "-u", "training/ppo/distill_gen25.py",
        "--teacher", str(_g51_step1 / "best_gen51.pt"),
        "--out", str(_g25_out),
        "--updates", "30",
        "--rollout-steps", "100000",
        "--num-envs", "512",
        "--env-workers", str(_g51_workers),
        "--eval-deals", "128",
        "--resume",
    ])
else:
    print(f"检测到已完成 Gen 2.5 ONNX，直接复用: {_g25_onnx}")

# 3) Step 3：固定 Gen 5.1 强化主干，用新鲜出炉的 Gen 2.5 重新精准标定 35 KB 元认知门控头
_run_g51([
    sys.executable, "-u", "training/ppo/gen51_metacog.py",
    "--gen5", str(_g51_step1 / "best_gen51.pt"),
    "--out", str(_g51_out),
    "--games", "2400",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(_g25_onnx),
    "--workers", str(_g51_workers),
    "--epochs", "24",
    "--no-refine-hard",
])
print("=== 全闭环全部完成！请下载两个回传包 ===")
print("  1) Gen 5.1 旗舰主模型（解压放 models/gen51/）:", _g51_out / "Gen5.1-return.zip")
print("  2) Gen 2.5 极速 MC 推演对手（解压放 models/gen2.5/）:", _g25_out / "Gen2.5-return.zip")
'''


def build_notebook(digest: str):
    intro = """# 长沙麻将 Gen 5.1 + Gen 2.5 极速蒙特卡洛闭环（全自动三步）
等 Gen 5.0 练完后，将 **Gen5.1-MetaCog-Bundle.zip** 传到云盘根目录，直接运行 2 个单元格即可完成全闭环：
1. **Step 1**：Gen 5.1 阶段 A+B（16 信念引导世界 + `gen2.4` 推演对手 + 难例反哺主干 + 256 种子镜像防退化回滚）；
2. **Step 2**：用强化后的 **Gen 5.1 蒸馏极速推演对手 Gen 2.5**（`v4_small` 108ch · 2.89MB · 6× 花色等变 · `pureOnnx.ts` 校验）；
3. **Step 3**：固定主干，用新鲜出炉的 **Gen 2.5** 重标 35 KB `search_meta` 门控头，导出最终 `Gen5.1-return.zip` + `Gen2.5-return.zip`。"""
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(True), id='overview')]
    for cid, code in [('setup', SETUP.replace('@HASH@', digest)), ('run', RUN)]:
        ast.parse(code)
        cells.append(dict(
            cell_type='code', metadata={}, source=code.splitlines(True),
            execution_count=None, outputs=[], id=cid,
        ))
    return dict(
        cells=cells,
        metadata=dict(accelerator='GPU', kernelspec=dict(name='python3', display_name='Python 3')),
        nbformat=4,
        nbformat_minor=5,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('build/nanikiru/colab/gen51'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / 'Gen5.1-MetaCog-Bundle.zip'
    sources = [Path(p) for p in INCLUDE_FILES if not p.endswith(('train.py', 'export_neural_sl.py'))]
    sources += [
        Path('src/mahjong-core/inference/wasmSimdKernel.ts'),
        Path('src/mahjong-core/inference/pureOnnxKernel.wasm'),
        Path('models/gen2.4/Model_PPO.onnx'),
        Path('models/gen2.4/model.json'),
    ]
    sources += [
        Path('training/ppo') / fname
        for fname in [
            'ppo_train.py', 'gen41_model.py', 'gen5_model.py', 'gen5_export.py',
            'gen5_train.py', 'gen51_model.py', 'gen51_metacog.py', 'distill_gen25.py',
        ]
    ]
    sources += [f for d in INCLUDE_DIRS for f in sorted(Path(d).rglob('*.ts')) if not f.name.endswith('.test.ts')]

    seen, uniq = set(), []
    for f in sources:
        k = f.as_posix()
        if k not in seen:
            seen.add(k)
            uniq.append(f)

    with ZipFile(target, 'w', compression=ZIP_DEFLATED) as z:
        z.writestr('package.json', '{"name":"changsha-gen51-metacog","type":"module"}')
        for f in uniq:
            if f.suffix == '.py':
                ast.parse(f.read_text(encoding='utf8'))
            z.writestr(f.as_posix(), f.read_bytes())

    with ZipFile(target) as z:
        if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError('Gen 5.1 训练包校验失败')

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    nb_path = args.out / 'Gen5.1-MetaCog-Colab.ipynb'
    nb_path.write_text(json.dumps(build_notebook(digest), ensure_ascii=False, indent=1), encoding='utf8')
    attach_code = ATTACH_AFTER_GEN5.replace('@HASH@', digest)
    ast.parse(attach_code)
    attach_path = args.out / 'run_gen51_after_gen5.py'
    attach_path.write_text(attach_code, encoding='utf8')
    print(f'已生成 Gen 5.1 标定包: {target} ({target.stat().st_size:,} bytes) SHA-256={digest}')
    print(f'已生成配套笔记本: {nb_path}')
    print(f'已生成 Gen 5.0 接力脚本: {attach_path}')


if __name__ == '__main__':
    main()
