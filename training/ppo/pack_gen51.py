"""打包 Gen 5.1 元认知自适应搜索标定 Colab 纯代码包（自动检索云盘 Gen 5.0 best_ppo.pt / Gen5.0-return.zip）。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pack_v4 import INCLUDE_DIRS, INCLUDE_FILES

SETUP = '''#@title 单元格 1：解压 Gen 5.1 代码包 + 自动检索云盘 Gen 5.0 底座与 Gen 4.1 强搜索对手
from pathlib import Path
from google.colab import drive
import hashlib, os, shutil, subprocess, sys, zipfile, torch

# 留空自动检索云盘最新 Gen 5.0 best_ppo.pt 与 Gen 4.1 best_ppo.pt；也可手动指定路径
GEN5_WEIGHT_ON_DRIVE = ""
GEN41_WEIGHT_ON_DRIVE = ""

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

# 1) 自动定位最新 Gen 5.0 底座（按最新修改时间优先，避免捞到早期旧目录）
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
                    cands.append((p.stat().st_mtime, int(m.get("update", 0)), "pt", p))
            except Exception:
                pass
        for zp in search_root.rglob("Gen5.0-return.zip"):
            try:
                with zipfile.ZipFile(zp) as zf:
                    if "best_ppo.pt" in zf.namelist():
                        cands.append((zp.stat().st_mtime, 0, "zip", zp))
            except Exception:
                pass
    if not cands:
        raise FileNotFoundError("未找到 Gen 5.0 的 best_ppo.pt 或 Gen5.0-return.zip，请先完成 Gen 5.0 检查点或手动填写 GEN5_WEIGHT_ON_DRIVE")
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

# 2) 自动定位云盘 Gen 4.1 强搜索推演对手（GPU 原生推理）
gen41_local = work / "weights" / "gen41_opp.pt"
chosen41 = Path(GEN41_WEIGHT_ON_DRIVE) if GEN41_WEIGHT_ON_DRIVE.strip() else None
if chosen41 is None:
    search_root = drive_root / "changsha-maj"
    c41 = []
    if search_root.is_dir():
        for p in search_root.rglob("best_ppo.pt"):
            if "gen5" in str(p.parent).lower():
                continue
            try:
                m = torch.load(p, map_location="cpu", weights_only=True)
                if not m.get("smoke", False) and m.get("arch") in ("gen41", "v4"):
                    c41.append((2 if m.get("arch") == "gen41" else 1, int(m.get("update", 0)), p.stat().st_mtime, "pt", p))
            except Exception:
                pass
    if not c41:
        raise FileNotFoundError("未找到 Gen 4.1 best_ppo.pt，请填写 GEN41_WEIGHT_ON_DRIVE")
    c41.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, kind41, chosen41 = c41[0]
else:
    kind41 = "zip" if chosen41.suffix.lower() == ".zip" else "pt"

print(f"加载 Gen 4.1 搜索推演对手 ({kind41}): {chosen41}")
if kind41 == "zip":
    with zipfile.ZipFile(chosen41) as zf:
        with zf.open("best_ppo.pt") as src_f, gen41_local.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)
else:
    shutil.copyfile(chosen41, gen41_local)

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

RUN = '''#@title 单元格 2：只跑 Gen 5.1 元认知标定（零污染冻结主干 + Gen 4.1 GPU 强搜索，不跑 Gen 2.5）
import tempfile

# 1) 端到端冒烟（验证 Gen 5.1 + Gen 4.1 GPU 推演 + 16 头 ONNX + pureOnnx.ts 校验）
with tempfile.TemporaryDirectory(dir=work) as smoke:
    run_live(cmd_base + ["--smoke", "--out", smoke + "/g51", "--opp-mode", "nn", "--opp-onnx", str(gen41_local), "--no-refine-hard"])

# 2) 正式标定：零污染冻结主干，用 Gen 4.1 (GPU) 跑 4,000 局 16 世界标定 35 KB 门控头 + 256 种子 vs Gen 4.1 基准验收（约 7 分钟）
run_live(cmd_base + [
    "--out", str(out),
    "--games", "4000",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(gen41_local),
    "--workers", str(workers_auto),
    "--epochs", "24",
    "--no-refine-hard",
    "--refine-eval-deals", "256",
])
print("Gen 5.1 标定完成！回传包:", out / "Gen5.1-return.zip")
'''

ATTACH_AFTER_GEN5 = '''#@title 单元格 4（精简直出 Gen 5.1）：零污染冻结主干 + Gen 4.1 GPU 强搜索标定（约 7 分钟，不跑 Gen 2.5）
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 留空优先直接接力当前会话刚练完的 Gen 5.0 `out/best_ppo.pt`，否则自动搜索云盘最新 Gen 5.0 与 Gen 4.1 权重
GEN5_WEIGHT_ON_DRIVE = ""
GEN41_WEIGHT_ON_DRIVE = ""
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

# 自动定位 Gen 5.0 底座：1) 手动指定 -> 2) 当前 Gen 5.0 会话的 out/best_ppo.pt -> 3) 云盘最新修改的 best_ppo.pt / Gen5.0-return.zip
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
                    _cands.append((_p.stat().st_mtime, int(_m.get("update", 0)), "pt", _p))
            except Exception:
                pass
        for _zp in _root.rglob("Gen5.0-return.zip"):
            try:
                with zipfile.ZipFile(_zp) as _zf:
                    if "best_ppo.pt" in _zf.namelist():
                        _cands.append((_zp.stat().st_mtime, 0, "zip", _zp))
            except Exception:
                pass
    if not _cands:
        raise FileNotFoundError("未找到 Gen 5.0 的 best_ppo.pt 或 Gen5.0-return.zip")
    _cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, _kind, _chosen = _cands[0]
    print(f"自动命中云盘最新 Gen 5.0 权重 ({_kind}): {_chosen}")
else:
    _kind = "zip" if _chosen.suffix.lower() == ".zip" else "pt"

if _kind == "zip":
    with zipfile.ZipFile(_chosen) as _zf:
        with _zf.open("best_ppo.pt") as _sf, _g51_base.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen, _g51_base)

# 自动定位云盘 Gen 4.1 强搜索推演对手（GPU 原生推理）
_g41_opp = _g51_work / "weights" / "gen41_opp.pt"
_chosen41 = Path(GEN41_WEIGHT_ON_DRIVE) if GEN41_WEIGHT_ON_DRIVE.strip() else None
_kind41 = "pt"
if _chosen41 is None:
    _c41 = []
    _root = _g51_drive / "changsha-maj"
    if _root.is_dir():
        for _p in _root.rglob("best_ppo.pt"):
            if "gen5" in str(_p.parent).lower():
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen41", "v4"):
                    _c41.append((2 if _m.get("arch") == "gen41" else 1, int(_m.get("update", 0)), _p.stat().st_mtime, "pt", _p))
            except Exception:
                pass
    if not _c41:
        raise FileNotFoundError("未找到 Gen 4.1 best_ppo.pt，请填写 GEN41_WEIGHT_ON_DRIVE")
    _c41.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, _kind41, _chosen41 = _c41[0]
else:
    _kind41 = "zip" if _chosen41.suffix.lower() == ".zip" else "pt"

print(f"自动命中 Gen 4.1 搜索推演对手 ({_kind41}): {_chosen41}")
if _kind41 == "zip":
    with zipfile.ZipFile(_chosen41) as _zf:
        with _zf.open("best_ppo.pt") as _sf, _g41_opp.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen41, _g41_opp)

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

print(f"=== 开始 Gen 5.1 标定（零污染冻结主干 · Gen 4.1 GPU 搜索）| workers={_g51_workers} | 输出={_g51_out} ===")
# 0) 快速端到端冒烟（Gen 5.1 + Gen 4.1 GPU 推演 + 16 输出 ONNX + pureOnnx.ts）
with tempfile.TemporaryDirectory(dir=_g51_work) as _smoke:
    _run_g51([
        sys.executable, "-u", "training/ppo/gen51_metacog.py",
        "--gen5", str(_g51_base), "--out", _smoke + "/g51",
        "--opp-mode", "nn", "--opp-onnx", str(_g41_opp), "--no-refine-hard", "--smoke",
    ])

# 1) 正式标定：零污染冻结原主干（--no-refine-hard），用 Gen 4.1 (GPU) 跑 4,000 局 16 世界标定 35 KB 门控头（约 7 分钟）
_run_g51([
    sys.executable, "-u", "training/ppo/gen51_metacog.py",
    "--gen5", str(_g51_base),
    "--out", str(_g51_out),
    "--games", "4000",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(_g41_opp),
    "--workers", str(_g51_workers),
    "--epochs", "24",
    "--no-refine-hard",
    "--refine-eval-deals", "256",
])
print("=== Gen 5.1 标定完成！回传包:", _g51_out / "Gen5.1-return.zip")
'''

FUSION_ONE_CELL = '''#@title 冠军融合蒸馏一键闭环（soft_gate_41heavy + pub_val 精校 + 重标 search_meta，L4 约 20 分钟）
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 留空自动命中云盘最新高熵 Gen 5.1/5.0 与 Gen 4.1 (u574)；也可手动指定路径锁死底座
GEN5_WEIGHT_ON_DRIVE = ""
GEN41_WEIGHT_ON_DRIVE = ""
GEN51_BUNDLE_HASH = "@HASH@"

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
print("设备:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)

_drive = Path("/content/drive/MyDrive")
if not _drive.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

_src_zip = _drive / "Gen5.1-MetaCog-Bundle.zip"
if not _src_zip.is_file():
    raise FileNotFoundError(f"请先将新版 Gen5.1-MetaCog-Bundle.zip 上传到云盘根目录: {_src_zip}")

_work = Path("/content/gen51_fusion") / GEN51_BUNDLE_HASH[:12]
_work.mkdir(parents=True, exist_ok=True)
_local_zip = _work / _src_zip.name
shutil.copyfile(_src_zip, _local_zip)
_actual = hashlib.sha256(_local_zip.read_bytes()).hexdigest()
if _actual != GEN51_BUNDLE_HASH:
    raise ValueError(f"Gen5.1-MetaCog-Bundle.zip SHA-256 不匹配: got={_actual} expected={GEN51_BUNDLE_HASH}")
with zipfile.ZipFile(_local_zip) as _zf:
    _zf.extractall(_work)

# 1) 自动定位高熵 Gen 5.1/5.0 底座（优先最新修改且带 critic 的 best_gen51.pt / Gen5.1-return.zip / Gen5.0-return.zip）
_base_pt = _work / "weights" / "gen5_base.pt"
_base_pt.parent.mkdir(parents=True, exist_ok=True)
_chosen5 = Path(GEN5_WEIGHT_ON_DRIVE) if GEN5_WEIGHT_ON_DRIVE.strip() else None
_inner5 = None
if _chosen5 is None:
    _cands = []
    _root = _drive / "changsha-maj"
    if _root.is_dir():
        for _zp in list(_root.rglob("Gen5.1-return.zip")) + list(_root.rglob("Gen5.0-return.zip")):
            if "fusion" in str(_zp.parent).lower():
                continue
            try:
                with zipfile.ZipFile(_zp) as _zf:
                    _names = set(_zf.namelist())
                    _in = "best_gen51.pt" if "best_gen51.pt" in _names else ("best_ppo.pt" if "best_ppo.pt" in _names else None)
                    if _in:
                        _prio = 2 if ("speed-ft" in str(_zp.parent).lower() or "1aa0a1b8a9e5" in str(_zp.parent).lower()) else 1
                        _cands.append((_prio, _zp.stat().st_mtime, "zip", _in, _zp))
            except Exception:
                pass
        for _p in list(_root.rglob("best_gen51.pt")) + list(_root.rglob("best_ppo.pt")):
            if "fusion" in str(_p.parent).lower():
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen5", "gen51") and "critic" in _m:
                    _prio = 2 if ("speed-ft" in str(_p.parent).lower() or "1aa0a1b8a9e5" in str(_p.parent).lower()) else 1
                    _cands.append((_prio, _p.stat().st_mtime, "pt", None, _p))
            except Exception:
                pass
    if not _cands:
        raise FileNotFoundError("未找到高熵 Gen 5.1/5.0 权重，请填写 GEN5_WEIGHT_ON_DRIVE")
    _cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, _k5, _inner5, _chosen5 = _cands[0]
else:
    _k5 = "zip" if _chosen5.suffix.lower() == ".zip" else "pt"

print(f"加载高熵 Gen 5 底座 ({_k5}): {_chosen5}")
if _k5 == "zip":
    with zipfile.ZipFile(_chosen5) as _zf:
        _names = set(_zf.namelist())
        _in = _inner5 or ("best_gen51.pt" if "best_gen51.pt" in _names else "best_ppo.pt")
        with _zf.open(_in) as _sf, _base_pt.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen5, _base_pt)

# 2) 自动定位云盘 Gen 4.1 (u574) 快攻老师与搜索推演对手
_g41_pt = _work / "weights" / "gen41_teacher.pt"
_chosen41 = Path(GEN41_WEIGHT_ON_DRIVE) if GEN41_WEIGHT_ON_DRIVE.strip() else None
if _chosen41 is None:
    _c41 = []
    _root = _drive / "changsha-maj"
    if _root.is_dir():
        for _p in _root.rglob("best_ppo.pt"):
            if "gen5" in str(_p.parent).lower():
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen41", "v4"):
                    _c41.append((2 if _m.get("arch") == "gen41" else 1, int(_m.get("update", 0)), _p.stat().st_mtime, _p))
            except Exception:
                pass
    if not _c41:
        raise FileNotFoundError("未找到 Gen 4.1 best_ppo.pt，请填写 GEN41_WEIGHT_ON_DRIVE")
    _c41.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, _chosen41 = _c41[0]
print(f"加载 Gen 4.1 老师与推演对手: {_chosen41}")
shutil.copyfile(_chosen41, _g41_pt)

# 3) 依赖与查表准备
_node_ver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(_node_ver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx, onnxruntime  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=_work, check=True)

_env = os.environ.copy()
_env["PYTHONPATH"] = f"{_work}/training/colab:{_work}/training/ppo"
_workers = max(4, min(8, (os.cpu_count() or 6) - 2))
_out = _drive / "changsha-maj" / ("gen51-fusion-" + GEN51_BUNDLE_HASH[:12])
_out_fusion = _out / "step1_fusion"
_out_meta = _out / "step2_metacog"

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

print(f"=== 开始 Gen 5.1 冠军融合闭环 | workers={_workers} | 输出={_out} ===")

# 0) 端到端全链路冒烟（融合蒸馏 + 重标门控 + 16 头 ONNX + pureOnnx.ts，约 20 秒）
with tempfile.TemporaryDirectory(dir=_work) as _sm:
    _run([
        sys.executable, "-u", "training/ppo/gen51_fusion_distill.py",
        "--gen5", str(_base_pt), "--gen41", str(_g41_pt),
        "--out", _sm + "/fusion", "--smoke",
    ])
    _run([
        sys.executable, "-u", "training/ppo/gen51_metacog.py",
        "--gen5", _sm + "/fusion/best_fusion.pt", "--out", _sm + "/meta",
        "--opp-mode", "nn", "--opp-onnx", str(_g41_pt), "--no-refine-hard", "--smoke",
    ])

# 1) 冠军配方 soft_gate_41heavy 融合蒸馏 + pub_val 精校（28 轮 × 640 局 = 17,920 局，每 7 轮 256 种子验收 vs 4.1）
_run([
    sys.executable, "-u", "training/ppo/gen51_fusion_distill.py",
    "--gen5", str(_base_pt),
    "--gen41", str(_g41_pt),
    "--out", str(_out_fusion),
    "--updates", "28",
    "--games-per-update", "640",
    "--epochs", "2",
    "--batch", "1024",
    "--lr", "1.5e-4",
    "--min-lr", "2.0e-5",
    "--temp", "1.05",
    "--w41-safe-nonk", "0.80",
    "--w41-safe-kamo", "0.60",
    "--w41-protect", "0.25",
    "--eval-every", "7",
    "--eval-deals", "256",
    "--workers", str(_workers),
])

# 2) 在强化后的新融合主干上零污染重标 35 KB search_meta 门控头 + 导出 16 头 ONNX（约 7 分钟）
_run([
    sys.executable, "-u", "training/ppo/gen51_metacog.py",
    "--gen5", str(_out_fusion / "best_fusion.pt"),
    "--out", str(_out_meta),
    "--games", "4000",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(_g41_pt),
    "--workers", str(_workers),
    "--epochs", "24",
    "--no-refine-hard",
    "--refine-eval-deals", "256",
])
print("=== 全闭环完成！全新 Gen 5.1 融合版回传包:", _out_meta / "Gen5.1-return.zip")
'''

PURE_PPO_ONE_CELL = '''#@title Gen 5.1 纯净去内耗 PPO 冲顶一键闭环（零 1 圈上帝 + 自动断点续训 + 终轮重标门控，L4 约 55 分钟）
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 留空自动优先命中云盘最新融合版 `best_fusion.pt` 与 `Gen 4.1 (u574)`；也可手动指定路径
GEN5_WEIGHT_ON_DRIVE = ""
GEN41_WEIGHT_ON_DRIVE = ""
PPO_UPDATES = 100   # 每轮 1,000 局：100 轮 = 10 万局（L4 约 45~55 分钟，A100 约 20 分钟）
GEN51_BUNDLE_HASH = "@HASH@"

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
print("设备:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)

_drive = Path("/content/drive/MyDrive")
if not _drive.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

_src_zip = _drive / "Gen5.1-MetaCog-Bundle.zip"
if not _src_zip.is_file():
    raise FileNotFoundError(f"请先将新版 Gen5.1-MetaCog-Bundle.zip 上传到云盘根目录: {_src_zip}")

_work = Path("/content/gen51_pureppo") / GEN51_BUNDLE_HASH[:12]
_work.mkdir(parents=True, exist_ok=True)
_local_zip = _work / _src_zip.name
shutil.copyfile(_src_zip, _local_zip)
_actual = hashlib.sha256(_local_zip.read_bytes()).hexdigest()
if _actual != GEN51_BUNDLE_HASH:
    raise ValueError(f"Gen5.1-MetaCog-Bundle.zip SHA-256 不匹配: got={_actual} expected={GEN51_BUNDLE_HASH}")
with zipfile.ZipFile(_local_zip) as _zf:
    _zf.extractall(_work)

# 1) 自动定位最新融合版主干（优先 gen51-fusion-*/step1_fusion/best_fusion.pt，其次最新带 critic 的 Gen 5.1/5.0）
_base_pt = _work / "weights" / "gen5_init.pt"
_base_pt.parent.mkdir(parents=True, exist_ok=True)
_chosen5 = Path(GEN5_WEIGHT_ON_DRIVE) if GEN5_WEIGHT_ON_DRIVE.strip() else None
_inner5 = None
if _chosen5 is None:
    _cands = []
    _root = _drive / "changsha-maj"
    if _root.is_dir():
        for _p in _root.rglob("best_fusion.pt"):
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen5", "gen51") and "critic" in _m:
                    _cands.append((3, _p.stat().st_mtime, "pt", None, _p))
            except Exception:
                pass
        for _zp in list(_root.rglob("Gen5.1-return.zip")) + list(_root.rglob("Gen5.0-return.zip")):
            if "pureppo" in str(_zp.parent).lower():
                continue
            try:
                with zipfile.ZipFile(_zp) as _zf:
                    _names = set(_zf.namelist())
                    _in = "best_gen51.pt" if "best_gen51.pt" in _names else ("best_ppo.pt" if "best_ppo.pt" in _names else None)
                    if _in:
                        _prio = 2 if "fusion" in str(_zp.parent).lower() else 1
                        _cands.append((_prio, _zp.stat().st_mtime, "zip", _in, _zp))
            except Exception:
                pass
    if not _cands:
        raise FileNotFoundError("未找到融合版 best_fusion.pt 或 Gen5.1/5.0 权重，请填写 GEN5_WEIGHT_ON_DRIVE")
    _cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, _k5, _inner5, _chosen5 = _cands[0]
else:
    _k5 = "zip" if _chosen5.suffix.lower() == ".zip" else "pt"

print(f"加载纯净 PPO 起点底座 ({_k5}): {_chosen5}")
if _k5 == "zip":
    with zipfile.ZipFile(_chosen5) as _zf:
        _names = set(_zf.namelist())
        _in = _inner5 or ("best_gen51.pt" if "best_gen51.pt" in _names else "best_ppo.pt")
        with _zf.open(_in) as _sf, _base_pt.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen5, _base_pt)

# 2) 自动定位云盘 Gen 4.1 (u574) 快攻基线与推演对手
_g41_pt = _work / "weights" / "gen41_base.pt"
_chosen41 = Path(GEN41_WEIGHT_ON_DRIVE) if GEN41_WEIGHT_ON_DRIVE.strip() else None
if _chosen41 is None:
    _c41 = []
    _root = _drive / "changsha-maj"
    if _root.is_dir():
        for _p in _root.rglob("best_ppo.pt"):
            if "gen5" in str(_p.parent).lower():
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen41", "v4"):
                    _c41.append((2 if _m.get("arch") == "gen41" else 1, int(_m.get("update", 0)), _p.stat().st_mtime, _p))
            except Exception:
                pass
    if not _c41:
        raise FileNotFoundError("未找到 Gen 4.1 best_ppo.pt，请填写 GEN41_WEIGHT_ON_DRIVE")
    _c41.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, _chosen41 = _c41[0]
print(f"加载 Gen 4.1 快攻基线与推演对手: {_chosen41}")
shutil.copyfile(_chosen41, _g41_pt)

# 3) 依赖与查表准备
_node_ver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(_node_ver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx, onnxruntime  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=_work, check=True)

_env = os.environ.copy()
_env["PYTHONPATH"] = f"{_work}/training/colab:{_work}/training/ppo"
_workers = max(4, min(10, (os.cpu_count() or 8) - 2))
_out = _drive / "changsha-maj" / ("gen51-pureppo-" + GEN51_BUNDLE_HASH[:12])
_out_ppo = _out / "step1_ppo"
_out_meta = _out / "step2_metacog"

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

print(f"=== 开始 Gen 5.1 纯净去内耗 PPO 闭环 | workers={_workers} | 输出={_out} ===")

# 0) 仅在首次启动（无断点）时跑 25 秒全链路冒烟（纯净 PPO + 重标门控 + 16 头 ONNX + pureOnnx.ts）
if not (_out_ppo / "last_ppo.pt").is_file():
    with tempfile.TemporaryDirectory(dir=_work) as _sm:
        _run([
            sys.executable, "-u", "training/ppo/gen51_pure_ppo.py",
            "--gen5", str(_base_pt), "--gen41", str(_g41_pt),
            "--out", _sm + "/ppo", "--smoke",
        ])
        _run([
            sys.executable, "-u", "training/ppo/gen51_metacog.py",
            "--gen5", _sm + "/ppo/best_ppo.pt", "--out", _sm + "/meta",
            "--opp-mode", "nn", "--opp-onnx", str(_g41_pt), "--no-refine-hard", "--smoke",
        ])
else:
    print(f"检测到云盘断点 {_out_ppo / 'last_ppo.pt'}，跳过冒烟无缝续训！")

# 1) 正式纯净 PPO（零 1 圈短视上帝，支持断连重跑自动续训）
_run([
    sys.executable, "-u", "training/ppo/gen51_pure_ppo.py",
    "--gen5", str(_base_pt),
    "--gen41", str(_g41_pt),
    "--out", str(_out_ppo),
    "--updates", str(PPO_UPDATES),
    "--critic-warm", "3",
    "--envs", "1000",
    "--epochs", "3",
    "--batch", "2048",
    "--effective-batch", "4096",
    "--actor-lr", "4.5e-5",
    "--critic-lr", "2.0e-4",
    "--discard-floor", "0.235",
    "--call-floor", "0.455",
    "--ref-margin", "0.72",
    "--base-opp-floor", "0.40",
    "--eval-every", "10",
    "--fast-deals", "128",
    "--promote-deals", "256",
    "--workers", str(_workers),
    "--resume",
])

# 2) 用全局最高分 best_ppo.pt 零污染重标 35 KB search_meta 门控头 + 导出 16 头 ONNX
_run([
    sys.executable, "-u", "training/ppo/gen51_metacog.py",
    "--gen5", str(_out_ppo / "best_ppo.pt"),
    "--out", str(_out_meta),
    "--games", "4000",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(_g41_pt),
    "--workers", str(min(8, _workers)),
    "--epochs", "24",
    "--no-refine-hard",
    "--refine-eval-deals", "256",
])
print("=== 纯净 PPO 全闭环完成！终极 Gen 5.1 回传包:", _out_meta / "Gen5.1-return.zip")
'''

DUP_PPO_ONE_CELL = '''#@title Gen 5.1 通宵冲顶一键闭环（融合版高熵起步 + 核武器 1+3 同牌复式 PPO + 零硬弹簧 + 晨起直出 16 头包）
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 默认优先锁定云盘高熵融合版 best_fusion.pt (熵 0.564/0.389, +0.0052 vs 4.1)；留空则自动优先搜 best_fusion.pt
GEN5_WEIGHT_ON_DRIVE = "/content/drive/MyDrive/changsha-maj/gen51-fusion-4efca908f6d7/step1_fusion/best_fusion.pt"
GEN41_WEIGHT_ON_DRIVE = ""
DUP_UPDATES = 0     # 0=通宵自动档：L4 跑 500 轮 (51.2万复式局, ~7.3小时, 明早7:15前收工)；A100 跑 1000 轮 (102万复式局, ~5小时)
GEN51_BUNDLE_HASH = "@HASH@"

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
_gpu_name = torch.cuda.get_device_name(0)
_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"设备: {_gpu_name} ({_vram_gb:.1f} GB) | PyTorch: {torch.__version__}")

_drive = Path("/content/drive/MyDrive")
if not _drive.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

_src_zip = _drive / "Gen5.1-MetaCog-Bundle.zip"
if not _src_zip.is_file():
    raise FileNotFoundError(f"请先将新版 Gen5.1-MetaCog-Bundle.zip 上传到云盘根目录: {_src_zip}")

_work = Path("/content/gen51_dupppo") / GEN51_BUNDLE_HASH[:12]
_work.mkdir(parents=True, exist_ok=True)
_local_zip = _work / _src_zip.name
shutil.copyfile(_src_zip, _local_zip)
_actual = hashlib.sha256(_local_zip.read_bytes()).hexdigest()
if _actual != GEN51_BUNDLE_HASH:
    raise ValueError(f"Gen5.1-MetaCog-Bundle.zip SHA-256 不匹配: got={_actual} expected={GEN51_BUNDLE_HASH}")
with zipfile.ZipFile(_local_zip) as _zf:
    _zf.extractall(_work)

_root = _drive / "changsha-maj"
_wdir = _work / "weights"
_wdir.mkdir(parents=True, exist_ok=True)

# 1) 自动定位起点（指定路径存在则直接锁死融合版，否则自动优先搜 best_fusion.pt -> pureppo best_ppo.pt）
_base_pt = _wdir / "gen5_init.pt"
_chosen5 = Path(GEN5_WEIGHT_ON_DRIVE) if (GEN5_WEIGHT_ON_DRIVE.strip() and Path(GEN5_WEIGHT_ON_DRIVE).is_file()) else None
_inner5 = None
if _chosen5 is None:
    _cands = []
    if _root.is_dir():
        for _p in list(_root.rglob("best_fusion.pt")) + list(_root.rglob("best_ppo.pt")):
            _ps = str(_p.parent).lower()
            if "dupppo" in _ps or "gen4" in _ps:
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen5", "gen51") and "critic" in _m:
                    _prio = 4 if _p.name == "best_fusion.pt" else (3 if "pureppo" in _ps else 1)
                    _cands.append((_prio, _p.stat().st_mtime, "pt", None, _p))
            except Exception:
                pass
        for _zp in _root.rglob("Gen5.1-return.zip"):
            if "dupppo" in str(_zp.parent).lower():
                continue
            try:
                with zipfile.ZipFile(_zp) as _zf:
                    if "best_gen51.pt" in _zf.namelist():
                        _cands.append((2, _zp.stat().st_mtime, "zip", "best_gen51.pt", _zp))
            except Exception:
                pass
    if not _cands:
        raise FileNotFoundError("未找到 Gen 5.1/5.0 起点权重，请填写 GEN5_WEIGHT_ON_DRIVE")
    _cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, _k5, _inner5, _chosen5 = _cands[0]
else:
    _k5 = "zip" if _chosen5.suffix.lower() == ".zip" else "pt"

print(f"加载复式 PPO 起点底座 ({_k5}): {_chosen5}")
if _k5 == "zip":
    with zipfile.ZipFile(_chosen5) as _zf:
        _in = _inner5 or ("best_gen51.pt" if "best_gen51.pt" in _zf.namelist() else "best_ppo.pt")
        with _zf.open(_in) as _sf, _base_pt.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen5, _base_pt)

# 2) 自动定位 Gen 4.1 (u574) 快攻基线
_g41_pt = _wdir / "gen41_base.pt"
_chosen41 = Path(GEN41_WEIGHT_ON_DRIVE) if GEN41_WEIGHT_ON_DRIVE.strip() else None
if _chosen41 is None:
    _c41 = []
    if _root.is_dir():
        for _p in _root.rglob("best_ppo.pt"):
            if "gen5" in str(_p.parent).lower():
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen41", "v4"):
                    _c41.append((2 if _m.get("arch") == "gen41" else 1, int(_m.get("update", 0)), _p.stat().st_mtime, _p))
            except Exception:
                pass
    if not _c41:
        raise FileNotFoundError("未找到 Gen 4.1 best_ppo.pt，请填写 GEN41_WEIGHT_ON_DRIVE")
    _c41.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, _chosen41 = _c41[0]
print(f"加载 Gen 4.1 极速快攻基线: {_chosen41}")
shutil.copyfile(_chosen41, _g41_pt)

# 3) 自动搜集云盘最多 3 个不同风格的异质强敌（如铁龟防守 Gen5.0、高熵原版 5.1、融合版）加入多风格强敌池
_extra_paths = []
_seen_dirs = {str(_chosen5.parent), str(_chosen41.parent)}
if _root.is_dir():
    _pool_cands = []
    for _pat, _prio in [("best_ppo.pt", 3), ("Gen5.0-return.zip", 2), ("best_fusion.pt", 2), ("Gen5.1-return.zip", 1)]:
        for _p in _root.rglob(_pat):
            _ps = str(_p.parent).lower()
            if "dupppo" in _ps or "gen4" in _ps or str(_p.parent) in _seen_dirs:
                continue
            if any(tag in _ps for tag in ("a100", "speed-ft", "flagship", "fusion", "metacog")):
                _pool_cands.append((_prio, _p.stat().st_mtime, _p))
    _pool_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for _, _, _ep in _pool_cands:
        if str(_ep.parent) in _seen_dirs:
            continue
        _seen_dirs.add(str(_ep.parent))
        _dst = _wdir / f"extra_{len(_extra_paths)}_{_ep.name}"
        shutil.copyfile(_ep, _dst)
        _extra_paths.append(str(_dst))
        print(f"吸纳异风格强敌 [{len(_extra_paths)}]: {_ep}")
        if len(_extra_paths) >= 3:
            break

# 4) 依赖与查表准备
_node_ver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(_node_ver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx, onnxruntime  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=_work, check=True)

_env = os.environ.copy()
_env["PYTHONPATH"] = f"{_work}/training/colab:{_work}/training/ppo"
_workers = max(4, min(10, (os.cpu_count() or 8) - 2))
_mb = 4096 if _vram_gb >= 35 else 2048
_updates = DUP_UPDATES if DUP_UPDATES > 0 else (1000 if _vram_gb >= 35 else 500)
_out = _root / ("gen51-dupppo-overnight-" + GEN51_BUNDLE_HASH[:12])
_out_ppo = _out / "step1_dupppo"
_out_meta = _out / "step2_metacog"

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

print(f"=== 开始 Gen 5.1 通宵同牌复式 PPO (核武器 1+3) | 计划={_updates}轮({_updates*1024:,}局) | workers={_workers} batch={_mb} | 输出={_out} ===")

# 0) 首次启动跑 25 秒全链路冒烟（复式 PPO + 重标门控 + 16 头 ONNX + pureOnnx.ts）
if not (_out_ppo / "last_ppo.pt").is_file():
    with tempfile.TemporaryDirectory(dir=_work) as _sm:
        _run([
            sys.executable, "-u", "training/ppo/gen51_dup_ppo.py",
            "--gen5", str(_base_pt), "--gen41", str(_g41_pt),
            "--extra-opps", ",".join(_extra_paths[:1]),
            "--out", _sm + "/ppo", "--smoke",
        ])
        _run([
            sys.executable, "-u", "training/ppo/gen51_metacog.py",
            "--gen5", _sm + "/ppo/best_ppo.pt", "--out", _sm + "/meta",
            "--opp-mode", "nn", "--opp-onnx", str(_g41_pt), "--no-refine-hard", "--smoke",
        ])
else:
    print(f"检测到云盘断点 {_out_ppo / 'last_ppo.pt'}，跳过冒烟无缝续训！")

# 1) 正式通宵同牌复式 PPO（256 副牌 × 4 座复式 = 1,024 局/轮，支持断连无缝续训）
_run([
    sys.executable, "-u", "training/ppo/gen51_dup_ppo.py",
    "--gen5", str(_base_pt),
    "--gen41", str(_g41_pt),
    "--extra-opps", ",".join(_extra_paths),
    "--out", str(_out_ppo),
    "--updates", str(_updates),
    "--critic-warm", "3",
    "--deals-per-update", "256",
    "--dup-weight", "0.40",
    "--epochs", "2",
    "--batch", str(_mb),
    "--effective-batch", "4096",
    "--actor-lr", "1.5e-5",
    "--awake-lr-mult", "3.0",
    "--critic-lr", "6.0e-5",
    "--anchor-kl-max", "0.040",
    "--anchor-kl-min", "0.025",
    "--ent-coef-max", "0.008",
    "--ent-coef-min", "0.004",
    "--base-opp-floor", "0.35",
    "--eval-every", "25",
    "--fast-deals", "128",
    "--promote-deals", "384",
    "--holdout-deals", "512",
    "--workers", str(_workers),
    "--resume",
])

# 2) 用复式最高分 best_ppo.pt 零污染重标 35 KB search_meta 门控头 + 导出终极 16 头 ONNX
_run([
    sys.executable, "-u", "training/ppo/gen51_metacog.py",
    "--gen5", str(_out_ppo / "best_ppo.pt"),
    "--out", str(_out_meta),
    "--games", "4000",
    "--chunk-games", "200",
    "--states-per-chunk", "320",
    "--mc-worlds", "16",
    "--opp-mode", "nn",
    "--opp-onnx", str(_g41_pt),
    "--workers", str(min(8, _workers)),
    "--epochs", "24",
    "--no-refine-hard",
    "--refine-eval-deals", "256",
])
print("=== 同牌复式 PPO 全闭环完成！终极 Gen 5.1 回传包:", _out_meta / "Gen5.1-return.zip")
'''


def build_notebook(digest: str):
    intro = """# 长沙麻将 Gen 5.1 元认知门控标定（零污染主干 · Gen 4.1 强搜索）
将 **Gen5.1-MetaCog-Bundle.zip** 传到云盘根目录，直接运行 2 个单元格即可完成（约 7 分钟）：
1. 零污染冻结 Gen 5.0 原主干（`--no-refine-hard`），用 16 信念引导世界 + **Gen 4.1 GPU 强推演对手** 标定 35 KB 元认知开关头；
2. 顺带跑 256 种子 vs Gen 4.1 基准镜像验证，并导出 16 头 `Gen5.1-return.zip`（含 `pureOnnx.ts` 校验）。"""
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
            'gen5_train.py', 'gen51_model.py', 'gen51_metacog.py',
            'gen51_fusion_distill.py', 'gen51_pure_ppo.py', 'gen51_dup_ppo.py', 'distill_gen25.py',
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
    fusion_code = FUSION_ONE_CELL.replace('@HASH@', digest)
    ast.parse(fusion_code)
    fusion_path = args.out / 'run_gen51_fusion.py'
    fusion_path.write_text(fusion_code, encoding='utf8')
    pure_ppo_code = PURE_PPO_ONE_CELL.replace('@HASH@', digest)
    ast.parse(pure_ppo_code)
    pure_ppo_path = args.out / 'run_gen51_pure_ppo.py'
    pure_ppo_path.write_text(pure_ppo_code, encoding='utf8')
    dup_ppo_code = DUP_PPO_ONE_CELL.replace('@HASH@', digest)
    ast.parse(dup_ppo_code)
    dup_ppo_path = args.out / 'run_gen51_dup_ppo.py'
    dup_ppo_path.write_text(dup_ppo_code, encoding='utf8')
    print(f'已生成 Gen 5.1 标定包: {target} ({target.stat().st_size:,} bytes) SHA-256={digest}')
    print(f'已生成配套笔记本: {nb_path}')
    print(f'已生成 Gen 5.0 接力脚本: {attach_path}')
    print(f'已生成冠军融合一键脚本: {fusion_path}')
    print(f'已生成纯净 PPO 冲顶脚本: {pure_ppo_path}')
    print(f'已生成复式 PPO (1+3) 脚本: {dup_ppo_path}')


if __name__ == '__main__':
    main()
