"""打包 Gen 5.0 旗舰版一体化 Colab A100 满血炼丹包（支持自动复用云盘 Stage 0 底座，零等待直入 60 万局 PPO）。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pack_v4 import INCLUDE_DIRS, INCLUDE_FILES

SETUP = '''#@title 单元格 1：A100 满血环境准备 + 解压代码包 + 自动检索云盘 Gen 4.1 与 Stage 0 底座
from pathlib import Path
from google.colab import drive
import hashlib, os, shutil, subprocess, sys, zipfile, torch

# 如需手动指定云盘上的 Gen 4.1 best_ppo.pt / Gen4.1-return.zip 路径，填在下面；留空自动检索最新 Gen 4.1
BASE_WEIGHT_ON_DRIVE = ""
# 默认自动复用云盘已验收通过的 stage0_best.pt，零等待直入 60 万局 PPO；若想重跑 Stage 0 蒸馏可改为 False
REUSE_STAGE0_FROM_DRIVE = True
STAGE0_WEIGHT_ON_DRIVE = ""

if not torch.cuda.is_available():
    raise RuntimeError("请在更改运行时类型中选择 A100 / L4 GPU")
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(
    f"设备: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | CPU: {os.cpu_count()} 核 | "
    f"PyTorch: {torch.__version__} | BF16: {torch.cuda.is_bf16_supported()}"
)
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive")
source = drive_root / "Gen5.0-Flagship-Bundle.zip"
expected = "@HASH@"
work = Path("/content/gen5") / expected[:12]
work.mkdir(parents=True, exist_ok=True)
local = work / source.name
shutil.copyfile(source, local)
if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
    raise ValueError("训练包 SHA-256 不匹配，请上传最新版 Gen5.0-Flagship-Bundle.zip 并检查云盘是否有同名旧副本")
with zipfile.ZipFile(local) as archive:
    archive.extractall(work)

# 1) 自动定位 Gen 4.1 基线权重（供镜像评测与 PFSP 基线对手使用）
base_local = work / "weights" / "base.pt"
base_local.parent.mkdir(parents=True, exist_ok=True)
if not base_local.is_file():
    chosen = Path(BASE_WEIGHT_ON_DRIVE) if BASE_WEIGHT_ON_DRIVE.strip() else None
    if chosen is not None and not chosen.is_file():
        raise FileNotFoundError(f"手动指定的基线权重不存在: {chosen}")
    if chosen is None:
        search_root = drive_root / "changsha-maj"
        candidates = []
        if search_root.is_dir():
            for p in search_root.rglob("best_ppo.pt"):
                if "gen5" in str(p.parent).lower():
                    continue
                try:
                    meta = torch.load(p, map_location="cpu", weights_only=True)
                    arch = meta.get("arch", "")
                    smoke = bool(meta.get("smoke", False))
                    upd = int(meta.get("update", 0))
                    if not smoke and arch in ("gen41", "v4"):
                        pri = 2 if arch == "gen41" else 1
                        candidates.append((pri, upd, p.stat().st_mtime, "pt", p))
                except Exception:
                    pass
            for zp in search_root.rglob("Gen4.1-return.zip"):
                try:
                    with zipfile.ZipFile(zp) as zf:
                        if "best_ppo.pt" in zf.namelist():
                            candidates.append((2, 0, zp.stat().st_mtime, "zip", zp))
                except Exception:
                    pass
        for root_pt in (drive_root / "best_ppo.pt", drive_root / "gen41_best_ppo.pt"):
            if root_pt.is_file():
                candidates.append((2, 0, root_pt.stat().st_mtime, "pt", root_pt))
        root_zip = drive_root / "Gen4.1-return.zip"
        if root_zip.is_file():
            candidates.append((2, 0, root_zip.stat().st_mtime, "zip", root_zip))
        if not candidates:
            raise FileNotFoundError(
                "未在 MyDrive/changsha-maj 下自动找到 Gen 4.1 的 best_ppo.pt 或 Gen4.1-return.zip，请在单元格顶部填写 BASE_WEIGHT_ON_DRIVE"
            )
        candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, _, _, kind, chosen = candidates[0]
        print(f"自动命中云盘基线权重 ({kind}): {chosen}")
    else:
        kind = "zip" if chosen.suffix.lower() == ".zip" else "pt"
        print(f"使用指定云盘基线权重 ({kind}): {chosen}")

    if kind == "zip":
        with zipfile.ZipFile(chosen) as zf:
            with zf.open("best_ppo.pt") as src_f, base_local.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
    else:
        shutil.copyfile(chosen, base_local)

base_meta = torch.load(base_local, map_location="cpu", weights_only=True)
print(f"已就绪基线权重: arch={base_meta.get('arch')} | update={base_meta.get('update')} | channels={base_meta.get('channels')} | smoke={base_meta.get('smoke')}")
del base_meta

# 2) 自动检索云盘已完成的干净 Stage 0 底座（命中后跳过 1 小时 SL，直接开跑 60 万局 PPO）
stage0_args = []
if REUSE_STAGE0_FROM_DRIVE:
    s0_chosen = Path(STAGE0_WEIGHT_ON_DRIVE) if STAGE0_WEIGHT_ON_DRIVE.strip() else None
    if s0_chosen is not None and not s0_chosen.is_file():
        raise FileNotFoundError(f"手动指定的 Stage 0 权重不存在: {s0_chosen}")
    if s0_chosen is None:
        s0_cands = []
        search_root = drive_root / "changsha-maj"
        if search_root.is_dir():
            for p in search_root.rglob("stage0_best.pt"):
                try:
                    m = torch.load(p, map_location="cpu", weights_only=True)
                    ev = m.get("sl_eval", {})
                    rounds = int(ev.get("d1", {}).get("rounds", 0))
                    net_s0 = float(ev.get("meanNet", -999.0))
                    if "model" in m and "critic" in m and rounds >= 256 and net_s0 >= -0.35:
                        s0_cands.append((net_s0, p.stat().st_mtime, p))
                except Exception:
                    pass
        if s0_cands:
            s0_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            s0_chosen = s0_cands[0][2]
    if s0_chosen is not None:
        stage0_local = work / "weights" / "stage0_best.pt"
        shutil.copyfile(s0_chosen, stage0_local)
        s0_meta = torch.load(stage0_local, map_location="cpu", weights_only=True)
        print(f"已命中云盘干净 Stage 0 底座 (sl_eval={s0_meta.get('sl_eval', {}).get('meanNet')}): {s0_chosen}")
        print(">>> 单元格 3 将零等待跳过 Stage 0，直接启动 60 万局 A100 满血 PPO！")
        stage0_args = ["--stage0-from", str(stage0_local)]
        del s0_meta
    else:
        print("未检测到现成 stage0_best.pt，单元格 3 将先自动完成 Stage 0 蒸馏再无缝进入 60 万局 PPO。")

if shutil.which("node"):
    version = subprocess.check_output(["node", "-v"], text=True).strip()
else:
    version = "v0"
if int(version[1:].split(".")[0]) < 24:
    if shutil.which("npm"):
        subprocess.run(["npm", "install", "--prefix", str(work / "tools"), "node@24"], check=True)
        os.environ["PATH"] = str(work / "tools/node_modules/.bin") + os.pathsep + os.environ["PATH"]
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
subprocess.run(["node", "-v"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=work, check=True)

run_env = os.environ.copy()
run_env["PYTHONPATH"] = f"{work}/training/colab:{work}/training/ppo:" + run_env.get("PYTHONPATH", "")
# 限制单进程底层线程争抢，让 A100 12 核 CPU 全力喂满多进程 Node 对局桥
run_env["OMP_NUM_THREADS"] = "2"
run_env["MKL_NUM_THREADS"] = "2"
run_env["UV_THREADPOOL_SIZE"] = "2"

out = drive_root / "changsha-maj" / ("gen5-a100-60w-" + expected[:12])
trainer = [sys.executable, "-u", "training/ppo/gen5_train.py", "--base", str(base_local)]
gates = [sys.executable, "-u", "training/ppo/test_gen5_gates.py"]
print(f"输出目录: {out}")

def run_live(command):
    with subprocess.Popen(command, cwd=work, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
'''

GATES = '''#@title 单元格 2：开练前 3 道 1 分钟硬单测门禁 + 端到端冒烟验证
import tempfile

# 1) Gate 1 (6×严格花色等变) + Gate 2 (ONNX & pureOnnx.ts 双端对齐) + Gate 3 (V5 + 1圈分支 + 108槽守恒)
run_live(gates)

# 2) 完整训练闭环冒烟（不覆盖正式目录）
smoke_ok = False
with tempfile.TemporaryDirectory(dir=work) as smoke:
    run_live(trainer + ["--smoke", "--out", smoke])
smoke_ok = True
print("全部门禁与冒烟验证 PASS！可以放心启动 60 万局 A100 满血 PPO。")
'''

TRAIN = '''#@title 单元格 3：正式启动 Gen 5.0 旗舰版 60 万局 A100 满血 PPO（自动断点恢复，无需任何中途调参）
if not globals().get("smoke_ok", False):
    raise RuntimeError("请先运行单元格 2 通过 3 道硬门禁与冒烟验证")

# workers / eval-workers / batch / infer-batch / teacher-worlds / branch-states 传 0 即按 A100 硬件自动满血拉满：
# - A100 (40GB/80GB, 12 vCPU): 11+8 核并行 | 微批 2048 零累积 + 推理批 4096 | 128世界×4096局 | 1024 真分支 | TF32+BF16+FusedAdamW
# - L4   (24GB):              自动降档为微批 1024 | 64世界×4096局 | 512 真分支，同样稳跑不爆显存
params = stage0_args + [
    "--envs", "1000",
    "--workers", "0",
    "--eval-workers", "0",
    "--sl-updates", "120",
    "--sl-eval-deals", "256",
    "--sl-min-net", "-0.35",
    "--warm", "8",                  # 8,000 局专职预热 128 世界极强全能上帝（Actor/Critic 冻结不漂移）
    "--updates", "600",             # 600 × 1,000 = 600,000 局正式旗舰 PPO
    "--batch", "0",
    "--infer-batch", "0",
    "--effective-batch", "2048",
    "--epochs", "3",
    "--max-step-kl", "0.015",
    "--actor-lr", "2.0e-5",
    "--critic-lr", "5.0e-5",
    "--teacher-lr", "2.5e-4",
    "--logit-pen-coef", "1.5e-3",
    "--mpo-gamma", "1.0",           # 保锐度镜像下降 MPO（保留 100% 先验锐度，仅按纯期望净分优势定向纠偏）
    "--mpo-tau", "4.0",
    "--pess-beta", "0.0",           # 纯期望 q_bar 不扣方差分，放开牌效与冲大胡
    "--base-opp-floor", "0.40",     # 快攻基线 Gen 4.1 最低 40% 保底出场，打破慢桌内卷
    "--teacher-worlds", "0",
    "--teacher-states", "4096",
    "--branch-states", "0",
    "--save-every", "10",           # 每 1 万局原子存档断点
    "--eval-every", "30",           # 每 3 万局镜像监控 + 384 种子高置信晋级导出
    "--pool-every", "50",
    "--deals", "128",
    "--promote-deals", "384",
    "--holdout-deals", "1250",      # 结束时 1 万局独立种子终极复验
]

run_live(trainer + ["--out", str(out)] + params)
print("Gen 5.0 旗舰版 60 万局 PPO 全部完成！回传包位置:", out / "Gen5.0-return.zip")
'''

ONE_CELL = '''#@title 一键单格全自动（A100 满血 60 万局 PPO）：解压校验 -> 复用 Stage 0 -> 门禁 -> 正式开练
from pathlib import Path
from google.colab import drive
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

BASE_WEIGHT_ON_DRIVE = ""       # 留空自动搜云盘最新 Gen 4.1
REUSE_STAGE0_FROM_DRIVE = True  # True=自动复用云盘干净 stage0_best.pt 直入 60 万局 PPO
STAGE0_WEIGHT_ON_DRIVE = ""

if not torch.cuda.is_available():
    raise RuntimeError("请选择 A100 / L4 GPU 运行时")
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB) | CPU: {os.cpu_count()}核 | PyTorch: {torch.__version__}")

drive_root = Path("/content/drive/MyDrive")
if not drive_root.is_dir():
    drive.mount("/content/drive")

expected = "@HASH@"
source = drive_root / "Gen5.0-Flagship-Bundle.zip"
work = Path("/content/gen5") / expected[:12]
work.mkdir(parents=True, exist_ok=True)
local = work / source.name
shutil.copyfile(source, local)
if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
    raise ValueError("SHA-256 不匹配，请确认已用最新 Gen5.0-Flagship-Bundle.zip 覆盖云盘根目录同名文件")
with zipfile.ZipFile(local) as zf:
    zf.extractall(work)

# 1) 自动检索 Gen 4.1 基线
base_local = work / "weights" / "base.pt"
base_local.parent.mkdir(parents=True, exist_ok=True)
if not base_local.is_file():
    chosen = Path(BASE_WEIGHT_ON_DRIVE) if BASE_WEIGHT_ON_DRIVE.strip() else None
    kind = "zip" if (chosen and chosen.suffix.lower() == ".zip") else "pt"
    if chosen is None:
        cands = []
        sroot = drive_root / "changsha-maj"
        if sroot.is_dir():
            for p in sroot.rglob("best_ppo.pt"):
                if "gen5" in str(p.parent).lower():
                    continue
                try:
                    m = torch.load(p, map_location="cpu", weights_only=True)
                    if not m.get("smoke", False) and m.get("arch") in ("gen41", "v4"):
                        cands.append((2 if m.get("arch") == "gen41" else 1, int(m.get("update", 0)), p.stat().st_mtime, "pt", p))
                except Exception:
                    pass
            for zp in sroot.rglob("Gen4.1-return.zip"):
                cands.append((2, 0, zp.stat().st_mtime, "zip", zp))
        for rp in (drive_root / "best_ppo.pt", drive_root / "gen41_best_ppo.pt", drive_root / "Gen4.1-return.zip"):
            if rp.is_file():
                cands.append((2, 0, rp.stat().st_mtime, "zip" if rp.suffix == ".zip" else "pt", rp))
        if not cands:
            raise FileNotFoundError("未找到 Gen 4.1 权重，请填写 BASE_WEIGHT_ON_DRIVE")
        cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, _, _, kind, chosen = cands[0]
    print(f"命中基线 ({kind}): {chosen}")
    if kind == "zip":
        with zipfile.ZipFile(chosen) as zf, zf.open("best_ppo.pt") as sf, base_local.open("wb") as df:
            shutil.copyfileobj(sf, df)
    else:
        shutil.copyfile(chosen, base_local)

# 2) 自动复用云盘干净 Stage 0 底座，零等待直入 60 万局 PPO
stage0_args = []
if REUSE_STAGE0_FROM_DRIVE:
    s0 = Path(STAGE0_WEIGHT_ON_DRIVE) if STAGE0_WEIGHT_ON_DRIVE.strip() else None
    if s0 is None and (drive_root / "changsha-maj").is_dir():
        s0_list = []
        for p in (drive_root / "changsha-maj").rglob("stage0_best.pt"):
            try:
                m = torch.load(p, map_location="cpu", weights_only=True)
                ev = m.get("sl_eval", {})
                if "model" in m and "critic" in m and int(ev.get("d1", {}).get("rounds", 0)) >= 256 and float(ev.get("meanNet", -999)) >= -0.35:
                    s0_list.append((float(ev.get("meanNet", 0)), p.stat().st_mtime, p))
            except Exception:
                pass
        if s0_list:
            s0_list.sort(key=lambda x: (x[0], x[1]), reverse=True)
            s0 = s0_list[0][2]
    if s0 is not None and s0.is_file():
        s0_dst = work / "weights" / "stage0_best.pt"
        shutil.copyfile(s0, s0_dst)
        print(f"命中干净 Stage 0 底座: {s0} -> 跳过 SL 直入 60 万局 PPO！")
        stage0_args = ["--stage0-from", str(s0_dst)]

# 3) Node 24 + ONNX 依赖 + 单色查表
nver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(nver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx, onnxruntime  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=work, check=True)

run_env = os.environ.copy()
run_env.update(PYTHONPATH=f"{work}/training/colab:{work}/training/ppo", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", UV_THREADPOOL_SIZE="2")
out = drive_root / "changsha-maj" / ("gen5-a100-60w-" + expected[:12])
trainer = [sys.executable, "-u", "training/ppo/gen5_train.py", "--base", str(base_local)]

def run_live(cmd):
    with subprocess.Popen(cmd, cwd=work, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)

if not (out / "last_ppo.pt").is_file():
    run_live([sys.executable, "-u", "training/ppo/test_gen5_gates.py"])
    with tempfile.TemporaryDirectory(dir=work) as _smk:
        run_live(trainer + ["--smoke", "--out", _smk])
else:
    print(f"检测到断点 {out / 'last_ppo.pt'}，跳过冒烟无缝续训！")

# gen5_train.py 已内置全部 A100 满血与 60 万局最优默认参数
run_live(trainer + ["--out", str(out)] + stage0_args)
print("60 万局 PPO 全部完成！回传包:", out / "Gen5.0-return.zip")
'''

SPEED_FINETUNE = '''#@title 一键单格热启：Gen 5.0 牌效快攻强化特训（30 万局 · L4 22GB / A100 满血通用）
from pathlib import Path
from google.colab import drive
import hashlib, os, shutil, subprocess, sys, zipfile, torch

RESUME_WEIGHT_ON_DRIVE = ""     # 留空自动搜云盘最新 Gen 5.0 last_ppo.pt（完整继承 Actor/Critic/成熟上帝）
BASE_WEIGHT_ON_DRIVE = ""       # 留空自动搜云盘最新 Gen 4.1 best_ppo.pt
TARGET_UPDATES = 300            # 300 × 1,000 = 300,000 局牌效强化特训（L4 约 5.5 小时 / A100 约 2.5 小时，每 3 万局自动更新回传包）

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
n_cpu = os.cpu_count() or 8
print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB) | CPU: {n_cpu}核 | PyTorch: {torch.__version__}")

drive_root = Path("/content/drive/MyDrive")
if not drive_root.is_dir():
    drive.mount("/content/drive")

expected = "@HASH@"
source = drive_root / "Gen5.0-Flagship-Bundle.zip"
work = Path("/content/gen5") / expected[:12]
work.mkdir(parents=True, exist_ok=True)
local = work / source.name
shutil.copyfile(source, local)
if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
    raise ValueError("SHA-256 不匹配，请先将新版 Gen5.0-Flagship-Bundle.zip 覆盖上传至云盘根目录")
with zipfile.ZipFile(local) as zf:
    zf.extractall(work)

# 1) 自动检索 Gen 4.1 快攻陪练基线
base_local = work / "weights" / "base.pt"
base_local.parent.mkdir(parents=True, exist_ok=True)
if not base_local.is_file():
    chosen = Path(BASE_WEIGHT_ON_DRIVE) if BASE_WEIGHT_ON_DRIVE.strip() else None
    kind = "zip" if (chosen and chosen.suffix.lower() == ".zip") else "pt"
    if chosen is None:
        cands = []
        sroot = drive_root / "changsha-maj"
        if sroot.is_dir():
            for p in sroot.rglob("best_ppo.pt"):
                if "gen5" in str(p.parent).lower():
                    continue
                try:
                    m = torch.load(p, map_location="cpu", weights_only=True)
                    if not m.get("smoke", False) and m.get("arch") in ("gen41", "v4"):
                        cands.append((2 if m.get("arch") == "gen41" else 1, int(m.get("update", 0)), p.stat().st_mtime, "pt", p))
                except Exception:
                    pass
        if not cands:
            raise FileNotFoundError("未找到 Gen 4.1 基线权重，请填写 BASE_WEIGHT_ON_DRIVE")
        cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, _, _, kind, chosen = cands[0]
    print(f"命中快攻基线 ({kind}): {chosen}")
    if kind == "zip":
        with zipfile.ZipFile(chosen) as zf, zf.open("best_ppo.pt") as sf, base_local.open("wb") as df:
            shutil.copyfileobj(sf, df)
    else:
        shutil.copyfile(chosen, base_local)

# 2) 自动检索云盘最新 Gen 5.0 权重（优先带成熟上帝的 last_ppo.pt，排除本次输出目录）
out = drive_root / "changsha-maj" / ("gen5-speed-ft-" + expected[:12])
resume_args = []
if not (out / "last_ppo.pt").is_file():
    rw = Path(RESUME_WEIGHT_ON_DRIVE) if RESUME_WEIGHT_ON_DRIVE.strip() else None
    if rw is None and (drive_root / "changsha-maj").is_dir():
        cands = []
        for fname, pri in (("last_ppo.pt", 2), ("best_ppo.pt", 1)):
            for p in (drive_root / "changsha-maj").rglob(fname):
                p_low = str(p.parent).lower()
                if "gen5" not in p_low or "speed-ft" in p_low or "gen51" in p_low:
                    continue
                try:
                    m = torch.load(p, map_location="cpu", weights_only=True)
                    if "model" in m and int(m.get("update", 0)) >= 20 and not m.get("smoke", False):
                        cands.append((pri if "teacher" in m else 1, int(m.get("update", 0)), p.stat().st_mtime, p))
                except Exception:
                    pass
        if not cands:
            raise FileNotFoundError("未找到现成 Gen 5.0 权重，请填写 RESUME_WEIGHT_ON_DRIVE")
        cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        rw = cands[0][3]
    rw_local = work / "weights" / "resume_gen5.pt"
    shutil.copyfile(rw, rw_local)
    if rw.name != "last_ppo.pt" and (rw.parent / "last_ppo.pt").is_file():
        shutil.copyfile(rw.parent / "last_ppo.pt", work / "weights" / "last_ppo.pt")
    print(f"命中 Gen 5.0 热启底座: {rw}")
    resume_args = ["--resume-weights", str(rw_local)]
else:
    print(f"检测到特训断点 {out / 'last_ppo.pt'}，直接无缝续训！")

# 3) Node 24 + ONNX 依赖 + 单色查表
nver = subprocess.check_output(["node", "-v"], text=True).strip() if shutil.which("node") else "v0"
if int(nver[1:].split(".")[0]) < 24:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nodejs-wheel>=24,<25"], check=True)
try:
    import onnx, onnxruntime  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx>=1.17", "onnxruntime>=1.20"], check=True)
subprocess.run(["node", "scripts/nanikiru/table.ts"], cwd=work, check=True)

run_env = os.environ.copy()
run_env.update(PYTHONPATH=f"{work}/training/colab:{work}/training/ppo", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", UV_THREADPOOL_SIZE="2")
trainer = [sys.executable, "-u", "training/ppo/gen5_train.py", "--base", str(base_local)]

def run_live(cmd):
    with subprocess.Popen(cmd, cwd=work, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)

# 牌效快攻强化：50%对抗(30% 1v3 + 20% 3v1) | 40%快攻基线保底 | pess=0纯期望 | 自适应CVaR(3%~12%) | MPO(1.0/4.0)
run_live(
    trainer
    + [
        "--out", str(out),
        "--warm", "2",
        "--updates", str(TARGET_UPDATES),
        "--actor-lr", "1.8e-5",
        "--mpo-gamma", "1.0",
        "--mpo-tau", "4.0",
        "--pess-beta", "0.0",
        "--base-opp-floor", "0.40",
        "--teacher-worlds", "128",
        "--branch-states", "1024",
        "--batch", "2048",
        "--infer-batch", "4096",
        "--workers", str(min(11, max(6, n_cpu - 1))),
        "--eval-workers", str(min(8, max(4, n_cpu // 2))),
        "--eval-every", "30",
        "--pool-every", "40",
        "--save-every", "10",
    ]
    + resume_args
)
print("Gen 5.0 牌效快攻强化特训完成！回传包:", out / "Gen5.0-return.zip")
'''


def build_notebook(digest: str):
    intro = """# 长沙麻将 Gen 5.0 旗舰版 · A100 满血 60 万局 PPO 一键炼丹包
将 **Gen5.0-Flagship-Bundle.zip** 上传至 Google 云端硬盘「我的云端硬盘」根目录后按顺序运行 3 个单元格（全程零补丁、无需中途改参）。

### 本版核心升级（A100 满血榨干 + 动力学根治）
- **零等待直入 60 万局 PPO**：自动检索并校验云盘已完成的干净 `stage0_best.pt` 蒸馏底座，省去 1 小时重复蒸馏直接开跑 60 万局 PPO（无现成底座时自动先跑 Stage 0）。
- **榨干 A100 硬件潜力**：TF32 + BF16 Tensor Cores 全开 + CUDA Fused AdamW + 采样环解耦 Critic（对局内循环 Node 11 核零空等，终局后 4096 大批一次性满载过 Critic）+ 微批 2048 零梯度累积 + 128 世界 × 128 局 16,384 并行块 + 1,024 条 1 圈真分支 + 8 核极速评测。
- **彻底根治“越练越糊”与偏守掉速**：修复 `anchor_kl` 误除 `soften` 陷阱、保锐度 `MPO(1.0 / 4.0)`、纯期望 `pess_beta=0.0` + 自适应 CVaR（安全/早中巡仅 3%，高危升至 12%）、攻防均衡 4,096 题库、50% 强对手对抗（30% 1v3 + 20% 3v1）与 40% 快攻基线保底、PPO 期冻结 Actor BN + 轮末温和 EMA BN 刷新。"""
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(True), id='overview')]
    for cid, code in [('setup', SETUP.replace('@HASH@', digest)), ('gates', GATES), ('train', TRAIN)]:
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
    parser.add_argument('--base', type=Path, default=None, help='可选：本地基线权重；省略则在 Colab 中自动检索云盘最新 Gen 4.1 best_ppo.pt')
    parser.add_argument('--out', type=Path, default=Path('build/nanikiru/colab/gen5'))
    args = parser.parse_args()
    if args.base is not None and not args.base.is_file():
        raise FileNotFoundError(f'找不到基线权重: {args.base}')

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / 'Gen5.0-Flagship-Bundle.zip'
    sources = [Path(p) for p in INCLUDE_FILES if not p.endswith(('train.py', 'export_neural_sl.py'))]
    sources += [
        Path('src/mahjong-core/inference/wasmSimdKernel.ts'),
        Path('src/mahjong-core/inference/pureOnnxKernel.wasm'),
    ]
    sources += [
        Path('training/ppo') / fname
        for fname in [
            'ppo_train.py', 'gen41_model.py',
            'gen5_model.py', 'gen5_export.py', 'gen5_train.py', 'test_gen5_gates.py',
        ]
    ]
    sources += [f for d in INCLUDE_DIRS for f in sorted(Path(d).rglob('*.ts')) if not f.name.endswith('.test.ts')]

    # 去重并校验 Python 语法
    seen = set()
    uniq_sources = []
    for f in sources:
        key = f.as_posix()
        if key in seen:
            continue
        seen.add(key)
        if not f.is_file():
            raise FileNotFoundError(f'缺少依赖文件: {f}')
        uniq_sources.append(f)

    with ZipFile(target, 'w', compression=ZIP_DEFLATED) as z:
        z.writestr('package.json', '{"name":"changsha-gen5-flagship","type":"module"}')
        for f in uniq_sources:
            if f.suffix == '.py':
                ast.parse(f.read_text(encoding='utf8'))
            z.writestr(f.as_posix(), f.read_bytes())
        if args.base is not None:
            z.write(args.base, 'weights/base.pt')

    with ZipFile(target) as z:
        if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError('Gen 5.0 训练包 CRC 或路径校验失败')

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    nb_path = args.out / 'Gen5.0-Flagship-Colab.ipynb'
    nb_path.write_text(json.dumps(build_notebook(digest), ensure_ascii=False, indent=1), encoding='utf8')

    one_cell = ONE_CELL.replace('@HASH@', digest)
    ast.parse(one_cell)
    one_cell_path = args.out / 'run_gen5_a100_60w.py'
    one_cell_path.write_text(one_cell, encoding='utf8')

    speed_ft = SPEED_FINETUNE.replace('@HASH@', digest)
    ast.parse(speed_ft)
    speed_ft_path = args.out / 'run_gen5_speed_finetune.py'
    speed_ft_path.write_text(speed_ft, encoding='utf8')

    print(f'已生成 Gen 5.0 旗舰训练包: {target} ({target.stat().st_size:,} bytes) SHA-256={digest}')
    print(f'已生成配套笔记本: {nb_path}')
    print(f'已生成单格一键脚本: {one_cell_path}')
    print(f'已生成牌效热启特训脚本: {speed_ft_path}')


if __name__ == '__main__':
    main()
