"""打包 Gen 4.2 Hakugin 纯代码训练包 + Colab 一键闭环脚本（纯代码 < 200 KB，秒传云盘）。"""
import argparse
import ast
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pack_v4 import INCLUDE_DIRS, INCLUDE_FILES

GEN42_ONE_CELL = '''#@title Gen 4.2 Hakugin 全闭环一键冲顶（164ch 纯空间平面 + 5.1 软蒸馏 + Suphx Oracle Guiding + 同牌复式 PPO + FP16 三片直出）
from pathlib import Path
import hashlib, os, shutil, subprocess, sys, tempfile, zipfile, torch

# 1) 默认锁定云盘高熵融合版 Gen 5.1 (u106) 为 Stage 0 蒸馏老师；留空则自动搜最新 best_fusion.pt / Gen5.1-return.zip
GEN51_TEACHER_ON_DRIVE = "/content/drive/MyDrive/changsha-maj/gen51-fusion-4efca908f6d7/step1_fusion/best_fusion.pt"
GEN41_BASELINE_ON_DRIVE = ""
STAGE0_FROM_ON_DRIVE = ""   # 可选：若已有干净的 Gen 4.2 stage0_best.pt，填路径可直接零等待进 Stage 1
PPO_UPDATES = 0             # 0=自动满血档：L4 跑 600 轮 (61.4万复式局, ~5.5h)；A100 跑 1000 轮 (102万复式局, ~4.0h)
GEN42_BUNDLE_HASH = "@HASH@"

if not torch.cuda.is_available():
    raise RuntimeError("请选择 L4 / A100 GPU 运行时")
_gpu_name = torch.cuda.get_device_name(0)
_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"设备: {_gpu_name} ({_vram_gb:.1f} GB) | PyTorch: {torch.__version__}")

_drive = Path("/content/drive/MyDrive")
if not _drive.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

_src_zip = _drive / "Gen4.2-Hakugin-Bundle.zip"
if not _src_zip.is_file():
    raise FileNotFoundError(f"请先将 Gen4.2-Hakugin-Bundle.zip 上传到云盘根目录: {_src_zip}")

_work = Path("/content/gen42") / GEN42_BUNDLE_HASH[:12]
_work.mkdir(parents=True, exist_ok=True)
_local_zip = _work / _src_zip.name
shutil.copyfile(_src_zip, _local_zip)
_actual = hashlib.sha256(_local_zip.read_bytes()).hexdigest()
if _actual != GEN42_BUNDLE_HASH:
    raise ValueError(f"Gen4.2-Hakugin-Bundle.zip SHA-256 不匹配: got={_actual} expected={GEN42_BUNDLE_HASH}")
with zipfile.ZipFile(_local_zip) as _zf:
    _zf.extractall(_work)

_root = _drive / "changsha-maj"
_wdir = _work / "weights"
_wdir.mkdir(parents=True, exist_ok=True)

# 1) 定位 Stage 0 蒸馏老师：高熵融合版 Gen 5.1 (u106)
_t51_pt = _wdir / "gen51_teacher.pt"
_chosen51 = Path(GEN51_TEACHER_ON_DRIVE) if (GEN51_TEACHER_ON_DRIVE.strip() and Path(GEN51_TEACHER_ON_DRIVE).is_file()) else None
_inner51 = None
if _chosen51 is None:
    _c51 = []
    if _root.is_dir():
        for _p in list(_root.rglob("best_fusion.pt")) + list(_root.rglob("best_ppo.pt")):
            _ps = str(_p.parent).lower()
            if "gen4" in _ps or "pureppo" in _ps:
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen51", "gen5"):
                    _prio = 4 if _p.name == "best_fusion.pt" else (3 if "dupppo" in _ps else 1)
                    _c51.append((_prio, _p.stat().st_mtime, "pt", None, _p))
            except Exception:
                pass
        for _zp in _root.rglob("Gen5.1-return.zip"):
            if "pureppo" in str(_zp.parent).lower():
                continue
            try:
                with zipfile.ZipFile(_zp) as _zf:
                    if "best_gen51.pt" in _zf.namelist():
                        _c51.append((2, _zp.stat().st_mtime, "zip", "best_gen51.pt", _zp))
            except Exception:
                pass
    if not _c51:
        raise FileNotFoundError("未找到 Gen 5.1 蒸馏老师权重，请填写 GEN51_TEACHER_ON_DRIVE")
    _c51.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, _k51, _inner51, _chosen51 = _c51[0]
else:
    _k51 = "zip" if _chosen51.suffix.lower() == ".zip" else "pt"

print(f"加载 Stage 0 蒸馏老师 Gen 5.1 ({_k51}): {_chosen51}")
if _k51 == "zip":
    with zipfile.ZipFile(_chosen51) as _zf:
        _in = _inner51 or ("best_gen51.pt" if "best_gen51.pt" in _zf.namelist() else "best_ppo.pt")
        with _zf.open(_in) as _sf, _t51_pt.open("wb") as _df:
            shutil.copyfileobj(_sf, _df)
else:
    shutil.copyfile(_chosen51, _t51_pt)

# 2) 定位 Gen 4.1 (u574) 快攻基线
_g41_pt = _wdir / "gen41_base.pt"
_chosen41 = Path(GEN41_BASELINE_ON_DRIVE) if GEN41_BASELINE_ON_DRIVE.strip() else None
if _chosen41 is None:
    _c41 = []
    if _root.is_dir():
        for _p in _root.rglob("best_ppo.pt"):
            if "gen5" in str(_p.parent).lower() or "hakugin" in str(_p.parent).lower():
                continue
            try:
                _m = torch.load(_p, map_location="cpu", weights_only=True)
                if not _m.get("smoke", False) and _m.get("arch") in ("gen41", "v4"):
                    _c41.append((2 if _m.get("arch") == "gen41" else 1, int(_m.get("update", 0)), _p.stat().st_mtime, _p))
            except Exception:
                pass
    if not _c41:
        raise FileNotFoundError("未找到 Gen 4.1 best_ppo.pt，请填写 GEN41_BASELINE_ON_DRIVE")
    _c41.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, _chosen41 = _c41[0]
print(f"加载 Gen 4.1 快攻基线: {_chosen41}")
shutil.copyfile(_chosen41, _g41_pt)

# 3) 自动吸纳最多 3 个云盘异风格老 Gen 5 强敌入池（避免纯自博弈偏科）
_extra_paths = []
_seen_dirs = {str(_chosen51.parent), str(_chosen41.parent)}
if _root.is_dir():
    _pool_cands = []
    for _pat, _prio in [("best_ppo.pt", 3), ("Gen5.0-return.zip", 2)]:
        for _p in _root.rglob(_pat):
            _ps = str(_p.parent).lower()
            if any(bad in _ps for bad in ("hakugin", "gen4", "pureppo")) or str(_p.parent) in _seen_dirs:
                continue
            if any(tag in _ps for tag in ("dupppo", "a100", "speed-ft", "flagship")):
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

# 4) 依赖与单色查表准备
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
_updates = PPO_UPDATES if PPO_UPDATES > 0 else (1000 if _vram_gb >= 35 else 600)
_out = _root / ("gen42-hakugin-" + GEN42_BUNDLE_HASH[:12])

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

print(f"=== 开始 Gen 4.2 Hakugin 全闭环 | 计划={_updates}轮({_updates*1024:,}复式局) | workers={_workers} batch={_mb} | 输出={_out} ===")

# 0) 首次启动先过 3 道硬门禁（6×等变 + V6 164ch 桥接 + FP32/FP16 pureOnnx.ts 导出校验）+ 25 秒全链路冒烟
if not (_out / "last_ppo.pt").is_file() and not (_out / "stage0_best.pt").is_file():
    _run([sys.executable, "-u", "training/ppo/test_gen42_gates.py"])
    with tempfile.TemporaryDirectory(dir=_work) as _sm:
        _run([
            sys.executable, "-u", "training/ppo/gen42_train.py",
            "--gen51", str(_t51_pt), "--gen41", str(_g41_pt),
            "--extra-opps", ",".join(_extra_paths[:1]),
            "--out", _sm + "/g42", "--smoke",
        ])
else:
    print(f"检测到云盘断点 ({_out})，跳过门禁与冒烟无缝续训！")

# 1) 正式 Stage 0 (5.1 软蒸馏) + Stage 1 (Suphx Oracle Guiding + 同牌复式 PPO) + 4096局盲验 + FP16 三片直出
_cmd = [
    sys.executable, "-u", "training/ppo/gen42_train.py",
    "--gen51", str(_t51_pt),
    "--gen41", str(_g41_pt),
    "--extra-opps", ",".join(_extra_paths),
    "--out", str(_out),
    "--sl-updates", "36",
    "--sl-games", "1024",
    "--sl-epochs", "2",
    "--sl-lr", "4.5e-4",
    "--sl-temp", "1.00",
    "--sl-eval-deals", "256",
    "--updates", str(_updates),
    "--critic-warm", "2",
    "--deals-per-update", "256",
    "--dup-weight", "0.40",
    "--oracle-keep-start", "0.75",
    "--oracle-anneal-frac", "0.55",
    "--epochs", "2",
    "--batch", str(_mb),
    "--effective-batch", "4096",
    "--actor-lr", "2.8e-5",
    "--ora-lr-mult", "2.5",
    "--critic-lr", "8.0e-5",
    "--anchor-kl-max", "0.032",
    "--anchor-kl-min", "0.018",
    "--ent-coef-max", "0.005",
    "--ent-coef-min", "0.0025",
    "--base-opp-floor", "0.35",
    "--eval-every", "25",
    "--fast-deals", "128",
    "--promote-deals", "384",
    "--holdout-deals", "512",
    "--workers", str(_workers),
    "--resume",
]
if STAGE0_FROM_ON_DRIVE.strip() and Path(STAGE0_FROM_ON_DRIVE).is_file():
    _cmd += ["--stage0-from", STAGE0_FROM_ON_DRIVE.strip()]
_run(_cmd)
print("=== Gen 4.2 Hakugin 全闭环完成！终极回传包 (含即插即用 FP16 三片 models/gen42/):", _out / "Gen4.2-return.zip")
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('build/nanikiru/colab/gen42'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / 'Gen4.2-Hakugin-Bundle.zip'

    sources = [Path(p) for p in INCLUDE_FILES if not p.endswith(('train.py', 'export_neural_sl.py'))]
    sources += [
        Path('src/mahjong-core/inference/wasmSimdKernel.ts'),
        Path('src/mahjong-core/inference/pureOnnxKernel.wasm'),
    ]
    sources += [
        Path('training/ppo') / fname
        for fname in [
            'ppo_train.py',
            'gen41_model.py',
            'gen5_model.py',
            'gen5_export.py',
            'gen5_train.py',
            'gen51_model.py',
            'gen51_fusion_distill.py',
            'gen51_dup_ppo.py',
            'gen42_model.py',
            'gen42_export.py',
            'gen42_train.py',
            'test_gen42_gates.py',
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
        z.writestr('package.json', '{"name":"changsha-gen42-hakugin","type":"module"}')
        for f in uniq:
            if f.suffix == '.py':
                ast.parse(f.read_text(encoding='utf8'))
            z.writestr(f.as_posix(), f.read_bytes())

    with ZipFile(target) as z:
        if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError('Gen 4.2 训练包校验失败')

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    runner_code = GEN42_ONE_CELL.replace('@HASH@', digest)
    ast.parse(runner_code)
    runner_path = args.out / 'run_gen42_colab.py'
    runner_path.write_text(runner_code, encoding='utf8')
    print(f'已生成 Gen 4.2 纯代码训练包: {target} ({target.stat().st_size:,} bytes, {len(uniq)} 文件) SHA-256={digest}')
    print(f'已生成 Colab 一键冲顶脚本: {runner_path}')


if __name__ == '__main__':
    main()
