"""打包 Gen 5.0 旗舰版一体化 Colab 炼丹包（含 3 道开练前硬门禁 + Stage 0 蒸馏 + Stage 1 60 万局 PPO）。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pack_v4 import INCLUDE_DIRS, INCLUDE_FILES

SETUP = '''from pathlib import Path
from google.colab import drive
import hashlib, os, shutil, subprocess, sys, zipfile, torch

if not torch.cuda.is_available():
    raise RuntimeError("请在更改运行时类型中选择 L4 / A100 GPU")
print("设备:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__, "| BF16:", torch.cuda.is_bf16_supported())
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive")
source = drive_root / "Gen5.0-Flagship-Bundle.zip"
expected = "@HASH@"
work = Path("/content/gen5") / expected[:12]
work.mkdir(parents=True, exist_ok=True)
local = work / source.name
shutil.copyfile(source, local)
if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
    raise ValueError("训练包 SHA-256 不匹配，请上传同一版 ZIP 并检查云盘重名文件")
with zipfile.ZipFile(local) as archive:
    archive.extractall(work)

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

workers_auto = max(4, min(8, (os.cpu_count() or 6) - 2))
out = drive_root / "changsha-maj" / ("gen5-flagship-" + expected[:12])
trainer = [sys.executable, "-u", "training/ppo/gen5_train.py"]
gates = [sys.executable, "-u", "training/ppo/test_gen5_gates.py"]
print(f"CPU核数={os.cpu_count()} | workers={workers_auto} | 输出目录={out}")

def run_live(command):
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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

# 2) Stage 0 + Stage 1 完整训练闭环冒烟（不覆盖正式目录）
smoke_ok = False
with tempfile.TemporaryDirectory(dir=work) as smoke:
    run_live(trainer + ["--smoke", "--out", smoke])
smoke_ok = True
print("全部门禁与冒烟验证 PASS！可以放心启动正式炼丹。")
'''

TRAIN = '''#@title 单元格 3：正式启动 Gen 5.0 旗舰版（Stage 0 12万局蒸馏 + Stage 1 60万局 PPO，支持自动断点恢复）
if not globals().get("smoke_ok", False):
    raise RuntimeError("请先运行单元格 2 通过 3 道硬门禁与冒烟验证")

params = [
    "--envs", "1000",
    "--workers", str(workers_auto),
    "--sl-updates", "120",          # Stage 0: 120,000 局流式蒸馏追平 Gen 4.1
    "--sl-eval-deals", "256",       # 1,024 局双向追平硬门槛
    "--sl-min-net", "-0.35",
    "--warm", "4",                  # Stage 1 预热 4,000 局全能上帝
    "--updates", "600",             # Stage 1: 600,000 局 PPO + 1 圈分支 + 64 世界极强上帝
    "--batch", "512",               # L4 24GB 显存安全微批，梯度累积至 2048
    "--effective-batch", "2048",
    "--epochs", "3",
    "--max-step-kl", "0.015",
    "--actor-lr", "3.5e-5",
    "--critic-lr", "5.0e-5",
    "--teacher-lr", "2.5e-4",
    "--logit-pen-coef", "1.5e-3",
    "--mpo-gamma", "0.75",          # 阻尼先验 MPO，数学封死一选 100% 坍缩（稳态温度 1.5 分）
    "--mpo-tau", "6.0",
    "--teacher-worlds", "64",       # 108 槽严格守恒 64 世界
    "--teacher-states", "2048",
    "--branch-states", "512",       # 每轮 512 关键局面 × Top-3 候选 1 圈 GPU 真分支推演
    "--save-every", "10",
    "--eval-every", "30",
    "--pool-every", "50",
    "--deals", "128",
    "--promote-deals", "384",       # 高置信度晋级与锚点滚动门槛（1,536 局/方向）
    "--holdout-deals", "1250",      # 结束 1 万局独立复验
]

run_live(trainer + ["--out", str(out)] + params)
print("Gen 5.0 旗舰版全部完成！回传包位置:", out / "Gen5.0-return.zip")
'''


def build_notebook(digest: str):
    intro = """# 长沙麻将 Gen 5.0 旗舰版（L4 / A100 BF16）
将 **Gen5.0-Flagship-Bundle.zip** 上传至 Google 云端硬盘「我的云端硬盘」根目录后按顺序运行 3 个单元格。

### 本版核心升级
- **V5 136 通道 + 32 步公开事件序列**：解开吃碰四路线独立前瞻、新增抓鸟 159/26/37/48 余牌密度、对手连摸切/暗杠/副露目标牌与精确番数可点炮听口。
- **Gen 5.0 旗舰骨干（W=320 / ~8.2M）**：严格 6× 花色置换等变 + 32 步读河 Cross-Attention + 2+1 信念级联（含 `opp_tenpai / opp_threat` 拟人盯防头）+ K=4 语义原型隐世界（含 CVaR 下尾 20% 桶）+ 2-ply 吃碰风险回注 + 有界 Q 残差直连 `logits`。
- **极强全能上帝 (`OracleQTeacherV5`)**：修复跨花色串卷积、拆分公开/上帝投影提速 40%、12 通道全视野、精确放铳去噪回归（含起手胡基准对齐）+ 1 圈 GPU 真分支推演 + 108 槽严格守恒 64 世界 + 阻尼先验 MPO（彻底封死一选 100% 坍缩）。
- **两段式零翻车管线**：开练前 3 道硬单测 → Stage 0 12 万局蒸馏追平基线硬门槛 → Stage 1 60 万局 PFSP + 滚动锚点，全自动断点续训。"""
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
    parser.add_argument('--base', type=Path, required=True, help='基线教师检查点（推荐 Gen 4.1 best_ppo.pt，也兼容 Gen 4 best_ppo.pt）')
    parser.add_argument('--out', type=Path, default=Path('build/nanikiru/colab/gen5'))
    args = parser.parse_args()
    if not args.base.is_file():
        raise FileNotFoundError(f'找不到基线权重: {args.base}')

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / 'Gen5.0-Flagship-Bundle.zip'
    sources = [Path(p) for p in INCLUDE_FILES if not p.endswith(('train.py', 'export_neural_sl.py'))]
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
        z.write(args.base, 'weights/base.pt')

    with ZipFile(target) as z:
        if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError('Gen 5.0 训练包 CRC 或路径校验失败')

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    nb_path = args.out / 'Gen5.0-Flagship-Colab.ipynb'
    nb_path.write_text(json.dumps(build_notebook(digest), ensure_ascii=False, indent=1), encoding='utf8')
    print(f'已生成 Gen 5.0 旗舰训练包: {target} ({target.stat().st_size:,} bytes) SHA-256={digest}')
    print(f'已生成配套笔记本: {nb_path}')


if __name__ == '__main__':
    main()
