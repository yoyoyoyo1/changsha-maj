"""生成包含三代权重、规则引擎和续训入口的一对 Colab 文件。"""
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
    raise RuntimeError("请在更改运行时类型中选择 GPU")
print("设备", torch.cuda.get_device_name(0), "PyTorch", torch.__version__)
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive")
source = drive_root / "Gen4.1-R2-120W-Bundle.zip"
expected = "@HASH@"
work = Path("/content/gen41") / expected[:12]
work.mkdir(parents=True, exist_ok=True)
local = work / source.name
shutil.copyfile(source, local)
if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
    raise ValueError("训练包摘要不匹配，请上传同一版 ZIP 并检查重名文件")
with zipfile.ZipFile(local) as archive:
    archive.extractall(work)

# 在本次 Colab 会话使用支持原生 TypeScript 的 Node，保留原有系统运行时。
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
out = drive_root / "changsha-maj" / ("gen41-120w-" + expected[:12])
trainer = [sys.executable, "-u", "training/ppo/gen41_train.py"]
print("正式训练目录", out)

def run_live(command):
    """在 Colab 单元格中实时显示训练日志，子进程失败时停止。"""
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
'''

CONFIG = '''#@title Gen 4.1 R2 训练配置（局数只统计 PPO 完整牌局）
PPO_GAMES = 1_200_000
GAMES_PER_UPDATE = 1_000
WARMUP_UPDATES = 4
WORKERS = 4
MICRO_BATCH = 1024
EFFECTIVE_BATCH = 4096
PPO_EPOCHS = 2
MAX_STEP_KL = 0.015
SAVE_EVERY = 10
EVAL_EVERY = 40
EVAL_DEALS = 128
HOLDOUT_DEALS = 1250
MC_WORLDS = 6
MC_STRIDE = 192
if PPO_GAMES <= 0 or GAMES_PER_UPDATE <= 0 or PPO_GAMES % GAMES_PER_UPDATE:
    raise ValueError("正式训练局数必须是每轮局数的正整数倍")
UPDATES = PPO_GAMES // GAMES_PER_UPDATE
params = ["--envs", str(GAMES_PER_UPDATE), "--updates", str(UPDATES),
          "--batch", str(MICRO_BATCH), "--effective-batch", str(EFFECTIVE_BATCH),
          "--epochs", str(PPO_EPOCHS), "--max-step-kl", str(MAX_STEP_KL),
          "--holdout-deals", str(HOLDOUT_DEALS),
          "--warm", str(WARMUP_UPDATES), "--workers", str(WORKERS),
          "--save-every", str(SAVE_EVERY), "--eval-every", str(EVAL_EVERY),
          "--deals", str(EVAL_DEALS), "--worlds", str(MC_WORLDS), "--stride", str(MC_STRIDE)]
print(f"PPO {UPDATES:,} 轮 × {GAMES_PER_UPDATE:,} 局 = {PPO_GAMES:,} 局")
print(f"预热另计 {WARMUP_UPDATES * GAMES_PER_UPDATE:,} 局，抓两鸟，每 {SAVE_EVERY * GAMES_PER_UPDATE:,} 局存档")
print("历史对手按轮次循环使用 Gen 3、Gen 3.5、Gen 4，每轮 30% 的桌为历史对抗。")
print(f"选模评测另计 {((UPDATES + EVAL_EVERY - 1) // EVAL_EVERY) * EVAL_DEALS * 24:,} 局，最终复验 {HOLDOUT_DEALS * 8:,} 局")
'''

SMOKE = '''# 先执行一轮预热和一轮 PPO，独立验证镜像评测、导出与回读，不覆盖正式权重。
import tempfile
smoke_ok = False
with tempfile.TemporaryDirectory(dir=work) as smoke:
    run_live(trainer + ["--smoke", "--out", smoke])
smoke_ok = True
'''

TRAIN = '''# 正式训练自动恢复最近保存点，已完成的 PPO 局数不会重复计入。
if not globals().get("smoke_ok", False):
    raise RuntimeError("请先运行冒烟验证")
run_live(trainer + ["--out", str(out)] + params)
print("完成，回传给本地的文件", out / "Gen4.1-return.zip")
'''


def notebook(digest):
    """构造带摘要校验、独立冒烟和断点续训的 Colab 笔记本。"""
    intro = """# 长沙麻将 Gen 4.1 R2 · 120 万局 PPO 续训
将 **Gen4.1-R2-120W-Bundle.zip** 放入 Google 云端硬盘的“我的云端硬盘”根目录，无需解压。选择 GPU 运行时，建议 A100，然后运行全部单元格。最后一格会直接开始正式训练并消耗 GPU 额度。

- 继承 Gen 4 第 32 轮策略与上帝视角 Critic，使用 Gen 3.5 混桌。抓两鸟，卡摸开关均衡。
- PPO 共 84 万局自博弈，另与 Gen 3、Gen 3.5、Gen 4 各对抗 12 万局。三个版本均参加双向镜像评测，最佳权重仍按 Gen 4 占 80%、Gen 3.5 占 20% 选择。
- 先训练新头，再联合 PPO。熵为合法动作归一化熵，尖峰率指原策略首选占比达到 99.5% 的频率。强制动作与可胡局面不加熵。
- 正式 PPO 共 1,200 轮，每轮 1,000 局。额外 4,000 局预热、冒烟和评测均不占正式局数。
- 每 1 万局保存恢复点，每 4 万局镜像评测并导出当前最佳。中断后重新运行全部即可。一次会话可能跑不完，请按实际每轮耗时安排额度。
- 输出在网盘 changsha-maj 下按训练包摘要隔离。取回 Gen4.1-return.zip 即可。保留 last_ppo.pt 供恢复。R2 从原 Gen 4 权重启动，不读取旧 4.1 目录。

## 怎么判断这次训练有没有提升

1. 前 4,000 局仅预热新增模块。PPO 训练保留原 108 通道和训练期 Critic，每轮重新采集完整对局。策略、辅助头、Critic 的起始学习率分别为 0.000015、0.00018、0.00004，余弦降至四分之一。这些是续训实验值，尚无最优性结论。
2. 用同一局面上的 Gen 4 温度分布作参考，温度由 1.30 降至 1.10。采样温度由 1.35 降至 1.00，采样与 PPO 更新同温。观察出牌与吃碰的熵、尖峰率、本轮 KL、裁剪率和 klStopped，不能用熵单独判断牌力。
3. 蒙特卡洛标签用规则策略续打，按同一组牌墙的相对收益波动降权。mc 是有标签的局面数，mcWeight 是权重总和。
4. 训练结束时锁定选模最佳权重，对 Gen 4 另开 1,250 个新种子，每个种子轮换四座、双向镜像。查看回传包 holdout.json 中的每席净分和 95% 区间。区间跨零则证据不足。评测关闭搜索，不能据此推断实战搜索收益。"""
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(True), id='overview')]
    for name, code in [('config', CONFIG), ('setup', SETUP.replace('@HASH@', digest)), ('smoke', SMOKE), ('train', TRAIN)]:
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(True),
                          execution_count=None, outputs=[], id=name))
    return dict(cells=cells, metadata=dict(accelerator='GPU', kernelspec=dict(name='python3', display_name='Python 3')),
                nbformat=4, nbformat_minor=5)


def main():
    """按白名单收集依赖和权重，避免将工作区其他文件带入云端。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen4', type=Path, required=True)
    parser.add_argument('--gen35', type=Path, default=Path('build/nanikiru/models/gen3.5/best_ppo.pt'))
    parser.add_argument('--gen3', type=Path, default=Path('build/nanikiru/models/v2-gen3/best_ppo.pt'))
    parser.add_argument('--out', type=Path, default=Path('build/nanikiru/colab/gen41'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / 'Gen4.1-R2-120W-Bundle.zip'
    sources = [Path(p) for p in INCLUDE_FILES if not p.endswith(('train.py', 'export_neural_sl.py'))]
    sources += [Path('training/ppo') / fname for fname in
                ['ppo_train.py', 'gen41_train.py', 'gen41_model.py', 'gen41_export.py']]
    sources += [f for d in INCLUDE_DIRS for f in sorted(Path(d).rglob('*.ts')) if not f.name.endswith('.test.ts')]
    with ZipFile(target, 'w', compression=ZIP_DEFLATED) as z:
        z.writestr('package.json', '{"name":"changsha-gen41","type":"module"}')
        for f in sources:
            if f.suffix == '.py':
                ast.parse(f.read_text(encoding='utf8'))
            z.writestr(f.as_posix(), f.read_bytes())
        z.write(args.gen4, 'weights/gen4.pt')
        z.write(args.gen35, 'weights/gen35.pt')
        z.write(args.gen3, 'weights/gen3.pt')
    with ZipFile(target) as z:
        if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError('训练包 CRC 或路径检查失败')
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    nb = args.out / 'Gen4.1-R2-120W-Colab.ipynb'
    nb.write_text(json.dumps(notebook(digest), ensure_ascii=False, indent=1), encoding='utf8')
    print(target, target.stat().st_size, digest, nb)


if __name__ == '__main__':
    main()
