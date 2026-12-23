"""打包 PPO 自博弈 Colab 运行包：最小规则内核 + Node 向量化桥 + PPO 训练脚本 + Gen 1 初始权重。"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


INCLUDE_DIRS = [
    "src/shared",
    "src/mahjong-core/ai",
    "src/mahjong-core/engine",
    "src/mahjong-core/features",
    "src/mahjong-core/lookup",
]
INCLUDE_FILES = [
    "src/mahjong-core/inference/onnx.ts",
    "src/mahjong-core/inference/nodePolicy.ts",
    "scripts/nanikiru/ppoBridge.ts",
    "scripts/nanikiru/table.ts",
    "training/colab/dataset.py",
    "training/colab/model.py",
    "training/ppo/env_client.py",
    "training/ppo/ppo_train.py",
]


def pack_ppo(repo: Path, init_pt: Path, out: Path):
    repo = repo.resolve()
    init_pt = init_pt.resolve()
    if not init_pt.is_file():
        raise FileNotFoundError(f"找不到初始权重文件: {init_pt}")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "PPO-Gen1-Bundle.zip"
    tmp = target.with_suffix(".zip.tmp")

    files: list[tuple[str, Path]] = []
    for rel_dir in INCLUDE_DIRS:
        for path in sorted((repo / rel_dir).rglob("*.ts")):
            if path.name.endswith(".test.ts"):
                continue
            files.append((path.relative_to(repo).as_posix(), path))
    for rel_file in INCLUDE_FILES:
        path = repo / rel_file
        if not path.is_file():
            raise FileNotFoundError(f"缺少文件: {path}")
        files.append((rel_file, path))

    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, allowZip64=True) as zf:
        # 最小 package.json 声明 type=module 供 Node.js 22/24 直接执行 TypeScript
        zf.writestr(ZipInfo("package.json"), json.dumps({"name": "changsha-maj-ppo", "type": "module"}, indent=2))
        for arcname, path in files:
            zf.writestr(ZipInfo(arcname), path.read_bytes())
        zf.writestr(ZipInfo("init/best.pt"), init_pt.read_bytes())

    with ZipFile(tmp) as zf:
        if zf.testzip() is not None:
            raise ValueError("压缩包 CRC 校验失败")
    tmp.replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    source_nb = repo / "training" / "ppo" / "PPO.ipynb"
    notebook = json.loads(source_nb.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        cell["source"] = [
            line.replace("PPO-Gen1-Bundle.zip", target.name).replace('EXPECTED_SHA = ""', f'EXPECTED_SHA = "{digest}"')
            for line in cell["source"]
        ]
    out_nb = out / "PPO-Gen1-Colab.ipynb"
    out_nb.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"已生成 PPO Colab 包: {target} ({target.stat().st_size:,} 字节) SHA-256={digest}")
    print(f"已生成配套笔记本: {out_nb}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--init-pt", type=Path, default=Path("build/nanikiru/models/gen1/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("build/nanikiru/colab"))
    args = parser.parse_args()
    pack_ppo(args.repo, args.init_pt, args.out)
