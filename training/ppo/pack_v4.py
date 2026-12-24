"""打包 V4 (真 Gen 4 · 104 通道读河猜牌 + 21 档分布价值) 一体化 Colab 炼丹包。"""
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
    "src/mahjong-core/inference/pureOnnx.ts",
    "src/mahjong-core/inference/nodePolicy.ts",
    "scripts/nanikiru/export.ts",
    "scripts/nanikiru/ppoBridge.ts",
    "scripts/nanikiru/table.ts",
    "training/colab/dataset.py",
    "training/colab/model.py",
    "training/colab/train.py",
    "training/ppo/env_client.py",
    "training/ppo/export_neural_sl.py",
    "training/ppo/ppo_train.py",
]
OPTIONAL_SEEDS = [
    ("seed_opponents/gen3.8/best_ppo.pt", "build/nanikiru/models/gen3.8/best_ppo.pt"),
    ("seed_opponents/gen3.5/best_ppo.pt", "build/nanikiru/models/gen3.5/best_ppo.pt"),
    ("seed_opponents/gen3/best_ppo.pt", "build/nanikiru/models/v2-gen3/best_ppo.pt"),
]


def pack_v4(repo: Path, out: Path):
    repo = repo.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "Gen4-V4-Bundle.zip"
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
            raise FileNotFoundError(f"缺少源码文件: {path}")
        files.append((rel_file, path))

    bundled_seeds: list[str] = []
    for arcname, rel_src in OPTIONAL_SEEDS:
        src = repo / rel_src
        if src.is_file():
            files.append((arcname, src))
            bundled_seeds.append(arcname)

    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, allowZip64=True) as zf:
        zf.writestr(ZipInfo("package.json"), json.dumps({"name": "changsha-maj-v4-gen4", "type": "module"}, indent=2))
        for arcname, path in files:
            zf.writestr(ZipInfo(arcname), path.read_bytes())

    with ZipFile(tmp) as zf:
        if zf.testzip() is not None:
            raise ValueError("压缩包 CRC 校验失败")
    tmp.replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    source_nb = repo / "training" / "ppo" / "PPO_V4.ipynb"
    notebook = json.loads(source_nb.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        cell["source"] = [
            line.replace("Gen4-V4-Bundle.zip", target.name).replace('EXPECTED_SHA = ""', f'EXPECTED_SHA = "{digest}"')
            for line in cell["source"]
        ]
    out_nb = out / "Gen4-V4-Colab.ipynb"
    out_nb.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"已生成 V4 (真 Gen 4) Colab 炼丹包: {target} ({target.stat().st_size:,} 字节) SHA-256={digest}")
    print(f"已内置跨代对手权重 ({len(bundled_seeds)} 个): {', '.join(bundled_seeds) if bundled_seeds else '无（将从云盘自动检索）'}")
    print(f"已生成配套笔记本: {out_nb}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("build/nanikiru/colab"))
    args = parser.parse_args()
    pack_v4(args.repo, args.out)
