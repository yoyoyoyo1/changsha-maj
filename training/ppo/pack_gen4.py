"""打包 Gen 4 (V3 88通道) 一体化 Colab 炼丹包（~160 KB 纯源码 + SHA-256 锁定笔记本）。"""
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
    "training/ppo/ppo_train.py",
]


OPTIONAL_SEED_OPPONENTS = [
    ("seed_opponents/gen2/best_ppo.pt", "build/nanikiru/models/v2-gen2/best_ppo.pt"),
    ("seed_opponents/gen1/best.pt", "build/nanikiru/models/gen1/best.pt"),
]


def pack_gen4(repo: Path, out: Path):
    repo = repo.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "Gen4-Bundle.zip"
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
    bundled_opps: list[str] = []
    for arcname, rel_src in OPTIONAL_SEED_OPPONENTS:
        src = repo / rel_src
        if src.is_file():
            files.append((arcname, src))
            bundled_opps.append(arcname)

    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, allowZip64=True) as zf:
        zf.writestr(ZipInfo("package.json"), json.dumps({"name": "changsha-maj-gen4", "type": "module"}, indent=2))
        for arcname, path in files:
            zf.writestr(ZipInfo(arcname), path.read_bytes())

    with ZipFile(tmp) as zf:
        if zf.testzip() is not None:
            raise ValueError("压缩包 CRC 校验失败")
    tmp.replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    source_nb = repo / "training" / "ppo" / "PPO_Gen4.ipynb"
    notebook = json.loads(source_nb.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        cell["source"] = [
            line.replace("Gen4-Bundle.zip", target.name).replace('EXPECTED_SHA = ""', f'EXPECTED_SHA = "{digest}"')
            for line in cell["source"]
        ]
    out_nb = out / "Gen4-Colab.ipynb"
    out_nb.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"已生成 Gen 4 Colab 炼丹包: {target} ({target.stat().st_size:,} 字节) SHA-256={digest}")
    if bundled_opps:
        print(f"已内置跨代对手权重: {', '.join(bundled_opps)}")
    print(f"已生成配套笔记本: {out_nb}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("build/nanikiru/colab"))
    args = parser.parse_args()
    pack_gen4(args.repo, args.out)
