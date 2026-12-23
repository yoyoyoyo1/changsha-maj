"""从白名单创建可直接上传的公开训练包，另生成绑定文件摘要的 Colab 笔记本。"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from dataset import read_manifest, require


def pack(root, out, with_oracle=False):
    """打包可上传的训练包，可选携带离线 Oracle 分片以同步预训练非对称 Critic。"""
    source = Path(__file__).resolve().parent
    meta = read_manifest(root)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"M15-Gen0-{meta['games']}" + ("-oracle" if with_oracle else "")
    target = out / (stem + ".zip")
    temp = target.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", compression=ZIP_STORED, allowZip64=True) as archive:
        for name in ("README.md", "dataset.py", "model.py", "train.py"):
            archive.writestr(ZipInfo(name), (source / name).read_bytes())
        archive.writestr(ZipInfo("manifest.json"), (root / "manifest.json").read_bytes())
        for item in meta["shards"]:
            data = (root / item["file"]).read_bytes()
            require(hashlib.sha256(data).hexdigest() == item["sha256"], "分片校验失败 " + item["file"])
            archive.writestr(ZipInfo(item["file"]), data)
        if with_oracle:
            private = json.loads((root / "oracle.json").read_text(encoding="utf-8"))
            archive.writestr(ZipInfo("oracle.json"), (root / "oracle.json").read_bytes())
            for item in private["shards"]:
                data = (root / item["file"]).read_bytes()
                require(hashlib.sha256(data).hexdigest() == item["sha256"], "Oracle 分片校验失败 " + item["file"])
                archive.writestr(ZipInfo(item["file"]), data)
    with ZipFile(temp) as archive:
        require(archive.testzip() is None, "压缩包 CRC 校验失败")
    temp.replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    # 上传时只需取这一对文件，笔记本会在运行脚本前核对整个压缩包。
    notebook = json.loads((source / "M15.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        cell["source"] = [
            line.replace("M15-Gen0-100000.zip", target.name)
                .replace('EXPECTED_SHA = ""', f'EXPECTED_SHA = "{digest}"')
                .replace("USE_ORACLE = False", f"USE_ORACLE = {str(with_oracle)}")
            for line in cell["source"]
        ]
    book = target.with_suffix(".ipynb")
    book.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(target, target.stat().st_size, "字节", digest)
    print(book)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/nanikiru/colab"))
    parser.add_argument("--with-oracle", action="store_true", help="一并打包 oracle/ 供非对称 Critic 预训练")
    args = parser.parse_args()
    pack(args.root, args.out, with_oracle=args.with_oracle)
