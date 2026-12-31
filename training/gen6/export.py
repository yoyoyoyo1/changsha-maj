"""Gen 6 ExIt 纯公开 11 输出 ONNX 导出器：
- 导出 Opsets 17 FP32 并校验 PyTorch vs ORT 精度；
- 无损 FP16 压缩 >=2D 权重（~15MB）并按 5.6MB 自动切分 3 片至 models/gen6/；
- 调用 Node.js pureOnnx.ts（含 Wasm SIMD128）实跑校验零未知算子与双端数值对齐；
- 打包即插即用 Gen6-return.zip。
"""
import hashlib
import inspect
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from model import ExportGen6, Gen6ExIt, V7_CHANNELS

INPUTS_V7 = ["features", "legal_action_mask"]
OUTPUTS_GEN6 = dict(
    logits=171,
    value=1,
    embedding=128,
    action_q=171,
    danger=27,
    opponent_discard=81,
    meld_plan=108,
    hand_estimate=81,
    wait_estimate=81,
    opp_tenpai=3,
    opp_threat=3,
)

ACTION_IDS = dict(
    discard=0,
    ting=27,
    an_gang=54,
    bu_gang=81,
    kai_shai=108,
    midway_sixi=135,
    chi_low=162,
    chi_middle=163,
    chi_high=164,
    peng=165,
    gang=166,
    hu=167,
    pass_=168,
    qishou_hu=169,
    haidi=170,
)
ACTION_IDS_JSON = {("pass" if k == "pass_" else k): v for k, v in ACTION_IDS.items()}


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _split_fields(buf: bytes) -> list[tuple[int, int, bytes]]:
    fields = []
    pos = 0
    n = len(buf)
    while pos < n:
        start = pos
        tag, pos = _read_varint(buf, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            _, pos = _read_varint(buf, pos)
        elif wt == 1:
            pos += 8
        elif wt == 2:
            length, pos = _read_varint(buf, pos)
            pos += length
        elif wt == 5:
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        fields.append((fn, wt, buf[start:pos]))
    return fields


def _decode_ld(field_bytes: bytes) -> bytes:
    _, p = _read_varint(field_bytes, 0)
    length, p = _read_varint(field_bytes, p)
    return field_bytes[p:p + length]


def _encode_ld(fn: int, payload: bytes) -> bytes:
    return _encode_varint((fn << 3) | 2) + _encode_varint(len(payload)) + payload


def compress_onnx_weights_fp16(src_bytes: bytes, min_floats: int = 64) -> bytes:
    """将 ONNX 中 >=2D 权重无损转为 IEEE-754 FP16 (dtype=10)，保留 1D 偏置/Norm/val_bins 为精确 FP32。"""
    model_fields = _split_fields(src_bytes)
    out_model = []
    for fn, wt, raw_f in model_fields:
        if fn != 7 or wt != 2:
            out_model.append(raw_f)
            continue
        g_fields = _split_fields(_decode_ld(raw_f))
        out_graph = []
        for gfn, gwt, graw in g_fields:
            if gfn != 5 or gwt != 2:
                out_graph.append(graw)
                continue
            t_bytes = _decode_ld(graw)
            t_fields = _split_fields(t_bytes)
            dtype = None
            raw = None
            dims = []
            for tfn, twt, traw in t_fields:
                if tfn == 2 and twt == 0:
                    _, p = _read_varint(traw, 0)
                    dtype, _ = _read_varint(traw, p)
                elif tfn == 9 and twt == 2:
                    raw = _decode_ld(traw)
                elif tfn == 1:
                    if twt == 0:
                        _, p = _read_varint(traw, 0)
                        v, _ = _read_varint(traw, p)
                        dims.append(v)
                    elif twt == 2:
                        pl = _decode_ld(traw)
                        pp = 0
                        while pp < len(pl):
                            v, pp = _read_varint(pl, pp)
                            dims.append(v)
            if dtype == 1 and raw is not None and len(dims) >= 2 and (len(raw) // 4) >= min_floats:
                cnt = len(raw) // 4
                vals = struct.unpack(f"<{cnt}f", raw)
                if all(math.isfinite(v) and abs(v) <= 65000.0 for v in vals):
                    fp16_raw = struct.pack(f"<{cnt}e", *vals)
                    nt = []
                    for tfn, twt, traw in t_fields:
                        if tfn == 2 and twt == 0:
                            nt.append(_encode_varint((2 << 3) | 0) + _encode_varint(10))
                        elif tfn == 9 and twt == 2:
                            nt.append(_encode_ld(9, fp16_raw))
                        else:
                            nt.append(traw)
                    t_bytes = b"".join(nt)
            out_graph.append(_encode_ld(5, t_bytes))
        out_model.append(_encode_ld(7, b"".join(out_graph)))
    return b"".join(out_model)


def verify_pure_onnx_gen6(repo_root: Path, onnx_path: Path, sample_json: Path, max_tol: float = 2e-3) -> dict:
    """调用 Node.js pureOnnx.ts (含 Wasm SIMD128) 实跑两输入 11 输出 V7 模型，确保零未知算子与高精度。"""
    js = r"""
import { readFileSync } from 'node:fs';
import { createPureOnnxRuntime } from './src/mahjong-core/inference/pureOnnx.ts';
const [onnxPath, metaPath] = process.argv.slice(-2);
const sample = JSON.parse(readFileSync(metaPath, 'utf8'));
const bytes = new Uint8Array(readFileSync(onnxPath));
const rt = createPureOnnxRuntime();
const session = await rt.InferenceSession.create(bytes);
const feeds = {
  features: new rt.Tensor('float32', Float32Array.from(sample.features), sample.featuresDims),
  legal_action_mask: new rt.Tensor('float32', Float32Array.from(sample.mask), sample.maskDims),
};
const t0 = performance.now();
const out = await session.run(feeds);
const ms = performance.now() - t0;
await session.release();
const maxErr = {};
for (const [name, expected] of Object.entries(sample.expected)) {
  const actual = out[name]?.data;
  if (!actual || actual.length !== expected.length) {
    throw new Error(`输出 ${name} 缺失或长度不匹配`);
  }
  let diff = 0;
  for (let i = 0; i < expected.length; i++) {
    const d = Math.abs(actual[i] - expected[i]);
    if (Number.isNaN(d)) throw new Error(`输出 ${name}[${i}] 出现 NaN`);
    if (d > diff) diff = d;
  }
  maxErr[name] = Number(diff.toPrecision(4));
}
console.log(JSON.stringify({ ms: Number(ms.toFixed(2)), maxErr }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js, "--", str(onnx_path), str(sample_json)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, err in res["maxErr"].items():
        if err > max_tol:
            raise ValueError(f"pureOnnx.ts 对齐超限 ({onnx_path.name}): {name} maxErr={err} > {max_tol}")
    return res


def export_best_gen6(
    ckpt_path: Path,
    out_dir: Path,
    env,
    repo_root: Path,
    part_bytes: int = 5_600_000,
) -> Path:
    """导出 Gen 6 ExIt FP16 三片即插即用模型至 models/gen6/ 并打包 Gen6-return.zip。"""
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    q_alpha = float(ckpt.get("qBlendAlpha", 0.0))

    net = Gen6ExIt().eval()
    net.load_state_dict(ckpt["model"])
    wrapper = ExportGen6(net, q_blend_alpha=q_alpha).eval()

    # 用真实对局采样 16 个 V7 公开局面做导出与双端精度检验
    step = env.reset(16, seed=600600, feature_version=7, bird_counts=[2], auto_reset=False)
    sample_x = torch.from_numpy(step.features[:16].astype(np.float32, copy=False))
    sample_m = torch.from_numpy(step.masks[:16].astype(np.float32, copy=False))
    out_names = list(OUTPUTS_GEN6.keys())

    fp32_onnx = out_dir / "Model_PPO.fp32.onnx"
    export_kw = dict(
        input_names=INPUTS_V7,
        output_names=out_names,
        dynamic_axes={
            "features": {0: "batch"},
            "legal_action_mask": {0: "batch"},
            **{k: {0: "batch"} for k in out_names},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kw["dynamo"] = False

    torch.onnx.export(wrapper, (sample_x[:1], sample_m[:1]), str(fp32_onnx), **export_kw)

    # 1) PyTorch vs ORT FP32 批量 1 & 16 双重核验
    sess = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for bsz in (1, min(16, len(sample_x))):
            bx, bm = sample_x[:bsz], sample_m[:bsz]
            pt_outs = wrapper(bx, bm)
            ort_outs = sess.run(out_names, {"features": bx.numpy(), "legal_action_mask": bm.numpy()})
            for name, pt_t, ort_a in zip(out_names, pt_outs, ort_outs):
                diff = float(np.max(np.abs(pt_t.numpy() - ort_a)))
                if not math.isfinite(diff) or diff > 2e-4:
                    raise ValueError(f"ORT FP32 校验失败 (B={bsz}, {name}): maxErr={diff}")

    # 2) 无损 FP16 权重量化 + Node.js pureOnnx.ts (Wasm SIMD128) 双端对齐校验
    fp32_bytes = fp32_onnx.read_bytes()
    fp16_bytes = compress_onnx_weights_fp16(fp32_bytes)
    fp16_onnx = out_dir / "Model_PPO.onnx"
    fp16_onnx.write_bytes(fp16_bytes)
    fp16_sha = hashlib.sha256(fp16_bytes).hexdigest()

    with torch.no_grad():
        pt1 = wrapper(sample_x[:1], sample_m[:1])
    sample_json = out_dir / "_pure_onnx_sample.json"
    sample_json.write_text(
        json.dumps(
            dict(
                features=sample_x[:1].numpy().reshape(-1).tolist(),
                featuresDims=list(sample_x[:1].shape),
                mask=sample_m[:1].numpy().reshape(-1).tolist(),
                maskDims=list(sample_m[:1].shape),
                expected={name: t.numpy().reshape(-1).tolist() for name, t in zip(out_names, pt1)},
            )
        ),
        encoding="utf8",
    )
    pure_fp32 = verify_pure_onnx_gen6(repo_root, fp32_onnx, sample_json, max_tol=5e-4)
    pure_fp16 = verify_pure_onnx_gen6(repo_root, fp16_onnx, sample_json, max_tol=5e-3)
    sample_json.unlink(missing_ok=True)
    fp32_onnx.unlink(missing_ok=True)

    # 3) 切分 FP16 权重至 models/gen6/Model_PPO.onnx.part1/2/3 + model.json
    model_dir = out_dir / "models" / "gen6"
    model_dir.mkdir(parents=True, exist_ok=True)
    for old in model_dir.glob("Model_PPO.onnx.part*"):
        old.unlink()
    parts = []
    for idx, off in enumerate(range(0, len(fp16_bytes), part_bytes), start=1):
        p = model_dir / f"Model_PPO.onnx.part{idx}"
        p.write_bytes(fp16_bytes[off:off + part_bytes])
        parts.append(p)

    meta = dict(
        arch="gen6",
        method="zero-ppo-crn-exit",
        teacher=str(ckpt.get("teacher", "gen42-fp16-onnx")),
        iter=int(ckpt.get("iter", 0)),
        channels=V7_CHANNELS,
        tiles=27,
        featureVersion=7,
        actionVersion=1,
        actionIds=ACTION_IDS_JSON,
        actionCount=171,
        embeddingSize=128,
        inputs=INPUTS_V7,
        outputs=out_names,
        opset=17,
        smoke=bool(ckpt.get("smoke", False)),
        qBlendAlpha=q_alpha,
        verifiedBatchSizes=[1, min(16, len(sample_x))],
        evalVs42=ckpt.get("evalVs42"),
        holdoutVs42=ckpt.get("holdoutVs42"),
        sha256=fp16_sha,
        weightDtype="float16",
        pureOnnxCheck=pure_fp16,
        pureOnnxFp32Ms=pure_fp32["ms"],
    )
    meta_path = model_dir / "model.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")

    # 4) 打包 Gen6-return.zip（解压到项目根目录即可直接生效 models/gen6/）
    zip_path = out_dir / "Gen6-return.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        for p in parts:
            zf.write(p, f"models/gen6/{p.name}")
        zf.write(meta_path, "models/gen6/model.json")
        zf.write(ckpt_path, "best_gen6.pt")
        rep = out_dir / "gen6_report.json"
        if rep.is_file():
            zf.write(rep, "gen6_report.json")
    fp16_onnx.unlink(missing_ok=True)
    print(
        f"[export] Gen 6 FP16 导出校验通过: {len(fp16_bytes)/1e6:.2f} MB ({len(parts)} 片) | "
        f"pureOnnx={pure_fp16['ms']}ms | qAlpha={q_alpha} | 回传包={zip_path}",
        flush=True,
    )
    return zip_path
