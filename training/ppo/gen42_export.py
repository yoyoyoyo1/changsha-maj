"""从最佳 Gen 4.2 Hakugin 权重导出纯公开 11 输出 ONNX（物理剥离训练期 stem_ora），
完成 ONNXRuntime + Node pureOnnx.ts 双端精度门禁，并同步打包即插即用 FP16 三片 (~13MB) 线上权重。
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

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from dataset import ACTION_IDS
from gen42_model import ExportGen42, Gen42Hakugin, V6_CHANNELS

INPUTS_V6 = ['features', 'legal_action_mask']
OUTPUTS_V42 = dict(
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
            raise ValueError(f'Unsupported protobuf wire type {wt}')
        fields.append((fn, wt, buf[start:pos]))
    return fields


def _decode_ld(field_bytes: bytes) -> bytes:
    _, p = _read_varint(field_bytes, 0)
    length, p = _read_varint(field_bytes, p)
    return field_bytes[p:p + length]


def _encode_ld(fn: int, payload: bytes) -> bytes:
    return _encode_varint((fn << 3) | 2) + _encode_varint(len(payload)) + payload


def compress_onnx_weights_fp16(src_bytes: bytes, min_floats: int = 64) -> bytes:
    """将 ONNX 中 >=2D 权重张量无损转为 IEEE-754 FP16 (dtype=10)，保留 1D 偏置/BN/val_bins 为精确 FP32。"""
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
                vals = struct.unpack(f'<{cnt}f', raw)
                if all(math.isfinite(v) and abs(v) <= 65000.0 for v in vals):
                    fp16_raw = struct.pack(f'<{cnt}e', *vals)
                    nt = []
                    for tfn, twt, traw in t_fields:
                        if tfn == 2 and twt == 0:
                            nt.append(_encode_varint((2 << 3) | 0) + _encode_varint(10))
                        elif tfn == 9 and twt == 2:
                            nt.append(_encode_ld(9, fp16_raw))
                        else:
                            nt.append(traw)
                    t_bytes = b''.join(nt)
            out_graph.append(_encode_ld(5, t_bytes))
        out_model.append(_encode_ld(7, b''.join(out_graph)))
    return b''.join(out_model)


def verify_pure_onnx_v42(repo_root: Path, onnx_path: Path, sample_json: Path, max_tol: float = 5e-4):
    """直接调用 Node.js pureOnnx.ts (含 Wasm SIMD128) 实跑两输入 11 输出模型，校验零未知算子与数值精度。"""
    js = r"""
import { readFileSync } from 'node:fs';
import { createPureOnnxRuntime } from './src/mahjong-core/inference/pureOnnx.ts';
const [onnxPath, metaPath] = process.argv.slice(-2);
const bytes = new Uint8Array(readFileSync(onnxPath));
const payload = JSON.parse(readFileSync(metaPath, 'utf8'));
const rt = createPureOnnxRuntime();
const sess = await rt.InferenceSession.create(bytes);
const feeds = {
  features: new rt.Tensor('float32', new Float32Array(payload.features), payload.featDims),
  legal_action_mask: new rt.Tensor('float32', new Float32Array(payload.mask), payload.maskDims),
};
await sess.run(feeds); // 预热
const t0 = performance.now();
const out = await sess.run(feeds);
const ms = performance.now() - t0;
const report = { ms: Number(ms.toFixed(2)), maxErr: {} };
for (const [name, exp] of Object.entries(payload.expected)) {
  const actual = out[name].data;
  let m = 0;
  for (let i = 0; i < actual.length; i++) {
    const d = Math.abs(actual[i] - exp[i]);
    if (d > m) m = d;
  }
  report.maxErr[name] = Number(m.toExponential(3));
}
await sess.release();
console.log(JSON.stringify(report));
"""
    proc = subprocess.run(
        ['node', '--input-type=module', '-e', js, str(onnx_path), str(sample_json)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'pureOnnx.ts Gen 4.2 校验失败:\n{proc.stderr}\n{proc.stdout}')
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    worst = max(report['maxErr'].values())
    if worst > max_tol:
        raise ValueError(f'pureOnnx.ts Gen 4.2 数值误差超标 ({worst:.2e} > {max_tol:.2e}): {report}')
    return report


@torch.no_grad()
def export_best_v42(best: Path, out: Path, env, repo_root: Path):
    """导出 Gen 4.2 纯公开 11 输出 ONNX（物理不含 stem_ora）+ FP16 三片线上部署包。"""
    import onnx
    import onnxruntime as ort

    saved = torch.load(best, map_location='cpu', weights_only=True)
    net = Gen42Hakugin()
    net.load_state_dict(saved['model'])
    model = ExportGen42(net).eval()

    step = env.reset(16, seed=842000000, feature_version=6, bird_counts=[2], auto_reset=False)
    args = (torch.from_numpy(step.features), torch.from_numpy(step.masks))
    options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    tmp = out / 'gen42.tmp.onnx'
    torch.onnx.export(
        model,
        args,
        str(tmp),
        opset_version=17,
        input_names=INPUTS_V6,
        output_names=list(OUTPUTS_V42),
        dynamic_axes={name: {0: 'batch'} for name in INPUTS_V6 + list(OUTPUTS_V42)},
        **options,
    )
    onnx.checker.check_model(str(tmp))

    # 校验导出的 ONNX 计算图彻底不含训练期 stem_ora 权重
    onnx_model = onnx.load(str(tmp))
    ora_inits = [init.name for init in onnx_model.graph.initializer if 'stem_ora' in init.name]
    if ora_inits:
        raise RuntimeError(f'导出 ONNX 严禁包含训练期 Oracle 旁路权重: {ora_inits}')
    del onnx_model

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(tmp), sess_options=opts, providers=['CPUExecutionProvider'])
    for n in [1, 16]:
        x, m = args[0][:n], args[1][:n]
        actual = session.run(list(OUTPUTS_V42), {INPUTS_V6[0]: x.numpy(), INPUTS_V6[1]: m.numpy()})
        expected_tuple = model(x, m)
        for (name, width), expected, value in zip(OUTPUTS_V42.items(), expected_tuple, actual):
            if value.shape != (n, width) or not np.isfinite(value).all():
                raise ValueError(f'非法输出 {name}')
            np.testing.assert_allclose(value, expected.numpy(), atol=4e-4, rtol=4e-4, err_msg=name)
        if not m.numpy()[np.arange(n), actual[0].argmax(1)].all():
            raise ValueError('Gen 4.2 策略选择非法动作')
    del session

    # 1) Node pureOnnx.ts (FP32) 精确校验
    x1, m1 = args[0][:1], args[1][:1]
    exp1 = model(x1, m1)
    sample_json = out / 'pure_onnx_v42_check.json'
    sample_json.write_text(
        json.dumps(
            dict(
                features=x1.numpy().reshape(-1).tolist(),
                featDims=list(x1.shape),
                mask=m1.numpy().reshape(-1).tolist(),
                maskDims=list(m1.shape),
                expected={name: t.numpy().reshape(-1).tolist() for name, t in zip(OUTPUTS_V42, exp1)},
            )
        ),
        encoding='utf8',
    )
    pure_fp32 = verify_pure_onnx_v42(repo_root, tmp, sample_json, max_tol=5e-4)

    # 2) 生成 FP16 三片即插即用线上权重（~13MB，每片 < 5.6MB）并用 Node pureOnnx.ts 实跑验证！
    fp32_bytes = tmp.read_bytes()
    fp16_bytes = compress_onnx_weights_fp16(fp32_bytes)
    tmp_fp16 = out / 'gen42.fp16.tmp.onnx'
    tmp_fp16.write_bytes(fp16_bytes)
    pure_fp16 = verify_pure_onnx_v42(repo_root, tmp_fp16, sample_json, max_tol=2.5e-2)
    sample_json.unlink(missing_ok=True)
    tmp_fp16.unlink(missing_ok=True)

    base_spec = dict(
        arch='gen42',
        teacher=saved.get('teacherName', 'gen51-u106'),
        epoch=int(saved.get('update', 0)),
        channels=V6_CHANNELS,
        tiles=27,
        featureVersion=6,
        actionVersion=1,
        actionIds=ACTION_IDS,
        actionCount=171,
        embeddingSize=128,
        inputs=INPUTS_V6,
        outputs=list(OUTPUTS_V42),
        opset=17,
        smoke=bool(saved.get('smoke', False)),
        verifiedBatchSizes=[1, 16],
        evalVs41=saved.get('evalVs41'),
        holdoutVs41=saved.get('holdoutVs41'),
        entropy=saved.get('entropy'),
    )

    # 保存 FP32 完整 ONNX（供本地高吞吐 ONNXRuntime 盲测）
    fp32_spec = dict(base_spec, sha256=hashlib.sha256(fp32_bytes).hexdigest(), pureOnnxCheck=pure_fp32)
    tmp.replace(out / 'Model_PPO.onnx')
    (out / 'model.json').write_text(json.dumps(fp32_spec, indent=2, ensure_ascii=False), encoding='utf8')

    # 保存即插即用 FP16 三片目录 models/gen42/（可直接拷进仓库零改上线）
    fp16_dir = out / 'models' / 'gen42'
    fp16_dir.mkdir(parents=True, exist_ok=True)
    for old in fp16_dir.glob('Model_PPO.onnx*'):
        old.unlink()
    chunk = 5_600_000
    parts = [fp16_bytes[i:i + chunk] for i in range(0, len(fp16_bytes), chunk)]
    for idx, part_b in enumerate(parts, 1):
        (fp16_dir / f'Model_PPO.onnx.part{idx}').write_bytes(part_b)
    fp16_spec = dict(
        base_spec,
        sha256=hashlib.sha256(fp16_bytes).hexdigest(),
        weightDtype='float16',
        pureOnnxCheck=pure_fp16,
    )
    (fp16_dir / 'model.json').write_text(json.dumps(fp16_spec, indent=2, ensure_ascii=False), encoding='utf8')

    archive = out / 'Gen4.2-return.tmp'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for name in ('model.json', 'Model_PPO.onnx', 'best_ppo.pt', 'gen42_report.json'):
            p = out / name
            if p.is_file():
                z.write(p, name)
        for p in sorted(fp16_dir.iterdir()):
            if p.is_file():
                z.write(p, f'models/gen42/{p.name}')
    archive.replace(out / 'Gen4.2-return.zip')
    print(
        f"Gen 4.2 十一项输出 + pureOnnx.ts 双校验通过 | FP32={len(fp32_bytes)/1e6:.1f}MB ({pure_fp32['ms']}ms) | "
        f"FP16={len(fp16_bytes)/1e6:.1f}MB ({len(parts)}片, {pure_fp16['ms']}ms) | {out / 'Gen4.2-return.zip'}",
        flush=True,
    )
