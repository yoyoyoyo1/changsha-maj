"""从最佳 Gen 5.0 旗舰权重导出完整 13 项 ONNX 输出，并自动执行 ONNXRuntime + Node pureOnnx.ts 双重校验。"""
import hashlib
import inspect
import json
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
from gen5_model import ExportGen5, Gen5Flagship, V5_CHANNELS, V5_SEQ_DIM, V5_SEQ_LEN

OUTPUTS_V5 = dict(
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
    world_weights=4,
    world_q=684,
)

INPUTS_V5 = ['features', 'events', 'legal_action_mask']


def verify_pure_onnx_node(repo_root: Path, onnx_path: Path, model_json_path: Path, sample_npz: Path):
    """直接调用 Node.js pureOnnx.ts 实跑导出模型，零未知算子、校验与 PyTorch 数值误差 < 5e-4 并测延迟。"""
    js = r"""
import { readFileSync } from 'node:fs';
import { createPureOnnxRuntime } from './src/mahjong-core/inference/pureOnnx.ts';
const [onnxPath, metaPath] = process.argv.slice(-2);
const bytes = new Uint8Array(readFileSync(onnxPath));
const payload = JSON.parse(readFileSync(metaPath, 'utf8'));
const rt = createPureOnnxRuntime();
const sess = await rt.InferenceSession.create(bytes);
const t0 = performance.now();
const feeds = {
  features: new rt.Tensor('float32', new Float32Array(payload.features), payload.featDims),
  events: new rt.Tensor('float32', new Float32Array(payload.events), payload.evDims),
  legal_action_mask: new rt.Tensor('float32', new Float32Array(payload.mask), payload.maskDims),
};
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
        ['node', '--input-type=module', '-e', js, str(onnx_path), str(sample_npz)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'pureOnnx.ts 校验失败:\n{proc.stderr}\n{proc.stdout}')
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    worst = max(report['maxErr'].values())
    if worst > 5e-4:
        raise ValueError(f'pureOnnx.ts 数值误差超标: {report}')
    return report


@torch.no_grad()
def export_best_v5(best: Path, out: Path, env, repo_root: Path, confirmed: bool = False):
    """导出 Gen 5.0 旗舰 ONNX，逐项核验动态批量、合法动作、ONNXRuntime 与纯 TS pureOnnx.ts 一致性。"""
    import onnx
    import onnxruntime as ort

    saved = torch.load(best, map_location='cpu', weights_only=True)
    net = Gen5Flagship()
    net.load_state_dict(saved['model'])
    model = ExportGen5(net).eval()

    step = env.reset(16, seed=820000000, feature_version=5, bird_counts=[2], auto_reset=False)
    args = (
        torch.from_numpy(step.features),
        torch.from_numpy(step.events),
        torch.from_numpy(step.masks),
    )
    options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    tmp = out / 'gen5.tmp.onnx'
    torch.onnx.export(
        model,
        args,
        str(tmp),
        opset_version=17,
        input_names=INPUTS_V5,
        output_names=list(OUTPUTS_V5),
        dynamic_axes={name: {0: 'batch'} for name in INPUTS_V5 + list(OUTPUTS_V5)},
        **options,
    )
    onnx.checker.check_model(str(tmp))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(tmp), sess_options=opts, providers=['CPUExecutionProvider'])
    for n in [1, 16]:
        x, e, m = args[0][:n], args[1][:n], args[2][:n]
        actual = session.run(
            list(OUTPUTS_V5),
            {INPUTS_V5[0]: x.numpy(), INPUTS_V5[1]: e.numpy(), INPUTS_V5[2]: m.numpy()},
        )
        expected_tuple = model(x, e, m)
        for (name, width), expected, value in zip(OUTPUTS_V5.items(), expected_tuple, actual):
            if value.shape != (n, width) or not np.isfinite(value).all():
                raise ValueError(f'非法输出 {name}')
            np.testing.assert_allclose(value, expected.numpy(), atol=4e-4, rtol=4e-4, err_msg=name)
        if not m.numpy()[np.arange(n), actual[0].argmax(1)].all():
            raise ValueError('策略选择非法动作')
    del session

    # 额外实跑本地 Node pureOnnx.ts 门禁校验（batch=1）
    x1, e1, m1 = args[0][:1], args[1][:1], args[2][:1]
    exp1 = model(x1, e1, m1)
    sample_json = out / 'pure_onnx_check.json'
    sample_json.write_text(
        json.dumps(
            dict(
                features=x1.numpy().reshape(-1).tolist(),
                featDims=list(x1.shape),
                events=e1.numpy().reshape(-1).tolist(),
                evDims=list(e1.shape),
                mask=m1.numpy().reshape(-1).tolist(),
                maskDims=list(m1.shape),
                expected={name: t.numpy().reshape(-1).tolist() for name, t in zip(OUTPUTS_V5, exp1)},
            )
        ),
        encoding='utf8',
    )
    pure_report = verify_pure_onnx_node(repo_root, tmp, out / 'model.json', sample_json)
    sample_json.unlink(missing_ok=True)

    spec = dict(
        arch='gen5',
        teacher=saved.get('teacherName', 'gen41-ppo'),
        epoch=saved['update'],
        channels=V5_CHANNELS,
        seqLen=V5_SEQ_LEN,
        seqDim=V5_SEQ_DIM,
        tiles=27,
        featureVersion=5,
        actionVersion=1,
        actionIds=ACTION_IDS,
        actionCount=171,
        embeddingSize=128,
        inputs=INPUTS_V5,
        outputs=list(OUTPUTS_V5),
        opset=17,
        smoke=saved['smoke'],
        sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
        verifiedBatchSizes=[1, 16],
        pureOnnxCheck=pure_report,
        evaluation=saved.get('evaluation', {}),
    )
    tmp.replace(out / 'Model_PPO.onnx')
    (out / 'model.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding='utf8')
    archive = out / 'Gen5.0-return.tmp'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for name in ['model.json', 'Model_PPO.onnx', 'history.json', 'best_ppo.pt']:
            if (out / name).is_file():
                z.write(out / name, name)
        if confirmed and (out / 'holdout.json').is_file():
            z.write(out / 'holdout.json', 'holdout.json')
    archive.replace(out / 'Gen5.0-return.zip')
    print(
        f"Gen 5.0 十三项输出 + pureOnnx.ts 校验通过 ({pure_report['ms']}ms) | 最佳轮次 {saved['update']} | {out / 'Gen5.0-return.zip'}",
        flush=True,
    )
