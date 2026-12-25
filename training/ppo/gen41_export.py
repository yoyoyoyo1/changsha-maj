"""从最佳 Gen 4.1 权重导出带完整辅助头的 ONNX，使用真实牌局校验。"""
import hashlib
import inspect
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from gen41_model import Gen41, Export41
from dataset import ACTION_IDS

OUTPUTS = dict(logits=171, value=1, embedding=128, action_q=171, danger=27,
               opponent_discard=81, meld_plan=108, hand_estimate=81, wait_estimate=81)


@torch.no_grad()
def export_best(best, out, env, confirmed=False):
    """保留公开策略的全部输出，逐个验证动态批量、有限值、合法动作和 PyTorch 一致性。"""
    import onnx
    import onnxruntime as ort

    saved = torch.load(best, map_location='cpu', weights_only=True)
    net = Gen41()
    net.load_state_dict(saved['model'])
    model = Export41(net).eval()
    step = env.reset(16, seed=820000000, feature_version=4, bird_counts=[2], auto_reset=False)
    inputs = ['features', 'legal_action_mask']
    args = (torch.from_numpy(step.features), torch.from_numpy(step.masks))
    options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    tmp = out / 'gen41.tmp.onnx'
    torch.onnx.export(model, args, str(tmp), opset_version=17, input_names=inputs, output_names=list(OUTPUTS),
                      dynamic_axes={name: {0: 'batch'} for name in inputs + list(OUTPUTS)}, **options)
    onnx.checker.check_model(str(tmp))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(tmp), sess_options=opts, providers=['CPUExecutionProvider'])
    for n in [1, 16]:
        x, m = args[0][:n], args[1][:n]
        actual = session.run(list(OUTPUTS), {inputs[0]: x.numpy(), inputs[1]: m.numpy()})
        for (name, width), expected, value in zip(OUTPUTS.items(), model(x, m), actual):
            if value.shape != (n, width) or not np.isfinite(value).all():
                raise ValueError(f'非法输出 {name}')
            np.testing.assert_allclose(value, expected.numpy(), atol=3e-4, rtol=3e-4, err_msg=name)
        if not m.numpy()[np.arange(n), actual[0].argmax(1)].all():
            raise ValueError('策略选择非法动作')
    del session
    spec = dict(arch='gen41', teacher='gen4-u32-ppo', epoch=saved['update'], channels=108, tiles=27,
                featureVersion=4, actionVersion=1, actionIds=ACTION_IDS, actionCount=171,
                embeddingSize=128, inputs=inputs, outputs=list(OUTPUTS), opset=17, smoke=saved['smoke'],
                sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(), verifiedBatchSizes=[1, 16],
                evaluation=saved['evaluation'])
    tmp.replace(out / 'Model_PPO.onnx')
    (out / 'model.json').write_text(json.dumps(spec, indent=2), encoding='utf8')
    archive = out / 'Gen4.1-return.tmp'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        for name in ['model.json', 'Model_PPO.onnx', 'history.json', 'best_ppo.pt']:
            z.write(out / name, name)
        if confirmed:
            z.write(out / 'holdout.json', 'holdout.json')
    archive.replace(out / 'Gen4.1-return.zip')
    print('Gen 4.1 九项输出校验通过，最佳轮次', saved['update'], out / 'Gen4.1-return.zip', flush=True)
