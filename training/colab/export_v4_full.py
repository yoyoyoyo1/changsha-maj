"""从 V4 完整检查点补导双预测头，原模型和续训文件保持不变。"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import torch
from torch import nn
import onnx
import onnxruntime as ort

from model import MahjongNetV4
from dataset import ACTION_IDS, require


class FullPolicy(nn.Module):
    """只接收公开特征和合法动作，共享主干计算，额外返回暗手和听口预测。"""

    def __init__(self, actor):
        """直接复用已严格加载的 V4 权重。"""
        super().__init__()
        self.actor = actor

    def forward(self, features, legal_action_mask):
        """保留原三输出、归一化张数和未经概率校准的听口原始分。"""
        logits, value, embedding, _, hand, wait = self.actor.forward_train(features, legal_action_mask)
        return logits, value, embedding, hand, wait


def export_full(checkpoint, destination):
    """从本人训练保存的 V4 权重导出，逐项对照 PyTorch 和同目录原始 ONNX。"""
    checkpoint = Path(checkpoint)
    meta_path = checkpoint.parent / "model.json"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = state["model"]
    require(state.get("arch", "v4") == "v4" and weights["body.0.weight"].shape[:2] == (256, 108),
            "需要 W=256、108 通道的 V4 检查点")
    require(all(k in weights for k in ("aux_hand.weight", "aux_hand.bias", "aux_wait.weight", "aux_wait.bias")),
            "检查点缺少双预测头，停止导出")
    require(not state.get("smoke", False) and not state.get("identity", {}).get("smoke", False),
            "不能发布冒烟模型")
    with torch.random.fork_rng(devices=[]):
        actor = MahjongNetV4()
    actor.load_state_dict(weights, strict=True)
    full = FullPolicy(actor).cpu().eval()
    is_ppo = "update" in state
    epoch = int(state["update"] if is_ppo else state["epoch"])
    base = "Model_PPO" if is_ppo else "Model_V4_SL"
    original = checkpoint.parent / (base + ".onnx")
    old = None
    if original.exists() and meta_path.exists() and checkpoint.name in ("best.pt", "best_ppo.pt"):
        spec = json.loads(meta_path.read_text(encoding="utf-8"))
        require(spec["channels"] == 108 and spec["featureVersion"] == 4 and int(spec["epoch"]) == epoch,
                "同目录模型和检查点版本不同，请核对训练目录")
        require(hashlib.sha256(original.read_bytes()).hexdigest() == spec["sha256"], "旧模型文件摘要不符")
        old = ort.InferenceSession(str(original), providers=["CPUExecutionProvider"])

    # 构造两组合法掩码以验证动态批量，避免影响正在训练的随机数流。
    rng = np.random.default_rng(886000000)
    x = rng.random((16, 108, 27), dtype=np.float32)
    mask = (rng.random((16, 171)) > 0.85).astype(np.float32)
    mask[:, 0] = 1
    args = (torch.from_numpy(x), torch.from_numpy(mask))
    inputs = ["features", "legal_action_mask"]
    outputs = ["logits", "value", "embedding", "aux_hand", "aux_wait_logits"]
    opts = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with tempfile.TemporaryDirectory() as work, torch.no_grad():
        path = Path(work) / (base + "_Full.onnx")
        torch.onnx.export(full, args, str(path), opset_version=17, input_names=inputs, output_names=outputs,
                          dynamic_axes={name: {0: "batch"} for name in inputs + outputs}, **opts)
        onnx.checker.check_model(str(path))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        require([v.name for v in session.get_inputs()] == inputs, "输入协议异常")
        require([v.name for v in session.get_outputs()] == outputs, "输出协议异常")
        for n in (1, 16):
            feed = dict(zip(inputs, (x[:n], mask[:n])))
            actual = session.run(outputs, feed)
            ref = full(args[0][:n], args[1][:n])
            for y, expected, shape in zip(actual, ref, [(n,171),(n,1),(n,128),(n,3,27),(n,3,27)]):
                require(y.shape == shape and np.isfinite(y).all(), "增强版输出维度或数值异常")
                np.testing.assert_allclose(y, expected.numpy(), atol=2e-4, rtol=2e-4)
            require(mask[np.arange(n), actual[0].argmax(1)].all(), "出现非法动作")
            require(((actual[3] >= 0) & (actual[3] <= 1)).all(), "暗手预测超出范围")
            if old is not None:
                for y, prev in zip(actual[:3], old.run(outputs[:3], feed)):
                    np.testing.assert_allclose(y, prev, atol=2e-4, rtol=2e-4)
        del session
        info = dict(arch="v4", featureVersion=4, actionVersion=1, actionIds=ACTION_IDS, tiles=27,
                    channels=108, actionCount=171, epoch=epoch, embeddingSize=128, smoke=False,
                    inputs=inputs, outputs=outputs, opset=17, verifiedBatchSizes=[1, 16],
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(), checkedAgainstOriginal=old is not None,
                    sourceCheckpoint=checkpoint.name, seatOffsets=[1, 2, 3],
                    aux_hand="张数除以 4 的回归值，形状 [B,3,27]",
                    aux_wait_logits="听口原始分，形状 [B,3,27]，使用加权损失，未经概率校准")
        # 额外存入独立压缩包，原三输出 ONNX、清单和检查点均不改写。
        out = Path(destination)
        out.mkdir(parents=True, exist_ok=True)
        name = f"{base}_Full-u{epoch}-{info['sha256'][:10]}.zip"
        pack = Path(work) / name
        with zipfile.ZipFile(pack, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.write(path, path.name)
            z.writestr("model_full.json", json.dumps(info, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(pack) as z:
            require(z.testzip() is None, "压缩包校验失败")
        target = out / name
        if not target.exists():
            with target.open("xb") as dest:
                dest.write(pack.read_bytes())
        with zipfile.ZipFile(target) as z:
            require(z.testzip() is None and hashlib.sha256(z.read(path.name)).hexdigest() == info["sha256"]
                    and json.loads(z.read("model_full.json")) == info, "目标包不匹配，请另选输出目录")
        print("增强版通过五输出数值核验", target, "已与原 ONNX 对照", old is not None)
        return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    export_full(options.checkpoint, options.out or options.checkpoint.parent / "full-export")
