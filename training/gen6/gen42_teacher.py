"""冻结 Gen 4.2 FP16 ONNX 老师/基准封装（零 .pt 依赖，自动优先 GPU ORT 并带安全 CPU 回退）+ 异风格对手变体。"""
import os
from pathlib import Path

import numpy as np
import torch


def read_onnx_bytes(path_or_dir: Path) -> bytes:
    """支持目录、单文件 .onnx 或分片 .onnx.part1 自动拼接读取。"""
    p = Path(path_or_dir)
    if p.is_dir():
        for name in ("Model_PPO.onnx", "Model_PPO.onnx.part1"):
            cand = p / name
            if cand.is_file():
                p = cand
                break
    if not p.is_file() and not p.name.endswith(".part1"):
        p1 = Path(f"{p}.part1")
        if p1.is_file():
            p = p1
    if not p.is_file():
        raise FileNotFoundError(f"找不到 Gen 4.2 ONNX 模型文件: {path_or_dir}")
    s = str(p)
    if not s.endswith(".part1"):
        return p.read_bytes()
    prefix = s[:-len("part1")]
    chunks = []
    idx = 1
    while True:
        part = Path(f"{prefix}part{idx}")
        if not part.is_file():
            break
        chunks.append(part.read_bytes())
        idx += 1
    if not chunks:
        raise FileNotFoundError(f"找不到 ONNX 分片文件: {p}")
    return b"".join(chunks)


def upcast_fp16_initializers_to_fp32(raw: bytes) -> bytes:
    """将仓库中供 pureOnnx.ts 使用的混合精度 FP16 权重头还原为纯 FP32，供 ONNXRuntime GPU/CPU 严格类型校验通过。"""
    import onnx
    from onnx import TensorProto, numpy_helper

    model = onnx.load_from_string(raw)
    changed = False
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32, copy=False)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
            changed = True
    return model.SerializeToString() if changed else raw


class Gen42OnnxTeacher:
    """加载仓库自带的 Gen 4.1 (V4/108ch) 或 Gen 4.2 (V6/164ch) ONNX，作为 Stage 0 冷启老师与全流程盲测基准。"""

    def __init__(self, model_dir_or_path: Path, device: torch.device, cpu_threads: int = 0):
        import json
        import onnxruntime as ort

        self.device = device
        p_in = Path(model_dir_or_path)
        info_path = (p_in / "model.json") if p_in.is_dir() else (p_in.parent / "model.json")
        meta = json.loads(info_path.read_text(encoding="utf8")) if info_path.is_file() else {}
        self.channels = int(meta.get("channels", 164))
        arch = str(meta.get("arch", f"gen{self.channels}"))
        epoch = meta.get("epoch")
        self.tag = f"{arch}-u{epoch}" if epoch is not None else arch
        raw = upcast_fp16_initializers_to_fp32(read_onnx_bytes(model_dir_or_path))

        # 如果环境装有 onnxruntime-gpu，尝试预加载 PyTorch 同源 CUDA/cuDNN 动态库后启用 CUDAExecutionProvider
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        threads = cpu_threads if cpu_threads > 0 else max(4, min(12, os.cpu_count() or 8))
        opts.intra_op_num_threads = threads

        avail = ort.get_available_providers()
        self.session = None
        if device.type == "cuda" and "CUDAExecutionProvider" in avail:
            try:
                sess = ort.InferenceSession(raw, sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                in_ch = sess.get_inputs()[0].shape[1]
                if isinstance(in_ch, int) and in_ch > 0:
                    self.channels = in_ch
                # 启动时立即做一次 1 样本实跑门禁，确保 cuDNN/CUDA 真正可用无隐性报错
                dummy_x = np.zeros((1, self.channels, 27), dtype=np.float32)
                dummy_m = np.ones((1, 171), dtype=np.float32)
                sess.run(["logits"], {"features": dummy_x, "legal_action_mask": dummy_m})
                self.session = sess
            except Exception as exc:
                print(f"[OnnxTeacher] CUDA EP 不可用，自动回退多线程 CPU EP: {exc}", flush=True)

        if self.session is None:
            self.session = ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])
            in_ch = self.session.get_inputs()[0].shape[1]
            if isinstance(in_ch, int) and in_ch > 0:
                self.channels = in_ch

        self.provider = self.session.get_providers()[0]
        self.output_names = [o.name for o in self.session.get_outputs()]
        print(
            f"[OnnxTeacher] 已加载 {self.tag} ONNX ({len(raw)/1e6:.2f} MB, {self.channels}ch, {len(self.output_names)}头) "
            f"| provider={self.provider} | threads={threads}",
            flush=True,
        )

    def predict_logits(
        self,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """极速批量前向（自动切片前 164 通道），返回 logits [N, 171] float32。"""
        n = len(obs_np)
        if n == 0:
            return np.zeros((0, 171), dtype=np.float32)
        out = np.empty((n, 171), dtype=np.float32)
        bsz = batch_size if "CUDA" in self.provider else min(batch_size, 256)
        for s0 in range(0, n, bsz):
            sl = slice(s0, min(n, s0 + bsz))
            x = np.ascontiguousarray(obs_np[sl, :self.channels, :], dtype=np.float32)
            m = np.ascontiguousarray(mask_np[sl], dtype=np.float32)
            logits = self.session.run(["logits"], {"features": x, "legal_action_mask": m})[0]
            out[sl] = np.where(m > 0.5, logits, -1e9)
        return out

    def predict_distill_targets(
        self,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        batch_size: int = 1024,
    ) -> dict[str, np.ndarray]:
        """提取 Stage 0 软蒸馏所需的教师输出（自动兼容 9 头 Gen 4.1 与 11 头 Gen 4.2）。"""
        n = len(obs_np)
        want = [o for o in ("logits", "action_q", "danger") if o in self.output_names]
        res = {
            "logits": np.empty((n, 171), dtype=np.float32),
            "action_q": np.empty((n, 171), dtype=np.float32),
            "danger": np.zeros((n, 27), dtype=np.float32),
        }
        if n == 0:
            return res
        bsz = batch_size if "CUDA" in self.provider else min(batch_size, 256)
        for s0 in range(0, n, bsz):
            sl = slice(s0, min(n, s0 + bsz))
            x = np.ascontiguousarray(obs_np[sl, :self.channels, :], dtype=np.float32)
            m = np.ascontiguousarray(mask_np[sl], dtype=np.float32)
            outs = self.session.run(want, {"features": x, "legal_action_mask": m})
            out_map = dict(zip(want, outs))
            res["logits"][sl] = np.where(m > 0.5, out_map["logits"], -1e9)
            res["action_q"][sl] = out_map["action_q"]
            if "danger" in out_map:
                res["danger"][sl] = out_map["danger"]
        return res


def apply_opponent_style(
    logits: torch.Tensor,
    obs: torch.Tensor,
    mask: torch.Tensor,
    danger: torch.Tensor,
    style: str,
) -> torch.Tensor:
    """将任意神经网实时调制为 4 类真人常见打法风格，供反事实训练期模拟真实牌桌多样性。"""
    adj = logits.float().clone()
    if style == "aggressive_caller":
        # 激进快鸣流：爱吃碰抢听、敢冲生张
        adj[:, 162:166] += 0.85
        adj[:, 0:27] += 0.9 * danger
        adj[:, 27:54] += 0.9 * danger
    elif style == "dahu_hunter":
        # 大胡疯狗流：优先往大胡向听最低的牌靠拢，非大胡跃迁时不爱乱吃碰
        big_sh = obs[:, 72, :].float()  # (big+1)/14, 0=invalid
        big_bonus = torch.where(big_sh > 1e-4, (1.0 - big_sh) * 2.2, torch.zeros_like(big_sh))
        adj[:, 0:27] += big_bonus
        adj[:, 27:54] += big_bonus
        dahu_jump = (obs[:, 85, :].amax(dim=1) > 1e-4) | (obs[:, 81, :].amax(dim=1) > 1e-4)
        adj[:, 162:166] += torch.where(dahu_jump[:, None], adj.new_tensor(0.45), adj.new_tensor(-0.65))
    elif style == "tight_defender":
        # 极度铁龟流：严防点炮、少副露
        adj[:, 162:166] -= 0.45
        adj[:, 0:27] -= 2.4 * danger
        adj[:, 27:54] -= 2.0 * danger
    elif style == "fast_tempo":
        # 极速平胡流：追最小向听与最大进张、偏快攻
        sh = obs[:, 32, :].float()
        eff = obs[:, 33, :].float()
        speed = torch.where(sh > 1e-4, (1.0 - sh) * 1.6 + eff * 2.0, torch.zeros_like(sh))
        adj[:, 0:27] += speed
        adj[:, 27:54] += speed
        adj[:, 162:166] += 0.40
    return adj.masked_fill(mask < 0.5, -1e9)
