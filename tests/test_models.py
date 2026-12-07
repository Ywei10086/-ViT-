"""用合成图验证实际 GPU 路径，不下载权重，也不读取训练或测试数据。"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import torch
from torch import nn

from src.models import build_model, parameter_counts
from src.utils import amp_context, seed_everything, sync, write_json


def check_strategy(strategy, device):
    config = {"strategy": strategy, "model_name": "vit_base_patch16_224.augreg_in21k_ft_in1k",
              "num_classes": 37, "pretrained": False, "lora_r": 8, "lora_alpha": 16,
              "lora_dropout": .1, "drop_path": .1, "pooling": "cls"}
    model = build_model(config, pretrained=False).to(device).train()
    parameters = parameter_counts(model)
    images = torch.randn(2, 3, 224, 224, device=device)
    labels = torch.tensor([0, 36], device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with amp_context(device, "bf16"):
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
    assert logits.shape == (2, 37)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    frozen = [(name, parameter) for name, parameter in model.named_parameters() if not parameter.requires_grad]
    assert all(parameter.grad is None for _, parameter in frozen), "Frozen parameter received a gradient"
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for _, parameter in trainable), "Missing/non-finite trainable gradient"
    assert any(torch.count_nonzero(parameter.grad) > 0 for _, parameter in trainable), "All gradients are zero"
    if strategy in {"scratch", "full"}:
        assert not frozen
    if strategy == "linear":
        assert all(name.startswith("head.") for name, _ in trainable)
        assert parameters["trainable"] == 769 * 37
        assert not model.backbone.training
    if strategy == "lora":
        assert all("lora_" in name or "modules_to_save" in name for name, _ in trainable)
        assert sum(name.endswith("qkv") for name, _ in model.get_base_model().named_modules()) == 12
        assert parameters["trainable"] == 12 * 8 * (768 + 2304) + 769 * 37
    sync(device)
    result = {"strategy": strategy, "parameters": parameters, "loss": float(loss.detach()),
              "seconds": time.perf_counter() - started,
              "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0,
              "forward_backward_finite": True, "freezing_contract_passed": True}
    if strategy == "lora":
        # 先更新B矩阵，确保验证的是非零LoRA增量，而非初始化时恒等合并。
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            before = model(images).float()
            merged = model.merge_and_unload().eval()
            after = merged(images).float()
        torch.testing.assert_close(after, before, atol=2e-5, rtol=1e-4)
        result["merge_max_abs_logit_error"] = float((before - after).abs().max())
        result["merge_equivalent_after_update"] = True
        assert not any("lora_" in name for name, _ in merged.named_parameters())
        del optimizer, merged, before, after
    del model, images, labels, logits, loss, trainable, frozen
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/verification/model_smoke.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    arguments = parser.parse_args()
    seed_everything(123)
    torch.set_num_threads(8)
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A real CUDA device is required for this verification")
    results = [check_strategy(strategy, device) for strategy in ("scratch", "linear", "full", "lora")]
    ranks = []
    for rank in (4, 8, 16):
        model = build_model({"strategy": "lora", "lora_r": rank, "pretrained": False}, pretrained=False)
        counts = parameter_counts(model)
        assert counts["trainable"] == 12 * rank * (768 + 2304) + 769 * 37
        ranks.append({"rank": rank, **counts})
        del model
        gc.collect()
    report = {"status": "passed", "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
              "synthetic_input_shape": [2, 3, 224, 224], "pretrained_download": False,
              "dataset_read": False, "strategies": results, "rank_parameter_counts": ranks}
    write_json(report, arguments.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
