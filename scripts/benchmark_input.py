"""同一V1初始化和一整轮训练，比较磁盘解码与CPU内存缓存的数据供给。"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
import yaml

from src.data import make_loader
from src.models import build_model
from src.train import loader_profile, run_epoch
from src.utils import amp_context, seed_everything, sha256_file, sync, write_json


def benchmark(config, initial_state, memory_cache, device):
    config = {**config, "memory_cache": memory_cache, "cache_eval_tensor": True,
              "grad_clip": 0.0, "log_interval": 1000}
    started = time.perf_counter()
    loader_started = time.perf_counter()
    train_loader = make_loader(config, "train", config["seed"], training=True)
    train_preparation = {**loader_profile(train_loader), "loader_prepare_seconds": time.perf_counter() - loader_started}
    loader_started = time.perf_counter()
    val_loader = make_loader(config, "val", config["seed"], training=False)
    val_preparation = {**loader_profile(val_loader), "loader_prepare_seconds": time.perf_counter() - loader_started}
    preparation_seconds = time.perf_counter() - started
    model = build_model(config, pretrained=False).to(device)
    # 两种模式都先暖GPU算子，然后恢复相同模型状态；暖机不计入epoch。
    model.train()
    warm_images = torch.zeros(config["batch_size"], 3, 224, 224, device=device)
    with amp_context(device, config["precision"]):
        warm_logits = model(warm_images)
        warm_loss = warm_logits.float().square().mean()
    warm_loss.backward()
    sync(device)
    del warm_images, warm_logits, warm_loss
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=.9, weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    seed_everything(config["seed"])
    train_loader.generator.manual_seed(config["seed"])
    val_loader.generator.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    training = run_epoch(model, train_loader, nn.CrossEntropyLoss(), device, config,
                         optimizer, scaler, epoch=0, base_lrs=[config["lr"]])
    validation = run_epoch(model, val_loader, nn.CrossEntropyLoss(), device, config)
    sync(device)
    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0
    final_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    result = {"memory_cache": memory_cache, "data_preparation_seconds": preparation_seconds,
              "train_loader": train_preparation, "val_loader": val_preparation,
              "train": training, "val": validation, "peak_memory_gb": peak_memory}
    del train_loader, val_loader, model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps({"event": "benchmark_mode_complete", **result}), flush=True)
    return result, final_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v1_scratch.yaml")
    parser.add_argument("--output", default="outputs/verification/input_benchmark.json")
    parser.add_argument("--data-dir")
    parser.add_argument("--splits-dir")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config.update({"seed": 42, "precision": "bf16", "grad_clip": 0.0, "log_interval": 1000})
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.splits_dir:
        config["splits_dir"] = args.splits_dir
    if config["strategy"] != "scratch":
        raise ValueError("This benchmark is deliberately restricted to the V1 baseline")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(8)
    seed_everything(config["seed"])
    initial = build_model(config, pretrained=False)
    initial_state = copy.deepcopy(initial.state_dict())
    del initial
    baseline, baseline_state = benchmark(config, initial_state, False, device)
    cached, cached_state = benchmark(config, initial_state, True, device)
    identical = all(torch.equal(baseline_state[name], cached_state[name]) for name in baseline_state)
    max_weight_difference = max(float((baseline_state[name].float() - cached_state[name].float()).abs().max()) for name in baseline_state)
    report = {"status": "passed" if identical else "failed", "formal_training": False,
              "dataset_splits_read": ["train", "val"], "test_set_read": False,
              "checkpoint_written": False, "config": config,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
              "torch": torch.__version__, "same_initial_weights": True,
              "same_seed_and_online_augmentation": True, "warmup_excluded": True,
              "epochs_per_mode": 1, "optimizer": "SGD", "post_epoch_weights_bitwise_identical": identical,
              "post_epoch_max_abs_weight_difference": max_weight_difference,
              "split_sha256": {split: sha256_file(Path(config.get("splits_dir", "splits")) / f"{split}.csv") for split in ("train", "val")},
              "baseline": baseline, "cached": cached,
              "train_throughput_speedup": cached["train"]["images_per_second"] / baseline["train"]["images_per_second"],
              "validation_speedup": baseline["val"]["seconds"] / cached["val"]["seconds"],
              "note": "CPU cache preparation is measured separately; OS file cache is not flushed. Single-epoch engineering benchmark, not a model-selection result."}
    write_json(report, args.output)
    print(json.dumps(report, indent=2))
    if not identical:
        raise AssertionError("Caching changed training results for identical initial weights and RNG seeds")


if __name__ == "__main__":
    main()
