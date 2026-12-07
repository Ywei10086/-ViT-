"""训练预先指定的配置，只用验证集选择 checkpoint，不读取测试集图像。"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import yaml

try:
    from .data import make_loader
    from .models import build_model, extract_features, forward_logits, parameter_counts, resolve_preprocess
    from .utils import (amp_context, atomic_save, capture_rng, config_fingerprint, cosine_factor,
                        restore_rng, run_name, seed_everything, sha256_file, sync, write_json)
except ImportError:
    from data import make_loader
    from models import build_model, extract_features, forward_logits, parameter_counts, resolve_preprocess
    from utils import (amp_context, atomic_save, capture_rng, config_fingerprint, cosine_factor,
                       restore_rng, run_name, seed_everything, sha256_file, sync, write_json)


DEFAULTS = {
    "scratch": dict(epochs=100, batch_size=128, lr=0.1, head_lr=0.1, weight_decay=5e-4, warmup_epochs=5, label_smoothing=0.0),
    "linear": dict(epochs=100, batch_size=256, lr=1e-3, head_lr=1e-3, weight_decay=0.0, warmup_epochs=0, label_smoothing=0.0),
    "full": dict(epochs=15, batch_size=64, lr=3e-5, head_lr=3e-4, weight_decay=0.05, warmup_epochs=1, label_smoothing=0.1),
    "lora": dict(epochs=15, batch_size=64, lr=1e-3, head_lr=1e-3, weight_decay=0.05, warmup_epochs=1, label_smoothing=0.1),
}


def loader_profile(loader):
    """CPU侧一次性缓存成本单列，避免混入稳定epoch耗时。"""
    dataset = loader.dataset
    return {"samples": len(dataset), "num_workers": loader.num_workers,
            "cache_mode": getattr(dataset, "cache_mode", "none"),
            "cache_build_seconds": getattr(dataset, "cache_build_seconds", 0.0),
            "cache_bytes": getattr(dataset, "cache_bytes", 0),
            "cache_item_count": getattr(dataset, "cache_item_count", 0)}


def cache_features(model, config, device):
    """冻结主干只做一次前向，缓存训练/验证特征；此阶段不触碰测试集。"""
    import hashlib
    import timm

    cache_dir = Path(config["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    datasets, extraction = {}, {}
    model.eval()
    for split in ("train", "val"):
        identity = {"version": 2, "model": config.get("model_name"), "timm": timm.__version__,
                    "preprocess": config["preprocess"], "precision": config["precision"],
                    "pretrained_cfg": getattr(model.backbone, "pretrained_cfg", {}),
                    "split_sha256": config["split_sha256"][split]}
        if config.get("pretrained_file"):
            identity["pretrained_sha256"] = sha256_file(config["pretrained_file"])
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:20]
        path = cache_dir / f"{split}_{digest}.pt"
        started = time.perf_counter()
        cached = None
        if path.is_file():
            candidate = torch.load(path, map_location="cpu", weights_only=False)
            if candidate.get("identity") == identity:
                cached = candidate
        cache_hit = cached is not None
        if cached is None:
            loader_config = {**config, "augmentation": "none", "batch_size": config["feature_batch_size"]}
            loader_started = time.perf_counter()
            loader = make_loader(loader_config, split, config["seed"], model=model, training=False)
            preparation = {**loader_profile(loader), "loader_prepare_seconds": time.perf_counter() - loader_started}
            values = {"cls": [], "mean": [], "targets": []}
            with torch.inference_mode():
                for images, targets, _ in loader:
                    images = images.to(device, non_blocking=True)
                    with amp_context(device, config["precision"]):
                        # 一次主干前向同时提取两种特征，避免重复读取数据。
                        tokens = model.backbone.forward_features(images)
                        features_cls = tokens[:, 0]
                        prefix = getattr(model.backbone, "num_prefix_tokens", 1)
                        features_mean = tokens[:, prefix:].mean(dim=1)
                    values["cls"].append(features_cls.float().cpu())
                    values["mean"].append(features_mean.float().cpu())
                    values["targets"].append(targets.cpu())
            cached = {key: torch.cat(items) for key, items in values.items()}
            cached["identity"] = identity
            cached["classes"] = [None] * config["num_classes"]
            for row in loader.dataset.rows:
                cached["classes"][int(row["label"])] = row["class_name"]
            sync(device)
            cached["extraction_profile"] = {"cold_seconds": time.perf_counter() - started,
                                             "cold_peak_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0,
                                             "data_preparation": preparation}
            atomic_save(cached, path)
        sync(device)
        extraction[split] = {"seconds": time.perf_counter() - started, "cache_hit": cache_hit,
                             "samples": len(cached["targets"]), "path": str(path), **cached.get("extraction_profile", {})}
        datasets[split] = cached
        print(json.dumps({"event": "feature_cache", "split": split, **extraction[split]}), flush=True)
    return datasets, extraction


def run_epoch(model, loader, criterion, device, config, optimizer=None, scaler=None, epoch=0, base_lrs=None, cached=False):
    training = optimizer is not None
    model.train(training)
    # 线性探测时冻结主干始终处于eval，关闭drop path等随机层。
    if config["strategy"] == "linear":
        model.backbone.eval()
    totals = {"loss": 0.0, "correct1": 0, "correct5": 0, "samples": 0}
    sync(device)
    started = time.perf_counter()
    data_wait = 0.0
    ready = time.perf_counter()
    context = contextlib.nullcontext() if training else torch.inference_mode()
    with context:
        for step, batch in enumerate(loader):
            data_wait += time.perf_counter() - ready
            images, targets = batch[:2]
            if training:
                factor = cosine_factor(epoch + step / len(loader), config["epochs"], config["warmup_epochs"], len(loader))
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * factor
                optimizer.zero_grad(set_to_none=True)
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with amp_context(device, config["precision"]):
                logits = model.head(images) if cached else forward_logits(model, images)
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch + 1}, step={step}")
            if training:
                scaler.scale(loss).backward()
                if config.get("grad_clip", 0) > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
            predictions = logits.detach().topk(min(5, logits.shape[1]), dim=1).indices
            count = targets.numel()
            totals["loss"] += float(loss.detach()) * count
            totals["correct1"] += int((predictions[:, 0] == targets).sum())
            totals["correct5"] += int((predictions == targets[:, None]).any(dim=1).sum())
            totals["samples"] += count
            if training and (step + 1) % config["log_interval"] == 0:
                print(json.dumps({"event": "batch", "epoch": epoch + 1, "step": step + 1,
                                  "steps": len(loader), "loss": totals["loss"] / totals["samples"]}), flush=True)
            ready = time.perf_counter()
    sync(device)
    elapsed = time.perf_counter() - started
    count = totals["samples"]
    return {"loss": totals["loss"] / count, "top1": 100.0 * totals["correct1"] / count,
            "top5": 100.0 * totals["correct5"] / count, "seconds": elapsed,
            "images_per_second": count / elapsed, "samples": count,
            "data_wait_seconds": data_wait, "data_wait_fraction": data_wait / elapsed}


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, axis, ylabel in (("loss", axes[0], "Loss"), ("top1", axes[1], "Top-1 accuracy (%)")):
        axis.plot(epochs, [r[f"train_{key}"] for r in history], label="Train")
        axis.plot(epochs, [r[f"val_{key}"] for r in history], label="Validation")
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def train(config):
    seed_everything(config["seed"])
    torch.set_num_threads(config.get("cpu_threads", 8))
    if not torch.cuda.is_available() and not config["allow_cpu"]:
        raise RuntimeError("CUDA is required. --allow-cpu is intended for smoke checks only.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(config["output_dir"]) / config["run_name"]
    checkpoint_dir = Path(config["checkpoint_dir"]) / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config["split_sha256"] = {split: sha256_file(Path(config["splits_dir"]) / f"{split}.csv") for split in ("train", "val")}
    fingerprint = config_fingerprint(config)
    retrain_missing_checkpoint = False
    if (run_dir / "summary.json").exists() and not config["restart"]:
        existing = json.loads((run_dir / "summary.json").read_text())
        if existing.get("config_sha256") == fingerprint and existing.get("status") == "complete":
            if (checkpoint_dir / "best.pt").is_file():
                print(json.dumps({"event": "skip_complete", "run_name": config["run_name"]}), flush=True)
                return existing
            # 提交包不含权重：保留随包提供的结果，再重新训练。旧测试标记也随目录归档。
            archive = Path(config["output_dir"]) / "_previous_runs" / f"{config['run_name']}_{time.time_ns()}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            run_dir.rename(archive)
            run_dir.mkdir(parents=True, exist_ok=True)
            retrain_missing_checkpoint = True
            print(json.dumps({"event": "missing_checkpoint_retrain", "run_name": config["run_name"], "archived_results": str(archive)}), flush=True)
        else:
            raise ValueError(f"Existing completed run has different configuration: {run_dir}. Use a different run name.")
    resume = config.get("resume")
    last_path = checkpoint_dir / "last.pt"
    if resume is None and last_path.exists() and not config["restart"] and not retrain_missing_checkpoint:
        resume = str(last_path)
    checkpoint = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    if checkpoint and checkpoint.get("config_sha256") != fingerprint:
        raise ValueError("Resume configuration or train/validation split differs from checkpoint")
    model = build_model(config, pretrained=False if checkpoint else None)
    if checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    config["preprocess"] = resolve_preprocess(config)
    config["device_name"] = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    config["environment"] = {"python": platform.python_version(), "torch": torch.__version__,
                             "cuda_runtime": torch.version.cuda, "deterministic_algorithms": "warn_only"}
    counts = parameter_counts(model)
    write_json(config, run_dir / "config.json")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    extraction, extraction_peak = None, 0.0
    preparation_started = time.perf_counter()
    if config["strategy"] == "linear":
        features, extraction = cache_features(model, config, device)
        actual_extraction_peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0
        extraction_peak = max([actual_extraction_peak] + [item.get("cold_peak_memory_gb", 0.0) for item in extraction.values()])
        if checkpoint:
            extraction_peak = max(extraction_peak, checkpoint.get("feature_extraction_peak_memory_gb", 0.0))
            if checkpoint.get("feature_extraction"):
                extraction = checkpoint["feature_extraction"]
        model.backbone.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator().manual_seed(config["seed"])
        train_loader = DataLoader(TensorDataset(features["train"][config["pooling"]], features["train"]["targets"]),
                                  batch_size=config["batch_size"], shuffle=True, generator=generator, pin_memory=device.type == "cuda")
        val_loader = DataLoader(TensorDataset(features["val"][config["pooling"]], features["val"]["targets"]),
                                batch_size=config["batch_size"], pin_memory=device.type == "cuda")
        classes = features["train"]["classes"]
        data_preparation = {"train": loader_profile(train_loader), "val": loader_profile(val_loader),
                            "feature_cache_extraction": extraction}
    else:
        loader_started = time.perf_counter()
        train_loader = make_loader(config, "train", config["seed"], model=model, training=True)
        train_preparation = {**loader_profile(train_loader), "loader_prepare_seconds": time.perf_counter() - loader_started}
        loader_started = time.perf_counter()
        val_loader = make_loader(config, "val", config["seed"], model=model, training=False)
        val_preparation = {**loader_profile(val_loader), "loader_prepare_seconds": time.perf_counter() - loader_started}
        data_preparation = {"train": train_preparation, "val": val_preparation}
        classes = [None] * config["num_classes"]
        for row in train_loader.dataset.rows:
            classes[int(row["label"])] = row["class_name"]
    data_preparation["total_prepare_seconds_this_process"] = time.perf_counter() - preparation_started
    if checkpoint and checkpoint.get("data_preparation"):
        data_preparation["previous_process"] = checkpoint["data_preparation"]
    write_json(data_preparation, run_dir / "data_preparation.json")
    parameters = [p for p in model.parameters() if p.requires_grad]
    if config["strategy"] == "scratch":
        optimizer = torch.optim.SGD(parameters, lr=config["lr"], momentum=config["momentum"], weight_decay=config["weight_decay"])
    elif config["strategy"] == "full":
        head_ids = {id(p) for p in model.get_classifier().parameters()}
        optimizer = torch.optim.AdamW([
            {"params": [p for p in parameters if id(p) not in head_ids], "lr": config["lr"]},
            {"params": [p for p in parameters if id(p) in head_ids], "lr": config["head_lr"]},
        ], weight_decay=config["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["precision"] == "fp16")
    train_criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    val_criterion = nn.CrossEntropyLoss()
    history, best_top1, best_epoch, start_epoch = [], -1.0, 0, 0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        history, best_top1, best_epoch = checkpoint["history"], checkpoint["best_val_top1"], checkpoint["best_epoch"]
        start_epoch = checkpoint["epoch"]
        restore_rng(checkpoint["rng"])
    del checkpoint
    writer = SummaryWriter(str(run_dir / "tensorboard"), purge_step=start_epoch + 1)
    started = time.perf_counter()
    print(json.dumps({"event": "start", "run_name": config["run_name"], "parameters": counts,
                      "device": config["device_name"], "resume_epoch": start_epoch}), flush=True)
    write_json({"status": "running", "run_name": config["run_name"], "epoch": start_epoch, "epochs": config["epochs"]}, run_dir / "status.json")
    for epoch in range(start_epoch, config["epochs"]):
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(config["seed"] + epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        training = run_epoch(model, train_loader, train_criterion, device, config, optimizer, scaler, epoch, base_lrs,
                             cached=config["strategy"] == "linear")
        train_peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0
        validation = run_epoch(model, val_loader, val_criterion, device, config, cached=config["strategy"] == "linear")
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0
        row = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
               **{f"train_{key}": value for key, value in training.items()},
               **{f"val_{key}": value for key, value in validation.items()},
               "train_peak_memory_gb": train_peak, "peak_memory_gb": peak}
        history.append(row)
        improved = validation["top1"] > best_top1
        if improved:
            best_top1, best_epoch = validation["top1"], epoch + 1
        base_state = {"model": model.state_dict(), "config": config, "config_sha256": fingerprint, "epoch": epoch + 1,
                      "best_val_top1": best_top1, "best_epoch": best_epoch, "classes": classes}
        if improved:
            atomic_save(base_state, checkpoint_dir / "best.pt")
        state = {**base_state, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history,
                 "rng": capture_rng(), "loader_generator_state": train_loader.generator.get_state() if train_loader.generator is not None else None,
                 "feature_extraction": extraction, "feature_extraction_peak_memory_gb": extraction_peak,
                 "data_preparation": data_preparation}
        atomic_save(state, last_path)
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
            csv_writer = csv.DictWriter(file, fieldnames=list(history[0]))
            csv_writer.writeheader()
            csv_writer.writerows(history)
        write_json(history, run_dir / "history.json")
        write_json({"status": "running", "run_name": config["run_name"], "epoch": epoch + 1, "epochs": config["epochs"],
                    "best_val_top1": best_top1, "best_epoch": best_epoch, **row}, run_dir / "status.json")
        for key, value in row.items():
            if key != "epoch":
                writer.add_scalar(key, value, epoch + 1)
        writer.flush()
        print(json.dumps({"event": "epoch", "run_name": config["run_name"], "best_val_top1": best_top1, **row}), flush=True)
    writer.close()
    plot_history(history, run_dir / "curves.png")
    summary = {"status": "complete", "run_name": config["run_name"], "config": config, "config_sha256": fingerprint,
               "parameters": counts, "epochs_completed": len(history), "best_val_top1": best_top1, "best_epoch": best_epoch,
               "train_peak_memory_gb": max(r["train_peak_memory_gb"] for r in history),
               "peak_memory_gb": max([extraction_peak] + [r["peak_memory_gb"] for r in history]),
               "feature_extraction_peak_memory_gb": extraction_peak, "feature_extraction": extraction,
               "data_preparation": data_preparation,
               "mean_train_epoch_seconds": float(np.mean([r["train_seconds"] for r in history])),
               "mean_epoch_seconds": float(np.mean([r["train_seconds"] + r["val_seconds"] for r in history])),
               "mean_train_images_per_second": float(np.mean([r["train_images_per_second"] for r in history])),
               "mean_data_wait_fraction": float(np.mean([r["train_data_wait_fraction"] for r in history])),
               "elapsed_this_process_seconds": time.perf_counter() - started, "best_checkpoint": str(checkpoint_dir / "best.pt")}
    write_json(summary, run_dir / "summary.json")
    write_json({"status": "complete", "run_name": config["run_name"], "epoch": config["epochs"], "epochs": config["epochs"],
                "best_val_top1": best_top1, "best_epoch": best_epoch}, run_dir / "status.json")
    print(json.dumps({"event": "complete", "run_name": config["run_name"], "best_val_top1": best_top1,
                      "peak_memory_gb": summary["peak_memory_gb"]}), flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    for option, kind in (("seed", int), ("epochs", int), ("batch-size", int), ("feature-batch-size", int),
                         ("lr", float), ("head-lr", float), ("weight-decay", float), ("warmup-epochs", int),
                         ("label-smoothing", float), ("num-workers", int), ("grad-clip", float)):
        parser.add_argument("--" + option, type=kind)
    parser.add_argument("--rank", "--lora-r", dest="lora_r", type=int)
    parser.add_argument("--augmentation", choices=["none", "basic", "randaugment"])
    parser.add_argument("--pooling", choices=["cls", "mean"])
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"])
    for option in ("data-dir", "splits-dir", "output-dir", "checkpoint-dir", "cache-dir", "run-name", "resume", "pretrained-file"):
        parser.add_argument("--" + option)
    parser.add_argument("--allow-cpu", action="store_true", default=None)
    parser.add_argument("--restart", action="store_true", default=None)
    args = vars(parser.parse_args())
    config_path = args.pop("config")
    supplied = yaml.safe_load(config_path.read_text()) or {}
    supplied.update({key: value for key, value in args.items() if value is not None})
    strategy = supplied.get("strategy", "full")
    config = dict(strategy=strategy, seed=42, augmentation="randaugment", lora_r=8, pooling="cls", num_workers=8,
                  data_dir="data", splits_dir="splits", output_dir="outputs", checkpoint_dir="checkpoints", cache_dir="cache/features",
                  num_classes=37, precision="bf16", feature_batch_size=64, allow_cpu=False, restart=False, resume=None,
                  drop_path=0.1, lora_alpha=16, lora_dropout=0.1, momentum=0.9, grad_clip=0.0, log_interval=10, persistent_workers=False)
    config.update(DEFAULTS[strategy])
    config.update(supplied)
    config["run_name"] = config.get("run_name") or run_name(config)
    if config["epochs"] < 1 or config["batch_size"] < 1:
        parser.error("epochs and batch-size must be positive")
    if config["num_workers"] < 0:
        parser.error("num-workers cannot be negative")
    return config


if __name__ == "__main__":
    train(parse_args())
