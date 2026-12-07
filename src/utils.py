"""随机状态、原子写盘与训练日程等公共工具。"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(config):
    # 运行位置和恢复操作不影响训练算法；其余配置必须一致才可续训。
    excluded = {"resume", "restart", "output_dir", "checkpoint_dir", "run_name", "device_name", "parameters", "preprocess", "environment", "config_sha256"}
    meaningful = {key: value for key, value in config.items() if key not in excluded}
    return hashlib.sha256(json.dumps(meaningful, sort_keys=True, default=str).encode()).hexdigest()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def amp_context(device, precision="bf16"):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def cosine_factor(progress, epochs, warmup_epochs, steps_per_epoch=1):
    if progress < warmup_epochs:
        return (progress + 1 / steps_per_epoch) / max(1, warmup_epochs)
    phase = (progress - warmup_epochs) / max(1, epochs - warmup_epochs)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, phase)))


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def run_name(config):
    base = config.get("variant", {"scratch": "v1_scratch", "linear": "v2_linear", "full": "v3_full", "lora": "v4_lora"}[config["strategy"]])
    if config["strategy"] == "linear":
        base += "_" + config.get("pooling", "cls")
    if config["strategy"] == "lora":
        base += "_r" + str(config.get("lora_r", 8))
    if config["strategy"] == "full" and config.get("augmentation", "randaugment") != "randaugment":
        base += "_" + config["augmentation"]
    return f"{base}_seed{config['seed']}"
