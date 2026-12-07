"""四种训练策略、ViT 特征提取及 PEFT LoRA 注入。"""
from __future__ import annotations

from typing import Any

import timm
import torch
from timm.data import resolve_data_config
from torch import nn

MODEL_NAME = "vit_base_patch16_224.augreg_in21k_ft_in1k"


class LinearProbe(nn.Module):
    """冻结主干的线性探测，始终关闭主干的随机层。"""

    def __init__(self, backbone: nn.Module, num_classes: int, pooling: str = "cls"):
        super().__init__()
        if pooling not in {"cls", "mean"}:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.backbone = backbone
        self.pooling = pooling
        self.num_features = backbone.num_features
        self.head = nn.Linear(self.num_features, num_classes)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def token_features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        # timm forward_features 已包含最后一层归一化；均值排除 CLS 等前缀 token。
        tokens = self.backbone.forward_features(images)
        prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
        return {"cls": tokens[:, 0], "mean": tokens[:, prefix:].mean(dim=1)}

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.token_features(images)[self.pooling]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.forward_features(images)
        return self.head(features)


def resolve_preprocess(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """直接解析预训练权重元数据，避免为预处理额外创建大型模型。"""
    config = config or {}
    name = config.get("preprocess_model", MODEL_NAME)
    pretrained_cfg = timm.get_pretrained_cfg(name)
    if pretrained_cfg is None:
        raise ValueError(f"No timm pretrained configuration for {name}")
    return dict(resolve_data_config({}, pretrained_cfg=pretrained_cfg.to_dict()))


def build_model(config: dict[str, Any], pretrained: bool | None = None) -> nn.Module:
    """按平铺 YAML 配置构建模型；pretrained=False 用于离线加载 checkpoint。"""
    variant = str(config.get("variant", "v3_full")).lower()
    strategy = config.get("strategy") or {
        "v1": "scratch", "v1_scratch": "scratch", "v2": "linear",
        "v2_linear": "linear", "v3": "full", "v3_full": "full",
        "v4": "lora", "v4_lora": "lora",
    }.get(variant)
    if strategy not in {"scratch", "linear", "full", "lora"}:
        raise ValueError(f"Unknown strategy {strategy!r} / variant {variant!r}")
    num_classes = int(config.get("num_classes", 37))
    if strategy == "scratch":
        return timm.create_model("resnet18", pretrained=False, num_classes=num_classes)
    use_pretrained = bool(config.get("pretrained", True) if pretrained is None else pretrained)
    kwargs = {}
    if config.get("pretrained_file"):
        # augreg 的原始配置指向 JAX .npz；本项目固定下载的是 PyTorch safetensors。
        # 关闭原始自定义加载器，交给 timm 的标准 safetensors/state_dict 加载路径。
        kwargs["pretrained_cfg_overlay"] = {"file": config["pretrained_file"], "custom_load": False}
    if strategy == "linear":
        backbone = timm.create_model(config.get("model_name", MODEL_NAME),
                                     pretrained=use_pretrained, num_classes=0, **kwargs)
        return LinearProbe(backbone, num_classes, config.get("pooling", "cls"))
    model = timm.create_model(config.get("model_name", MODEL_NAME), pretrained=use_pretrained,
                              num_classes=num_classes,
                              drop_path_rate=float(config.get("drop_path", 0.1)), **kwargs)
    if config.get("grad_checkpointing", False):
        model.set_grad_checkpointing(True)
    if strategy == "lora":
        from peft import LoraConfig, get_peft_model
        lora = LoraConfig(r=int(config.get("lora_r", 8)),
                          lora_alpha=int(config.get("lora_alpha", 16)),
                          lora_dropout=float(config.get("lora_dropout", 0.1)),
                          target_modules=["qkv"], modules_to_save=["head"], bias="none")
        model = get_peft_model(model, lora)
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or any("lora_" not in name and "modules_to_save" not in name for name in trainable):
            raise RuntimeError(f"Unexpected trainable parameters in LoRA: {trainable}")
        qkv_count = sum(name.endswith("qkv") for name, _ in model.get_base_model().named_modules())
        if qkv_count != 12:
            raise RuntimeError(f"Expected 12 ViT attention qkv modules, got {qkv_count}")
    return model


def parameter_counts(model: nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable,
            "trainable_percent": 100.0 * trainable / total}


def forward_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    return model(images)


def extract_features(model: nn.Module, images: torch.Tensor, pooling: str = "cls") -> torch.Tensor:
    if pooling not in {"cls", "mean"}:
        raise ValueError(f"Unknown pooling: {pooling}")
    if isinstance(model, LinearProbe):
        return model.token_features(images)[pooling]
    backbone = model.get_base_model() if hasattr(model, "get_base_model") else model
    tokens = backbone.forward_features(images)
    if tokens.ndim != 3:
        raise ValueError("Token pooling requires a ViT model")
    prefix = int(getattr(backbone, "num_prefix_tokens", 1))
    return tokens[:, 0] if pooling == "cls" else tokens[:, prefix:].mean(dim=1)
