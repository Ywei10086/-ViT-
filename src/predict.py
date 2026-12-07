"""读取训练 checkpoint，对单张图片或文件夹输出 top-3；LoRA 默认合并后推理。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch

try:
    from .data import build_transforms
    from .models import build_model, forward_logits
except ImportError:
    from data import build_transforms
    from models import build_model, forward_logits


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_model_checkpoint(checkpoint, device="cpu"):
    """离线重建已训练模型，严格加载参数，并沿用训练时的类别顺序。"""
    # 这里只读取本项目自己生成的 checkpoint，不能用来加载来源不明的 pickle。
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or not {"config", "model", "classes"} <= saved.keys():
        raise ValueError("Checkpoint needs config, model and classes from src.train")
    classes = saved["classes"]
    if not isinstance(classes, list) or not classes:
        raise ValueError("Checkpoint classes must be a non-empty ordered list")
    model = build_model(saved["config"], pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).float().eval()
    return model, saved


def collect_images(path):
    """文件夹按路径排序递归读取，保证批量预测顺序可复现。"""
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if files:
            return files
        raise ValueError(f"No supported images in {path}")
    raise FileNotFoundError(path)


def load_image(path, transform):
    with Image.open(path) as image:
        # EXIF 的方向先处理，随后统一 RGB，与训练数据读取一致。
        return transform(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)


def merge_and_verify(model, examples, device="cpu", atol=2e-4, rtol=2e-4):
    """实际执行 PEFT 合并，并用同一批图片比较合并前后的 FP32 logits。"""
    if not callable(getattr(model, "merge_and_unload", None)):
        raise ValueError("This model does not expose PEFT merge_and_unload")
    model.float().eval()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.inference_mode():
            before = forward_logits(model, examples.to(device)).float()
            merged = model.merge_and_unload(safe_merge=True).float().eval()
            after = forward_logits(merged, examples.to(device)).float()
        absolute = (before - after).abs()
        matches = bool(torch.allclose(before, after, atol=atol, rtol=rtol))
        proof = {
            "method": "peft.merge_and_unload(safe_merge=True)",
            "comparison_precision": "float32; CUDA and cuDNN TF32 disabled; AMP disabled",
            "num_verification_images": int(examples.shape[0]),
            "max_abs_logit_difference": float(absolute.max().item()),
            "mean_abs_logit_difference": float(absolute.mean().item()),
            "atol": atol,
            "rtol": rtol,
            "passed": matches,
            "same_top1_all": bool(torch.equal(before.argmax(1), after.argmax(1))),
            "before_top1": before.argmax(1).cpu().tolist(),
            "after_top1": after.argmax(1).cpu().tolist(),
        }
        if not matches:
            raise RuntimeError(f"LoRA merge equivalence check failed: {proof}")
        return merged, proof
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def predict(checkpoint, input_path, output=None, device="cpu", merge_lora=True, batch_size=16):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model, saved = load_model_checkpoint(str(checkpoint), device)
    config = saved["config"]
    classes = saved["classes"]
    transform = build_transforms(config, training=False)
    files = collect_images(input_path)
    valid, errors, examples = [], [], []
    for path in files:
        try:
            sample = load_image(path, transform)
            valid.append(path)
            if len(examples) < 8:
                examples.append(sample)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"image": str(path), "error": str(exc)})
    if not valid:
        raise ValueError(f"No readable images: {errors}")
    merge_proof = None
    is_lora = str(config.get("strategy", "")).lower() == "lora"
    if merge_lora and is_lora:
        model, merge_proof = merge_and_verify(model, torch.cat(examples), device)
        merge_proof["verification_images"] = [str(path) for path in valid[:len(examples)]]
    predictions = []
    # 最终 top-3 也使用 FP32，便于复查合并后推理与数值等价性演示。
    with torch.inference_mode():
        for start in range(0, len(valid), batch_size):
            paths = valid[start:start + batch_size]
            batch = torch.cat([load_image(path, transform) for path in paths]).to(device)
            probabilities = forward_logits(model, batch).float().softmax(-1)
            scores, indices = probabilities.topk(min(3, len(classes)), dim=1)
            for path, values, labels in zip(paths, scores.cpu().tolist(), indices.cpu().tolist()):
                predictions.append({"image": str(path), "top3": [
                    {"label": label, "class": classes[label], "confidence": score}
                    for label, score in zip(labels, values)
                ]})
    result = {
        "checkpoint": str(checkpoint),
        "variant": config.get("variant"),
        "strategy": config.get("strategy"),
        "checkpoint_epoch": saved.get("epoch"),
        "class_order": classes,
        "confidence_definition": "softmax probability; not calibrated",
        "inference_precision": "float32",
        "lora_merged": bool(is_lora and merge_lora),
        "lora_merge_verification": merge_proof,
        "predictions": predictions,
        "errors": errors,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if output:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    print(rendered, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", help="图片路径，或递归读取的图片文件夹")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", help="将 top-3 与 LoRA 合并校验保存为 JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-merge", action="store_true", help="保留 LoRA 适配器，不执行合并")
    args = parser.parse_args()
    predict(args.checkpoint, args.input_path, args.output, args.device,
            not args.no_merge, args.batch_size)


if __name__ == "__main__":
    main()
