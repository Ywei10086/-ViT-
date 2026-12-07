"""生成 V1/V3 同图 Grad-CAM 对比和带编号的错分图片人工复核清单。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

try:
    from .data import build_transforms
    from .models import forward_logits, resolve_preprocess
    from .predict import load_model_checkpoint
except ImportError:
    from data import build_transforms
    from models import forward_logits, resolve_preprocess
    from predict import load_model_checkpoint


def read_predictions(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Predictions CSV is empty")
    return rows


def image_path(row, data_root):
    path = Path(row["path"])
    return path if path.is_absolute() else Path(data_root) / path


def image_id(row):
    return Path(row["path"]).stem


def true_class(row):
    return row.get("class_name", row.get("true_class", "unknown"))


def predicted_class(row):
    return row.get("predicted_class", row.get("pred_class", "unknown"))


def is_correct(row):
    return str(row["correct"]).lower() in {"1", "true", "1.0"}


def diverse_selection(rows, count=10, seed=42):
    """固定选择规则：先从不同真值类别选半数错分、半数正确，再补齐。"""
    if count < 1:
        raise ValueError("count must be positive")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    chosen, seen_classes, seen_paths = [], set(), set()
    for desired, quota in [(False, count // 2), (True, count - count // 2)]:
        selected = 0
        if quota == 0:
            continue
        for row in shuffled:
            if is_correct(row) == desired and true_class(row) not in seen_classes:
                chosen.append(row)
                seen_classes.add(true_class(row))
                seen_paths.add(row["path"])
                selected += 1
                if selected == quota:
                    break
    for row in shuffled:
        if len(chosen) >= count:
            break
        if row["path"] not in seen_paths:
            chosen.append(row)
            seen_paths.add(row["path"])
    if len(chosen) < count:
        raise ValueError(f"Need {count} distinct samples, found {len(chosen)}")
    return chosen


class GradCAM:
    """单层标准 Grad-CAM；用 tensor hook 避免 full-backward-hook 与原地 ReLU 冲突。"""

    def __init__(self, model, target_layer, vit=False):
        self.model = model
        self.vit = vit
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._capture)

    def _capture(self, _module, _args, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("Grad-CAM target layer must return a tensor")
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient):
        self.gradients = gradient

    def _spatial(self, tensor):
        if not self.vit:
            return tensor
        # 在最后一个 block 的 norm1 上取值：此处 patch 尚会影响最后的 CLS。
        # 如果在最后输出 token 上取 patch 梯度，CLS 分类头会使这些梯度为零。
        patches = tensor[:, 1:, :]
        side = math.isqrt(patches.shape[1])
        if side * side != patches.shape[1]:
            raise ValueError("Expected one CLS token followed by a square patch grid")
        return patches.reshape(tensor.shape[0], side, side, tensor.shape[-1]).permute(0, 3, 1, 2)

    def __call__(self, inputs, target_class):
        self.activations, self.gradients = None, None
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inputs = inputs.detach().requires_grad_(True)
            logits = forward_logits(self.model, inputs)
            logits[:, int(target_class)].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hook did not capture activations and gradients")
        activations = self._spatial(self.activations.detach().float())
        gradients = self._spatial(self.gradients.detach().float())
        weights = gradients.mean(dim=(-2, -1), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        maximum = float(cam.max())
        if maximum > 0:
            cam /= maximum
        return cam, logits.detach()

    def close(self):
        self.handle.remove()


def _rgb_from_tensor(tensor, preprocessing):
    mean = np.asarray(preprocessing["mean"], dtype=np.float32)[None, None, :]
    std = np.asarray(preprocessing["std"], dtype=np.float32)[None, None, :]
    return np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy() * std + mean, 0, 1)


def _overlay(rgb, cam):
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip(.55 * rgb + .45 * heat, 0, 1)


def gradcam_comparison(v1_checkpoint, v3_checkpoint, predictions, data_root, output_dir,
                       count=10, device="cpu", seed=42):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = diverse_selection(read_predictions(predictions), count, seed)
    v1, ck1 = load_model_checkpoint(v1_checkpoint, device)
    v3, ck3 = load_model_checkpoint(v3_checkpoint, device)
    if ck1["classes"] != ck3["classes"]:
        raise ValueError("Models use different class orders")
    if ck1["config"].get("strategy") != "scratch" or ck3["config"].get("strategy") != "full":
        raise ValueError("Expected V1 scratch ResNet and V3 full ViT checkpoints")
    classes = ck1["classes"]
    transform1 = build_transforms(ck1["config"], training=False)
    transform3 = build_transforms(ck3["config"], training=False)
    prep1, prep3 = resolve_preprocess(ck1["config"]), resolve_preprocess(ck3["config"])
    # ResNet 用最后一个残差块；ViT 用最后一次注意力之前的 LayerNorm。
    cam1 = GradCAM(v1, v1.layer4[-1], vit=False)
    cam3 = GradCAM(v3, v3.blocks[-1].norm1, vit=True)
    provenance = []
    fig, axes = plt.subplots(count, 3, figsize=(10.5, count * 3.2), squeeze=False)
    try:
        for index, row in enumerate(rows):
            with Image.open(image_path(row, data_root)) as image:
                rgb_image = ImageOps.exif_transpose(image).convert("RGB")
                x1 = transform1(rgb_image).unsqueeze(0).to(device)
                x3 = transform3(rgb_image).unsqueeze(0).to(device)
            target = int(row["label"])
            heat1, logits1 = cam1(x1, target)
            heat3, logits3 = cam3(x3, target)
            p1, p3 = int(logits1.argmax(1).item()), int(logits3.argmax(1).item())
            rgb1, rgb3 = _rgb_from_tensor(x1[0], prep1), _rgb_from_tensor(x3[0], prep3)
            visuals = [rgb3, _overlay(rgb1, heat1), _overlay(rgb3, heat3)]
            titles = [f"{index+1:02d} {image_id(row)}\nTrue: {classes[target]}",
                      f"V1 ResNet Grad-CAM\nPred: {classes[p1]}",
                      f"V3 ViT Grad-CAM\nPred: {classes[p3]}"]
            single, single_axes = plt.subplots(1, 3, figsize=(10.5, 3.7), squeeze=False)
            for column, (visual, title) in enumerate(zip(visuals, titles)):
                for ax in [axes[index, column], single_axes[0, column]]:
                    ax.imshow(visual)
                    ax.set_title(title, fontsize=8)
                    ax.axis("off")
            single.suptitle("Both maps target the true class; intensity normalized per map", fontsize=9)
            single.tight_layout()
            single.savefig(out / f"gradcam_{index+1:02d}_{image_id(row)}.png", dpi=150)
            plt.close(single)
            provenance.append({
                "case": index+1, "path": row["path"], "true_class": classes[target],
                "target_label": target, "v1_prediction": classes[p1], "v3_prediction": classes[p3],
                "v1_layer": "layer4[-1]", "v3_layer": "blocks[-1].norm1",
                "target_definition": "same ground-truth class for both models",
                "v1_cam_all_zero": bool(heat1.max() == 0),
                "v3_cam_all_zero": bool(heat3.max() == 0),
            })
        fig.suptitle("Same images and true-class targets; FP32 Grad-CAM", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .99))
        fig.savefig(out / "gradcam_comparison_10.png", dpi=140)
    finally:
        plt.close(fig)
        cam1.close()
        cam3.close()
    manifest = {
        "v1_checkpoint": str(v1_checkpoint), "v3_checkpoint": str(v3_checkpoint),
        "prediction_source": str(predictions), "selection_seed": seed,
        "selection_rule": "diverse true classes; half V3 errors then half V3 correct; fill remaining",
        "interpretation": "Grad-CAM attribution, not a segmentation or causal explanation; each map normalized independently",
        "cases": provenance,
    }
    (out / "gradcam_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def error_review(predictions, data_root, output_dir, count=20):
    """优先挑选不同品种的高置信度错分；人工观察的错误类型先留空。"""
    if count < 1:
        raise ValueError("count must be positive")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # 重新生成图片或复现实验时，保留同一图片、同一真值/预测组合的人工观察。
    # 若预测类别改变，不沿用旧归因，避免把旧模型的错误解释附到新模型上。
    review_path = out / "errors_20_review.csv"
    preserved_reviews = {}
    if review_path.exists():
        with review_path.open(newline="", encoding="utf-8") as handle:
            for previous in csv.DictReader(handle):
                identity = (previous.get("path"), previous.get("true_class"),
                            previous.get("predicted_class"))
                preserved_reviews[identity] = {
                    field: previous[field] for field in
                    ("review_status", "error_type", "visible_evidence", "notes")
                    if previous.get(field)
                }
    rows = [row for row in read_predictions(predictions) if not is_correct(row)]
    rows.sort(key=lambda row: (-float(row["confidence"]), row["path"]))
    chosen, seen_classes, seen_paths = [], set(), set()
    for row in rows:
        if true_class(row) not in seen_classes:
            chosen.append(row)
            seen_classes.add(true_class(row))
            seen_paths.add(row["path"])
        if len(chosen) == count:
            break
    for row in rows:
        if len(chosen) == count:
            break
        if row["path"] not in seen_paths:
            chosen.append(row)
            seen_paths.add(row["path"])
    if len(chosen) < count:
        raise ValueError(f"Need {count} misclassified images for review; only {len(chosen)} available")
    columns = 4
    nrows = math.ceil(len(chosen) / columns)
    fig, axes = plt.subplots(nrows, columns, figsize=(16, nrows * 4), squeeze=False)
    review = []
    for ax in axes.flat:
        ax.axis("off")
    for index, row in enumerate(chosen):
        with Image.open(image_path(row, data_root)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            axes.flat[index].imshow(image)
            # 单张图片便于复核局部遮挡、是否多只宠物同框等现象。
            image.save(out / f"error_{index+1:02d}_{image_id(row)}.jpg", quality=92)
        axes.flat[index].set_title(
            f"{index+1:02d} {image_id(row)}\nTrue: {true_class(row)}\n"
            f"Pred: {predicted_class(row)} ({100*float(row['confidence']):.1f}%)", fontsize=9)
        species_correct = str(row.get("species_correct", "")).lower()
        cat_dog_error = "" if not species_correct else int(species_correct not in {"1", "true", "1.0"})
        entry = {
            "case": index+1, "path": row["path"], "true_class": true_class(row),
            "predicted_class": predicted_class(row), "confidence": row["confidence"],
            "cat_dog_error": cat_dog_error,
            "review_status": "pending_visual_review", "error_type": "", "visible_evidence": "", "notes": "",
        }
        identity = (entry["path"], entry["true_class"], entry["predicted_class"])
        entry.update(preserved_reviews.get(identity, {}))
        review.append(entry)
    fig.suptitle("V3 test errors: class-diverse high-confidence examples", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out / "errors_20_review.png", dpi=150)
    plt.close(fig)
    with review_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    (out / "error_selection.json").write_text(json.dumps({
        "prediction_source": str(predictions), "count": len(review),
        "selection_rule": "descending confidence, one per true class first; fill with remaining errors",
        "review_requirement": "Fill error_type and visible_evidence after inspecting images; no automatic visual claims",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-checkpoint")
    parser.add_argument("--v3-checkpoint")
    parser.add_argument("--predictions", required=True, help="V3 最终测试导出的 predictions.csv")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="outputs/visualizations")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--error-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--errors-only", action="store_true")
    args = parser.parse_args()
    if not args.errors_only:
        if not args.v1_checkpoint or not args.v3_checkpoint:
            parser.error("Grad-CAM 需要同时指定 --v1-checkpoint 和 --v3-checkpoint")
        gradcam_comparison(args.v1_checkpoint, args.v3_checkpoint, args.predictions,
                           args.data_root, args.output_dir, args.count, args.device, args.seed)
    error_review(args.predictions, args.data_root, args.output_dir, args.error_count)


if __name__ == "__main__":
    main()
