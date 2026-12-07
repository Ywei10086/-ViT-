"""对验证集选出的最佳 checkpoint 执行一次最终评估并保存逐图预测。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
from torch import nn

try:
    from .data import make_loader
    from .models import build_model, forward_logits
    from .utils import amp_context, seed_everything, sha256_file, sync, write_json
except ImportError:
    from data import make_loader
    from models import build_model, forward_logits
    from utils import amp_context, seed_everything, sha256_file, sync, write_json


def calculate_metrics(labels, probabilities, species_by_label):
    """top-k用百分数，Macro-F1用0..1；类别维度始终包含全部37类。"""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities)
    num_classes = probabilities.shape[1]
    top = np.argsort(-probabilities, axis=1)[:, :min(5, num_classes)]
    predicted = top[:, 0]
    matrix = confusion_matrix(labels, predicted, labels=np.arange(num_classes))
    totals = matrix.sum(axis=1)
    per_class = np.divide(np.diag(matrix), totals, out=np.zeros(num_classes, dtype=float), where=totals > 0)
    actual_species = np.array([species_by_label[int(label)] for label in labels])
    predicted_species = np.array([species_by_label[int(label)] for label in predicted])
    species_matrix = confusion_matrix(actual_species, predicted_species, labels=[0, 1])
    return {"samples": len(labels), "top1": float(100 * np.mean(predicted == labels)),
            "top5": float(100 * np.mean(np.any(top == labels[:, None], axis=1))),
            "macro_f1": float(f1_score(labels, predicted, labels=np.arange(num_classes), average="macro", zero_division=0)),
            "species_accuracy": float(100 * np.mean(actual_species == predicted_species)),
            "species_error_count": int(np.sum(actual_species != predicted_species)),
            "species_confusion_matrix": species_matrix.tolist(), "per_class_accuracy": (100 * per_class).tolist(),
            "confusion_matrix": matrix.tolist()}, predicted, top


def plot_confusion(matrix, classes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrix = np.asarray(matrix)
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(13, 12))
    display = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(classes)), [c.replace("_", " ") for c in classes], rotation=90, fontsize=7)
    axis.set_yticks(range(len(classes)), [c.replace("_", " ") for c in classes], fontsize=7)
    axis.set(xlabel="Predicted class", ylabel="True class", title="Test confusion matrix (row-normalized)")
    figure.colorbar(display, ax=axis, fraction=.025, pad=.02)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def evaluate(checkpoint_path, output_dir=None, data_dir=None, splits_dir=None, batch_size=None, num_workers=None, split="test", allow_cpu=False):
    checkpoint_path = Path(checkpoint_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    for key, value in {"data_dir": data_dir, "splits_dir": splits_dir, "batch_size": batch_size, "num_workers": num_workers}.items():
        if value is not None:
            config[key] = value
    run_dir = Path(output_dir) if output_dir else Path(config["output_dir"]) / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    metric_path = run_dir / f"{split}_metrics.json"
    split_sha = sha256_file(Path(config["splits_dir"]) / f"{split}.csv")
    if metric_path.exists():
        existing = json.loads(metric_path.read_text())
        if existing.get("checkpoint_sha256") != checkpoint_sha or existing.get("split_sha256") != split_sha:
            raise ValueError("Existing final metrics refer to a different checkpoint/split; refusing another test evaluation")
        print(json.dumps({"event": "skip_evaluation", "run_name": config["run_name"], "split": split}), flush=True)
        return existing
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError("CUDA is required; --allow-cpu is intended for smoke checks")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(config["seed"])
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    checkpoint_classes = checkpoint["classes"]
    del checkpoint
    loader = make_loader(config, split, config["seed"], model=model, training=False)
    if checkpoint_classes != loader.dataset.classes:
        raise ValueError("Evaluation label-to-class mapping differs from the checkpoint")
    labels, probabilities, indices = [], [], []
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    sync(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for images, targets, index in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with amp_context(device, config.get("precision", "bf16")):
                logits = forward_logits(model, images)
                loss = criterion(logits, targets)
            labels.append(targets.cpu().numpy())
            probabilities.append(logits.float().softmax(dim=1).cpu().numpy())
            indices.extend(index.tolist())
            loss_sum += float(loss)
    sync(device)
    elapsed = time.perf_counter() - started
    labels, probabilities = np.concatenate(labels), np.concatenate(probabilities)
    classes = loader.dataset.classes
    species_by_label = loader.dataset.class_species
    metrics, predicted, top = calculate_metrics(labels, probabilities, species_by_label)
    metrics.update({"split": split, "run_name": config["run_name"], "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": checkpoint_sha, "split_sha256": split_sha,
                    "loss": loss_sum / len(labels), "seconds": elapsed, "images_per_second": len(labels) / elapsed,
                    "classes": classes, "class_species": species_by_label,
                    "test_policy": "Predeclared settings; checkpoint selected using validation top-1 only; final test evaluated once"})
    fields = ["index", "path", "label", "class_name", "species", "prediction", "predicted_class", "confidence",
              "correct", "predicted_species", "species_correct", "top3_labels", "top3_classes", "top3_confidences"]
    prediction_file = run_dir / ("predictions.csv" if split == "test" else f"{split}_predictions.csv")
    with prediction_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for position, index in enumerate(indices):
            record = loader.dataset.rows[index]
            prediction = int(predicted[position])
            true_species = species_by_label[int(labels[position])]
            pred_species = species_by_label[prediction]
            top3 = top[position, :3].tolist()
            writer.writerow({"index": index, "path": record["path"], "label": int(labels[position]),
                             "class_name": classes[int(labels[position])], "species": true_species,
                             "prediction": prediction, "predicted_class": classes[prediction],
                             "confidence": float(probabilities[position, prediction]),
                             "correct": int(prediction == labels[position]), "predicted_species": pred_species,
                             "species_correct": int(true_species == pred_species), "top3_labels": json.dumps(top3),
                             "top3_classes": json.dumps([classes[label] for label in top3]),
                             "top3_confidences": json.dumps([float(probabilities[position, label]) for label in top3])})
    with (run_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_class/predicted_class", *classes])
        writer.writerows([[name, *row] for name, row in zip(classes, metrics["confusion_matrix"])])
    with (run_dir / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "class_name", "accuracy_percent", "correct", "total"])
        matrix = np.asarray(metrics["confusion_matrix"])
        for label, name in enumerate(classes):
            writer.writerow([label, name, metrics["per_class_accuracy"][label], matrix[label, label], matrix[label].sum()])
    plot_confusion(metrics["confusion_matrix"], classes, run_dir / "confusion_matrix.png")
    report = classification_report(labels, predicted, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    write_json(report, run_dir / "classification_report.json")
    # metrics最后写入，作为评估完整完成的标记。
    write_json(metrics, metric_path)
    print(json.dumps({"event": "evaluated", "run_name": config["run_name"], "top1": metrics["top1"],
                      "top5": metrics["top5"], "macro_f1": metrics["macro_f1"]}), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--splits-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--allow-cpu", action="store_true")
    arguments = vars(parser.parse_args())
    arguments["checkpoint_path"] = arguments.pop("checkpoint")
    evaluate(**arguments)


if __name__ == "__main__":
    main()
