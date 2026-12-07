"""Oxford-IIIT Pet 固定划分、数据审计、增强及可复现 DataLoader。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode

from .models import resolve_preprocess


def build_transforms(config: dict[str, Any], training: bool = False):
    """归一化来自权重元数据；验证和测试固定为 Resize(248)+CenterCrop(224)。"""
    settings = resolve_preprocess(config)
    size = int(settings["input_size"][-1])
    if size != 224:
        raise ValueError(f"Assignment requires 224px input, got {size}")
    interpolation = {"bicubic": InterpolationMode.BICUBIC,
                     "bilinear": InterpolationMode.BILINEAR,
                     "nearest": InterpolationMode.NEAREST,
                     "lanczos": InterpolationMode.LANCZOS}.get(
                         settings.get("interpolation", "bicubic"), InterpolationMode.BICUBIC)
    augmentation = str(config.get("augmentation", "randaugment")).lower()
    if augmentation not in {"none", "basic", "randaugment"}:
        raise ValueError(f"Unknown augmentation: {augmentation}")
    if training and augmentation != "none":
        operations = [transforms.RandomResizedCrop(size, interpolation=interpolation),
                      transforms.RandomHorizontalFlip()]
        if augmentation == "randaugment":
            operations.append(transforms.RandAugment(num_ops=2, magnitude=9,
                                                     interpolation=interpolation))
    else:
        operations = [transforms.Resize(248, interpolation=interpolation),
                      transforms.CenterCrop(size)]
    operations += [transforms.ToTensor(),
                   transforms.Normalize(mean=settings["mean"], std=settings["std"])]
    return transforms.Compose(operations)


class PetDataset(Dataset):
    """固定划分的数据集，可缓存解码 RGB 图像或确定性的评估张量。

    训练仅缓存解码结果，每次取样仍重新抽取随机增强。Linux fork worker
    共享父进程中的只读图像页，增强前复制单张图像，避免修改缓存。
    """
    def __init__(self, csv_path, data_dir="data", transform=None,
                 memory_cache: bool = True, cache_eval_tensor: bool = False):
        self.csv_path = Path(csv_path)
        self.data_dir = Path(data_dir)
        self.data_root = self.data_dir
        with self.csv_path.open(newline="", encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows:
            raise ValueError(f"Empty split: {self.csv_path}")
        for row in self.rows:
            row["label"] = int(row["label"])
            row["species"] = {"cat": 0, "dog": 1, "0": 0, "1": 1}[str(row["species"])]
            row["filename"] = Path(row["path"]).name
        self.records = self.rows
        self.targets = [row["label"] for row in self.rows]
        class_map = {row["label"]: row["class_name"] for row in self.rows}
        if set(class_map) != set(range(37)):
            raise ValueError(f"Split must contain all 37 classes: {self.csv_path}")
        self.classes = [class_map[index] for index in range(37)]
        self.class_names = self.classes
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.class_species = {row["label"]: row["species"] for row in self.rows}
        self.samples = [(str(self.image_path(row)), row["label"]) for row in self.rows]
        self.transform = transform
        self.memory_cache = bool(memory_cache)
        self.cache_eval_tensor = bool(memory_cache and cache_eval_tensor and transform is not None)
        self.cache_mode = ("tensor" if self.cache_eval_tensor else "pil_rgb") if memory_cache else "none"
        self.cache_build_seconds = 0.0
        # 统计像素或张量存储字节，不包含 Python 对象及列表的少量开销。
        self.cache_bytes = 0
        self.cache_item_count = 0
        self._cache = None
        if self.memory_cache:
            started = time.perf_counter()
            self._cache = []
            for row in self.rows:
                image = self._read_rgb(row)
                if self.cache_eval_tensor:
                    item = self.transform(image)
                    if not isinstance(item, torch.Tensor):
                        raise TypeError("cache_eval_tensor requires a tensor-producing evaluation transform")
                    self.cache_bytes += item.numel() * item.element_size()
                else:
                    item = image
                    self.cache_bytes += image.width * image.height * len(image.getbands())
                self._cache.append(item)
            self.cache_item_count = len(self._cache)
            self.cache_build_seconds = time.perf_counter() - started

    def image_path(self, row):
        path = Path(row["path"])
        return path if path.is_absolute() else self.data_dir / path

    def __len__(self):
        return len(self.rows)

    def _read_rgb(self, row):
        path = self.image_path(row)
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Unreadable audited image {path}: {exc}") from exc
        return image

    def __getitem__(self, index):
        row = self.rows[index]
        if self.cache_eval_tensor:
            # DataLoader 默认 collate 会新建 batch；调用方应把缓存张量视为只读。
            return self._cache[index], row["label"], index
        image = self._cache[index].copy() if self._cache is not None else self._read_rgb(row)
        if self.transform is not None:
            image = self.transform(image)
        return image, row["label"], index


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(config: dict[str, Any], split: str, seed: int = 42,
                model=None, training: bool | None = None):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    training = (split == "train") if training is None else training
    memory_cache = bool(config.get("memory_cache", True))
    cache_eval_tensor = bool(memory_cache and not training and config.get("cache_eval_tensor", True))
    dataset = PetDataset(Path(config.get("splits_dir", "splits")) / f"{split}.csv",
                         config.get("data_dir", "data"), build_transforms(config, training),
                         memory_cache=memory_cache, cache_eval_tensor=cache_eval_tensor)
    generator = torch.Generator().manual_seed(seed)
    workers = int(config.get("num_workers", 8))
    if not training:
        # 缓存的评估张量无需解码和增强，单进程可避开每轮启动 worker 的开销。
        workers = int(config.get("eval_num_workers", 0 if cache_eval_tensor else workers))
    # 不持久化 worker，断点恢复后可由 seed+epoch 重建同一组增强随机数。
    extra = {"persistent_workers": bool(config.get("persistent_workers", False)),
             "prefetch_factor": 2} if workers > 0 else {}
    return DataLoader(dataset, batch_size=int(config.get("batch_size", 64)), shuffle=training,
                      num_workers=workers, pin_memory=True, drop_last=False,
                      worker_init_fn=seed_worker, generator=generator, **extra)


def make_loaders(config: dict[str, Any], seed: int = 42, model=None):
    return {split: make_loader(config, split, seed, model=model)
            for split in ("train", "val", "test")}


FIELDS = ["image_id", "path", "label", "class_name", "species"]
EXPECTED = {"trainval": 3680, "test": 3669}


def read_annotations(path: Path, data_root: Path):
    records = []
    for text in path.read_text(encoding="utf-8").splitlines():
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        image_id, class_id, species_id, *_ = text.split()
        records.append({
            "image_id": image_id,
            "path": (Path("oxford-iiit-pet") / "images" / f"{image_id}.jpg").as_posix(),
            "label": int(class_id) - 1,
            "class_name": image_id.rsplit("_", 1)[0],
            "species": {"1": "cat", "2": "dog"}[species_id],
        })
    return records


def write_csv(path, rows, fields=FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_images(records, data_root):
    inventory, corrupt = [], []
    for index, row in enumerate(records):
        path = data_root / row["path"]
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                mode, format_name = image.mode, image.format
                orientation = image.getexif().get(274, 1)
                corrected = ImageOps.exif_transpose(image)
                corrected.load()
                width, height = corrected.size
                # 检查训练时使用的 RGB 转换。
                corrected.convert("RGB").load()
            inventory.append({**row, "width": width, "height": height,
                              "aspect_ratio": width / height, "mode": mode,
                              "format": format_name, "exif_orientation": orientation})
        except Exception as exc:
            corrupt.append({**row, "error": f"{type(exc).__name__}: {exc}"})
        if (index + 1) % 1000 == 0:
            print(f"Audited {index + 1}/{len(records)} images", flush=True)
    return inventory, corrupt


def numeric_summary(values):
    array = np.asarray(values, dtype=np.float64)
    return {"min": float(array.min()), "q25": float(np.quantile(array, .25)),
            "median": float(np.median(array)), "mean": float(array.mean()),
            "q75": float(np.quantile(array, .75)), "max": float(array.max())}


def plot_statistics(inventory, splits, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for key, axis in zip(["width", "height", "aspect_ratio"], axes):
        values = [row[key] for row in inventory]
        axis.hist(values, bins=40, color="#31688e", edgecolor="white")
        axis.set_xlabel({"width": "Width (pixels)", "height": "Height (pixels)",
                         "aspect_ratio": "Width / height"}[key])
        axis.set_ylabel("Number of images")
    figure.tight_layout()
    figure.savefig(output_dir / "image_dimensions.png", dpi=180)
    plt.close(figure)

    classes = [row["class_name"] for row in sorted(
        {row["label"]: row for row in inventory}.values(), key=lambda row: row["label"])]
    figure, axis = plt.subplots(figsize=(15, 6))
    positions = np.arange(len(classes))
    for offset, (name, rows) in enumerate(splits.items()):
        counts = Counter(row["class_name"] for row in rows)
        axis.bar(positions + (offset - 1) * .27, [counts[c] for c in classes],
                 .27, label=name)
    axis.set_xticks(positions, classes, rotation=65, ha="right", fontsize=8)
    axis.set_ylabel("Number of images")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "class_counts.png", dpi=180)
    plt.close(figure)


def make_gallery(train_records, data_root, output_dir, seed):
    # 每行 3 个品种，每个品种抽取 4 张训练图片。
    rng = np.random.default_rng(seed)
    by_class = {}
    for row in train_records:
        by_class.setdefault(row["label"], []).append(row)
    tile, gap, title_height = 112, 16, 25
    block_width, block_height = 4 * tile + gap, tile + title_height + gap
    columns, rows = 3, int(np.ceil(len(by_class) / 3))
    canvas = Image.new("RGB", (columns * block_width + gap, rows * block_height + gap), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    chosen = []
    for index, label in enumerate(sorted(by_class)):
        candidates = sorted(by_class[label], key=lambda row: row["image_id"])
        selected = rng.choice(len(candidates), size=min(4, len(candidates)), replace=False)
        x = gap + (index % columns) * block_width
        y = gap + (index // columns) * block_height
        draw.text((x, y + 2), candidates[0]["class_name"].replace("_", " "), fill="black", font=font)
        for j, selected_index in enumerate(selected):
            row = candidates[int(selected_index)]
            with Image.open(data_root / row["path"]) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image = ImageOps.fit(image, (tile, tile), method=Image.Resampling.LANCZOS)
            canvas.paste(image, (x + j * tile, y + title_height))
            chosen.append(row)
    canvas.save(output_dir / "images_by_class.png")
    write_csv(output_dir / "gallery_samples.csv", chosen)


def prepare(args):
    data_root, split_dir, output_dir = map(Path, [args.data_root, args.split_dir, args.output_dir])
    split_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    for split in ("trainval", "test"):
        OxfordIIITPet(str(data_root), split=split, target_types="category", download=not args.no_download)
    annotation_dir = data_root / "oxford-iiit-pet" / "annotations"
    original = {split: read_annotations(annotation_dir / f"{split}.txt", data_root)
                for split in ("trainval", "test")}
    for name, expected in EXPECTED.items():
        if len(original[name]) != expected:
            raise ValueError(f"Unexpected official {name} size {len(original[name])}; expected {expected}")
    original_ids = {name: {row["image_id"] for row in rows} for name, rows in original.items()}
    if original_ids["trainval"] & original_ids["test"]:
        raise ValueError("Official trainval/test image IDs overlap")
    inventory, corrupt = audit_images(original["trainval"] + original["test"], data_root)
    valid_ids = {row["image_id"] for row in inventory}
    trainval = [row for row in original["trainval"] if row["image_id"] in valid_ids]
    test = [row for row in original["test"] if row["image_id"] in valid_ids]
    train, val = train_test_split(trainval, test_size=.1, random_state=args.seed,
                                 stratify=[row["label"] for row in trainval])
    splits = {"train": sorted(train, key=lambda row: row["image_id"]),
              "val": sorted(val, key=lambda row: row["image_id"]),
              "test": sorted(test, key=lambda row: row["image_id"])}
    # 已有划分不一致时拒绝覆盖。
    for name, records in splits.items():
        path = split_dir / f"{name}.csv"
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                existing = list(csv.DictReader(stream))
            expected_rows = [{key: str(row[key]) for key in FIELDS} for row in records]
            if existing != expected_rows:
                raise RuntimeError(f"Refusing to overwrite changed split {path}; use a new split directory")
        else:
            write_csv(path, records)
    class_rows = sorted({row["label"]: row for row in trainval}.values(), key=lambda row: row["label"])
    class_names = [row["class_name"] for row in class_rows]
    metadata = {
        "dataset": "Oxford-IIIT Pet", "source": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
        "split_seed": args.seed, "validation_fraction": .1,
        "official_counts": {name: len(rows) for name, rows in original.items()},
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "classes": class_names,
        "class_species": {row["class_name"]: row["species"] for row in class_rows},
        "class_counts": {name: dict(sorted(Counter(row["class_name"] for row in records).items()))
                         for name, records in splits.items()},
        "species_counts": {name: dict(Counter(row["species"] for row in records))
                           for name, records in splits.items()},
        "image_modes": dict(Counter(row["mode"] for row in inventory)),
        "image_formats": dict(Counter(row["format"] for row in inventory)),
        "non_rgb_images": sum(row["mode"] != "RGB" for row in inventory),
        "exif_reoriented_images": sum(row["exif_orientation"] not in (None, 1) for row in inventory),
        "rgb_handling": "EXIF transpose followed by PIL convert('RGB') in every dataset read",
        "corrupt_count": len(corrupt), "corrupt_images": corrupt,
        "corrupt_handling": "Unreadable files are excluded before stratified splitting; exclusions are logged",
        "width": numeric_summary([row["width"] for row in inventory]),
        "height": numeric_summary([row["height"] for row in inventory]),
        "aspect_ratio": numeric_summary([row["aspect_ratio"] for row in inventory]),
        "split_sha256": {name: hashlib.sha256((split_dir / f"{name}.csv").read_bytes()).hexdigest()
                         for name in splits},
        "leakage_checks": {"train_val_disjoint": True, "official_test_disjoint": True},
        "gallery_source": "Training split only, four images per class",
        "likely_confusions_before_training": [
            ["american_pit_bull_terrier", "american_bulldog"],
            ["staffordshire_bull_terrier", "american_pit_bull_terrier"],
            ["Siamese", "Birman"], ["Ragdoll", "Birman"],
            ["Maine_Coon", "Persian"], ["British_Shorthair", "Russian_Blue"],
            ["english_cocker_spaniel", "english_setter"],
            ["wheaten_terrier", "soft_coated_wheaten_terrier"],
        ],
        "confusion_note": "Visual hypotheses only; final measured confusion pairs come from the final evaluation",
        "test_policy": "File audit and fixed split registration only; no model selection uses test labels",
    }
    # 过滤数据集中不存在的品种名称。
    metadata["likely_confusions_before_training"] = [pair for pair in metadata["likely_confusions_before_training"]
                                                       if all(name in class_names for name in pair)]
    (output_dir / "data_stats.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(output_dir / "image_inventory.csv", inventory,
              FIELDS + ["width", "height", "aspect_ratio", "mode", "format", "exif_orientation"])
    write_csv(output_dir / "corrupt_images.csv", corrupt, FIELDS + ["error"])
    plot_statistics(inventory, splits, output_dir)
    make_gallery(splits["train"], data_root, output_dir, args.seed)
    print(json.dumps({"splits": metadata["split_counts"], "corrupt": len(corrupt),
                      "non_rgb": metadata["non_rgb_images"], "output_dir": str(output_dir)}, indent=2), flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split-dir", default="splits")
    parser.add_argument("--output-dir", default="outputs/data")
    parser.add_argument("--seed", type=int, default=42,
                        help="Fixed data split seed, independent of training seed")
    parser.add_argument("--no-download", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
