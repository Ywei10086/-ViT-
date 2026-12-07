"""分块下载官方 Pet 数据和固定版本 ViT 权重，完整校验后才安装文件。

权重建议直连并行 8 路；官方 Pet 数据可在 source /etc/network_turbo 后并行 4 路。
平台代理不适用于 PyPI，也不适合高并发。下载脚本不包含任何凭据。
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time

import requests


MODEL_REPO = "timm/vit_base_patch16_224.augreg_in21k_ft_in1k"
MODEL_COMMIT = "2ec9fb3d7bb664aac471ac44582c94d18de33780"
ASSETS = {
    "weights": {
        "url": f"https://hf-mirror.com/{MODEL_REPO}/resolve/{MODEL_COMMIT}/model.safetensors",
        "source_url": f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_COMMIT}/model.safetensors",
        "size": 346284714,
        "algorithm": "sha256",
        "digest": "c401d219603ac3e20b6373c7b198c78d3a733f80b755d148bda3bc320ae69800",
        "target": "pretrained/vit_base_patch16_224.augreg_in21k_ft_in1k.safetensors",
    },
    "images": {
        "url": "https://thor.robots.ox.ac.uk/pets/images.tar.gz",
        "source_url": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
        "algorithm": "md5",
        "digest": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
        "target": "data/archives/images.tar.gz",
    },
    "annotations": {
        "url": "https://thor.robots.ox.ac.uk/pets/annotations.tar.gz",
        "source_url": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz",
        "algorithm": "md5",
        "digest": "95a8c909bbe2e81eed6a22bccdf3f68f",
        "target": "data/archives/annotations.tar.gz",
    },
}


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path, spec):
    return path.exists() and digest_file(path, spec["algorithm"]) == spec["digest"]


def probe_size(spec):
    response = requests.get(spec["url"] + "?vit_size_probe=1", headers={"Range": "bytes=0-0"},
                            timeout=(20, 60), stream=True)
    response.raise_for_status()
    content_range = response.headers.get("Content-Range", "")
    if response.status_code != 206 or not content_range.startswith("bytes 0-0/"):
        raise RuntimeError(f"Range download unsupported: {spec['source_url']}")
    size = int(content_range.rsplit("/", 1)[1])
    if "size" in spec and spec["size"] != size:
        raise RuntimeError(f"Unexpected file size: {size} != {spec['size']}")
    response.close()
    return size


def download_part(job):
    name, spec, start, end, path = job
    count = end - start + 1
    if path.exists() and path.stat().st_size == count:
        return name, count
    url = spec["url"] + f"?download=true&vit_chunk={start}"
    for attempt in range(6):
        try:
            response = requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                                    timeout=(20, 70), stream=True)
            response.raise_for_status()
            expected = f"bytes {start}-{end}/{spec['size']}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise RuntimeError(f"Invalid Content-Range for {name} {start}-{end}")
            payload = response.content
            if len(payload) != count:
                raise RuntimeError(f"Incomplete chunk for {name}: {len(payload)} != {count}")
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            return name, count
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("all", "weights", "data"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mb", type=int, default=4)
    args = parser.parse_args()
    selected = {name: dict(spec) for name, spec in ASSETS.items()
                if args.target == "all" or (args.target == "weights") == (name == "weights")}
    started = time.monotonic()
    provenance_dir = Path("outputs/provenance")
    provenance_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, spec in selected.items():
        path = Path(spec["target"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if verified(path, spec):
            spec["size"] = path.stat().st_size
            print(f"Verified cached {name}: {path}", flush=True)
            continue
        spec["size"] = probe_size(spec)
        part_dir = path.with_suffix(path.suffix + ".parts")
        part_dir.mkdir(exist_ok=True)
        chunk_size = args.chunk_mb * 1024 * 1024
        for start in range(0, spec["size"], chunk_size):
            end = min(start + chunk_size, spec["size"]) - 1
            jobs.append((name, spec, start, end, part_dir / f"{start:012d}.part"))
    done = 0
    total = sum(end - start + 1 for _, _, start, end, _ in jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download_part, job) for job in jobs]
        failures = []
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                name, count = future.result()
            except Exception as exc:
                failures.append(type(exc).__name__)
                print(f"Chunk failure: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                continue
            done += count
            if index % 5 == 0 or index == len(futures):
                elapsed = time.monotonic() - started
                print(f"{name}: {done/1e6:.1f}/{total/1e6:.1f} MB, "
                      f"{done/1e6/max(elapsed,.01):.2f} MB/s; chunks {index}/{len(futures)}", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} chunks failed; verified partial chunks are retained for retry")
    for name, spec in selected.items():
        path = Path(spec["target"])
        if not verified(path, spec):
            temporary = path.with_suffix(path.suffix + ".assembling")
            chunks = [job for job in jobs if job[0] == name]
            with temporary.open("wb") as destination:
                for _, _, _, _, part in chunks:
                    with part.open("rb") as source:
                        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                            destination.write(block)
            if temporary.stat().st_size != spec["size"] or not verified(temporary, spec):
                raise RuntimeError(f"Full {spec['algorithm']} verification failed: {name}")
            os.replace(temporary, path)
        provenance = {**spec, "name": name, "sha256": digest_file(path),
                      "verified_utc": datetime.now(timezone.utc).isoformat()}
        if name == "weights":
            provenance["model_commit"] = MODEL_COMMIT
        (provenance_dir / f"{name}.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(f"VERIFIED {name}: {path} sha256={provenance['sha256']}", flush=True)
        if name in {"images", "annotations"}:
            destination = Path("data/oxford-iiit-pet")
            destination.mkdir(parents=True, exist_ok=True)
            # Python 3.12+ 的 data filter 阻止绝对路径及越界符号链接。
            with tarfile.open(path, "r:gz") as archive:
                archive.extractall(destination, filter="data")
            print(f"EXTRACTED {name}: {destination}", flush=True)
    print(f"ASSETS_READY elapsed={time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
