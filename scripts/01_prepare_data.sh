#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
"$PYTHON" scripts/download_assets.py --target all --workers "${DOWNLOAD_WORKERS:-4}"
"$PYTHON" -m src.data --data-root "${DATA_DIR:-data}" --split-dir splits --output-dir outputs/data --seed 42 --no-download "$@"
