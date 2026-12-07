#!/usr/bin/env bash
# 全部测试完成后生成解释图和LoRA合并证明；图像复核后生成最终报告。
set -Eeuo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
"$PYTHON" -m src.visualize \
  --v1-checkpoint checkpoints/v1_scratch_seed42/best.pt \
  --v3-checkpoint checkpoints/v3_full_seed42/best.pt \
  --predictions outputs/v3_full_seed42/predictions.csv \
  --data-root data --output-dir outputs/visualizations --device cuda

# 建立8张测试图的临时软链接，避免对整个数据集重复进行FP32推理。
"$PYTHON" - <<'PY'
import csv
import random
from pathlib import Path
directory=Path('cache/inference_demo')
directory.mkdir(parents=True,exist_ok=True)
for path in directory.glob('*.jpg'):
    if not path.is_symlink():
        raise RuntimeError(f'Refusing to replace non-symlink {path}')
    path.unlink()
with Path('splits/test.csv').open(newline='') as stream:
    rows=list(csv.DictReader(stream))
random.Random(42).shuffle(rows)
selected=[next(r for r in rows if r['species']=='cat'),next(r for r in rows if r['species']=='dog')]
seen={r['label'] for r in selected}
for row in rows:
    if row['label'] not in seen:
        selected.append(row)
        seen.add(row['label'])
    if len(selected)==8:
        break
for i,row in enumerate(selected):
    (directory/f'{i:02d}_{Path(row["path"]).name}').symlink_to((Path('data')/row['path']).resolve())
PY
"$PYTHON" -m src.predict cache/inference_demo \
  --checkpoint checkpoints/v4_lora_r8_seed42/best.pt \
  --output outputs/lora_merge_demo.json --device cuda
if [[ "${SKIP_REPORT:-0}" != 1 ]]; then
  "$PYTHON" scripts/build_report.py
fi
