#!/usr/bin/env bash
# 所有设置预先固定；全部训练结束后才进入最终测试，测试结果不反馈给训练。
set -Eeuo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
STAGE="${STAGE:-all}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints}"
DATA_DIR="${DATA_DIR:-data}"
SPLITS_DIR="${SPLITS_DIR:-splits}"
mkdir -p "$OUTPUT_DIR/logs" "$CHECKPOINT_DIR"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

case "$STAGE" in all|train|evaluate) ;; *) printf 'STAGE must be all, train, or evaluate\n' >&2; exit 2;; esac

status() {
    "$PYTHON" - "$OUTPUT_DIR/pipeline_status.json" "$1" "$2" <<'PY'
import datetime, json, os, pathlib, sys
path = pathlib.Path(sys.argv[1])
value = {"status": sys.argv[2], "current_job": sys.argv[3],
         "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(value, indent=2))
os.replace(temporary, path)
PY
}
current_job="initializing"
on_exit() {
    code=$?
    if (( code != 0 )); then status failed "$current_job (exit $code)"; fi
}
trap on_exit EXIT

# 把实验清单写盘，明确三个种子以及单种子消融的区别。
"$PYTHON" - "$OUTPUT_DIR/experiment_plan.json" <<'PY'
import json, pathlib, sys
main = [{"config": f"configs/{variant}.yaml", "variant": variant, "seed": seed,
         "role": "main"} for variant in ("v1_scratch", "v2_linear", "v3_full", "v4_lora")
        for seed in (42, 43, 44)]
ablation = [
    {"config": "configs/v2_linear.yaml", "variant": "v2_linear", "seed": 42, "pooling": "mean", "role": "pooling_ablation"},
    *[{"config": "configs/v3_full.yaml", "variant": "v3_full", "seed": 42, "augmentation": augmentation, "role": "augmentation_ablation"} for augmentation in ("none", "basic")],
    *[{"config": "configs/v4_lora.yaml", "variant": "v4_lora", "seed": 42, "lora_r": rank, "role": "rank_ablation"} for rank in (4, 16)],
]
value = {"split_seed": 42, "training_seeds": [42,43,44], "main_runs": 12,
         "additional_ablation_runs": 5, "test_policy": "Train all predeclared settings first; evaluate each best checkpoint once at the end",
         "experiments": main + ablation}
pathlib.Path(sys.argv[1]).write_text(json.dumps(value, indent=2))
PY

common=(--data-dir "$DATA_DIR" --splits-dir "$SPLITS_DIR" --output-dir "$OUTPUT_DIR" --checkpoint-dir "$CHECKPOINT_DIR")
if [[ -z "${PRETRAINED_FILE:-}" && -f pretrained/vit_base_patch16_224.augreg_in21k_ft_in1k.safetensors ]]; then
    PRETRAINED_FILE=pretrained/vit_base_patch16_224.augreg_in21k_ft_in1k.safetensors
fi
if [[ -n "${PRETRAINED_FILE:-}" ]]; then common+=(--pretrained-file "$PRETRAINED_FILE"); fi

run_train() {
    local name="$1"; shift
    current_job="train:$name"
    status running "$current_job"
    "$PYTHON" -m src.train "$@" "${common[@]}" --run-name "$name" 2>&1 | tee -a "$OUTPUT_DIR/logs/$name.log"
}

if [[ "$STAGE" == all || "$STAGE" == train ]]; then
    for seed in 42 43 44; do
        run_train "v1_scratch_seed$seed" --config configs/v1_scratch.yaml --seed "$seed"
        run_train "v2_linear_cls_seed$seed" --config configs/v2_linear.yaml --seed "$seed" --pooling cls
        run_train "v3_full_seed$seed" --config configs/v3_full.yaml --seed "$seed"
        run_train "v4_lora_r8_seed$seed" --config configs/v4_lora.yaml --seed "$seed" --rank 8
    done
    run_train v2_linear_mean_seed42 --config configs/v2_linear.yaml --seed 42 --pooling mean
    for augmentation in none basic; do
        run_train "v3_full_${augmentation}_seed42" --config configs/v3_full.yaml --seed 42 --augmentation "$augmentation"
    done
    for rank in 4 16; do
        run_train "v4_lora_r${rank}_seed42" --config configs/v4_lora.yaml --seed 42 --rank "$rank"
    done
fi

if [[ "$STAGE" == all || "$STAGE" == evaluate ]]; then
    # 不扫描任意目录，严格评估预先登记的17个结果。
    names=()
    for seed in 42 43 44; do
        names+=("v1_scratch_seed$seed" "v2_linear_cls_seed$seed" "v3_full_seed$seed" "v4_lora_r8_seed$seed")
    done
    names+=(v2_linear_mean_seed42 v3_full_none_seed42 v3_full_basic_seed42 v4_lora_r4_seed42 v4_lora_r16_seed42)
    for name in "${names[@]}"; do
        [[ -s "$OUTPUT_DIR/$name/summary.json" && -s "$CHECKPOINT_DIR/$name/best.pt" ]] || {
            printf 'Training result incomplete: %s\n' "$name" >&2; exit 1;
        }
    done
    for name in "${names[@]}"; do
        current_job="evaluate:$name"
        status running "$current_job"
        "$PYTHON" -m src.evaluate --checkpoint "$CHECKPOINT_DIR/$name/best.pt" \
            --output-dir "$OUTPUT_DIR/$name" --data-dir "$DATA_DIR" --splits-dir "$SPLITS_DIR" \
            --batch-size 64 2>&1 | tee -a "$OUTPUT_DIR/logs/$name.log"
    done
fi
status complete "$STAGE"
printf 'Completed stage: %s\n' "$STAGE"
