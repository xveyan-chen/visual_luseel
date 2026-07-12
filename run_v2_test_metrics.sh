#!/usr/bin/env bash
set -euo pipefail

PY=/home/cxy/miniconda3/envs/visualvoice/bin/python
META=/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_test/metadata.json
ROOT=/home/cxy/work1/luseel_visual/v2_large_50k_30ep
OUT="$ROOT/test_metrics"

mkdir -p "$OUT"

run_one() {
  local gpu="$1"
  local name="$2"
  local ckpt_rel="$3"
  echo "[$(date '+%F %T')] START $name on cuda:$gpu ckpt=$ckpt_rel"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$PY" inference.py \
    --metadata "$META" \
    --split test \
    --checkpoint "$ROOT/$ckpt_rel" \
    --out-dir "$OUT/$name" \
    --device cuda:0 \
    --batch-size 32 \
    --num-workers 8 \
    --metrics-only \
    --save-records \
    > "$OUT/${name}.log" 2>&1
  echo "[$(date '+%F %T')] DONE $name"
}

run_one 0 joint_seed42_best_total joint_seed42/checkpoints/best_total_model.pt &
run_one 1 joint_seed43_best_total joint_seed43/checkpoints/best_total_model.pt &
run_one 2 joint_seed44_best_total joint_seed44/checkpoints/best_total_model.pt &
run_one 3 extraction_only_seed42_best_sep extraction_only_seed42/checkpoints/best_separation_model.pt &
wait

run_one 3 localization_only_seed42_best_doa localization_only_seed42/checkpoints/best_doa_loss_model.pt

echo "[$(date '+%F %T')] ALL DONE"
