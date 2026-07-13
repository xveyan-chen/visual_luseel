#!/usr/bin/env bash
set -euo pipefail

# Controlled Oracle: the mature Joint separator and DoA head are frozen.
# Only the new IPD/ILD spatial refiner learns, so the original seed43 model is
# the exact no-refiner baseline at initialization.
ROOT="/home/cxy/work1/luseel_visual"
OUT="${ROOT}/spatial_refiner_oracle"
PYTHON="/home/cxy/miniconda3/envs/visualvoice/bin/python"
INIT="${ROOT}/v2_large_50k_120ep_resume/joint_seed43/checkpoints/best_total_model.pt"
TRAIN_META="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_train/metadata.json"
VAL_META="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_val/metadata.json"
TEST_META="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_test/metadata.json"
LIP="/home/cxy/work1/luseel/pretrained_models/lipreading_best.pth"
FACE="/home/cxy/work1/luseel/pretrained_models/facial_best.pth"
GPU_GT="${GPU_GT:-2}"
GPU_PREDICTED="${GPU_PREDICTED:-3}"

train_refiner() {
    local mode="$1" gpu="$2"
    mkdir -p "${OUT}/${mode}/checkpoints"
    CUDA_VISIBLE_DEVICES="${gpu}" PYTHONUNBUFFERED=1 "${PYTHON}" "${ROOT}/train.py" \
        --metadata "${TRAIN_META}" --split train \
        --val-metadata "${VAL_META}" --val-split val \
        --init-checkpoint "${INIT}" \
        --pretrained-lipreading "${LIP}" --pretrained-facial "${FACE}" \
        --spatial-refiner "${mode}" --spatial-refiner-only \
        --lambda-spatial-template 0.2 \
        --epochs 12 --batch-size 8 --lr 1e-4 --warmup-steps 200 \
        --lr-patience 3 --early-stop-patience 5 --num-workers 8 --seed 42 \
        --save-dir "${OUT}/${mode}/checkpoints" \
        > "${OUT}/${mode}/train.log" 2>&1
}

train_refiner gt "${GPU_GT}" &
pid_gt=$!
train_refiner predicted "${GPU_PREDICTED}" &
pid_pred=$!
wait "${pid_gt}"
wait "${pid_pred}"

infer_refiner() {
    local trained="$1" condition="$2" gpu="$3"
    CUDA_VISIBLE_DEVICES="${gpu}" PYTHONUNBUFFERED=1 "${PYTHON}" "${ROOT}/inference.py" \
        --metadata "${TEST_META}" --split test \
        --checkpoint "${OUT}/${trained}/checkpoints/best_separation_model.pt" \
        --spatial-refiner-override "${condition}" \
        --out-dir "${OUT}/metrics_${condition}" --batch-size 8 --num-workers 8 \
        --metrics-only --save-records \
        > "${OUT}/inference_${condition}.log" 2>&1
}

infer_refiner gt gt "${GPU_GT}" &
pid_gt=$!
infer_refiner gt wrong "${GPU_PREDICTED}" &
pid_wrong=$!
wait "${pid_gt}"
wait "${pid_wrong}"
infer_refiner predicted predicted "${GPU_GT}"
date -Iseconds > "${OUT}/completed.txt"
