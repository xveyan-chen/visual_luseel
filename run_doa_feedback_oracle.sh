#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/cxy/work1/luseel_visual"
OUT_ROOT="${ROOT}/doa_feedback_oracle"
TRAIN_META="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_train/metadata.json"
VAL_META="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_val/metadata.json"
TEST_META="/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_test/metadata.json"
INIT_CKPT="${ROOT}/v2_large_50k_120ep_resume/joint_seed43/checkpoints/best_total_model.pt"
PYTHON="/home/cxy/miniconda3/envs/visualvoice/bin/python"
LIP="/home/cxy/work1/luseel/pretrained_models/lipreading_best.pth"
FACE="/home/cxy/work1/luseel/pretrained_models/facial_best.pth"
GPU_GT="${GPU_GT:-0}"
GPU_PREDICTED="${GPU_PREDICTED:-1}"

mkdir -p "${OUT_ROOT}/gt/checkpoints" "${OUT_ROOT}/predicted/checkpoints"

train_mode() {
    local mode="$1"
    local gpu="$2"
    local out="${OUT_ROOT}/${mode}"
    CUDA_VISIBLE_DEVICES="${gpu}" PYTHONUNBUFFERED=1 "${PYTHON}" "${ROOT}/train.py" \
        --metadata "${TRAIN_META}" \
        --split train \
        --val-metadata "${VAL_META}" \
        --val-split val \
        --init-checkpoint "${INIT_CKPT}" \
        --pretrained-lipreading "${LIP}" \
        --pretrained-facial "${FACE}" \
        --doa-feedback "${mode}" \
        --epochs 20 \
        --batch-size 4 \
        --lr 1e-5 \
        --warmup-steps 500 \
        --lr-patience 4 \
        --early-stop-patience 8 \
        --num-workers 8 \
        --seed 42 \
        --save-dir "${out}/checkpoints" \
        > "${out}/train.log" 2>&1
}

train_mode gt "${GPU_GT}" &
pid_gt=$!
train_mode predicted "${GPU_PREDICTED}" &
pid_predicted=$!
wait "${pid_gt}"
wait "${pid_predicted}"

infer_mode() {
    local trained_mode="$1"
    local eval_mode="$2"
    local gpu="$3"
    local checkpoint="${OUT_ROOT}/${trained_mode}/checkpoints/best_separation_model.pt"
    local out="${OUT_ROOT}/metrics_${eval_mode}"
    CUDA_VISIBLE_DEVICES="${gpu}" PYTHONUNBUFFERED=1 "${PYTHON}" "${ROOT}/inference.py" \
        --metadata "${TEST_META}" \
        --split test \
        --checkpoint "${checkpoint}" \
        --doa-feedback-override "${eval_mode}" \
        --out-dir "${out}" \
        --batch-size 4 \
        --num-workers 8 \
        --metrics-only \
        --save-records \
        > "${OUT_ROOT}/inference_${eval_mode}.log" 2>&1
}

# GT and wrong use exactly the same trained checkpoint. Only the posterior
# supplied at evaluation changes, making this a valid corruption test.
infer_mode gt gt "${GPU_GT}" &
pid_gt=$!
infer_mode gt wrong "${GPU_PREDICTED}" &
pid_wrong=$!
wait "${pid_gt}"
wait "${pid_wrong}"
infer_mode predicted predicted "${GPU_GT}"

date -Iseconds > "${OUT_ROOT}/completed.txt"
