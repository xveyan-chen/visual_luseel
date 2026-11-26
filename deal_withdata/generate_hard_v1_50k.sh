#!/usr/bin/env bash
set -euo pipefail

# Two independent, speaker-disjoint hard-set protocols. Source assets remain
# on /datasets; visual assets below /backup are symlinks, not cross-device copies.
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/cxy/miniconda3/envs/visualvoice/bin/python"
SOURCE="/datasets/voxceleb2_exchange_datasets"
OUTPUT="/backup/cxy/luseel_visual_hard_data"
LOG_DIR="${PROJECT}/deal_withdata/generation_logs/hard_v1_50k"
MIXER="${PROJECT}/deal_withdata/spatial_mixer_hard.py"
VALIDATOR="${PROJECT}/deal_withdata/validate_hard_spatial_dataset.py"
ANGLE_BINS="5:15,15:30,30:60,60:180"
SNR_BINS="-8:-5,-5:0,0:5"
WORKERS="${WORKERS:-8}"

mkdir -p "${LOG_DIR}"

generate_split() {
    local name="$1" source_split="$2" speaker_list="$3" num_sources="$4" count="$5" seed="$6"
    local args=(
        --audio "${SOURCE}/audio_clean/${source_split}"
        --video "${SOURCE}/video_clean/${source_split}"
        --mouth-roi "${SOURCE}/mouth_roi/${source_split}"
        --output "${OUTPUT}/${name}"
        --num "${count}" --num-sources "${num_sources}" --seed "${seed}"
        --angle-bins "${ANGLE_BINS}" "--snr-bins=${SNR_BINS}"
        --far-min-angle 60 --workers "${WORKERS}" --asset-mode symlink --resume
    )
    if [[ -n "${speaker_list}" ]]; then
        args+=(--speaker-list "${speaker_list}")
    fi
    "${PYTHON}" "${MIXER}" "${args[@]}" > "${LOG_DIR}/${name}.log" 2>&1
    "${PYTHON}" "${VALIDATOR}" --dataset "${OUTPUT}/${name}" > "${LOG_DIR}/${name}_validation.json" 2>&1
}

# Same split protocol as v2: train/val use disjoint speaker lists from the
# original train tree; test uses the independent VoxCeleb2 test tree.
generate_split hard2_train train "${PROJECT}/deal_withdata/speaker_split_v1/train_speakers.txt" 2 50000 20260715
generate_split hard2_val train "${PROJECT}/deal_withdata/speaker_split_v1/val_speakers.txt" 2 5000 20260716
generate_split hard2_test test "" 2 5000 20260717
generate_split hard3_train train "${PROJECT}/deal_withdata/speaker_split_v1/train_speakers.txt" 3 50000 20260718
generate_split hard3_val train "${PROJECT}/deal_withdata/speaker_split_v1/val_speakers.txt" 3 5000 20260719
generate_split hard3_test test "" 3 5000 20260720

date -Iseconds > "${OUTPUT}/generation_completed.txt"
