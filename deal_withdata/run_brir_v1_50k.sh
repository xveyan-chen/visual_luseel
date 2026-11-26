#!/usr/bin/env bash
# Formal BRIR-v1 generation: 50k train / 5k val / 5k test, two speakers only.
# Safe to re-run: every split passes --resume and writes metadata atomically.
set -euo pipefail

# Resolve the repository root from this script so the release copy is
# reproducible after the original worktree is removed or relocated.
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/cxy/miniconda3/envs/visualvoice/bin/python"
SOURCE="/datasets/voxceleb2_exchange_datasets"
ASSETS="${SOURCE}/spatial_assets"
OUTPUT="/backup/cxy/luseel_visual_brir_v1"
LOG_DIR="${PROJECT}/deal_withdata/generation_logs/brir_v1_50k"
MIXER="${PROJECT}/deal_withdata/spatial_mixer_brir.py"
WORKERS="${WORKERS:-8}"

mkdir -p "${LOG_DIR}"

generate() {
  local name="$1" source_split="$2" hrtf_split="$3" speaker_list="$4" count="$5" seed="$6"
  local args=(
    --audio "${SOURCE}/audio_clean/${source_split}"
    --video "${SOURCE}/video_clean/${source_split}"
    --mouth-roi "${SOURCE}/mouth_roi/${source_split}"
    --hrtf-dir "${ASSETS}/hrtf_hutubs_measured/${hrtf_split}"
    --sofamyroom "${ASSETS}/sofamyroom/build/sofamyroom"
    --output "${OUTPUT}/${name}"
    --num "${count}" --seed "${seed}" --workers "${WORKERS}" --flush-every 25 --resume
  )
  if [[ -n "${speaker_list}" ]]; then
    args+=(--speaker-list "${speaker_list}")
  fi
  PYTHONUNBUFFERED=1 "${PYTHON}" "${MIXER}" "${args[@]}" \
    > "${LOG_DIR}/${name}.log" 2>&1
}

# Speaker-disjoint protocol: train/val partition the original VoxCeleb train
# speakers; test uses the independent VoxCeleb test tree.  HRTF subjects are
# also disjoint 16/4/4 across train/val/test.
generate brir2_train train train "${PROJECT}/deal_withdata/speaker_split_v1/train_speakers.txt" 50000 20260731
generate brir2_val   train val   "${PROJECT}/deal_withdata/speaker_split_v1/val_speakers.txt"    5000 20260801
generate brir2_test  test  test  ""                                                               5000 20260802

date -Iseconds > "${OUTPUT}/generation_completed.txt"
