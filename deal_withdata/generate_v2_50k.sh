#!/usr/bin/env bash
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=/home/cxy/miniconda3/envs/visualvoice/bin/python
DATA=/datasets/voxceleb2_exchange_datasets
LOG_DIR="$PROJECT/deal_withdata/generation_logs"
mkdir -p "$LOG_DIR"

cd "$PROJECT"

"$PYTHON" deal_withdata/spatial_mixer.py \
  --audio "$DATA/audio_clean/train" \
  --video "$DATA/video_clean/train" \
  --mouth-roi "$DATA/mouth_roi/train" \
  --speaker-list deal_withdata/speaker_split_v1/train_speakers.txt \
  --output "$DATA/spatial_mixtures_v2_train" \
  --num 50000 --seed 20260707 --workers 4 --asset-mode hardlink \
  --resume \
  > "$LOG_DIR/train.log" 2>&1

"$PYTHON" deal_withdata/validate_spatial_dataset.py \
  --dataset "$DATA/spatial_mixtures_v2_train" \
  > "$LOG_DIR/train_validation.json" 2>&1

"$PYTHON" deal_withdata/spatial_mixer.py \
  --audio "$DATA/audio_clean/train" \
  --video "$DATA/video_clean/train" \
  --mouth-roi "$DATA/mouth_roi/train" \
  --speaker-list deal_withdata/speaker_split_v1/val_speakers.txt \
  --output "$DATA/spatial_mixtures_v2_val" \
  --num 5000 --seed 20260708 --workers 4 --asset-mode hardlink \
  --resume \
  > "$LOG_DIR/val.log" 2>&1

"$PYTHON" deal_withdata/validate_spatial_dataset.py \
  --dataset "$DATA/spatial_mixtures_v2_val" \
  > "$LOG_DIR/val_validation.json" 2>&1

"$PYTHON" deal_withdata/spatial_mixer.py \
  --audio "$DATA/audio_clean/test" \
  --video "$DATA/video_clean/test" \
  --mouth-roi "$DATA/mouth_roi/test" \
  --output "$DATA/spatial_mixtures_v2_test" \
  --num 5000 --seed 20260709 --workers 4 --asset-mode hardlink \
  --resume \
  > "$LOG_DIR/test.log" 2>&1

"$PYTHON" deal_withdata/validate_spatial_dataset.py \
  --dataset "$DATA/spatial_mixtures_v2_test" \
  > "$LOG_DIR/test_validation.json" 2>&1

echo "All v2 datasets generated and validated."
