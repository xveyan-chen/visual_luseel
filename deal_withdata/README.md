# Spatial mixture dataset v2

This pipeline reconstructs the lost `spatial_mixer.py` workflow from the
available VoxCeleb2-derived clean audio/video/mouth-ROI trees and the existing
3000/1000 mixture metadata.

## Recovered legacy distribution

- Anchor and interference always use different speakers.
- Azimuths are SOFA measurement positions.
- Circular source separation is at least 60 degrees.
- Requested SNR is uniformly sampled from -5 to +5 dB.
- Rendered binaural anchor and interference are summed to form the mixture.
- The current legacy set contains 3000 train and 1000 test mixtures.

The legacy metadata SNR does not exactly equal the final binaural RMS SNR, and
the SOFA positions include unrecorded elevation variation. V2 therefore uses
near-horizontal HRIRs and enforces SNR after binaural rendering.

## Available source data

| Split | Matched wav/mp4/h5 clips | Speakers |
|---|---:|---:|
| train | 157,726 | 868 |
| test | 23,046 | 92 |

## Recommended split

The fixed speaker lists in `speaker_split_v1/` divide the original train
speakers into 781 train and 87 validation speakers, with zero overlap. The
original test speakers remain disjoint from both.

## Generate 50k train mixtures

```bash
cd /home/cxy/work1/luseel_visual_release

sudo /home/cxy/miniconda3/envs/visualvoice/bin/python \
  deal_withdata/spatial_mixer.py \
  --audio /datasets/voxceleb2_exchange_datasets/audio_clean/train \
  --video /datasets/voxceleb2_exchange_datasets/video_clean/train \
  --mouth-roi /datasets/voxceleb2_exchange_datasets/mouth_roi/train \
  --speaker-list deal_withdata/speaker_split_v1/train_speakers.txt \
  --output /datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_train \
  --num 50000 --seed 20260707 --workers 8 --asset-mode hardlink
```

## Generate 5k validation mixtures

```bash
sudo /home/cxy/miniconda3/envs/visualvoice/bin/python \
  deal_withdata/spatial_mixer.py \
  --audio /datasets/voxceleb2_exchange_datasets/audio_clean/train \
  --video /datasets/voxceleb2_exchange_datasets/video_clean/train \
  --mouth-roi /datasets/voxceleb2_exchange_datasets/mouth_roi/train \
  --speaker-list deal_withdata/speaker_split_v1/val_speakers.txt \
  --output /datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_val \
  --num 5000 --seed 20260708 --workers 8 --asset-mode hardlink
```

## Generate 5k test mixtures

```bash
sudo /home/cxy/miniconda3/envs/visualvoice/bin/python \
  deal_withdata/spatial_mixer.py \
  --audio /datasets/voxceleb2_exchange_datasets/audio_clean/test \
  --video /datasets/voxceleb2_exchange_datasets/video_clean/test \
  --mouth-roi /datasets/voxceleb2_exchange_datasets/mouth_roi/test \
  --output /datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_test \
  --num 5000 --seed 20260709 --workers 8 --asset-mode hardlink
```

Add `--resume` to the same command after an interruption. Generation is
deterministic per sample index and metadata is atomically flushed every 25
samples.

## Validate generated data

```bash
/home/cxy/miniconda3/envs/visualvoice/bin/python \
  deal_withdata/validate_spatial_dataset.py \
  --dataset /datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_train
```

The validator checks stereo format, sample rate, mixture reconstruction,
rendered SNR, different-speaker pairing, mouth-frame count, and asset paths.

## Storage estimate

With hardlinked video and mouth assets, physical storage is dominated by the
three PCM16 stereo audio files:

| Mixtures | Approximate new audio storage |
|---:|---:|
| 10k | 13.7 GiB |
| 20k | 27.4 GiB |
| 50k | 68.5 GiB |
| 100k | 137 GiB |

Do not use `--asset-mode copy` for a large run unless duplicate video and H5
storage is intentional.
