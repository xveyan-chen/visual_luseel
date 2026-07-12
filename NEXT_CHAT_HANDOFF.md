# LuSeeL Visual / VisualVoice project handoff

This file is the compact project memory for continuing in a new chat.

## Current project

- Repo: `/home/cxy/work1/luseel_visual`
- Main training file: `train.py`
- Main inference file: `inference.py`
- Large v2 dataset:
  - Train: `/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_train/metadata.json`，50k
  - Val: `/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_val/metadata.json`，5k
  - Test: `/datasets/voxceleb2_exchange_datasets/spatial_mixtures_v2_test/metadata.json`，5k
- Pretrained visual weights:
  - Lipreading: `/home/cxy/work1/luseel/pretrained_models/lipreading_best.pth`
  - Facial: `/home/cxy/work1/luseel/pretrained_models/facial_best.pth`

## Important code state

- DoA loss uses Soft-KL against circular Gaussian soft labels.
- Training uses random synchronized crop by default; do not pass `--center-crop-audio` for large training.
- `train.py` saves:
  - `latest.pt`: full resume checkpoint with model, optimizer, scheduler, epoch, global_step, best metrics.
  - `best_total_model.pt`: model-only, selected by minimum val total loss.
  - `best_separation_model.pt`: model-only, selected by maximum val SI-SNRi.
  - `best_doa_loss_model.pt`: model-only, selected by minimum val DoA loss.
  - `best_doa_acc_model.pt`, `best_doa_mae_model.pt`: diagnostic only.
- Checkpoint selection policy:
  - Joint: use `best_total_model.pt`.
  - Extraction-only: use `best_separation_model.pt`.
  - Localization-only: use `best_doa_loss_model.pt`.
  - Do not select checkpoint by test results.

## Completed large 30-epoch run

Root: `/home/cxy/work1/luseel_visual/v2_large_50k_30ep`

Experiments:

- `joint_seed42`
- `joint_seed43`
- `joint_seed44`
- `extraction_only_seed42`
- `localization_only_seed42`

Validation best summary:

| experiment | best epoch | best val SI-SNRi | best val DoA acc@5 | best val DoA MAE |
|---|---:|---:|---:|---:|
| Joint seed42 | 28 | 13.725 | 98.10% | 2.483° |
| Joint seed43 | 30 | 14.367 | 98.36% | 2.181° |
| Joint seed44 | 30 | 13.642 | 98.06% | 2.699° |
| Extraction-only seed42 | 30 | 13.880 | — | — |
| Localization-only seed42 | 29 | — | 97.62% | 3.051° |

5k test metrics are in:

`/home/cxy/work1/luseel_visual/v2_large_50k_30ep/test_metrics`

Test summary:

| experiment | SI-SNRi mean | SI-SNRi median | DoA acc@5 | DoA MAE |
|---|---:|---:|---:|---:|
| Joint seed42 | 13.039 | 16.354 | 98.04% | 2.647° |
| Joint seed43 | 13.709 | 17.120 | 98.08% | 2.505° |
| Joint seed44 | 12.804 | 16.458 | 97.64% | 3.131° |
| Extraction-only seed42 | 13.221 | 16.539 | — | — |
| Localization-only seed42 | — | — | 97.24% | 3.645° |

Joint 3-seed test:

- SI-SNRi mean: `13.184 ± 0.470 dB`
- SI-SNRi median: `16.644 ± 0.416 dB`
- DoA acc@5: `97.92% ± 0.24%`
- DoA MAE: `2.761° ± 0.328°`

## DoA baseline analysis

Script:

`/home/cxy/work1/luseel_visual/analyze_doa_baselines.py`

Outputs:

- `/home/cxy/work1/luseel_visual/v2_large_50k_30ep/doa_baseline_analysis/doa_baseline_analysis.md`
- `/home/cxy/work1/luseel_visual/v2_large_50k_30ep/doa_baseline_analysis/doa_baseline_analysis.json`

Angle-prior baseline on test:

| baseline | acc@5 | MAE |
|---|---:|---:|
| majority train angle | 5.60% | 90.06° |
| random unique train angle | 4.48% ± 0.30% | 90.01° |
| random empirical train angle | 4.55% ± 0.29% | 90.00° |
| random uniform 1° | 3.01% ± 0.24% | 89.98° |

Interpretation: high DoA accuracy is not due to majority-angle prior.

## Current next step

Resume the five large runs from epoch 30 to epoch 60.

Use real resume from:

`/home/cxy/work1/luseel_visual/v2_large_50k_30ep/*/checkpoints/latest.pt`

New output root:

`/home/cxy/work1/luseel_visual/v2_large_50k_60ep_resume`

The resume launcher should:

- copy previous `history.json`, `history.csv`, `training_summary.json`, and model-only best checkpoints into the new checkpoint dirs;
- run `train.py --resume old/latest.pt --epochs 60`;
- preserve same data split, batch size, LR, workers, seed, and ablation flags;
- after training, infer on the same 5k v2 test set.

