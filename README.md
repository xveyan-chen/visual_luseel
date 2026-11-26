# Visual LuSeeL

Visual LuSeeL is a target-speaker binaural speech extraction and target-conditioned direction-of-arrival (DoA) localization system.

The model takes a binaural mixture, one target face frame, and synchronized target mouth-region frames. A visual-conditioned HTDemucs backbone extracts target-aware time/frequency features. These features are fused with GCC-PHAT cues for DoA prediction. The final Self-Verified Spatial Adapter feeds reliable directional information back into the decoder while suppressing unreliable feedback.

## Repository layout

- `train.py`, `inference.py`: training and locked-test evaluation
- `models/`: visual encoder, HTDemucs, DoA head, spatial adapter, and reliability head
- `configs/`, `dataset.py`, `losses.py`: configuration, loading, and objectives
- `deal_withdata/`: spatial mixture generation and validation scripts
- `baselines/`, `SEANet/`: external baseline adapters
- `paper_draft/`, `paper_figures/`, `figures/`: paper materials
- `results/`: selected experiment reports
- `checkpoints/`: selected local checkpoints; ignored by Git because model files are large
- `dependencies/`: vendored Demucs source and VisualVoice-derived pretrained weights

## Reproducibility requirements

The release includes the Demucs source under `dependencies/demucs/` and the VisualVoice-derived pretrained weights under `dependencies/pretrained_models/`. The Visual LuSeeL Python environment is still external at `/home/cxy/miniconda3/envs/visualvoice`. Set `DEMUCS_ROOT` only if you want to override the bundled Demucs copy.

Dataset files are intentionally not included. Set the metadata paths in the launch scripts to the local dataset cache before training.

## Metrics

Extraction is evaluated with SI-SNR and SI-SNR improvement (SI-SNRi). Localization is evaluated with target-conditioned DoA Acc@5° and circular mean absolute error (MAE). Checkpoints are selected on validation data; the test split is reserved for final evaluation.
