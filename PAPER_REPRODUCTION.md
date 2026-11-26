# Paper experiment reproducibility

The checkpoints used by the paper result tables are stored locally under:

```text
checkpoints/paper_experiments/
```

This archive contains the 64 checkpoint files referenced by the experiment
tables, together with available `training_summary.json`, history files,
protocol files, and metric summaries. The BRIR-v1 seed-42 artifacts are under
`checkpoints/brir_v1_seed42/` and `reports/brir_v1_seed42/`.

The release can reproduce inference without the old worktree. Use the model
code in this directory, the bundled Demucs and visual pretrained weights under
`dependencies/`, and the corresponding dataset metadata paths documented in
`deal_withdata/README.md`.

The test-set metrics in `results/` and `paper_draft/` are preserved reports;
they are not recomputed by deleting or recreating the old project directory.
