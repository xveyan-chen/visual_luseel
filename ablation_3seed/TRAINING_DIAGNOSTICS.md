# Training diagnostics

Recovered from legacy logs. Per-epoch train SI-SNR/DoA metrics were not logged,
so the available train/validation gap is based on total loss.

| Experiment | Best epoch | Val−train loss gap | Val deterioration after best | Early stopped |
|---|---:|---:|---:|---:|
| extraction_only | 38.0 | 5.385 | 0.679 | 2/3 |
| joint | 44.7 | 5.935 | 0.407 | 0/3 |
| joint_f_only | 43.7 | 5.286 | 0.511 | 1/3 |
| joint_gcc_only | 47.7 | 6.269 | 0.175 | 0/3 |
| joint_stopgrad | 44.0 | 5.339 | 0.447 | 0/3 |
| localization_only | 25.0 | 0.003 | 0.014 | 3/3 |
