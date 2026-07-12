# Three-seed ablation results

Values are mean ± sample standard deviation across seeds.

| Experiment | SI-SNRi mean (dB) | DoA acc@5° | DoA mean error | DoA median error |
|---|---:|---:|---:|---:|
| joint | 4.411 ± 0.648 | 26.367 ± 1.909% | 57.821 ± 2.809° | 36.810 ± 5.691° |
| extraction_only | 4.446 ± 1.005 | — | — | — |
| localization_only | — | 22.833 ± 1.589% | 68.752 ± 2.037° | 60.997 ± 6.476° |
| joint_f_only | 4.320 ± 0.089 | 15.333 ± 1.966% | 57.000 ± 1.930° | 41.350 ± 5.143° |
| joint_gcc_only | 5.290 ± 0.375 | 25.033 ± 1.607% | 65.330 ± 1.537° | 56.005 ± 6.535° |
| joint_stopgrad | 4.566 ± 0.765 | 28.933 ± 0.321% | 55.019 ± 5.251° | 32.530 ± 6.446° |

## Paired bootstrap differences (A − B)

### joint_f_only_minus_joint_gcc_only

- doa_accuracy_5deg: -0.0970 [95% CI -0.1187, -0.0753]
- mean_doa_error_deg: -8.3294 [95% CI -11.7675, -5.0607]
- median_doa_error_deg: -14.6550 [95% CI -23.8403, -5.5195]
- si_snri_mean_db: -0.9707 [95% CI -1.4779, -0.4786]
- si_snri_median_db: -0.9028 [95% CI -1.3483, -0.5339]

### joint_minus_joint_stopgrad

- doa_accuracy_5deg: -0.0257 [95% CI -0.0397, -0.0123]
- mean_doa_error_deg: 2.8018 [95% CI 0.6195, 4.9470]
- median_doa_error_deg: 4.2800 [95% CI 0.6950, 9.2451]
- si_snri_mean_db: -0.1551 [95% CI -0.5873, 0.2688]
- si_snri_median_db: 0.3570 [95% CI -0.0648, 0.8010]

### joint_minus_localization_only

- doa_accuracy_5deg: 0.0353 [95% CI 0.0183, 0.0527]
- mean_doa_error_deg: -10.9314 [95% CI -13.7387, -8.1352]
- median_doa_error_deg: -24.1867 [95% CI -31.3167, -16.1433]

### joint_minus_extraction_only

- si_snri_mean_db: -0.0349 [95% CI -0.4680, 0.4059]
- si_snri_median_db: 0.3744 [95% CI -0.1634, 0.7460]
