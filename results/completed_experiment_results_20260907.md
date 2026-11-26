# Visual LuSeeL 已完成正式实验结果总账

- 生成依据：磁盘中的完整 5,000 条测试集 `summary.json`。
- 每个 seed 单独展示；加粗行是跨现有 seed 的均值 ± 样本标准差。
- `n=1/2` 表示尚未凑齐三个种子，不能作为正式 3-seed 结论。
- `trim` 为去除两端各 5% 极端样本后的截尾均值。
- GT/Wrong 仅改变同一模型推理时使用的方向条件，不应当被描述为独立训练模型。

## v2

| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Extraction-only (120 epoch) | 42 | 33.230 | 34.081 | 33.756 | 26.618 | 31.556 | 28.213 | — | — | — | — |
| **Extraction-only (120 epoch) mean ± std** | **n=1** | **33.230 (n=1)** | **34.081 (n=1)** | **33.756 (n=1)** | **26.618 (n=1)** | **31.556 (n=1)** | **28.213 (n=1)** | **—** | **—** | **—** | **—** |
| Joint (120 epoch) | 42 | 24.724 | 23.556 | 24.479 | 18.112 | 21.205 | 19.331 | 98.420 | 1.927 | 0.000 | 0.006 |
| Joint (120 epoch) | 43 | 33.291 | 34.193 | 33.818 | 26.678 | 31.610 | 28.247 | 98.800 | 1.477 | 0.000 | 0.006 |
| Joint (120 epoch) | 44 | 30.126 | 30.611 | 30.504 | 23.514 | 28.085 | 25.022 | 98.660 | 1.672 | 0.000 | 0.006 |
| **Joint (120 epoch) mean ± std** | **n=3** | **29.380 ± 4.332 (n=3)** | **29.453 ± 5.412 (n=3)** | **29.600 ± 4.735 (n=3)** | **22.768 ± 4.332 (n=3)** | **26.966 ± 5.292 (n=3)** | **24.200 ± 4.515 (n=3)** | **98.627 ± 0.192 (n=3)** | **1.692 ± 0.226 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.006 ± 0.000 (n=3)** |

## hard2

| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Extraction-only | 42 | 24.188 | 23.936 | 24.247 | 19.745 | 23.787 | 21.340 | — | — | — | — |
| Extraction-only | 43 | 23.923 | 23.645 | 23.967 | 19.481 | 23.588 | 21.086 | — | — | — | — |
| Extraction-only | 44 | 25.255 | 25.498 | 25.478 | 20.813 | 25.167 | 22.422 | — | — | — | — |
| **Extraction-only mean ± std** | **n=3** | **24.455 ± 0.705 (n=3)** | **24.360 ± 0.997 (n=3)** | **24.564 ± 0.804 (n=3)** | **20.013 ± 0.705 (n=3)** | **24.181 ± 0.860 (n=3)** | **21.616 ± 0.709 (n=3)** | **—** | **—** | **—** | **—** |
| GT Adapter (oracle inference) | 42 | 25.174 | 24.966 | 25.194 | 20.732 | 24.504 | 22.168 | 97.060 | 1.733 | 1.000 | 0.976 |
| GT Adapter (oracle inference) | 43 | 25.691 | 25.651 | 25.780 | 21.249 | 25.265 | 22.681 | 98.660 | 1.858 | 1.000 | 0.952 |
| GT Adapter (oracle inference) | 44 | 24.799 | 25.072 | 24.989 | 20.357 | 24.564 | 21.905 | 96.540 | 1.614 | 1.000 | 0.838 |
| **GT Adapter (oracle inference) mean ± std** | **n=3** | **25.222 ± 0.448 (n=3)** | **25.230 ± 0.369 (n=3)** | **25.321 ± 0.411 (n=3)** | **20.779 ± 0.448 (n=3)** | **24.778 ± 0.423 (n=3)** | **22.251 ± 0.395 (n=3)** | **97.420 ± 1.105 (n=3)** | **1.735 ± 0.122 (n=3)** | **1.000 ± 0.000 (n=3)** | **0.922 ± 0.073 (n=3)** |
| Joint no-feedback | 42 | 25.156 | 25.311 | 25.375 | 20.714 | 25.062 | 22.339 | 98.820 | 0.715 | 0.000 | 0.048 |
| Joint no-feedback | 43 | 26.868 | 27.450 | 27.275 | 22.426 | 27.104 | 24.096 | 98.420 | 0.898 | 0.000 | 0.022 |
| Joint no-feedback | 44 | 23.308 | 22.570 | 23.116 | 18.865 | 22.552 | 20.306 | 98.840 | 0.853 | 0.000 | 0.129 |
| **Joint no-feedback mean ± std** | **n=3** | **25.111 ± 1.781 (n=3)** | **25.110 ± 2.446 (n=3)** | **25.255 ± 2.082 (n=3)** | **20.668 ± 1.781 (n=3)** | **24.906 ± 2.280 (n=3)** | **22.247 ± 1.897 (n=3)** | **98.693 ± 0.237 (n=3)** | **0.822 ± 0.096 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.066 ± 0.056 (n=3)** |
| Localization-only F+GCC | 42 | -50.758 | -50.794 | -50.730 | -55.200 | -50.232 | -52.897 | 97.460 | 1.451 | 0.000 | 0.096 |
| Localization-only F+GCC | 43 | -52.071 | -52.158 | -52.108 | -56.514 | -51.763 | -54.255 | 97.080 | 1.864 | 0.000 | 0.224 |
| Localization-only F+GCC | 44 | -48.317 | -48.307 | -48.301 | -52.759 | -47.990 | -50.542 | 97.080 | 1.826 | 0.000 | 0.158 |
| **Localization-only F+GCC mean ± std** | **n=3** | **-50.382 ± 1.905 (n=3)** | **-50.419 ± 1.952 (n=3)** | **-50.380 ± 1.928 (n=3)** | **-54.824 ± 1.905 (n=3)** | **-49.995 ± 1.897 (n=3)** | **-52.564 ± 1.878 (n=3)** | **97.207 ± 0.219 (n=3)** | **1.714 ± 0.228 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.159 ± 0.064 (n=3)** |
| Localization-only GCC-only | 42 | -31.971 | -31.073 | -31.705 | -36.414 | -31.031 | -34.156 | 60.760 | 21.777 | 1.000 | 15.638 |
| Localization-only GCC-only | 43 | -34.007 | -33.233 | -33.781 | -38.450 | -33.199 | -36.140 | 60.820 | 21.703 | 1.000 | 15.594 |
| Localization-only GCC-only | 44 | -30.264 | -29.041 | -29.928 | -34.707 | -29.330 | -32.446 | 60.640 | 22.265 | 1.000 | 16.113 |
| **Localization-only GCC-only mean ± std** | **n=3** | **-32.081 ± 1.874 (n=3)** | **-31.116 ± 2.096 (n=3)** | **-31.805 ± 1.928 (n=3)** | **-36.523 ± 1.874 (n=3)** | **-31.187 ± 1.939 (n=3)** | **-34.247 ± 1.849 (n=3)** | **60.740 ± 0.092 (n=3)** | **21.915 ± 0.305 (n=3)** | **1.000 ± 0.000 (n=3)** | **15.782 ± 0.288 (n=3)** |
| Predicted Adapter | 42 | 26.527 | 26.947 | 26.823 | 22.085 | 26.424 | 23.726 | 97.060 | 1.733 | 1.000 | 0.976 |
| Predicted Adapter | 43 | 26.583 | 26.916 | 26.864 | 22.141 | 26.530 | 23.720 | 98.660 | 1.858 | 1.000 | 0.952 |
| Predicted Adapter | 44 | 26.171 | 26.961 | 26.647 | 21.729 | 26.590 | 23.502 | 96.540 | 1.614 | 1.000 | 0.838 |
| **Predicted Adapter mean ± std** | **n=3** | **26.427 ± 0.223 (n=3)** | **26.941 ± 0.023 (n=3)** | **26.778 ± 0.115 (n=3)** | **21.985 ± 0.223 (n=3)** | **26.514 ± 0.084 (n=3)** | **23.649 ± 0.128 (n=3)** | **97.420 ± 1.105 (n=3)** | **1.735 ± 0.122 (n=3)** | **1.000 ± 0.000 (n=3)** | **0.922 ± 0.073 (n=3)** |
| Self-verification / GT | 42 | 26.741 | 27.322 | 27.150 | 22.298 | 26.938 | 24.031 | 98.680 | 1.311 | 1.000 | 0.613 |
| Self-verification / GT | 43 | 26.521 | 26.818 | 26.842 | 22.079 | 26.526 | 23.691 | 98.400 | 1.404 | 1.000 | 0.593 |
| Self-verification / GT | 44 | 26.582 | 27.143 | 26.970 | 22.139 | 26.700 | 23.885 | 98.480 | 1.667 | 1.000 | 0.701 |
| **Self-verification / GT mean ± std** | **n=3** | **26.615 ± 0.113 (n=3)** | **27.094 ± 0.256 (n=3)** | **26.988 ± 0.155 (n=3)** | **22.172 ± 0.113 (n=3)** | **26.721 ± 0.207 (n=3)** | **23.869 ± 0.171 (n=3)** | **98.520 ± 0.144 (n=3)** | **1.461 ± 0.185 (n=3)** | **1.000 ± 0.000 (n=3)** | **0.635 ± 0.057 (n=3)** |
| Self-verification / Predicted | 42 | 26.756 | 27.341 | 27.169 | 22.314 | 26.955 | 24.049 | 98.680 | 1.311 | 1.000 | 0.613 |
| Self-verification / Predicted | 43 | 26.516 | 26.815 | 26.841 | 22.074 | 26.535 | 23.689 | 98.400 | 1.404 | 1.000 | 0.593 |
| Self-verification / Predicted | 44 | 26.589 | 27.153 | 26.989 | 22.147 | 26.712 | 23.900 | 98.480 | 1.667 | 1.000 | 0.701 |
| **Self-verification / Predicted mean ± std** | **n=3** | **26.620 ± 0.123 (n=3)** | **27.103 ± 0.267 (n=3)** | **27.000 ± 0.164 (n=3)** | **22.178 ± 0.123 (n=3)** | **26.734 ± 0.211 (n=3)** | **23.879 ± 0.181 (n=3)** | **98.520 ± 0.144 (n=3)** | **1.461 ± 0.185 (n=3)** | **1.000 ± 0.000 (n=3)** | **0.635 ± 0.057 (n=3)** |
| Self-verification / Wrong | 42 | 26.579 | 27.092 | 26.974 | 22.137 | 26.709 | 23.862 | 98.680 | 1.311 | 1.000 | 0.613 |
| Self-verification / Wrong | 43 | 26.499 | 26.794 | 26.817 | 22.057 | 26.496 | 23.668 | 98.400 | 1.404 | 1.000 | 0.593 |
| Self-verification / Wrong | 44 | 26.472 | 27.001 | 26.853 | 22.029 | 26.563 | 23.770 | 98.480 | 1.667 | 1.000 | 0.701 |
| **Self-verification / Wrong mean ± std** | **n=3** | **26.517 ± 0.056 (n=3)** | **26.962 ± 0.153 (n=3)** | **26.881 ± 0.082 (n=3)** | **22.074 ± 0.056 (n=3)** | **26.589 ± 0.109 (n=3)** | **23.767 ± 0.097 (n=3)** | **98.520 ± 0.144 (n=3)** | **1.461 ± 0.185 (n=3)** | **1.000 ± 0.000 (n=3)** | **0.635 ± 0.057 (n=3)** |
| Uniform Adapter | 42 | 25.873 | 26.113 | 26.160 | 21.431 | 25.994 | 23.143 | 98.700 | 0.813 | 0.000 | 0.031 |
| Uniform Adapter | 43 | 27.157 | 27.667 | 27.564 | 22.715 | 27.347 | 24.360 | 98.600 | 0.858 | 0.000 | 0.004 |
| Uniform Adapter | 44 | 25.271 | 25.823 | 25.700 | 20.829 | 25.532 | 22.546 | 98.760 | 0.738 | 0.000 | 0.083 |
| **Uniform Adapter mean ± std** | **n=3** | **26.101 ± 0.963 (n=3)** | **26.534 ± 0.992 (n=3)** | **26.474 ± 0.971 (n=3)** | **21.658 ± 0.963 (n=3)** | **26.291 ± 0.943 (n=3)** | **23.350 ± 0.925 (n=3)** | **98.687 ± 0.081 (n=3)** | **0.803 ± 0.061 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.039 ± 0.040 (n=3)** |
| Wrong Adapter (control inference) | 42 | 11.597 | 8.975 | 10.638 | 7.154 | 8.958 | 7.832 | 97.060 | 1.733 | 1.000 | 0.976 |
| Wrong Adapter (control inference) | 43 | 13.606 | 11.408 | 12.868 | 9.163 | 11.092 | 9.859 | 98.660 | 1.858 | 1.000 | 0.952 |
| Wrong Adapter (control inference) | 44 | 9.691 | 7.691 | 8.976 | 5.249 | 7.518 | 6.108 | 96.540 | 1.614 | 1.000 | 0.838 |
| **Wrong Adapter (control inference) mean ± std** | **n=3** | **11.631 ± 1.957 (n=3)** | **9.358 ± 1.888 (n=3)** | **10.827 ± 1.953 (n=3)** | **7.189 ± 1.957 (n=3)** | **9.189 ± 1.798 (n=3)** | **7.933 ± 1.877 (n=3)** | **97.420 ± 1.105 (n=3)** | **1.735 ± 0.122 (n=3)** | **1.000 ± 0.000 (n=3)** | **0.922 ± 0.073 (n=3)** |

## hard3

| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Extraction-only | 42 | 15.393 | 14.299 | 14.792 | 13.328 | 14.729 | 14.373 | — | — | — | — |
| Extraction-only | 43 | 15.907 | 14.822 | 15.420 | 13.841 | 15.240 | 14.887 | — | — | — | — |
| Extraction-only | 44 | 14.463 | 13.322 | 13.635 | 12.397 | 13.748 | 13.341 | — | — | — | — |
| **Extraction-only mean ± std** | **n=3** | **15.254 ± 0.732 (n=3)** | **14.147 ± 0.761 (n=3)** | **14.616 ± 0.906 (n=3)** | **13.189 ± 0.732 (n=3)** | **14.572 ± 0.758 (n=3)** | **14.201 ± 0.787 (n=3)** | **—** | **—** | **—** | **—** |
| GT Adapter (oracle inference) | 42 | 15.866 | 14.483 | 14.976 | 13.801 | 14.870 | 14.618 | 97.460 | 2.694 | 1.000 | 0.654 |
| GT Adapter (oracle inference) | 43 | 16.116 | 14.783 | 15.360 | 14.050 | 15.206 | 14.876 | 97.460 | 2.637 | 0.050 | 0.549 |
| GT Adapter (oracle inference) | 44 | 15.938 | 14.610 | 15.154 | 13.872 | 14.987 | 14.753 | 97.480 | 2.527 | 0.950 | 0.556 |
| **GT Adapter (oracle inference) mean ± std** | **n=3** | **15.973 ± 0.129 (n=3)** | **14.625 ± 0.150 (n=3)** | **15.163 ± 0.192 (n=3)** | **13.908 ± 0.129 (n=3)** | **15.021 ± 0.171 (n=3)** | **14.749 ± 0.130 (n=3)** | **97.467 ± 0.012 (n=3)** | **2.619 ± 0.085 (n=3)** | **0.667 ± 0.535 (n=3)** | **0.586 ± 0.059 (n=3)** |
| Joint no-feedback | 42 | 15.757 | 14.680 | 15.225 | 13.691 | 15.105 | 14.766 | 98.140 | 1.922 | 0.000 | 0.187 |
| Joint no-feedback | 43 | 16.003 | 14.858 | 15.514 | 13.937 | 15.315 | 14.965 | 97.880 | 1.719 | 0.000 | 0.075 |
| Joint no-feedback | 44 | 15.435 | 14.299 | 14.759 | 13.370 | 14.629 | 14.375 | 98.160 | 1.700 | 0.000 | 0.168 |
| **Joint no-feedback mean ± std** | **n=3** | **15.732 ± 0.284 (n=3)** | **14.613 ± 0.286 (n=3)** | **15.166 ± 0.381 (n=3)** | **13.666 ± 0.284 (n=3)** | **15.016 ± 0.352 (n=3)** | **14.702 ± 0.300 (n=3)** | **98.060 ± 0.156 (n=3)** | **1.780 ± 0.123 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.143 ± 0.060 (n=3)** |
| Localization-only F+GCC | 42 | -47.477 | -47.498 | -47.483 | -49.543 | -46.628 | -47.271 | 94.680 | 3.993 | 0.000 | 0.267 |
| Localization-only F+GCC | 43 | -40.546 | -40.067 | -40.424 | -42.612 | -39.482 | -40.391 | 95.340 | 3.857 | 0.000 | 0.183 |
| Localization-only F+GCC | 44 | -33.756 | -33.128 | -33.557 | -35.822 | -32.514 | -33.498 | 94.940 | 4.280 | 0.000 | 0.225 |
| **Localization-only F+GCC mean ± std** | **n=3** | **-40.593 ± 6.861 (n=3)** | **-40.231 ± 7.186 (n=3)** | **-40.488 ± 6.963 (n=3)** | **-42.659 ± 6.861 (n=3)** | **-39.541 ± 7.057 (n=3)** | **-40.387 ± 6.887 (n=3)** | **94.987 ± 0.332 (n=3)** | **4.043 ± 0.216 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.225 ± 0.042 (n=3)** |
| Localization-only GCC-only | 42 | -32.080 | -31.327 | -31.795 | -34.145 | -30.504 | -31.856 | 57.420 | 35.931 | 2.000 | 30.508 |
| Localization-only GCC-only | 43 | -34.024 | -33.319 | -33.790 | -36.089 | -32.605 | -33.768 | 57.040 | 35.556 | 2.000 | 30.114 |
| Localization-only GCC-only | 44 | -30.330 | -29.145 | -29.971 | -32.395 | -28.578 | -30.208 | 57.440 | 35.078 | 2.000 | 29.602 |
| **Localization-only GCC-only mean ± std** | **n=3** | **-32.144 ± 1.848 (n=3)** | **-31.264 ± 2.088 (n=3)** | **-31.852 ± 1.910 (n=3)** | **-34.210 ± 1.848 (n=3)** | **-30.562 ± 2.014 (n=3)** | **-31.944 ± 1.781 (n=3)** | **57.300 ± 0.225 (n=3)** | **35.521 ± 0.428 (n=3)** | **2.000 ± 0.000 (n=3)** | **30.075 ± 0.454 (n=3)** |
| Predicted Adapter | 42 | 15.715 | 14.500 | 15.012 | 13.650 | 14.878 | 14.584 | 97.460 | 2.694 | 1.000 | 0.654 |
| Predicted Adapter | 43 | 15.863 | 14.831 | 15.387 | 13.797 | 15.220 | 14.810 | 97.460 | 2.637 | 0.050 | 0.549 |
| Predicted Adapter | 44 | 15.780 | 14.640 | 15.200 | 13.715 | 15.031 | 14.722 | 97.480 | 2.527 | 0.950 | 0.556 |
| **Predicted Adapter mean ± std** | **n=3** | **15.786 ± 0.074 (n=3)** | **14.657 ± 0.166 (n=3)** | **15.200 ± 0.187 (n=3)** | **13.720 ± 0.074 (n=3)** | **15.043 ± 0.171 (n=3)** | **14.706 ± 0.114 (n=3)** | **97.467 ± 0.012 (n=3)** | **2.619 ± 0.085 (n=3)** | **0.667 ± 0.535 (n=3)** | **0.586 ± 0.059 (n=3)** |
| Self-verification / GT | 42 | 15.730 | 14.659 | 15.240 | 13.665 | 15.119 | 14.737 | 97.740 | 2.154 | 0.000 | 0.396 |
| Self-verification / GT | 43 | 15.851 | 14.917 | 15.544 | 13.786 | 15.334 | 14.900 | 97.520 | 2.350 | 0.000 | 0.384 |
| Self-verification / GT | 44 | 15.933 | 14.618 | 15.230 | 13.868 | 15.128 | 14.837 | 98.280 | 1.767 | 0.000 | 0.309 |
| **Self-verification / GT mean ± std** | **n=3** | **15.838 ± 0.102 (n=3)** | **14.731 ± 0.162 (n=3)** | **15.338 ± 0.179 (n=3)** | **13.773 ± 0.102 (n=3)** | **15.193 ± 0.122 (n=3)** | **14.825 ± 0.082 (n=3)** | **97.847 ± 0.391 (n=3)** | **2.091 ± 0.297 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.363 ± 0.047 (n=3)** |
| Self-verification / Predicted | 42 | 15.711 | 14.672 | 15.256 | 13.646 | 15.116 | 14.743 | 97.740 | 2.154 | 0.000 | 0.396 |
| Self-verification / Predicted | 43 | 15.840 | 14.932 | 15.558 | 13.775 | 15.348 | 14.900 | 97.520 | 2.350 | 0.000 | 0.384 |
| Self-verification / Predicted | 44 | 15.932 | 14.618 | 15.247 | 13.867 | 15.133 | 14.847 | 98.280 | 1.767 | 0.000 | 0.309 |
| **Self-verification / Predicted mean ± std** | **n=3** | **15.828 ± 0.111 (n=3)** | **14.741 ± 0.168 (n=3)** | **15.354 ± 0.177 (n=3)** | **13.763 ± 0.111 (n=3)** | **15.199 ± 0.129 (n=3)** | **14.830 ± 0.080 (n=3)** | **97.847 ± 0.391 (n=3)** | **2.091 ± 0.297 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.363 ± 0.047 (n=3)** |
| Self-verification / Wrong | 42 | 15.592 | 14.543 | 15.107 | 13.526 | 15.001 | 14.609 | 97.740 | 2.154 | 0.000 | 0.396 |
| Self-verification / Wrong | 43 | 15.739 | 14.841 | 15.433 | 13.673 | 15.260 | 14.791 | 97.520 | 2.350 | 0.000 | 0.384 |
| Self-verification / Wrong | 44 | 15.791 | 14.504 | 15.092 | 13.725 | 15.020 | 14.701 | 98.280 | 1.767 | 0.000 | 0.309 |
| **Self-verification / Wrong mean ± std** | **n=3** | **15.707 ± 0.103 (n=3)** | **14.629 ± 0.185 (n=3)** | **15.211 ± 0.193 (n=3)** | **13.642 ± 0.103 (n=3)** | **15.094 ± 0.144 (n=3)** | **14.700 ± 0.091 (n=3)** | **97.847 ± 0.391 (n=3)** | **2.091 ± 0.297 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.363 ± 0.047 (n=3)** |
| Uniform Adapter | 42 | 15.448 | 14.438 | 14.967 | 13.382 | 14.855 | 14.447 | 97.660 | 1.997 | 0.000 | 0.076 |
| Uniform Adapter | 43 | 16.293 | 14.974 | 15.670 | 14.227 | 15.420 | 15.219 | 98.360 | 1.573 | 0.000 | 0.107 |
| Uniform Adapter | 44 | 15.547 | 14.554 | 15.129 | 13.481 | 15.011 | 14.615 | 97.900 | 1.933 | 0.000 | 0.114 |
| **Uniform Adapter mean ± std** | **n=3** | **15.762 ± 0.462 (n=3)** | **14.655 ± 0.282 (n=3)** | **15.255 ± 0.368 (n=3)** | **13.697 ± 0.462 (n=3)** | **15.096 ± 0.292 (n=3)** | **14.760 ± 0.406 (n=3)** | **97.973 ± 0.356 (n=3)** | **1.835 ± 0.229 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.099 ± 0.020 (n=3)** |
| Wrong Adapter (control inference) | 42 | 7.773 | 6.042 | 6.340 | 5.708 | 6.711 | 6.162 | 97.460 | 2.694 | 1.000 | 0.654 |
| Wrong Adapter (control inference) | 43 | 8.422 | 7.137 | 7.207 | 6.356 | 7.565 | 6.954 | 97.460 | 2.637 | 0.050 | 0.549 |
| Wrong Adapter (control inference) | 44 | 7.713 | 6.252 | 6.425 | 5.647 | 6.777 | 6.205 | 97.480 | 2.527 | 0.950 | 0.556 |
| **Wrong Adapter (control inference) mean ± std** | **n=3** | **7.969 ± 0.393 (n=3)** | **6.477 ± 0.581 (n=3)** | **6.657 ± 0.478 (n=3)** | **5.904 ± 0.393 (n=3)** | **7.018 ± 0.475 (n=3)** | **6.440 ± 0.445 (n=3)** | **97.467 ± 0.012 (n=3)** | **2.619 ± 0.085 (n=3)** | **0.667 ± 0.535 (n=3)** | **0.586 ± 0.059 (n=3)** |

## hard2 visual ablation

| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Face-only | 42 | 8.905 | 11.784 | 8.386 | 4.463 | 11.620 | 5.616 | 76.080 | 13.671 | 1.000 | 7.474 |
| Face-only | 43 | 8.322 | 12.580 | 8.080 | 3.880 | 12.640 | 5.272 | 76.900 | 12.787 | 0.050 | 6.627 |
| **Face-only mean ± std** | **n=2** | **8.614 ± 0.412 (n=2)** | **12.182 ± 0.563 (n=2)** | **8.233 ± 0.217 (n=2)** | **4.171 ± 0.412 (n=2)** | **12.130 ± 0.721 (n=2)** | **5.444 ± 0.244 (n=2)** | **76.490 ± 0.580 (n=2)** | **13.229 ± 0.625 (n=2)** | **0.525 ± 0.672 (n=2)** | **7.051 ± 0.599 (n=2)** |
| Lip-only | 42 | 20.874 | 19.303 | 20.357 | 16.432 | 19.385 | 17.647 | 98.640 | 0.863 | 0.000 | 0.082 |
| Lip-only | 43 | 20.594 | 19.291 | 20.177 | 16.152 | 19.250 | 17.405 | 98.540 | 0.908 | 0.000 | 0.127 |
| Lip-only | 44 | 20.758 | 19.320 | 20.329 | 16.316 | 19.414 | 17.602 | 98.660 | 0.923 | 0.000 | 0.093 |
| **Lip-only mean ± std** | **n=3** | **20.742 ± 0.141 (n=3)** | **19.305 ± 0.015 (n=3)** | **20.288 ± 0.097 (n=3)** | **16.300 ± 0.141 (n=3)** | **19.350 ± 0.088 (n=3)** | **17.552 ± 0.129 (n=3)** | **98.613 ± 0.064 (n=3)** | **0.898 ± 0.031 (n=3)** | **0.000 ± 0.000 (n=3)** | **0.101 ± 0.024 (n=3)** |

## hard2 localization MLP

| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GCC-only MLP | 42 | — | — | — | — | — | — | 56.740 | 23.812 | 2.000 | 17.768 |
| GCC-only MLP | 43 | — | — | — | — | — | — | 56.600 | 23.696 | 2.000 | 17.663 |
| GCC-only MLP | 44 | — | — | — | — | — | — | 57.560 | 23.522 | 2.000 | 17.530 |
| **GCC-only MLP mean ± std** | **n=3** | **—** | **—** | **—** | **—** | **—** | **—** | **56.967 ± 0.519 (n=3)** | **23.677 ± 0.146 (n=3)** | **2.000 ± 0.000 (n=3)** | **17.654 ± 0.119 (n=3)** |
| Visual-GCC MLP | 42 | — | — | — | — | — | — | 66.400 | 19.180 | 2.000 | 12.893 |
| Visual-GCC MLP | 43 | — | — | — | — | — | — | 64.800 | 20.030 | 2.000 | 13.814 |
| Visual-GCC MLP | 44 | — | — | — | — | — | — | 66.220 | 18.913 | 2.000 | 12.659 |
| **Visual-GCC MLP mean ± std** | **n=3** | **—** | **—** | **—** | **—** | **—** | **—** | **65.807 ± 0.876 (n=3)** | **19.374 ± 0.583 (n=3)** | **2.000 ± 0.000 (n=3)** | **13.122 ± 0.610 (n=3)** |
| Visual-only MLP | 42 | — | — | — | — | — | — | 3.840 | 89.951 | 90.000 | 89.931 |
| Visual-only MLP | 43 | — | — | — | — | — | — | 4.140 | 89.722 | 89.000 | 89.720 |
| Visual-only MLP | 44 | — | — | — | — | — | — | 4.240 | 88.938 | 88.000 | 88.849 |
| **Visual-only MLP mean ± std** | **n=3** | **—** | **—** | **—** | **—** | **—** | **—** | **4.073 ± 0.208 (n=3)** | **89.537 ± 0.531 (n=3)** | **89.000 ± 1.000 (n=3)** | **89.500 ± 0.574 (n=3)** |

## hard2 external baseline

| Experiment | Seed | SI-SNR | SI-SNR med | SI-SNR trim | SI-SNRi | SI-SNRi med | SI-SNRi trim | Acc@5 (%) | MAE (deg) | Median err | Trimmed MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AV-SepFormer | 42 | 14.765 | 12.202 | 13.684 | 10.323 | 12.483 | 11.187 | — | — | — | — |
| **AV-SepFormer mean ± std** | **n=1** | **14.765 (n=1)** | **12.202 (n=1)** | **13.684 (n=1)** | **10.323 (n=1)** | **12.483 (n=1)** | **11.187 (n=1)** | **—** | **—** | **—** | **—** |
| SEANet | 42 | 15.608 | 13.518 | 15.676 | 11.166 | 13.771 | 11.087 | — | — | — | — |
| SEANet | 43 | 15.595 | 13.286 | 15.661 | 11.153 | 13.599 | 11.073 | — | — | — | — |
| SEANet | 44 | 15.359 | 13.434 | 15.441 | 10.917 | 13.733 | 10.853 | — | — | — | — |
| **SEANet mean ± std** | **n=3** | **15.521 ± 0.140 (n=3)** | **13.413 ± 0.117 (n=3)** | **15.593 ± 0.131 (n=3)** | **11.079 ± 0.140 (n=3)** | **13.701 ± 0.091 (n=3)** | **11.004 ± 0.131 (n=3)** | **—** | **—** | **—** | **—** |

## Summary provenance

| Dataset | Experiment | Seed | Summary file |
|---|---|---:|---|
| hard2 | Extraction-only | 42 | `hard2_scratch_120_seed42/metrics_extraction_only/summary.json` |
| hard2 | Extraction-only | 43 | `hard2_3seed/seed43/metrics_extraction_only/summary.json` |
| hard2 | Extraction-only | 44 | `hard2_3seed/seed44/metrics_extraction_only/summary.json` |
| hard2 | GT Adapter (oracle inference) | 42 | `hard2_scratch_120_seed42/metrics_adapter_gt/summary.json` |
| hard2 | GT Adapter (oracle inference) | 43 | `hard2_3seed/seed43/metrics_adapter_gt/summary.json` |
| hard2 | GT Adapter (oracle inference) | 44 | `hard2_3seed/seed44/metrics_adapter_gt/summary.json` |
| hard2 | Joint no-feedback | 42 | `hard2_scratch_120_seed42/metrics_joint_no_feedback/summary.json` |
| hard2 | Joint no-feedback | 43 | `hard2_3seed/seed43/metrics_joint_no_feedback/summary.json` |
| hard2 | Joint no-feedback | 44 | `hard2_3seed/seed44/metrics_joint_no_feedback/summary.json` |
| hard2 | Localization-only F+GCC | 42 | `hard2_localization_only_120_seed42/metrics_best_doa_loss/summary.json` |
| hard2 | Localization-only F+GCC | 43 | `hard2_3seed/seed43/metrics_localization_f_gcc/summary.json` |
| hard2 | Localization-only F+GCC | 44 | `hard2_3seed/seed44/metrics_localization_f_gcc/summary.json` |
| hard2 | Localization-only GCC-only | 42 | `hard2_localization_gcc_only_120_seed42/metrics_best_doa_loss/summary.json` |
| hard2 | Localization-only GCC-only | 43 | `hard2_3seed/seed43/metrics_localization_gcc_only/summary.json` |
| hard2 | Localization-only GCC-only | 44 | `hard2_3seed/seed44/metrics_localization_gcc_only/summary.json` |
| hard2 | Predicted Adapter | 42 | `hard2_scratch_120_seed42/metrics_adapter_predicted/summary.json` |
| hard2 | Predicted Adapter | 43 | `hard2_3seed/seed43/metrics_adapter_predicted/summary.json` |
| hard2 | Predicted Adapter | 44 | `hard2_3seed/seed44/metrics_adapter_predicted/summary.json` |
| hard2 | Self-verification / GT | 42 | `hard2_selfverify_120_seed42/metrics_gt/summary.json` |
| hard2 | Self-verification / GT | 43 | `hard2_3seed/seed43/metrics_selfverify_gt/summary.json` |
| hard2 | Self-verification / GT | 44 | `hard2_3seed/seed44/metrics_selfverify_gt/summary.json` |
| hard2 | Self-verification / Predicted | 42 | `hard2_selfverify_120_seed42/metrics_predicted/summary.json` |
| hard2 | Self-verification / Predicted | 43 | `hard2_3seed/seed43/metrics_selfverify_predicted/summary.json` |
| hard2 | Self-verification / Predicted | 44 | `hard2_3seed/seed44/metrics_selfverify_predicted/summary.json` |
| hard2 | Self-verification / Wrong | 42 | `hard2_selfverify_120_seed42/metrics_wrong/summary.json` |
| hard2 | Self-verification / Wrong | 43 | `hard2_3seed/seed43/metrics_selfverify_wrong/summary.json` |
| hard2 | Self-verification / Wrong | 44 | `hard2_3seed/seed44/metrics_selfverify_wrong/summary.json` |
| hard2 | Uniform Adapter | 42 | `hard2_scratch_120_seed42/metrics_adapter_uniform/summary.json` |
| hard2 | Uniform Adapter | 43 | `hard2_3seed/seed43/metrics_adapter_uniform/summary.json` |
| hard2 | Uniform Adapter | 44 | `hard2_3seed/seed44/metrics_adapter_uniform/summary.json` |
| hard2 | Wrong Adapter (control inference) | 42 | `hard2_scratch_120_seed42/metrics_adapter_wrong/summary.json` |
| hard2 | Wrong Adapter (control inference) | 43 | `hard2_3seed/seed43/metrics_adapter_wrong/summary.json` |
| hard2 | Wrong Adapter (control inference) | 44 | `hard2_3seed/seed44/metrics_adapter_wrong/summary.json` |
| hard2 external baseline | AV-SepFormer | 42 | `baseline_avsepformer/hard2_seed42_lr1p5e4_fp32/metrics_best_val_model_partial/summary.json` |
| hard2 external baseline | SEANet | 42 | `baseline_seanet/hard2_seed42/metrics_best_val_model/summary.json` |
| hard2 external baseline | SEANet | 43 | `baseline_seanet/hard2_seed43/metrics_best_val_model/summary.json` |
| hard2 external baseline | SEANet | 44 | `baseline_seanet/hard2_seed44/metrics_best_val_model/summary.json` |
| hard2 localization MLP | GCC-only MLP | 42 | `baseline_visual_gcc_mlp/hard2_seed42/gcc_only/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | GCC-only MLP | 43 | `baseline_visual_gcc_mlp/hard2_seed43/gcc_only/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | GCC-only MLP | 44 | `baseline_visual_gcc_mlp/hard2_seed44/gcc_only/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | Visual-GCC MLP | 42 | `baseline_visual_gcc_mlp/hard2_seed42/visual_gcc/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | Visual-GCC MLP | 43 | `baseline_visual_gcc_mlp/hard2_seed43/visual_gcc/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | Visual-GCC MLP | 44 | `baseline_visual_gcc_mlp/hard2_seed44/visual_gcc/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | Visual-only MLP | 42 | `baseline_visual_gcc_mlp/hard2_seed42/visual_only/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | Visual-only MLP | 43 | `baseline_visual_gcc_mlp/hard2_seed43/visual_only/metrics_best_doa_loss_model/summary.json` |
| hard2 localization MLP | Visual-only MLP | 44 | `baseline_visual_gcc_mlp/hard2_seed44/visual_only/metrics_best_doa_loss_model/summary.json` |
| hard2 visual ablation | Face-only | 42 | `baseline_luseel_face_only/hard2_seed42/metrics_best_separation/summary.json` |
| hard2 visual ablation | Face-only | 43 | `baseline_luseel_face_only/hard2_seed43/metrics_best_separation/summary.json` |
| hard2 visual ablation | Lip-only | 42 | `baseline_luseel_lip_only/hard2_seed42/metrics_best_separation/summary.json` |
| hard2 visual ablation | Lip-only | 43 | `baseline_luseel_lip_only/hard2_seed43/metrics_best_separation/summary.json` |
| hard2 visual ablation | Lip-only | 44 | `baseline_luseel_lip_only/hard2_seed44/metrics_best_separation/summary.json` |
| hard3 | Extraction-only | 42 | `hard3_scratch_120_seed42/metrics_extraction_only/summary.json` |
| hard3 | Extraction-only | 43 | `hard3_3seed/seed43/metrics_extraction_only/summary.json` |
| hard3 | Extraction-only | 44 | `hard3_3seed/seed44/metrics_extraction_only/summary.json` |
| hard3 | GT Adapter (oracle inference) | 42 | `hard3_scratch_120_seed42/metrics_adapter_gt/summary.json` |
| hard3 | GT Adapter (oracle inference) | 43 | `hard3_3seed/seed43/metrics_adapter_gt/summary.json` |
| hard3 | GT Adapter (oracle inference) | 44 | `hard3_3seed/seed44/metrics_adapter_gt/summary.json` |
| hard3 | Joint no-feedback | 42 | `hard3_scratch_120_seed42/metrics_joint_no_feedback/summary.json` |
| hard3 | Joint no-feedback | 43 | `hard3_3seed/seed43/metrics_joint_no_feedback/summary.json` |
| hard3 | Joint no-feedback | 44 | `hard3_3seed/seed44/metrics_joint_no_feedback/summary.json` |
| hard3 | Localization-only F+GCC | 42 | `hard3_localization_only_120_seed42/metrics_best_doa_loss/summary.json` |
| hard3 | Localization-only F+GCC | 43 | `hard3_3seed/seed43/metrics_localization_f_gcc/summary.json` |
| hard3 | Localization-only F+GCC | 44 | `hard3_3seed/seed44/metrics_localization_f_gcc/summary.json` |
| hard3 | Localization-only GCC-only | 42 | `hard3_localization_gcc_only_120_seed42/metrics_best_doa_loss/summary.json` |
| hard3 | Localization-only GCC-only | 43 | `hard3_3seed/seed43/metrics_localization_gcc_only/summary.json` |
| hard3 | Localization-only GCC-only | 44 | `hard3_3seed/seed44/metrics_localization_gcc_only/summary.json` |
| hard3 | Predicted Adapter | 42 | `hard3_scratch_120_seed42/metrics_adapter_predicted/summary.json` |
| hard3 | Predicted Adapter | 43 | `hard3_3seed/seed43/metrics_adapter_predicted/summary.json` |
| hard3 | Predicted Adapter | 44 | `hard3_3seed/seed44/metrics_adapter_predicted/summary.json` |
| hard3 | Self-verification / GT | 42 | `hard3_selfverify_120_seed42/metrics_gt/summary.json` |
| hard3 | Self-verification / GT | 43 | `hard3_3seed/seed43/metrics_selfverify_gt/summary.json` |
| hard3 | Self-verification / GT | 44 | `hard3_3seed/seed44/metrics_selfverify_gt/summary.json` |
| hard3 | Self-verification / Predicted | 42 | `hard3_selfverify_120_seed42/metrics_predicted/summary.json` |
| hard3 | Self-verification / Predicted | 43 | `hard3_3seed/seed43/metrics_selfverify_predicted/summary.json` |
| hard3 | Self-verification / Predicted | 44 | `hard3_3seed/seed44/metrics_selfverify_predicted/summary.json` |
| hard3 | Self-verification / Wrong | 42 | `hard3_selfverify_120_seed42/metrics_wrong/summary.json` |
| hard3 | Self-verification / Wrong | 43 | `hard3_3seed/seed43/metrics_selfverify_wrong/summary.json` |
| hard3 | Self-verification / Wrong | 44 | `hard3_3seed/seed44/metrics_selfverify_wrong/summary.json` |
| hard3 | Uniform Adapter | 42 | `hard3_scratch_120_seed42/metrics_adapter_uniform/summary.json` |
| hard3 | Uniform Adapter | 43 | `hard3_3seed/seed43/metrics_adapter_uniform/summary.json` |
| hard3 | Uniform Adapter | 44 | `hard3_3seed/seed44/metrics_adapter_uniform/summary.json` |
| hard3 | Wrong Adapter (control inference) | 42 | `hard3_scratch_120_seed42/metrics_adapter_wrong/summary.json` |
| hard3 | Wrong Adapter (control inference) | 43 | `hard3_3seed/seed43/metrics_adapter_wrong/summary.json` |
| hard3 | Wrong Adapter (control inference) | 44 | `hard3_3seed/seed44/metrics_adapter_wrong/summary.json` |
| v2 | Extraction-only (120 epoch) | 42 | `v2_large_50k_120ep_resume/extraction_only_seed42/metrics_best_separation_model/summary.json` |
| v2 | Joint (120 epoch) | 42 | `v2_large_50k_120ep_resume/joint_seed42/metrics_best_total_model/summary.json` |
| v2 | Joint (120 epoch) | 43 | `v2_large_50k_120ep_resume/joint_seed43/metrics_best_total_model/summary.json` |
| v2 | Joint (120 epoch) | 44 | `v2_large_50k_120ep_resume/joint_seed44/metrics_best_total_model/summary.json` |

## Registered but not yet complete

| Dataset | Experiment | Seed |
|---|---|---:|
| hard2 external baseline | AV-SepFormer | 43 |
| hard2 external baseline | AV-SepFormer | 44 |
| hard2 visual ablation | Face-only | 44 |

