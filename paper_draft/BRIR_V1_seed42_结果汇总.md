# BRIR-V1：seed=42 训练与测试结果汇总

依据本次读取的训练日志、training_summary.json、测试 summary.json 和完成标记整理。未重新训练或重新测试。

## 数据与统计口径

- 双说话人：一个目标、一个干扰者；目标人脸和同步唇动作为视觉条件。
- 50,000 / 5,000 / 5,000 条训练、验证、测试样本。
- 16 / 4 / 4 个 HRTF 受试者，划分间不重叠；说话人身份也不重叠。
- 固定 7×6×3 m 房间几何，变化声源位置、HRTF 和吸声参数；请求 T60 为 0.1–0.6 s，不等同实测 RT60。
- 每条 2.6 秒，16 kHz 双耳音频；SIR 为 −3 至 3 dB；不额外加环境噪声。
- 本表仅 seed=42。每组测试均为 5,000 条的普通均值，不使用 trimmed_mean。
- summary.json 的 std 是样本间标准差，不是多 seed 标准差，不写成三种子 mean±std。

## 1. 正常条件测试结果

| 方法 | SI-SNRi (dB) ↑ | SI-SNR (dB) ↑ | Acc@5° (%) ↑ | MAE (°) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Extraction-only | 8.355 | 8.402 | — | — |
| Localization-only GCC-only | — | — | 36.04 | 34.379 |
| Localization-only F+GCC | — | — | **77.84** | **10.761** |
| Joint no-feedback | 8.469 | 8.516 | 68.26 | 15.223 |
| Uniform Adapter | **8.517** | **8.564** | 68.14 | 16.226 |
| Spatial Adapter / Predicted | 8.010 | 8.057 | 67.50 | 15.312 |
| Self-verified / Predicted | 8.494 | 8.541 | 69.64 | 15.014 |

F 指目标相关的定位频谱特征，GCC 指混合音频的 GCC-PHAT 特征。GCC-only 移除了定位头的目标相关 F 输入，不只是少了一组普通频谱特征，也失去了这一路目标条件信息。

Localization-only 未以语音重建为训练目标，其音频输出分数不作为提取结果列入表格。混合音频平均 SI-SNR 为 0.046960 dB，因此 SI-SNR 与 SI-SNRi 相差约 0.047 dB。

## 2. 同 checkpoint 的方向反馈替换测试

| 模型 | Predicted SI-SNRi | GT SI-SNRi | Wrong SI-SNRi | Predicted→Wrong 降幅 |
| --- | ---: | ---: | ---: | ---: |
| Spatial Adapter | 8.010 | 8.118 | 7.239 | 0.772 dB |
| Self-verified | 8.494 | 8.502 | 8.448 | 0.046 dB |

每一行固定同一个 best_separation_model.pt，仅在测试时替换反馈后验。GT 是 oracle 控制，不是正常推理结果；Wrong 是受控错误反馈，不代表自然定位错误分布。这里报告的定位指标仍来自模型自身的预测，因此切换反馈条件不会将定位精度变为 GT 精度。

这支持“自验证与失配训练组合减轻错误反馈损害”，但不单独分离门控和失配训练的贡献，也不证明反馈在正常条件下带来显著净收益。

## 3. 关键差值与可支持结论

- Joint no-feedback 相对 Extraction-only：+0.114 dB SI-SNRi。
- Self-verified 相对 Extraction-only：+0.139 dB。
- Self-verified 相对 Joint no-feedback：+0.025 dB。
- Self-verified 相对普通 Predicted Adapter：+0.484 dB。
- Self-verified 相对 Uniform Adapter：−0.023 dB。
- Localization-only 加入 F 后：Acc@5° 从 36.04% 到 77.84%，增加 41.80 个百分点；MAE 从 34.379° 到 10.761°。
- 当前选择的完整模型 checkpoint 定位弱于 Localization-only F+GCC，不能声称 BRIR-V1 上两个任务均得到最优改善。两类模型分别按验证集提取指标与 DoA loss 选择 checkpoint，任务权衡解释需要考虑这一差异。

总体判断：目标相关特征对定位有明显作用；自验证组合降低了错误反馈敏感性，但方向反馈的正常提取收益有限，尚未超过 uniform 对照。只有一个 seed，不应把 0.025 dB 的差异写成稳定或显著提升。

仅凭这些结果无法确定瓶颈来自 HRTF 变化、混响、训练策略还是其他因素，也不能直接认为是模型忽略反馈。若进一步诊断，应检查真实残差/门控、角度分层和受控数据对照，而不是只依据整体均值下结论。

## 4. 训练完成状态与选模

7 个模型均以 early_stopping 正常结束；11 组测试均有 summary.json 和 inference_completed.txt。

| 训练模型 | 完成 epoch 数 | 本次测试选用 epoch | 选模依据 |
| --- | ---: | ---: | --- |
| Extraction-only | 76 | 46 | 验证 SI-SNRi |
| Localization-only GCC-only | 38 | 8 | 验证 DoA loss |
| Localization-only F+GCC | 70 | 40 | 验证 DoA loss |
| Joint no-feedback | 78 | 48 | 验证 SI-SNRi |
| Uniform Adapter | 75 | 45 | 验证 SI-SNRi |
| Spatial Adapter | 81 | 51 | 验证 SI-SNRi |
| Self-verified | 72 | 54 | 验证 SI-SNRi |

Self-verified 的 training_summary.json 顶层 best_epoch=42 对应 total_loss，不是本次测试使用的最佳分离轮次；best_epochs_by_metric.separation_si_snri=54。不要混用。

三条队列完成标记：lane1 为 2026-09-22 01:20，lane2 为 04:13，lane0 为 11:24（UTC+8）。本次确认的是这一套 BRIR-V1 seed42 实验，不外推到所有项目实验。

## 5. 原始证据

- [实验启动与选模脚本](../run_brir_v1_seed42_lane.sh)
- [完整模型正常测试](../brir_v1_core/seed42/metrics_selfverify_predicted/summary.json)
- [完整模型错误反馈测试](../brir_v1_core/seed42/metrics_selfverify_wrong/summary.json)
- [联合无反馈测试](../brir_v1_core/seed42/metrics_joint_no_feedback/summary.json)
- [Uniform Adapter 测试](../brir_v1_core/seed42/metrics_adapter_uniform/summary.json)
- [普通 Adapter 正常测试](../brir_v1_core/seed42/metrics_adapter_predicted/summary.json)
- [普通 Adapter 错误反馈测试](../brir_v1_core/seed42/metrics_adapter_wrong/summary.json)
- [完整模型训练摘要](../brir_v1_core/seed42/selfverify/checkpoints/training_summary.json)

其余结果均位于 `/home/cxy/work1/luseel_visual_release/checkpoints/brir_v1_seed42/metrics_*/summary.json`；逐样本记录位于各目录的 `results.csv`。
