# 修订说明与投稿前核对

原稿：`9月4日 论文初稿.md`（保留）。

修订正文：`ICASSP2027_中文修订稿.md`。

本次只修改论文文件，未改变训练、推理代码、运行队列或实验结果。正文以当前已完成的 Hard2/Hard3 正式实验为依据，不将历史 v2 微调、GT oracle 或 BRIR 实验纳入本文结论。

## 1. 论证结构

采用“问题 → 方法 → 设置 → 任务交互 → 模块消融 → 基线比较 → 结论”的顺序。引言删去多次重复的“持续形成目标表征/反向指导重建”，保留三个贡献：目标表征与方向反馈的联合框架；自验证空间反馈方案；两类合成竞争场景中的受控实验和收益边界。

原稿贡献点 3 和结论承诺了 Predicted、GT、Wrong 全套对照，但正文没有 GT 数据。因此删除 GT 承诺，不通过临时新增 oracle 数据填补叙事。原稿表 5.3 已列出 Wrong 条件，修订稿保留该证据并明确其定义。

表 1 补入 Joint no-feedback，理由是：

- Localization-only F+GCC → Joint no-feedback，主要检验加入提取监督是否帮助定位。
- Joint no-feedback → 完整模型，检验空间反馈方案的整体额外效果。
- Extraction-only → 完整模型，检验完整系统相对单任务提取的收益，不能将全部差值归因于 Adapter 或自验证头。

表 2 补入 Uniform Adapter，避免将附加参数、混合 IPD/ILD、模板监督带来的全部收益都归因于预测方向。视觉消融采用联合无反馈作为完整视觉参考，因为 Face-only 和 Lip-only 也采用联合损失。

表 3 明确外部单通道基线的双耳适配方法、视觉输入范围及种子数；加入 LuSeeL Lip-only，提供输入范围相同的参考。该比较仍存在主干、损失、双耳处理和训练配置差异，不能单凭它隔离空间反馈的贡献。

表 4 将 Visual/GCC MLP 明确标为本文构建的定位基线，不能称为直接复现了原始文本条件 MLP-GCC 的同一任务结果。也不能将 Visual-GCC MLP → F+GCC 的全部差值解释为提取损失的作用，两者同时改变了表示和架构。

## 2. 与代码对齐的修正

| 内容 | 修订结果 | 证据 |
|---|---|---|
| FiLM 位置 | 三个自注意力层之前；跨域注意力是音频 F/T 两分支间交互 | `models/visual_htdemucs.py` |
| 定位 F 特征 | 全部五层输出（3 self + 2 cross），并非自注意力之前的特征 | `models/visual_htdemucs.py` |
| DoA 估计次数 | 五层特征聚合后一次预测，随后进入 decoder | `models/luseel_binaural.py` |
| Adapter 位置 | Transformer 输出与 decoder 输入之间，不是“后两层 decoder 内” | `models/decoder_spatial_adapter.py` |
| GCC 来源 | 混合双耳音频；时间平均 PHAT 互谱后逆变换得到相关延迟特征 | `models/doa_module.py` |
| 可靠性梯度 | 自验证头输入 `posterior/features` 均 detach；其用于调制的 gate 也 detach | `models/luseel_binaural.py`, `models/decoder_spatial_adapter.py` |
| 方向错配训练 | 概率 0.25；后验移位后同时输入 verifier 和 adapter | `models/luseel_binaural.py`, `configs/config.py` |
| 模板损失 | 原稿漏写；实际为后验模板与干净目标双耳模板的 Smooth L1，正式 Adapter 实验权重 0.2 | `losses.py`, `models/decoder_spatial_adapter.py`, `run_hard2_core_seed.sh` |
| 完整损失权重 | SI-SNR/MRSTFT/DoA/template/verification = 1/1/0.1/0.2/0.2 | 同上及 `configs/config.py` |
| 数据时长 | 原始混合为长片段，加载时裁剪 2.56 s，并非所有存储文件长 2.56 s | `deal_withdata/spatial_mixer_hard.py`, `dataset.py` |
| 数据 SIR | 相对于总干扰，Hard3 不能写成目标相对单个干扰者 | `deal_withdata/spatial_mixer_hard.py:111` |
| warmup | Hard2 为 5000；Hard3 配套 batch16 协议为 2500 | `run_hard2_scratch_120_suite.sh`, `run_hard3_scratch_120_lane.sh` |

代码当前还会在带标签评测中计算可靠性标签和模板辅助量；这些标签用于统计/监督，不决定常规 Predicted 模式的后验、门控或重建结果。无需将 GT 表述为模型部署输入。

## 3. 数值与统计口径

本次直接读取正式 `summary.json`，通过 `summarize_completed_formal_results.py` 中的 `load_run` 与 `aggregate` 做只读重算。仅纳入 `num_samples=5000` 的结果。统一报告每个 seed 的测试集均值，再对 seed 计算均值与样本标准差 `statistics.stdev`（ddof=1）。

此前聊天中我给出的以下标准差误用了总体标准差（ddof=0）；这里明确纠正，均值不变：

| 项目 | 先前值 | 修订值（样本标准差） |
|---|---|---|
| Face-only，3 seeds，SI-SNRi | 4.209 ± 0.244 | 4.209 ± 0.299 |
| Spatial Adapter Wrong，3 seeds，SI-SNRi | 7.189 ± 1.598 | 7.189 ± 1.957 |
| AV-SepFormer，2 seeds，SI-SNRi | 10.772 ± 0.449 | 10.772 ± 0.635 |
| AV-SepFormer，2 seeds，SI-SNR | 15.214 ± 0.449 | 15.214 ± 0.635 |

SEANet 的三种子 SI-SNR 为 15.521 ± 0.140；15.359 是 seed44 单次值。主实验已有汇总行采用样本标准差，其结果无需随上述修正改变。

主要证据来源：

- Hard2 seed42：`hard2_scratch_120_seed42/metrics_*/summary.json`、`hard2_selfverify_120_seed42/metrics_{predicted,wrong}/summary.json`、两个 `hard2_localization_*_120_seed42/metrics_best_doa_loss/summary.json`。
- Hard2 seed43/44：`hard2_3seed/seed{43,44}/metrics_*/summary.json`。
- Hard3：对应的 `hard3_scratch_120_seed42`、`hard3_selfverify_120_seed42`、`hard3_localization_*_120_seed42` 和 `hard3_3seed/seed{43,44}`。
- 视觉消融：`baseline_luseel_{face,lip}_only/hard2_seed{42,43,44}/metrics_best_separation/summary.json`。
- SEANet：`baseline_seanet/hard2_seed{42,43,44}/metrics_best_val_model/summary.json`。
- AV-SepFormer seed42：`baseline_avsepformer/hard2_seed42_lr1p5e4_fp32/metrics_best_val_model_partial/summary.json`；目录虽带 partial，实际包含 5000 条。
- AV-SepFormer seed43：`baseline_avsepformer/hard2_seed43_lr1p5e4_fp32_bs2/metrics_best_val_model/summary.json`。
- 定位 MLP：`baseline_visual_gcc_mlp/hard2_seed{42,43,44}/{visual_only,gcc_only,visual_gcc}/metrics_best_doa_loss_model/summary.json`。

## 4. 审稿时最可能被追问的地方

1. **“双向帮助”是条件性的。** Joint 相对 F+GCC Localization-only 的定位提升最适合说明提取监督的作用；完整模型的提取更好，但定位不如 Joint。修订主表保留这些结果并分别加粗各列最佳值。不能只删除 Joint 行后声称完整模型在两项指标上均最优。
2. **Hard3 反馈增益很小。** 完整模型相对 Extraction-only 为 +0.574 dB，但相对 Joint 仅 +0.097 dB。正文报告两种差值，不用“显著提升”替代统计检验。三个种子的均值和标准差不是 paired bootstrap 置信区间。
3. **空间反馈不等于纯方向收益。** Hard2 Uniform Adapter 已达 21.658 dB，Predicted Adapter 为 21.985 dB。保留此行比仅比较 Joint 和 Adapter 更能回应“是不是多了参数”的问题。
4. **自验证比较同时改变了训练扰动。** 有自验证的模型还接受错配后验训练，无自验证模型未必接受同一扰动。因此当前表支持“整个自验证方案对受控错误更稳健”，不能严格隔离“可靠性头本身”的贡献。若要单独声称门控优于数据增强，后续需增加同样错配训练但无门控的对照；本次没有启动新实验。
5. **Wrong 控制的边界。** 测试 Wrong 使用错配真实方向构造高斯后验，与 Predicted 后验同时存在方向和分布形状差异。宜称为受控错误反馈测试，不宜据此断言已覆盖真实定位错误、后验校准或全部 OOD 情况。训练时错配标签按实现设为负例；“所有移位后验均物理错误”并非严格保证。
6. **固定 HRTF 与视觉场景。** 高 DoA 准确率来自单受试者、离散测量方向、无混响协议，不能推广为真实复杂房间下的精度。裁剪脸/嘴的视觉线索不含原始图像坐标；不要将本任务描述成已知相机几何的视觉定位。
7. **外部比较的公平性。** 表中明确 lips-only、独立声道、不同优化设置。Lip-only LuSeeL 仅使视觉输入范围更接近，仍包含不同架构和定位监督，不能称为完全同配置。外部基线训练超参数需在英文稿的实现细节或补充材料给全。
8. **引用尚不完整。** 原稿未附 [1–16] 的参考文献，无法核验这些文献是否支持对应陈述。修订保留原有占位并添加模型/数据集文献键，没有虚构引用。尤其需要核对原始 LuSeeL/MLP-GCC、VisualVoice、HTDemucs 的归属，说明哪些模块是既有方法、哪些是本文新增。

## 5. 投稿前的必要收尾与篇幅安排

- 补齐 AV-SepFormer seed44 的正式测试后，更新表 3 的 n 和两项均值/标准差；目前只能写 n=2。
- 使用完整参考文献替换占位键；核对原始方法的引用和创新归属。
- 若要使用“统计显著”措辞，先对完整模型与 matched baseline 的同样本结果补配对统计，并明确 bootstrap 的采样单位。本修订不宣称已做显著性检验。
- 英文双栏稿应以实际模板排版控制长度。本次未联网核查 ICASSP 2027 的页数/截稿要求，也未声称修订 Markdown 已满足版面限制。
- 篇幅紧张时，优先保留表 1 的 Joint 行、表 2 的 Uniform/Predicted/Wrong 控制；可以先缩短 MLP 讨论、删除表 4 与表 1 重复的 F+GCC/完整模型两行，将模型实现尺寸移至补充材料。不要靠删除不利结果来缩短正文。

本次将“方法+数据+指标”作为可复现的基础说明，结果段落仅解释直接可见的对照关系。未来 BRIR、多受试者 HRTF 和目标归属图仅保留为简短展望，不作为已验证的贡献。
