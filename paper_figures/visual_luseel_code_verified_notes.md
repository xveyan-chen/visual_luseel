# 结构图：以 code_verified 版本为准

最终临摹参考：`visual_luseel_code_verified.png`（高清 PNG）和同名 PDF（可无限放大）。这是根据源代码用 TikZ 精确连接后渲染的横向图，不需要你编辑源文件，可以直接照着在 draw.io 还原。

先前 imagegen 生成的 `visual_luseel_detailed_reference_v1.png` 只作视觉风格尝试，包含错误连线，不作为代码依据。生成修订图也出现跨节点误连，因此最终交付改为独立绘制的精确图。论文中仍保留原来的简单示意占位，没有擅自把这张讲解用大图塞入正文。

## 布局

- A：主数据流。双耳混合同时送入时域/频域编码器及 GCC，目标视觉进入六个 FiLM。每条音频路径均为 SA/Cross/SA/Cross/SA。五层 F 输出被收集用于一次 DoA 预测。Adapter 先于 decoder；不是波形后处理。
- B：Adapter 展开。混合逐时频 IPD/ILD 与后验加权方向模板组成 6 通道证据，通过 Conv2D 得到频域残差。另一支 posterior MLP 产生时域 FiLM 参数。频域和时域更新是两个独立输出，不串联。
- C：Self-verification 展开。posterior 和 DoA 头之前的拼接特征 z 分别 detach 后投影、拼接、分类；输出标量 gate。门控用于重建时再次 detach。

绿色带框标签为同名连接端口，不是额外网络模块。例如 A 的 p 与 B、C 的 p 是同一个 posterior；A 的 z→C 从 DoA MLP **之前**取出；g 来自 C，输入 B 的两个更新式。采用端口是为了避免长线穿过其他模块。

## 画图时不要改错

1. 不是左耳进 T、右耳进 F：两条路径都输入左右耳信息。
2. FiLM 在三个 SA 前，两个 cross-attention 只负责两条音频路径之间的信息交互；不能把 V 直接画到 cross-attention 上。
3. GCC 来自混合，不是 clean target，也不是提取波形。
4. p→Adapter 的梯度保留；p/z→Verifier 以及 g→Adapter 截断梯度。不能把全部反馈路径都标成 stopgrad。
5. clean target 和 GT DoA 用于损失及可靠性标签，不是常规预测模式的外部条件。
6. 25% posterior mismatch 是训练扰动；推理不主动扰动方向。不能把“预测后验是完全正确”作为前提。
7. 图中 384 是特征通道数，不是音频时间长度。257 是 Adapter 的 STFT 频率维度，不能套用于 HTDemucs 主频域编码器。
8. 图中省略 encoder–decoder skip connections；方法图需要时可以加回，不要画成这部分不存在。

## 代码证据

- `models/visual_htdemucs.py`：六个 FiLM、五层 F 输出、Transformer 后 callback、双耳 HTDemucs。
- `models/visual_encoder.py`：冻结视觉编码器，训练融合；脸特征沿时间重复并与 lip 特征拼接。
- `models/doa_module.py`：GCC-PHAT、五个投影、F-DoA 聚合、888维输入和六层 DoA MLP。
- `models/decoder_spatial_adapter.py`：角度模板、STFT512/hop160、6→64→384 Conv2D、360→384→768 FiLM、scale0.25。
- `models/doa_reliability.py`：360/888输入各投影256、拼接512、MLP256→1及sigmoid。
- `models/luseel_binaural.py`：callback运行顺序、detach位置、25% posterior mismatch、门控传入Adapter。

时频网格大小随输入长度、STFT及编码器降采样变化，因此图中没有虚构固定的中间时间/频率长度。用于论文正式制图时，可以省略部分实现尺寸，但上述连线与梯度含义应保持。
