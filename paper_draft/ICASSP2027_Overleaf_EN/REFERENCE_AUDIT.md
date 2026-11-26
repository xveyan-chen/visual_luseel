# 引用核对与排版来源

核对日期：2026-09-12。包含 **25 篇文献，全部在正文实际引用**；没有使用 nocite 凑数，没有继承模板的无关引用编号。引文按首次出现顺序编号。会议采用标准缩写；出版年与预印本上传年分开处理。

## 逐篇来源及引用用途

来源使用出版社、会议、作者/作者机构、作者预印本。访问受限时交叉核对作者版本与出版元数据，不声称所有出版社页面均能直接访问。

| BibTeX key | 文献与正文用途 | 核对来源 |
|---|---|---|
| zmolikova2019speakerbeam | SpeakerBeam：参考语音目标条件 | [作者机构及 BibTeX](https://www.fit.vut.cz/research/result/c159990/.en)，2019，13(4):800–814 |
| wang2019voicefilter | VoiceFilter：说话人嵌入条件谱掩码 | [ISCA](https://www.isca-archive.org/interspeech_2019/wang19h_interspeech.html)，2019，2728–2732 |
| xu2020spex | SpEx：参考语音引导的时域提取 | [IEEE](https://ieeexplore.ieee.org/document/9067003/)及[作者仓库](https://github.com/xuchenglin28/speaker_extraction_SpEx)，2020，28:1370–1384 |
| ephrat2018looking | Looking to Listen：可见说话人引导分离 | [作者论文](https://arxiv.org/abs/1804.03619)，ACM TOG 37(4)，2018；未填未重新核实的文章编号/页码 |
| afouras2018conversation | The Conversation：唇部引导增强 | [ISCA](https://www.isca-archive.org/interspeech_2018/afouras18_interspeech.html)及[作者论文](https://www.robots.ox.ac.uk/~vgg/publications/2018/Afouras18/afouras18.pdf)；2018，3244–3248 与原模板条目一致 |
| gao2021visualvoice | VisualVoice：面部/口型互补及实际视觉预训练来源 | [CVPR 正式记录](https://openaccess.thecvf.com/content/CVPR2021/html/Gao_VisualVoice_Audio-Visual_Speech_Separation_With_Cross-Modal_Consistency_CVPR_2021_paper.html)，2021，15495–15505 |
| wu2019tdse | 时域音视频提取 | [作者论文](https://arxiv.org/abs/1904.03760)及[ASRU2019 接收列表](https://cmsworkshops.com/ASRU2019/Papers/AcceptedPapers.asp)；667–673 与原模板条目一致 |
| pan2021muse | MuSE：唇部引导、无需预录参考语音 | [作者论文](https://arxiv.org/abs/2010.07775)，明确 ICASSP2021 接收；6678–6682 与原模板条目一致 |
| pan2022selective | 语音—口型同步预训练 | [作者论文](https://arxiv.org/abs/2106.07150)及[NUS 书目](https://cde.nus.edu.sg/ece/journal-articles-hlt/)，2022，30:1650–1664 |
| pan2022usev | USEV：重叠比例变化、目标缺席 | [作者论文](https://arxiv.org/abs/2109.14831)及[NUS 书目](https://cde.nus.edu.sg/ece/journal-articles-hlt/)，2022，30:3032–3045 |
| lin2023avsepformer | AV-SepFormer：跨模态注意力；实际外部基线 | [作者论文](https://arxiv.org/abs/2306.14170)，作者及 ICASSP2023 接收信息；暂不猜测 DOI/页码 |
| tao2025seanet | SEANet：干扰抑制；实际外部基线 | [作者 v3 PDF](https://arxiv.org/pdf/2404.18501)、[官方代码](https://github.com/TaoRuijie/SEANet)、[出版商登记元数据](https://api.crossref.org/works/10.1109/TASLPRO.2025.3527766)，详见下文 |
| luo2019convtasnet | Conv-TasNet：学习型波形域表示 | [作者论文及出版 DOI](https://arxiv.org/abs/1809.07454)，2019，27(8):1256–1266；不是视觉模型 |
| luo2020dprnn | DPRNN：时域双路径序列建模 | [作者论文](https://arxiv.org/abs/1910.06379)及[会议 PDF](https://dihana.cps.unizar.es/proceedings/ICASSP/2020/pdfs/0000046.pdf)，2020，46–50 |
| subakan2021sepformer | SepFormer：时域 Transformer 分离 | [作者论文](https://arxiv.org/abs/2010.13154)，ICASSP2021，不与 AV-SepFormer 混同；暂不填页码 |
| wang2023tfgridnet | TF-GridNet：复数时频建模 | [作者保存的正式期刊 PDF](https://zqwang7.github.io/publications/TASLP2023_TF-GridNet.pdf)，2023，31:3221–3236；作者含 Byeong-Yeol Kim；不是视觉模型 |
| pegg2024rtfsnet | RTFS-Net：较新的音视频时频分离 | [作者论文](https://arxiv.org/abs/2309.17189)，明确 ICLR2024 接收；不是本文已测试基线 |
| pan2026luseel | 原始 LuSeeL：联合骨架及条件化 MLP-GCC 来源 | [作者论文](https://arxiv.org/abs/2601.19153)，ICASSP2026；原始任务为语言查询 |
| rouard2023htdemucs | HTDemucs：双域骨干与 cross-domain Transformer | [作者论文](https://arxiv.org/abs/2211.08553)及[作者仓库](https://github.com/facebookresearch/demucs)，ICASSP2023；作者按这两处记为 Francisco Massa |
| he2016resnet | ResNet：视觉编码器基础架构 | [原始论文](https://arxiv.org/abs/1512.03385)及[CVPR 记录](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)，2016，770–778；实际权重仍引用 VisualVoice |
| perez2018film | FiLM：特征仿射条件化 | [AAAI 正式记录](https://ojs.aaai.org/index.php/AAAI/article/view/11671)，2018；不借用该文视觉推理结果来证明本任务效果 |
| knapp1976gcc | GCC-PHAT：相关时延估计基础 | [IEEE 原始记录](https://ieeexplore.ieee.org/document/1162830)，1976，24(4):320–327；不用于支持“GCC 自动选目标” |
| leroux2019sdr | 尺度不变投影的损失/评价基础 | [作者论文](https://arxiv.org/abs/1811.02508)及[会议 PDF](https://dihana.cps.unizar.es/proceedings/ICASSP/2019/pdfs/0000626.pdf)，2019，626–630；双耳平均和数值裁剪是本项目协议 |
| chung2018voxceleb2 | VoxCeleb2：原始单说话人素材 | [ISCA 论文](https://www.isca-archive.org/interspeech_2018/chung18b_interspeech.pdf)，2018，1086–1090 |
| loshchilov2019adamw | AdamW：解耦权重衰减 | [作者论文](https://arxiv.org/abs/1711.05101)及[作者实现](https://github.com/loshchil/AdamW-and-SGDW)，ICLR2019，不写为2017会议论文 |

## SEANet 版本纠正

arXiv 网页与仓库 BibTeX 仍含 Reverse，但作者 v3 PDF 首页及 Crossref 的出版商登记信息均为 **Audio-Visual Target Speaker Extraction With Selective Auditory Attention**。本稿使用正式版本：

- IEEE Transactions on Audio, Speech and Language Processing（此2025出版记录不是 IEEE/ACM 名称）。
- 2025，卷33，797–811；DOI 10.1109/TASLPRO.2025.3527766。
- 原始元数据保存在 reference_sources/seanet_crossref.json，可复核题目、六位作者、期刊、年份与页码。

## 引用边界

- 新增相关工作不等于已经跑过的外部基线。实验仍仅为表中系统，不添加虚构结果。
- 明确继承 LuSeeL、HTDemucs、FiLM；新增点聚焦视觉条件与自验证空间反馈。
- MLP 定位基线是视觉适配，不是原论文文本任务的直接复现。
- 自验证同时包含可靠性门控与错配训练；保留二者贡献尚未隔离的说明。
- 部分会议条目未填页码，保留可识别的作者、题目、会议与年份，不猜测补齐。
- 本地 Thesis_v2.pdf 与原始 LuSeeL 不是同一文献，未将两者混引。
- HRTF 数据库名称、subject ID、素材许可仍需从生成器配置/清单确认，不能随意引用某个 HRTF 库顶替。

## ICASSP2027 排版核对

来源：[官方 Paper Kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)，2026-09-12 核对。

- 总计最多5页，技术内容最多4页；第5页限参考文献、资助致谢及必要的伦理合规说明。
- 字号不得小于9pt（含图注）。本稿表格从旧版8pt改回9pt，结构占位图文字也已放大。
- 单匿名审稿：应填写作者/机构；每位作者需要 ORCID。当前作者占位不可直接投稿。
- 摘要建议100–150词；本版保留主要数字与结论边界后进行了精简。
- 已采用[当届 spconf.sty](https://cmsworkshops.com/ICASSP2027/papers/PaperFormat/spconf.sty)及[当届 IEEEbib.bst](https://cmsworkshops.com/ICASSP2027/papers/PaperFormat/IEEEbib.bst)，没有自行改写这两个下载文件。
- 官方 spconf 与旧模板的主要区别是 ninept 基线倍率；旧 IEEEbib 实际为另一版 IEEEtran 样式。旧文件有本地备份，不进入上传包。
- 会议缩写放在 BibTeX booktitle，不缩写论文标题；编号与标点由官方样式生成。

官方样式 SHA256：

- spconf.sty：dc5d632639040cb183f2ab62780f314845aa021be73048c8a9ec9c2072d64a86
- IEEEbib.bst：7e6ca0c8b72158d504a12bb091f817c07032a021ba41ca783cca4c2dd80d570b

成功编译不等于可直接投稿。作者信息、最终结构图、准确 HRTF 来源/许可、外部基线优化细节、AV-SepFormer 第三个种子的完成情况仍需最终确认。本次不修改实验数据或训练任务。
