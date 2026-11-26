# Visual LuSeeL — Overleaf 英文工作稿

已将 `../ICASSP2027_中文修订稿.md` 整理为英文 LaTeX，并于2026-09-12补齐相关引用与紧凑排版。用户原模板文件夹、原中文稿、实验代码和训练队列均未修改；本英文稿内的样式依赖已换成当届官方下载版。实验数字保持中文修订稿快照，没有混入新结果，也没有因篇幅删去整段方法或实验。

## 最省事的用法

1. 将旁边的 `ICASSP2027_Overleaf_EN.zip` 下载到本地电脑。
2. 在 Overleaf 项目列表选择 **New Project → Upload Project**，上传 ZIP。建议新建项目，保留旧项目。
3. 主文档设为 `main.tex`，编译器选 **pdfLaTeX**，点击 Recompile。
4. 如使用现有项目，可先解压再上传本包内文件，但请先备份原 `main.tex` / `Bibliography.bib`。

主文档所有章节均在同一个 `main.tex`，不需要逐段复制。正文引用使用 `\cite{...}`，表、公式和图用自动编号。

## 文件

- `main.tex`：英文标题、摘要、引言、方法、实验设置、四组实验及结论。
- `Bibliography.bib`：25篇文献，全部在正文实际引用，不继承模板无关引用。
- `spconf.sty`、`IEEEbib.bst`：从 ICASSP2027 官方 Paper Kit 下载，文件本身未修改。
- `fig/architecture_schematic.tex`：可编辑的 TikZ 结构示意，作为图 1 占位。
- `main.pdf`：本机编译预览；不需要手动把它设为主文档。
- `REFERENCE_AUDIT.md`：书目来源、继承关系与尚需核对项。
- `reference_sources/seanet_crossref.json`：SEANet正式出版元数据原始记录。
- `build.sh`：本地编译指令（`bash build.sh`）。

## 结构图怎么换

把最终图导出为裁边 PDF，命名 `architecture.pdf`，上传到 `fig/`。主文档检测到它后会自动替换 TikZ 示意，不需要改 LaTeX。默认示意没有把干净目标或真实 DoA 画成推理输入；梯度规则仍以方法公式为准。

## 已保留的内容

- 完整五项 loss、权重、门控与 posterior 梯度路径。
- Hard2/Hard3 的角距、SIR、规模、同步裁剪、固定 HRTF 限制。
- 表 1 的 Joint no-feedback 和两种 Localization-only；不会为了突出最终模型删掉 Joint 更好的定位指标。
- 表 2 的 Face-only、Lip-only、Uniform、Predicted、Wrong 和 self-verification 对照。
- 表 3 的全部外部基线及 Lip-only 公平性说明；AV-SepFormer 保持 **2 seeds**。
- 表 4 的全部定位 MLP 对比；保留架构/容量差异解释。
- Hard3 较小收益、自验证与扰动训练的混杂因素、外部双耳适配等必要边界。

## 投稿前待填/待核对

1. `main.tex` 中作者/机构是明确占位。ICASSP2027为单匿名审稿，请填写真实作者和机构，准备每位作者的ORCID；没有沿用模板作者或基金。
2. 用你认可的最终模型图替换示意。它目前只是一个可编译、数据流清楚的占位版本。
3. AV-SepFormer 第三个种子测试完成后更新表 3 的 n、两个均值和**样本**标准差；本稿尚未声称它已完成。
4. 精确 HRTF 数据库名称和 subject ID、许可、外部基线完整训练参数仍需补齐。少量会议引用没有填未核实的页码，见引用核对文件。
5. 已核对[ICASSP2027 Paper Kit](https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php)：技术内容最多4页，总计最多5页，第5页限参考文献、资助致谢及必要伦理声明；字号不小于9pt。填写作者、替换图、更新结果后须重新检查排版，不能直接当作最终投稿稿。

## 篇幅与后续精简

正文和表格均为 **9pt**；旧版8pt表格已纠正，结构占位图文字也放大了。按作者要求，对章节/小节标题保留适量负 `\vspace`，减少浮动体间距，并用 `\raggedbottom` 避免为了对齐栏底而拉大空白；不靠缩小字号或扩展页边距压页数。

当前编译仍为 **5 页（含参考文献）**，正文、四张表及结论结束于第 4 页，第 5 页仅为剩余参考文献。表一保留跨双栏，表二/三/四改成单栏。所有表题为一行短标题，实验协议解释在正文并有 `Table~\ref{...}` 引用。

表三仍不含 Binaural processing、n 两列，双耳处理与种子数在正文说明。表二新增 **Visual** 列（Face / Lip / F+L），铺满单栏宽度，保留全部八行及数值。48组均值±标准差与本次修改前完全一致。

历史备份 `main_before_compact.tex`、`main_before_25refs.tex` 及旧样式文件仅保留在本地，不进入上传包，以免选错主文档。

先上传通读即可。之后需要缩短时，优先压缩重复的表格说明和 MLP 讨论、调整宽表布局；在你确认之前不删除大段内容。图替换后页数可能变化。

## 本次核验

使用 pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX 完整编译；检查引用、交叉引用、表格数值和PDF布局。25个书目键对应25个实际引用，无缺失或为凑数列入的未引用条目。会议名统一为 Proc. ICASSP / CVPR / Interspeech / ICLR / ASRU / AAAI；编号与标点使用官方下载的BibTeX样式。

按出版商登记信息纠正了SEANet的正式标题、期刊名称、卷号和页码，避免混用预印本标题与正式出版记录。引用核对遵循“每篇对应实际论述”的证据规则；新增相关工作不代表本文已经跑过那些模型。
