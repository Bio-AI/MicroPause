# 细菌 RNA polymerase pausing 正式复现工作区

研究对象为 *Escherichia coli* MG1655 与 *Bacillus subtilis* 168。正式主线是：SRA → FASTQ → trim/alignment → RNA链校正3′端counts → paraclu/shared summit → 201 bp matched negative → block50kb + strict500 → RF/LR/CNN → 模型解释 → 双向跨物种 → Figure 1–6。

## 先看三份中文文件

1. `docs/project_guide.md`：项目目标、目录和复现边界；
2. `docs/workflow.tsv`：从输入到代码再到输出的阶段关系；
3. `docs/file_catalog.tsv`：逐文件用途、直接输入、输出、保留与GitHub策略。

## 工作流目录结构 (`workflow/`)

- `00_download`: 原始测序数据 (SRA/FASTQ) 与参考基因组及索引文件的自动下载与构建；
- `01_preprocess_align`: 测序接头修剪 (Cutadapt)、序列比对 (Bowtie2) 以及 RNA 3′ 端计数提取；
- `02_pause_sites`: 样本转录暂停位点识别、一致性事件构建与共有峰值 (Shared Summits) 筛选；
- `03_model_input`: 匹配序列窗口构建 (201 bp)、正负样本集制作与全基因组冻结划分 (Train/Val/Test Split)；
- `04_models`: 经典序列/物理化学特征工程提取，以及逻辑回归、随机森林 (RF) 和卷积神经网络 (CNN) 模型训练；
- `05_interpretation`: 模型可解释性分析 (DeepSHAP、TF-MoDISco、特征消融/置换检验、转录区域特异性统计)；
- `06_cross_species`: 大肠杆菌与枯草芽孢杆菌之间的跨物种泛化能力测试与特征迁移分析；
- `07_figures`: 论文 Figure 1 至 Figure 6 全部主图与附图的自动化绘制与复现脚本；
- `config`: 项目全局路径、环境变量与参数配置。


