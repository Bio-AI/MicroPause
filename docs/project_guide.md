# 细菌 RNA polymerase pausing 项目说明

更新日期：2026-08-15  
正式工作区：`/data/szhao_data/03_xijun`

## 1. 研究目标

比较 *Escherichia coli* MG1655 与 *Bacillus subtilis* 168，依次回答：pause位点是否可靠；局部信息能否预测pausing；模型依赖哪些序列/结构特征；CNN局部模式能否独立复现；信息能否跨物种迁移；pausing是否随转录单元区域改变。

## 2. 唯一正式流程

`03_workflow`按执行顺序编号：

1. `00_download`：SRA/FASTQ与参考下载；
2. `01_preprocess_align`：cutadapt、Bowtie2、BAM及MAPQ>=10 RNA链校正3′端计数；
3. `02_pause_sites`：paraclu、support>=2 consensus event、唯一shared summit；
4. `03_model_input`：201 bp正窗口、1:1 stratified matched negative、block50kb+strict500；
5. `04_models`：1,827维features、RF/LR/CNN；
6. `05_interpretation`：permutation、ablation、shape-kmer、DeepSHAP、TF-MoDISco、Tomtom、HCR和transcript regions；
7. `06_cross_species`：双向RF/LR/CNN及12特征组迁移；
8. `07_figures`：Figure 1–6独立PNG/PDF。

每一阶段的输入、代码、操作、输出和状态见`workflow.tsv`；每个文件的具体作用见`file_catalog.tsv`。

## 3. 数据层与结果层为何不和代码目录一一同名

代码目录按“计算步骤”组织，数据目录按“文件生命周期”组织，因此不是机械的一对一。一个阶段可能同时读取参考、原始数据和上一阶段结果，也可能产生中间数据与正式结果两类输出。

- `04_data/00_sra`：NCBI归档；
- `04_data/01_fastq`：未剪切reads；
- `04_data/02_trimmed_fastq`：处理后reads；
- `04_data/03_bam`：正式比对及BAI；
- `04_data/04_pause_sites`：3′端counts等pause-site中间输入；
- `04_data/frozen_inputs`：冻结201 bp、matched negative、split和features输入。

`05_results`不只保存图片，因为Figure不能替代统计证据：

- `01_pause_sites`：shared summit形成证据；
- `02_models`：模型、预测、指标和物种内解释；
- `03_interpretation`：独立序列验证等结果；
- `04_cross_species`：双向迁移与控制；
- `05_supplementary`：支持性QC；
- `06_figure_source_data`：最终小图及其source TSV。

## 4. 当前复现状态

- 9个正式样本的SRA、raw FASTQ、trimmed FASTQ、BAM和BAI已从旧证据库复制并逐文件校验；旧源文件仍保留。
- 下载、参考、trim/alignment、3′端counts、pause-site、201 bp、模型、跨物种和绘图入口均已纳入连续编号工作流。
- Figure 3/4/6所依赖的正式解释算法已迁入；19个旧路径脚本已改为从`PAUSING_PROJECT_ROOT`（默认`/data/szhao_data/03_xijun`）读取，旧项目硬编码已清零。另保存与锁定checkpoint匹配的`cnn_model_definition.py`，因此解释阶段不再需要导入`03_Bacterial`中的训练脚本。
- 特征重要性、shape-kmer、DeepSHAP、TF-MoDISco、Tomtom/HCR和转录区域脚本的逐项输入、作用与输出见`03_workflow/05_interpretation/README.md`。本次路径规范化不改变模型、统计方法、随机种子或既有正式结果。
- Figure 1–6当前正式图源和PNG/PDF继续保存在`05_results/06_figure_source_data`。

## 5. GitHub边界

上传：README、00_docs、样本表、正式Python/Slurm/config、环境说明、小型metrics/QC/manifest/source TSV和PNG/PDF。  
不上传：SRA、FASTQ、BAM/BAI、Bowtie2索引、大型冻结TSV、特征矩阵、模型权重、逐窗口预测、bootstrap/DeepSHAP大数组、任何密码或密钥。

修改正式脚本、路径、结果或Figure构成时，同步更新`workflow.tsv`和`file_catalog.tsv`。
