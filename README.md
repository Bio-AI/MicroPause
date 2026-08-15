# 细菌 RNA polymerase pausing 正式复现工作区

研究对象为 *Escherichia coli* MG1655 与 *Bacillus subtilis* 168。正式主线是：SRA → FASTQ → trim/alignment → RNA链校正3′端counts → paraclu/shared summit → 201 bp matched negative → block50kb + strict500 → RF/LR/CNN → 模型解释 → 双向跨物种 → Figure 1–6。

## 先看三份中文文件

1. `00_docs/project_guide.md`：项目目标、目录和复现边界；
2. `00_docs/workflow.tsv`：从输入到代码再到输出的阶段关系；
3. `00_docs/file_catalog.tsv`：逐文件用途、直接输入、输出、保留与GitHub策略。

## 顶层目录

- `01_metadata`：9个正式样本的统一样本表；
- `02_reference`：两物种FASTA、注释、FAI和Bowtie2索引；
- `03_workflow`：唯一正式代码，连续编号00–07；
- `04_data`：SRA、FASTQ、trimmed FASTQ、BAM和冻结201 bp输入；
- `05_results`：pause sites、模型、解释、跨物种和Figure 1–6；
- `06_environment`：环境和依赖说明；
- `07_audit`：迁移、校验和执行证据。

`/data/szhao_data/03_Bacterial`仍是只读旧证据库，本项目迁移不修改它。大型原始数据、BAM、模型和数组不上传GitHub。
