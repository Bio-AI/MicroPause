# 计算环境说明

更新日期：2026-08-12。  
本文件记录服务器中已经存在的 Conda 环境；仅描述用途与已读取的包元数据，不安装、升级或删除软件。

初始化 Conda：

```bash
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
```

| 环境 | 已核对版本 | 本项目用途 | 正式运行前仍需核对 |
|---|---|---|---|
| `ai` | Python 3.11.6；PyTorch 2.5.1 CPU；scikit-learn 1.9.0 | RF、LR、CNN、DeepSHAP、跨物种模型与 bootstrap 汇总 | 实际 import、CPU/GPU 可用性、脚本所需包。 |
| `ruiyan` | Python 3.9.23；paraclu 10 | RNA 3′ end counts、paraclu、shared summit、模型输入构建 | BAM/FAI 输入可读性和 paraclu 命令。 |
| `struct` | Python 3.10.20；ViennaRNA 2.7.2 | DNA shape、RNA 结构、G4、MFE 等 handcrafted features | RNAfold、特征工具和所需数据库/资源。 |
| `rna` | Python 3.6.10；samtools 1.9 | RNA-seq 相关辅助工具 | Bowtie2、samtools 及脚本实际调用的版本。 |
| `meme` | Python 3.14.6；MEME 5.5.9 | TF-MoDISco 相关 motif 工作与 Tomtom | meme、streme、tomtom 命令及数据库路径。 |

## 环境选择规则

- 模型、CNN、DeepSHAP、跨物种：`conda activate ai`
- pause-site、paraclu 与 201 bp 输入：`conda activate ruiyan`
- DNA shape / RNA structure / G4 / MFE：`conda activate struct`
- RNA-seq 辅助任务：`conda activate rna`
- motif 数据库匹配和 Tomtom：`conda activate meme`

环境名称不能替代实际检查。每次首次提交某一类任务前，须在对应环境中只读核对关键 import 或命令版本；核对结果写入 `07_audit/` 或该任务的 manifest。

此前逐环境激活版本检查在登录节点超时，因此本文件不把 RNAfold、Bowtie2、Tomtom 等可执行文件写成“已运行验证”；表中的版本来自环境 `conda-meta` 包元数据。
