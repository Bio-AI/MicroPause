# 模型解释与转录区域分析

本目录只保存正式分析代码。默认项目根目录为`/data/szhao_data/03_xijun`；如在其他位置复现，可设置环境变量`PAUSING_PROJECT_ROOT`。脚本不再读取旧项目`03_Bacterial`。

## 1. 特征重要性（`feature_importance`）

| 脚本 | 直接输入 | 作用 | 主要输出 |
|---|---|---|---|
| `ecoli_group_permutation.py` | E. coli冻结1,827维矩阵、row metadata、RF模型 | 固定RF后逐组打乱特征，测量Test AUROC/AUPRC下降 | `05_results/02_models/ecoli/rf/permutation_importance_group_seed42` |
| `bsubtilis_group_permutation.py` | B. subtilis冻结矩阵、row metadata、RF模型 | 同上，B. subtilis | `05_results/02_models/bsubtilis/rf/permutation_importance_group_seed42_v1` |
| `ecoli_group_ablation.py` | E. coli冻结矩阵、strict500 ID、完整RF预测 | 删除一组特征后重新训练RF，检验其不可替代性 | `05_results/02_models/ecoli/rf/group_leave_one_out_ablation_seed42_v1` |
| `bsubtilis_group_ablation.py` | B. subtilis冻结矩阵、完整RF模型与指标 | 同上，B. subtilis | `05_results/02_models/bsubtilis/rf/group_leave_one_out_ablation_seed42_v1` |
| `ecoli_individual_permutation.py` | E. coli冻结矩阵、RF模型 | 先在Validation筛选单特征，再在Test确认前10个特征 | `05_results/02_models/ecoli/rf/individual_permutation_valscreen_testconfirm_v1` |
| `bsubtilis_individual_permutation.py` | B. subtilis冻结矩阵、RF模型 | 同上，B. subtilis | `05_results/02_models/bsubtilis/rf/individual_permutation_valscreen_testconfirm_v1` |

`permutation`回答“已训练模型是否依赖该信息”；`ablation`回答“删掉该信息后其余特征能否补偿”。两者不要求排序相同。

## 2. DNA shape与k-mer重叠（`shape_kmer`）

| 脚本 | 直接输入 | 作用 | 主要输出 |
|---|---|---|---|
| `ecoli_shape_kmer_overlap.py` | E. coli冻结矩阵及feature names | 用3/4/5-mer回归预测225个shape特征，计算每个shape的R² | `05_results/05_supplementary/ecoli/validity_controls/shape_kmer_information_overlap` |
| `bsubtilis_shape_kmer_overlap.py` | B. subtilis冻结矩阵及feature names | 同上，B. subtilis | `05_results/05_supplementary/bsubtilis/validity_controls/shape_kmer_information_overlap` |

该分析检验信息重叠，不证明DNA shape具有独立因果机制。

## 3. CNN归因与可复现模式（`cnn_patterns`）

| 脚本 | 直接输入 | 作用 | 主要输出 |
|---|---|---|---|
| `cnn_model_definition.py` | 无（被其他脚本导入） | 保存与锁定CNN checkpoint匹配的`SimpleCNN201`结构；文件哈希由DeepSHAP脚本核对 | 供`bsubtilis_deepshap.py`导入 |
| `ecoli_deepshap.py` | E. coli seed42 CNN、冻结201 bp数据与预测 | 计算Validation/Test正样本DeepSHAP及位置汇总 | E. coli `cnn/seed42/deepshap_formal_val_test_v1` |
| `bsubtilis_deepshap.py` | B. subtilis seed42 CNN、冻结201 bp数据与预测 | 同上，B. subtilis | B. subtilis `cnn/seed42/deepshap_formal_val_test_v1` |
| `ecoli_prepare_tfmodisco.py` | E. coli DeepSHAP数组与背景选择 | 生成Validation发现集和Test确认集的TF-MoDISco输入 | E. coli DeepSHAP目录下`tfmodisco_inputs_hypothetical_v1` |
| `bsubtilis_prepare_tfmodisco.py` | B. subtilis DeepSHAP数组与背景选择 | 同上，B. subtilis | B. subtilis DeepSHAP目录下`tfmodisco_inputs_hypothetical_v1` |
| `ecoli_tfmodisco_validation.py` | E. coli Validation TF-MoDISco H5、index和作业日志 | 核对pattern、seqlet坐标和计数一致性 | Validation QC表与完成标记 |
| `bsubtilis_tfmodisco_validation.py` | B. subtilis Validation one-hot与hypothetical contribution | 只在Validation发现pattern | `tfmodisco_validation_discovery_v1` |
| `ecoli_tfmodisco_test.py` | E. coli Test one-hot、hypothetical contribution及Validation冻结参数 | 在独立Test中确认pattern，并核对输入哈希、pattern数和seqlet数 | `tfmodisco_test_confirmation_v1` |
| `bsubtilis_tfmodisco_test.py` | B. subtilis Test输入及已冻结Validation参数 | 在独立Test中确认pattern | `tfmodisco_test_confirmation_v1` |
| `ecoli_compare_tfmodisco.py` | E. coli Validation/Test TF-MoDISco H5 | 比较pattern的一对一匹配、位置与贡献曲线 | `tfmodisco_validation_test_comparison_v1` |
| `bsubtilis_compare_tfmodisco.py` | B. subtilis Validation/Test TF-MoDISco H5 | 同上，B. subtilis | `tfmodisco_validation_test_comparison_v1` |

## 4. 已知motif数据库与HCR验证（`motif_database`）

| 脚本 | 直接输入 | 作用 | 主要输出 |
|---|---|---|---|
| `ecoli_prepare_tomtom.py` | E. coli确认pattern与RegulonDB motif | 生成Tomtom查询和数据库输入 | E. coli Tomtom输入与manifest |
| `bsubtilis_prepare_tomtom.py` | B. subtilis确认pattern、CollecTF与RegPrecise | 生成Tomtom查询和数据库输入 | B. subtilis Tomtom输入与manifest |
| `ecoli_summarize_tomtom.py` | E. coli Tomtom结果 | 汇总q值及显著匹配 | E. coli Tomtom汇总表 |
| `bsubtilis_summarize_tomtom.py` | B. subtilis Tomtom结果 | 汇总q值及显著匹配 | B. subtilis Tomtom汇总表 |
| `run_tomtom.py` | 两物种确认pattern、冻结的本地motif数据库及参考基因组 | 导出查询、调用Tomtom并运行物种对应汇总程序；不联网下载数据库 | E. coli `tomtom_regulondb_v3`或B. subtilis `tomtom_known_tf_motifs_v1` |
| `validate_motif_reproducibility.py` | 冻结输入、TF-MoDISco H5、motif数据库和完成标记 | 只读核对哈希、数组维度、软件版本和关键QC | `07_audit/motif_reproducibility_preflight.tsv`及PASS标记 |
| `hcr_motif_enrichment.py` | 两物种冻结201 bp、DeepSHAP位置曲线、4个已知TF motif库 | 从Validation定义HCR和发现motif，在独立Test检验富集，并做50-kb block bootstrap与Tomtom | `05_results/03_interpretation/hcr_motif_enrichment/hcr_motif_enrichment_validation_test_v1` |

TF-MoDISco/HCR输出只能称为pause相关局部模式；Tomtom无显著匹配只能表述为“未发现q≤0.05的已知TF motif匹配”。

## 5. 转录单元区域（`transcript_regions`）

| 脚本 | 直接输入 | 作用 | 主要输出 |
|---|---|---|---|
| `mask_transcript_regions.py` | 冻结候选转录区域、两物种positive summit | 按固定优先级构建互斥六区域mask并统计pause分配数；不计算rate或显著性 | `05_results/03_interpretation/transcript_regions/primary_mask_*` |
| `build_transcript_regions.py` | 上述候选区域、参考GFF、positive summit | 用参考GFF补齐internal CDS后重建正式六区域mask | `05_results/03_interpretation/transcript_regions/primary_gfffill_mask_*` |
| `transcript_region_statistics.py` | 正式六区域mask、两物种3′端counts、positive summit | 计算每1,000 covered positions的pause occurrence；以internal CDS为参照，做1,000次50-kb block bootstrap、RR/95% CI及BH校正 | `05_results/03_interpretation/transcript_regions/primary_gfffill_mask_occurrence_statistics_v1` |

正式执行顺序为：`build_transcript_regions.py` → `transcript_region_statistics.py`。`mask_transcript_regions.py`保留为未补齐internal CDS时的边界审计，不作为Figure 6最终统计入口。

## 6. 唯一执行入口与依赖表

- 唯一提交文件：`run_interpretation.sbatch`。
- 步骤、直接输入、依赖、环境和正式输出：`interpretation_steps.tsv`。
- 只读预检：`validate_interpretation_workflow.py`。

先运行预检：

```bash
cd /data/szhao_data/03_xijun/03_workflow/05_interpretation
sbatch --export=ALL,STEP=preflight run_interpretation.sbatch
```

单特征Validation筛选必须使用16个array task，例如：

```bash
sbatch --array=0-15 --export=ALL,STEP=individual_screen_ecoli run_interpretation.sbatch
```

其余步骤用`--export=ALL,STEP=<step_id>`提交；有上游依赖时按`interpretation_steps.tsv`使用`--dependency=afterok:<job_id>`。入口默认拒绝已有正式输出，避免误覆盖。

E. coli独立Test TF-MoDISco以及两物种Tomtom均已纳入统一入口。预检会锁定E. coli Test输入、正式H5、两物种motif数据库、软件版本与完成标记。统一入口仍默认拒绝覆盖已有正式输出；因此日常复现审计运行`preflight`即可，不需要为了验证代码而重算或覆盖冻结结果。
