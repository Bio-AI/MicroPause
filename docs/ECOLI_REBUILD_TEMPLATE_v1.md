# E. coli 正式主线 逐项重建模板清单 (v1)

本文件用途:B. subtilis 侧从 BAM 之后重建时,逐条对齐的唯一依据。
凡本文件未列出的参数,一律视为"尚未冻结",需先在 E. coli 侧确认后再补入本文件。

生成日期:2026-07-28
适用数据集:ecoli_shared_summit_posneg201_strict500_frozen
项目根目录:/data/szhao_data/03_Bacterial

---

## 步骤 0. 输入 BAM(不重建,直接继承)

| 项 | E. coli 取值 | B. subtilis 对应 |
|---|---|---|
| 参考基因组 | NC_000913.3 (MG1655) | NC_000964.3 |
| 正式样本 | SRR1232430, SRR1603659, SRR24324338, SRR24324339, SRR24324340 (5 个) | 4 个正式样本 |
| BAM 状态 | trimmed → bowtie2 → sorted | 同 |

注:`results/qc_pcr_duplicate_diagnostic_v1/bam/*.markdup.bam` 仅用于 duplicate 诊断,
**不是**正式流程的输入。正式流程输入为 `<SAMPLE>/<SAMPLE>.trimmed.sorted.bam`。

---

## 步骤 1. 3' end 提取

脚本:`scripts/extract_3end_paraclu_input_ecoli.py`
包装:`scripts/run_extract_3end_paraclu_input_ecoli.sh`

| 参数 | 取值 |
|---|---|
| samtools 过滤 | `-F 2308`(排除 unmapped 0x4 / secondary 0x100 / supplementary 0x800) |
| MAPQ | `-q 10` |
| **PCR duplicate 处理** | **不去重。`-F 2308` 不含 0x400,duplicate reads 全部保留。理由见附录 A** |
| 链向校正 | BAM + strand read (flag 无 16) → RNA − strand,取 read start(BAM 5' 端) |
| | BAM − strand read (flag 有 16) → RNA + strand,取 read end(BAM 5' 端) |

**B. subtilis 必须完全照搬,包括不去重这一条**,即使其 duplicate rate 与 E. coli 不同。

---

## 步骤 2. paraclu 聚类

脚本:`scripts/run_paraclu_cut_ecoli.sh` + `scripts/paraclu_cut_manual.py`

| 参数 | 取值 |
|---|---|
| `MIN_VALUE`(paraclu 最小 cluster 值) | 30 |
| `MAX_LEN`(-l,最大 cluster 长度) | 200 |
| `MIN_DENSITY`(-d,最小密度倍数) | 2 |

E. coli 实测产出(`results/consensus_summit10_l200/summary/summit10_l200_per_sample_summary.tsv`):

| 样本 | l200 clusters | summit10 records | missing_summit |
|---|---|---|---|
| SRR1232430 | 33,127 | 33,127 | 0 |
| SRR1603659 | 12,267 | 12,267 | 0 |
| SRR24324338 | 34,245 | 34,245 | 0 |
| SRR24324339 | 27,854 | 27,854 | 0 |
| SRR24324340 | 46,856 | 46,856 | 0 |

QC 判据:`missing_summit` 必须为 0。

---

## 步骤 3. 多样本 consensus

产出:`results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.events.merged.bed`

| 参数 | 取值 |
|---|---|
| 合并距离 d | 2 |
| 最低样本支持数 | support ≥ 2 |

E. coli 实测 support 分布
(`summary/ecoli_summit10_l200_d2_multiinter_support_summary.tsv`):

| strand | support=1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| + | 29,377 | 14,283 | 9,666 | 4,457 | 1,072 |
| − | 33,856 | 17,288 | 11,607 | 5,087 | 1,217 |

**B. subtilis 注意**:E. coli 是 5 个样本,B. subtilis 是 4 个。support ≥ 2 这一阈值
保持不变(即"至少两个独立样本支持"),不要按样本数比例缩放。

---

## 步骤 4. 201 bp shared-summit 窗口 + stratified matched negative

脚本:`scripts/codex_build_ecoli_shared_summit_201_stratified_all_negative_v1.py`
产出:`results/model_input/shared_summit_201bp_stratified_all_negative_v1/`

| 参数 | 取值 |
|---|---|
| `WINDOW_BP` | 201 |
| `HALF` | 100(−100 / summit / +100) |
| `SEED` | 42 |
| `GRID_STEP` | 5 |
| 负例匹配 bin 宽(log1p 背景信号) | `BG_BIN_WIDTH` = 0.25 |
| 最大背景 bin 搜索半径 | `MAX_BG_RADIUS` = 48 |
| 匹配权重 | `BG_WEIGHT`=3.0, `REL_WEIGHT`=1.0, `GC_WEIGHT`=1.0, `DIST_WEIGHT`=0.5 |
| 序列过滤 | 长度必须 = 201 且不含 N |
| 链向存储约定 | 存储序列为转录方向 5'→3' 的 **non-template / coding 链**;负链窗口在构建时已反向互补 |

E. coli 实测:70,240 行(正 35,120 / 负 35,120)。

**坐标约定(务必照搬)**:`summit_relative_0` = 最后掺入的核苷酸 = RNAP −1 位;
`summit +1` = RNAP +1 位;**不存在 RNAP 0 位**。

---

## 步骤 5. genomic block split(seed 42)

脚本:`scripts/codex_make_ecoli_allsite_block50kb_split_seed42.py`

| 参数 | 取值 |
|---|---|
| `BLOCK_SIZE` | 50,000 bp |
| block 总数(E. coli, 4,641,652 bp) | 93 |
| `SPLIT_SEED` | 42 |
| `RATIOS` | train 0.70 / val 0.15 / test 0.15 |
| `N_ATTEMPTS` | 80,000 |
| 平衡目标 | 每桶内 label / genomic_context / GC bin / log1p 背景信号 bin 的分布尽量匹配整体比例 |
| `CONTEXTS` | gene_body, antisense_gene_body, intergenic_unannotated |

**重要性质**:block 到 split 的指派是随机穿插的(block 0-4 train, 5 val, 6-8 train,
9 val, ..., 17 test, 20 test, 21 val ...),**不是**连续三段基因组。
这意味着整条染色体上存在大量 train/val/test 相邻边界 → 必须做步骤 6。

E. coli 实测 block 数:train 66 / val 13 / test 14。

---

## 步骤 6. strict500 邻近过滤 + 冻结

产出:`results/model_input/shared_summit_201bp_stratified_all_negative_v1/splits/block50kb_seed42_strict500_frozen/`

| 参数 | 取值 |
|---|---|
| `strict_distance_bp` | 500 |
| 规则 | 任一窗口若与**不同 split** 的窗口中心距离 < 500 bp,整体剔除 |

E. coli 实测(`freeze_manifest.json`):

- 源 70,240 行 → 保留 **69,726** 行(剔除 514)
- train 49,065 / val 10,196 / test 10,465
- **过滤后跨 split 最小中心距离 = 592 bp**(> 500 阈值,过滤生效)
- 最近的一对:train 249,709 ↔ val 250,301
- 全部冻结文件记录 SHA256

**QC 判据(B. subtilis 必须复现)**:过滤后 `cross_split_min_center_distance_bp` 必须 > 500。

---

## 步骤 7. 特征矩阵

产出:`results/model_input/.../features/full_feature_rf_v2_dnashape/`
(`*.npz` + `feature_names.tsv` + `row_metadata.tsv`)

10 个特征组:

| 组名 | 特征数 |
|---|---|
| DNA_shape_DNAshapeR | 225 |
| positional_nucleotide | 160 |
| stacking_energy | 21 |
| RNA_DNA_hybrid_approx | 24 |
| RNA_hairpin_MFE | 6 |
| G4_features_python | 32 |
| GC_composition | 15 |
| kmer3 / kmer4 / kmer5 | 64 / 256 / 1024 |

---

## 步骤 8. 三个模型(冻结 test 性能)

| 模型 | 目录 | Test AUROC |
|---|---|---|
| L2 Logistic Regression | `results/model_lr/full_feature_l2_strict500_seed42_v1/` | 0.8485 |
| Random Forest | `results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500/` | 0.8685 |
| CNN (seq-only 201bp) | `results/model_cnn/seqonly201_strict500_seed{42,1,2}_v1/` | 0.8823 ± 0.0005 |

CNN 用 3 个随机种子(42/1/2),汇总在 `seqonly201_strict500_seeds42_1_2_summary_v1/`。

---

## 步骤 9. 解释性分析

| 分析 | 目录 |
|---|---|
| 组级 permutation importance(10 组 ×10 repeats) | `model_rf/.../permutation_importance_group_seed42/` |
| 单特征 permutation(验证集筛选 → 测试集确认) | `model_rf/.../individual_permutation_valscreen_testconfirm_v1/` |
| leave-one-group-out 消融 | `model_rf/.../group_leave_one_out_ablation_seed42_v1/` |
| DeepSHAP(验证集 + 测试集) | `model_cnn/seqonly201_strict500_seed42_v1/deepshap_formal_val_test_v1/` |
| TF-MoDISco 发现(验证集) | `.../tfmodisco_validation_discovery_v2/` |
| TF-MoDISco 确认(测试集,参数冻结自验证集) | `.../tfmodisco_test_confirmation_v1/` |
| 两者比较 | `.../tfmodisco_validation_test_comparison_v1/` |
| Tomtom vs RegulonDB | `.../tomtom_regulondb_v3/` |

E. coli 组重要性实测(AUROC drop,基线 0.86846):
DNA_shape 0.2059 > positional_nucleotide 0.0282 > stacking_energy 0.0067 >
RNA_DNA_hybrid 0.0043 > RNA_hairpin_MFE 0.0026 > G4 0.0012 ≈ kmer5 0.0012 >
kmer3 0.0008 > kmer4 0.0007 > GC_composition −0.0001。

---

## 步骤 10. 地基检验(validity controls)

| 检验 | 目录 | E. coli 结果 |
|---|---|---|
| genomic-block-level bootstrap CI | `results/validity_controls_v1/block_bootstrap_ci_strict500/` | 模型排序稳健 |
| shape ⊥ kmer 信息重叠回归 | `results/validity_controls_v1/shape_kmer_information_overlap/` | shape 不是 kmer 的马甲 |
| 6 变体对照(含 label-shuffle) | `results/model_rf/validity_controls_seed42_strict500/` | label-shuffle test AUROC 0.5131 |
| full201 positional 对照 | `results/model_rf/full_feature_rf_v2_full201_positional_seed42_strict500/` | — |
| PCR duplicate 诊断 | `results/qc_pcr_duplicate_diagnostic_v1/` | 见附录 A |
| 文献 consensus 一致性 | `results/model_interpretation/figure6_ecoli_pause_consensus_shared_summit_v3/` | 非模板链 5/5 一致,模板链 5/5 相反 |

**两类泄露检验各自防什么(不可互相替代)**:
- 步骤 6 的 strict500 + 实测 592 bp → 防"物理位置过近导致认地点而非认规律"
- label-shuffle 0.8685 → 0.5131 → 防"存在与标签无关的结构性捷径(特征 bug、
  split 归属被编码进特征、系统性批次混杂)"

---

# 附录 A. PCR duplicate:为什么不去重

## A.1 表面证据(单看会得出错误结论)

`results/qc_pcr_duplicate_diagnostic_v1/`:

- 5 个样本 samtools markdup duplicate rate:86.90% – 93.46%
- 正例窗口平均 dup rate **97.37%** vs 配对负例 **90.44%**,
  Wilcoxon signed-rank p → 0(n = 34,607 对)
- dup rate 与信号强度 Spearman r = **0.652**, p → 0

若只看这三行,自然的结论是"正例被 PCR 重复富集污染了,必须去重"。**这个结论是错的。**

## A.2 决定性证据:duplicate 在这里是深度的恒等变换

逐位点核对 `position_counts/*.pos3end_dup_counts.tsv.gz`(列:chrom, strand, pos,
total_reads, dup_reads),对 5 个样本全部位点计算 `total_reads − dup_reads`:

| 样本 | 覆盖位点数 | max(total − dup) | P(total − dup ≤ 1) |
|---|---|---|---|
| SRR1232430 | 3,836,635 | 1 | 1.000000 |
| SRR1603659 | 848,649 | 1 | 1.000000 |
| SRR24324338 | 5,321,314 | 1 | 1.000000 |
| SRR24324339 | 5,113,299 | 1 | 1.000000 |
| SRR24324340 | 6,002,420 | 1 | 1.000000 |

**在所有 2,112 万个覆盖位点上,非 duplicate 读数恒等于 1(或 0)。**

原因是机制性的:这是单核苷酸分辨率的 3' end 测序,一条 read 的"身份"就是
(strand, position)。samtools markdup 在每个位点只保留 1 条 read,其余全部标记为
duplicate。因此

> dup_rate(位点) = (n − 1) / n,其中 n = 该位点深度

duplicate rate **不携带任何文库复杂度信息**,它只是深度的单调变换。

## A.3 A.1 三个"可疑"发现的机械解释

代入 `n = 1/(1 − dup_rate)`:

- 正例平均 dup rate 97.37% → 等价位点深度 **38.1** reads
- 负例平均 dup rate 90.44% → 等价位点深度 **10.5** reads

所以 "正例 dup rate 显著高于负例" 这句话,逐字翻译就是
**"正例位点的 3' end 读数比负例深约 3.6 倍"** —— 这正是 pause site 的定义本身,
不是污染。同理,"dup rate 与信号强度 r = 0.652" 翻译过来是"深度与深度正相关"。
这两个发现都是恒等式的推论,不构成任何独立证据。

## A.4 去重会造成什么后果

若执行去重,每个位点深度被强制压成 0 或 1:

| 样本 | 去重后保留 reads | 占比 |
|---|---|---|
| SRR1232430 | 3,501,690 / 34,745,115 | 10.08% |
| SRR1603659 | 848,477 / 4,133,550 | 20.53% |
| SRR24324338 | 5,041,467 / 30,378,372 | 16.60% |
| SRR24324339 | 4,821,556 / 26,711,957 | 18.05% |
| SRR24324340 | 5,588,940 / 39,069,829 | 14.31% |

以 SRR1232430 为例,原始位点深度中位数 2、90 分位 15、99 分位 101、最大 349,550;
去重后深度取值只剩 **{0, 1}**。

即:**去重会把定量的 3' end 信号图谱摧毁成一张二值覆盖图,paraclu 赖以定义
cluster 的"局部信号密度"将不复存在**,整个 summit calling 流程失去输入。

## A.5 结论与论文写法

**决定:正式流程不去重(`samtools view -F 2308`,不含 0x400)。**

Methods 建议表述(要点,非最终措辞):

> 3' end 读数按 (strand, position) 计数。由于本方法为单核苷酸分辨率,
> 同一位点的重复读数即为信号强度本身,samtools markdup 标记的 "duplicate"
> 与 PCR 文库偏差无关 —— 逐位点核查显示所有覆盖位点的非重复读数恒为 1,
> 即 duplicate rate 与位点深度构成恒等关系 (n−1)/n。执行去重会将定量信号
> 压缩为二值覆盖(保留 10.1%–20.5% 读数),使基于局部信号密度的 paraclu
> 聚类失效。因此保留全部通过 MAPQ ≥ 10 与 `-F 2308` 过滤的读数。

**B. subtilis 侧规则(强制)**:同样不去重,**不论其 duplicate rate 数值为多少**。
duplicate rate 在本设计下不是质量指标,不得作为样本取舍或流程分支的依据。
若需报告文库复杂度,应改用其他指标(如覆盖位点数 / 总 reads,即上表的"占比"列),
并在两个物种间用同一指标比较。

---

# 附录 B. 已知缺口(如实记录,不隐藏)

1. **无独立外部数据集验证。** 全项目搜索无任何外部数据集验证产出。
   `figure6_..._v3/` 检验的是**已发表 consensus 序列特征**在本数据中的复现
   (非模板链 5/5 方向一致且显著,q = 0;模板链 5/5 方向相反),属于
   "外部知识验证",**不是**"外部数据验证",论文中不可混写。
2. **Tomtom vs RegulonDB 无显著匹配。** TF 归属只能写成候选相似性提示,不能写成发现。
3. **leave-one-sample-out 未做**(已决定跳过,以文献一致性验证替代)。
   这是可公开写入 Methods 的取舍,不是隐藏缺口。
