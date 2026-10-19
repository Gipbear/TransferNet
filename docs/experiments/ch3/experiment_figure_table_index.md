# 第三章实验图表—结果产物索引

本文档以 [`thesis_draft.md`](thesis_draft.md) 当前编号为准，将第三章每个实验表格和实验图对应到
配置、汇总结果、逐样本原始数据及分析归档。第三章正式实验证据仅使用 WebQSP；MetaQA 和 CWQ 的历史产物
不进入本索引的正文证据链。

最后核对时间：2026-08-28。

## 1. 路径与文件口径

以下路径均相对于仓库根目录。为便于阅读，第三章 WebQSP 结果根目录记为：

```text
CH3_ROOT=data/output/kgqa/ch3_retrieval/webqsp/transfernet
```

产物文件含义如下：

- `test_summary.json`：路径检索的全量汇总指标，正文中的 PathHit、路径 P/R/F1 和多样性指标以此为准。
- `test.jsonl`：路径检索的逐样本原始结果，包含问题、标准答案和候选路径等信息。
- `eval/summary.json`：固定基座大语言模型问答的全量汇总指标。
- `eval/predictions.jsonl`：问答评测的逐样本原始输出、解析答案和逐题指标。
- `condition_matrix.json`：不同路径条件下问答结果的统一汇总入口。
- 除外部方法参照和定性方法表外，本索引列出的正式结果均基于 WebQSP 全量 1,581 条测试样本。

## 2. 实验表格索引

### 表3-1　本文方法的主要参数

正文结果：最大推理跳数 $H=2$、最终路径规模 $K=20$、中间候选上限 $B_c=200$、得分阈值
$\tau=0.01$、关系冗余系数 $\beta=0.2$、终点实体得分权重 $\eta=1.0$、平滑项
$\varepsilon=10^{-9}$。

- 权威配置：`experiments/configs/ch3/webqsp_transfernet_v2.json`
- 冻结配置副本：`CH3_ROOT/confirmed_profiles/transfernet_v2/confirmed_config.json`
- 正式配置汇总：`CH3_ROOT/confirmed_profiles/transfernet_v2/candidates/beam20_lambda02_eta1/test_summary.json`
- 正式配置逐样本数据：`CH3_ROOT/confirmed_profiles/transfernet_v2/candidates/beam20_lambda02_eta1/test.jsonl`
- 说明：该表属于实验设置表；参数值由配置与运行产物共同确认，不是从单独的统计表生成。

### 表3-2　WebQSP上与现有方法的总体结果对照

正文结果：本章 RSDPR 的 Hit 为 90.01%，Hit@1 为 82.23%；其余行是外部方法的论文结果，主要用于
背景参照，不是同一问题子图、骨干模型和训练协议下的受控对照。

- 本章方法汇总：`CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/tarrs/eval/summary.json`
- 本章方法逐样本预测：`CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/tarrs/eval/predictions.jsonl`
- 六种路径条件统一汇总：`CH3_ROOT/downstream_qa/transfernet_v2/reports/base_zeroshot/full/condition_matrix.json`
- 外部结果来源与口径核对：`docs/experiments/ch3/experiment_results.md` 第3.1—3.2节
- 说明：TransferNet、ReaRev、UniKGQA、LLaMA2-Chat、ChatGPT+CoT、ToG、RoG 和 GNN-RAG
  等外部行没有本仓库逐样本原始数据；其来源是相应论文或 GNN-RAG 对照表，不能伪装成本地复现实验。

### 表3-3　现有路径检索方法与本章方法的对比

正文结果：该表比较 ToG、RoG、GNN-RAG、GNN-RAG+RA 与 RSDPR 的路径获取方式及本章方法差异，
不包含数值实验结果。

- 方法来源与可比性记录：`docs/experiments/ch3/experiment_results.md` 第3.1节
- 本章方法定义：`docs/experiments/ch3/thesis_draft.md` 第3.2节
- 原始数据：不适用。该表是定性方法对照，不应关联某个本地 `test.jsonl`。

### 表3-4　WebQSP测试集上的路径检索与大语言模型问答结果

正文结果：无路径条件 Hit/Hit@1 为 48.89%/25.05%；最短路径检索的 PathHit@20、路径P、路径R、
关系多样性、尾实体多样性、Hit、Hit@1 分别为 90.01%、34.53%、79.38%、80.45%、42.37%、
85.96%、79.06%；RSDPR 对应为 94.43%、33.52%、87.96%、71.79%、51.18%、90.01%、82.23%。

| 条件 | 路径汇总 | 路径逐样本数据 | QA汇总 | QA逐样本预测 |
|---|---|---|---|---|
| 无路径 | 不适用 | `CH3_ROOT/confirmed_profiles/transfernet_v2/test.jsonl`（仅提供问题和标准答案） | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/no_path/eval/summary.json` | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/no_path/eval/predictions.jsonl` |
| 最短路径检索 | `CH3_ROOT/shortest_path_baselines/transfernet_v1/top20_hop_available/test_summary.json` | `CH3_ROOT/shortest_path_baselines/transfernet_v1/top20_hop_available/test.jsonl` | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/shortest_path/eval/summary.json` | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/shortest_path/eval/predictions.jsonl` |
| RSDPR | `CH3_ROOT/penalty_ablations/transfernet_v2/adaptive/test_summary.json` | `CH3_ROOT/penalty_ablations/transfernet_v2/adaptive/test.jsonl` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/tarrs/eval/summary.json` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/tarrs/eval/predictions.jsonl` |

- 统一QA汇总：`CH3_ROOT/downstream_qa/transfernet_v2/reports/base_zeroshot/full/condition_matrix.json`
- 配置：`experiments/configs/ch3/webqsp_transfernet_v2.json`、
  `experiments/configs/ch3/webqsp_transfernet_v2_downstream_qa.json`
- 版本说明：无路径输入与检索版本无关；最短路径产物在 v2 中未重跑，正式结果按配置复用同口径 v1
  产物。RSDPR 路径与问答采用现役 v2 产物。

### 表3-5　两项策略的消融实验

正文结果：最短路径基准的 PathHit@20/关系多样性/Hit/Hit@1 为
90.01%/80.45%/85.96%/79.06%；加入模型推理得分引导策略后为
92.98%/64.73%/88.61%/81.59%；进一步加入自适应冗余抑制后为
94.43%/71.79%/90.01%/82.23%。

| 条件 | 路径汇总与逐样本数据 | QA汇总与逐样本预测 |
|---|---|---|
| 最短路径检索 | `CH3_ROOT/shortest_path_baselines/transfernet_v1/top20_hop_available/` | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/shortest_path/eval/` |
| + 模型推理得分引导策略 | `CH3_ROOT/penalty_ablations/transfernet_v2/none/` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/terminal_score_beam/eval/` |
| + 自适应冗余抑制策略 | `CH3_ROOT/penalty_ablations/transfernet_v2/adaptive/` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/tarrs/eval/` |

各路径目录读取 `test_summary.json` 与 `test.jsonl`，各QA目录读取 `summary.json` 与
`predictions.jsonl`。统一QA汇总仍为
`CH3_ROOT/downstream_qa/transfernet_v2/reports/base_zeroshot/full/condition_matrix.json`。

### 表3-6　推理得分项的消融实验

正文结果：仅实体、仅关系、关系+实体、关系+实体+终点四组的 PathHit@20 分别为
91.14%、93.49%、94.12%、94.43%；PathHit@1 分别为 63.00%、70.02%、67.93%、76.22%；
关系多样性分别为 75.77%、70.62%、72.88%、71.79%。

| 配置 | 汇总文件 | 逐样本原始数据 |
|---|---|---|
| 仅逐跳实体得分 | `CH3_ROOT/score_component_ablations/transfernet_v2/entity_only/test_summary.json` | `CH3_ROOT/score_component_ablations/transfernet_v2/entity_only/test.jsonl` |
| 仅逐跳关系得分 | `CH3_ROOT/score_component_ablations/transfernet_v2/relation_only/test_summary.json` | `CH3_ROOT/score_component_ablations/transfernet_v2/relation_only/test.jsonl` |
| 关系+实体，不融合终点 | `CH3_ROOT/score_component_ablations/transfernet_v2/joint_eta0/test_summary.json` | `CH3_ROOT/score_component_ablations/transfernet_v2/joint_eta0/test.jsonl` |
| 关系+实体+终点 | `CH3_ROOT/score_component_ablations/transfernet_v2/joint_eta1/test_summary.json` | `CH3_ROOT/score_component_ablations/transfernet_v2/joint_eta1/test.jsonl` |

- 配置入口：`experiments/configs/ch3/webqsp_transfernet_v2.json` 的 `score_component_ablation`
- 说明：末行与完整方法采用同一组路径配置，因此与表3-4和表3-5中的 RSDPR 路径结果一致。

### 表3-7　关系冗余抑制形式的对比实验

正文结果：无惩罚、固定加性惩罚、自适应冗余抑制三组的
PathHit@20 分别为 92.98%、93.61%、94.43%，关系多样性分别为 64.73%、66.34%、71.79%，
Hit 分别为 88.61%、89.25%、90.01%，Hit@1 分别为 81.59%、82.16%、82.23%。

| 条件 | 路径汇总与逐样本数据 | QA汇总与逐样本预测 |
|---|---|---|
| 不施加惩罚 | `CH3_ROOT/penalty_ablations/transfernet_v2/none/` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/terminal_score_beam/eval/` |
| 固定加性惩罚 | `CH3_ROOT/penalty_ablations/transfernet_v2/fixed/` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/fixed/eval/` |
| 自适应冗余抑制 | `CH3_ROOT/penalty_ablations/transfernet_v2/adaptive/` | `CH3_ROOT/downstream_qa/transfernet_v2/base_zeroshot/full/tarrs/eval/` |

各路径目录读取 `test_summary.json` 与 `test.jsonl`，各QA目录读取 `summary.json` 与
`predictions.jsonl`。配置入口为 `experiments/configs/ch3/webqsp_transfernet_v2.json` 的
`penalty_ablation`。

## 3. 实验图索引

### 图3-5　路径检索参数敏感性分析

图中包含路径规模 $K$、关系冗余系数 $\beta$ 和终点实体得分权重 $\eta$ 三组单因素扫描。主要结果为：

- $K=3\rightarrow100$：PathHit@K 由 85.83% 提高到 96.71%，路径P由 64.80% 降至 16.47%。
- $\beta=0\rightarrow1$：关系多样性由 64.73% 提高到 81.31%，路径P由 33.99% 降至 27.95%。
- $\eta=0\rightarrow0.5$：PathHit@1 由 67.93% 提高到 76.22%；继续增大权重后指标仅小幅波动。

- 图片文件：`docs/experiments/ch3/images/fig3-5_param_sensitivity.png`
- 绘图脚本：`scripts/plot_ch3_param_sensitivity.py`
- 权威配置：`experiments/configs/ch3/webqsp_transfernet_v2.json` 的 `parameter_scan`
- 权威汇总目录：`CH3_ROOT/confirmed_profiles/transfernet_v2/candidates/`
- 逐样本原始数据目录：同上；每个扫描点目录均包含 `test_summary.json` 与 `test.jsonl`
- $K$ 扫描目录：`beam{3,5,10,20,50,100}_lambda02_eta1/`
- $\beta$ 扫描目录：`beam20_lambda{0,01,02,03,05,07,1}_eta1/`
- $\eta$ 扫描目录：`beam20_lambda02_eta{0,05,1,15,2}/`
- 水平基线：`CH3_ROOT/shortest_path_baselines/transfernet_v1/top20_hop_available/test_summary.json`
- 说明：绘图脚本固化了从上述汇总文件核对后的绘图点；若汇总结果变化，应先更新脚本中的点值再重新生成图片。

### 图3-6　路径检索机制与适用边界的案例分析

图中三个 WebQSP 2-hop 案例分别为：样本185展示推理信号融合后的排序收益，样本634展示自适应冗余
抑制补足职位关系，样本678展示更高关系多样性引入替代演员噪声的边界。

- 图片文件：`docs/experiments/ch3/images/fig3-6_case_analysis.drawio.svg`
- 案例结果与筛选规则：`data/analysis/20260722_2040__ch3_case_analysis/README.md`
- 图形生成脚本：`scripts/build_ch3_fig6_case_drawio.py`
- 实体名称映射：`data/resources/WebQSP/fbwq_full/mid2name.txt`

| 案例 | 路径逐样本数据 | QA逐样本预测 |
|---|---|---|
| 样本185：推理信号融合 | `CH3_ROOT/score_component_ablations/transfernet_v2/entity_only/test.jsonl`、`CH3_ROOT/score_component_ablations/transfernet_v2/joint_eta1/test.jsonl` | 不适用，图中只比较路径排序 |
| 样本634：关系互补收益 | `CH3_ROOT/penalty_ablations/transfernet_v1/fixed/test.jsonl`、`CH3_ROOT/penalty_ablations/transfernet_v1/adaptive/test.jsonl` | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/fixed/eval/predictions.jsonl`、`CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/tarrs/eval/predictions.jsonl` |
| 样本678：多样性噪声边界 | `CH3_ROOT/penalty_ablations/transfernet_v1/fixed/test.jsonl`、`CH3_ROOT/penalty_ablations/transfernet_v1/adaptive/test.jsonl` | `CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/fixed/eval/predictions.jsonl`、`CH3_ROOT/downstream_qa/transfernet_v1/base_zeroshot/full/tarrs/eval/predictions.jsonl` |

版本说明：图3-6依据 2026-07-22 已完成逐样本对齐和人工核验的案例包定稿，其中样本634和678使用
`transfernet_v1` 固定/自适应产物；正文全量主表使用现役 `transfernet_v2`。案例图只用于说明机制和边界，
不能替代 v2 全量统计结果。

## 4. 非实验图说明

图3-1至图3-4属于外部方法流程或本章方法框架，不是由实验汇总指标绘制的结果图。为避免把方法示意图
误认为实验产物，其文件来源单独记录如下。

| 编号 | 图名 | 图片文件 | 数据或生成来源 |
|---|---|---|---|
| 图3-1 | ToG方法流程 | `docs/experiments/ch3/images/fig3-1_tog_flow.drawio.svg` | 根据 ToG 方法论文绘制，无本地实验原始数据 |
| 图3-2 | GNN-RAG方法流程 | `docs/experiments/ch3/images/fig3-2_gnn_rag_flow.drawio.svg` | 根据 GNN-RAG 方法论文绘制，无本地实验原始数据 |
| 图3-3 | RSDPR引言流程 | `docs/experiments/ch3/images/fig3-3_rsdpr_intro_flow.drawio.svg` | 本章方法定义；生成逻辑见 `scripts/build_ch3_fig34_drawio.py` |
| 图3-4 | RSDPR整体框架 | `docs/experiments/ch3/images/fig3-4_overall_framework.drawio.svg` | 生成脚本为 `scripts/build_ch3_fig34_drawio.py`；示例数据由 `scripts/export_ch3_fig34_data.py` 导出到 `data/analysis/ch3_fig34/fig34_data.json` |

## 5. 使用与更新规则

1. 论文表格数值优先从本索引列出的 `summary.json` 或 `test_summary.json` 读取，不从 Markdown 二次抄录。
2. 复核单个样本时，路径结果按 `sample_index` 与对应 QA `predictions.jsonl` 对齐，同时核对 `question`
   和 `golden`，不能只按文件行号拼接。
3. `transfernet_v1` 与 `transfernet_v2` 不能无说明混用；本索引明确标记的无路径、最短路径复用及图3-6
   历史案例包除外。
4. 第三章正式结论仅使用 WebQSP；MetaQA 和 CWQ 即使存在历史目录，也不补入本章图表。
5. 修改论文图表编号、正式配置或结果目录后，应同步更新本索引，并执行路径存在性检查。
