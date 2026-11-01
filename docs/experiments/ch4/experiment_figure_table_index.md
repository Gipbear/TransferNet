# 第四章实验图表—结果产物索引

本文档以 [`thesis_draft.md`](thesis_draft.md) 当前编号为准，将第四章每个实验表格和方法架构图对应到权威配置、汇总结果文件、逐样本原始数据及深度分析归档，确保论文所有数值均具备明确的溯源证据链。

最后核对时间：2026-10-20。

## 1. 路径与文件口径

以下路径均相对于仓库根目录。为便于阅读，第四章各数据集产物根目录记为：

```text
CH4_WEBQSP=data/output/kgqa/ch4_pfit/webqsp/transfernet_v2
CH4_CWQ=data/output/kgqa/ch4_pfit/cwq/rog_transfernet_v1
```

产物文件含义如下：

- `eval/summary.json`：下游问答全量汇总指标，包含 `overall`（Hit@1、Hit、Macro-F1、EM、引用精确率、引用召回率、路径外实体率 OPER、格式合规率等）以及拒答评测 `rejection` 指标。
- `eval/predictions.jsonl`：逐样本原始预测结果，包含问题、候选路径、模型 raw 输出、提取的答案实体与引用编号。
- `test.jsonl` / `train.jsonl`：SFT 训练集与测试集构造数据，包含每条样本的候选路径、正负标注及提示词上下文。
- `adapter/` 或 `adapter_model.safetensors`：微调产出的轻量化 LoRA 权重。
- WebQSP 测试集全量样本数为 1,581 条（口径剔除了 58 条无有效答案或标准格式样本，详见口径说明）；CWQ 全量测试集为 3,531 条。

---

## 2. 实验表格索引

### 表4-1　输入指令与上下文提示词模板

方法设计表：
- 对应正文第 4.2.4 节结构化输入指令设计说明；
- 详述系统提示词（System Prompt）与用户输入（User Prompt）的模板定义、输入规约与链式路径表示规范。

---

### 表4-2　模型联合目标输出格式设计

方法设计表：
- 对应正文第 4.2.4 节模型联合目标输出设计说明；
- 详述模型生成目标（Assistant Target）在可回答正向样本与显式拒答负向样本下的输出格式规范与示例。

---

### 表4-3　PFIT指令微调结果对比（%）

正文结果：
- 仅基座模型（无路径）：Hit@1=25.05、Hit=48.89、Macro-F1=17.02、EM=1.39；
- 仅微调模型（无路径）：Hit@1=26.25、Hit=43.77、Macro-F1=20.48、EM=9.11；
- 基座模型+候选路径：Hit@1=82.23、Hit=90.01、Macro-F1=64.07、EM=33.08、引用精确率=64.25、引用召回率=69.27、OPER=0.86；
- 微调模型+候选路径（M1，seed17）：Hit@1=86.21、Hit=90.77、Macro-F1=79.60、EM=64.77、引用精确率=84.08、引用召回率=88.66、OPER=0.00。

| 方法 | 评测汇总文件 | 逐样本预测数据 |
|---|---|---|
| 仅基座模型（无路径） | `CH4_WEBQSP/无路径基线/seed_17/eval/summary.json` | `CH4_WEBQSP/无路径基线/seed_17/eval/predictions.jsonl` |
| 仅微调模型（无路径） | `CH4_WEBQSP/无路径基线/seed_17/eval/summary.json`（微调模型在无路径输入下的评测） | 同上 |
| 基座模型+候选路径 | `CH4_WEBQSP/零样本基线/seed_17/eval/summary.json` | `CH4_WEBQSP/零样本基线/seed_17/eval/predictions.jsonl` |
| 微调模型+候选路径 | `CH4_WEBQSP/主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/主实验/seed_17/eval/predictions.jsonl` |

- 权威配置：`experiments/configs/ch4/webqsp_v2.json`（项：`main_v2`）
- 种子稳定性记录：seed 17/23/29 三种子均值分别为 Hit@1=86.38±0.47、Macro-F1=79.21±0.34、EM=64.87±0.13，详见 `docs/experiments/ch4/experiment_results.md` 第 3.4 节。

---

### 表4-4　不同基座模型经PFIT微调前后的性能对比（%）

正文结果：系统对比 LLaMA 3.2 1B/3B、Qwen 3.5 0.8B/2B/4B 等不同架构与参数规模的基座模型在 PFIT 微调前后的泛化性能表现。

| 基座模型 | 阶段 | 评测汇总文件 | 逐样本预测数据 |
|---|---|---|---|
| LLaMA 3.2 1B Instruct | 微调前 | `CH4_WEBQSP/Llama3.2-1B零样本/seed_17/eval/summary.json` | `CH4_WEBQSP/Llama3.2-1B零样本/seed_17/eval/predictions.jsonl` |
| | PFIT微调后 | `CH4_WEBQSP/Llama3.2-1B主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/Llama3.2-1B主实验/seed_17/eval/predictions.jsonl` |
| LLaMA 3.2 3B Instruct | 微调前 | `CH4_WEBQSP/Llama3.2-3B零样本/seed_17/eval/summary.json` | `CH4_WEBQSP/Llama3.2-3B零样本/seed_17/eval/predictions.jsonl` |
| | PFIT微调后 | `CH4_WEBQSP/Llama3.2-3B主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/Llama3.2-3B主实验/seed_17/eval/predictions.jsonl` |
| Qwen3.5-0.8B（非思考） | 微调前 | `CH4_WEBQSP/Qwen3.5-0.8B非思考零样本/seed_17/eval/summary.json` | `CH4_WEBQSP/Qwen3.5-0.8B非思考零样本/seed_17/eval/predictions.jsonl` |
| | PFIT微调后 | `CH4_WEBQSP/Qwen3.5-0.8B非思考微调/seed_17/eval/summary.json` | `CH4_WEBQSP/Qwen3.5-0.8B非思考微调/seed_17/eval/predictions.jsonl` |
| Qwen3.5-2B（非思考） | 微调前 | `CH4_WEBQSP/Qwen3.5-2B零样本/seed_17/eval/summary.json` | `CH4_WEBQSP/Qwen3.5-2B零样本/seed_17/eval/predictions.jsonl` |
| | PFIT微调后 | `CH4_WEBQSP/Qwen3.5-2B主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/Qwen3.5-2B主实验/seed_17/eval/predictions.jsonl` |
| Qwen3.5-4B（非思考） | 微调前 | `CH4_WEBQSP/Qwen3.5-4B非思考零样本/seed_17/eval/summary.json` | `CH4_WEBQSP/Qwen3.5-4B非思考零样本/seed_17/eval/predictions.jsonl` |
| | PFIT微调后 | `CH4_WEBQSP/Qwen3.5-4B非思考微调/seed_17/eval/summary.json` | `CH4_WEBQSP/Qwen3.5-4B非思考微调/seed_17/eval/predictions.jsonl` |

- 说明：同目录还包含 Mistral-7B 与 Qwen 2.5 7B 的对比产物（见 `CH4_WEBQSP/Mistral-7B主实验` 及 `Qwen2.5-7B主实验`）。

---

### 表4-5　CWQ下的拒答能力表现（%）

正文结果：
- 基座模型：Hit@1=48.29、Hit=60.10、Macro-F1=42.67、EM=20.87；
- PFIT（无拒答监督）：Hit@1=59.13、Hit=62.31、Macro-F1=57.21、EM=50.92；
- PFIT（含拒答监督）：Hit@1=59.08、Hit=61.85、Macro-F1=56.80、EM=50.47、拒答精确率=97.11、拒答召回率=72.00、拒答F1=82.69。

| 方法 | 评测汇总文件 | 逐样本预测数据 |
|---|---|---|
| 基座模型 | `CH4_CWQ/零样本基线/seed_17/eval/summary.json` | `CH4_CWQ/零样本基线/seed_17/eval/predictions.jsonl` |
| PFIT（无拒答监督） | `CH4_CWQ/全量无拒答_1ep/seed_17/eval/summary.json` | `CH4_CWQ/全量无拒答_1ep/seed_17/eval/predictions.jsonl` |
| PFIT（含拒答监督） | `CH4_CWQ/全量拒答_1ep/seed_17/eval/summary.json` | `CH4_CWQ/全量拒答_1ep/seed_17/eval/predictions.jsonl` |

- 测试集样本量：全量 N=3,531；
- 权威配置与分析：`data/analysis/20260916_2255__cwq_model_fusion/`、`docs/experiments/ch4/experiment_results.md` 第 6.1 与 6.2.3 节。

---

### 表4-6　不同输出监督形式的对比结果（%）

正文结果：
- 仅答案（v1 Answer）：Hit@1=86.97、Hit=91.02、Macro-F1=81.11、EM=68.06、OPER=1.33、合规率=100.00、平均耗时=2.19秒/条；
- 引用+答案（v2 Cite，主实验）：Hit@1=86.21、Hit=90.77、Macro-F1=79.60、EM=64.77、引用精确率=84.08、OPER=0.00、合规率=100.00、平均耗时=4.42秒/条；
- 引用+答案（JSON格式，v3 CiteJSON）：Hit@1=86.08、Hit=89.37、Macro-F1=78.69、EM=63.57、引用精确率=83.27、OPER=0.06、合规率=99.05、平均耗时=6.44秒/条；
- 显式思维链（v4 CoT）：Hit@1=85.58、Hit=90.07、Macro-F1=77.97、EM=61.42、引用精确率=82.27、OPER=0.06、合规率=100.00、平均耗时=7.95秒/条。

| 输出格式 | 评测汇总文件 | 逐样本预测数据 |
|---|---|---|
| 仅答案（v1） | `CH4_WEBQSP/输出格式Answer/seed_17/eval/summary.json` | `CH4_WEBQSP/输出格式Answer/seed_17/eval/predictions.jsonl` |
| 引用+答案（v2） | `CH4_WEBQSP/主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/主实验/seed_17/eval/predictions.jsonl` |
| 引用+答案（JSON格式，v3） | `CH4_WEBQSP/输出格式CiteJSON/seed_17/eval/summary.json` | `CH4_WEBQSP/输出格式CiteJSON/seed_17/eval/predictions.jsonl` |
| 显式思维链（v4） | `CH4_WEBQSP/输出格式CoT/seed_17/eval/summary.json` | `CH4_WEBQSP/输出格式CoT/seed_17/eval/predictions.jsonl` |

- 配置入口：`experiments/configs/ch4/webqsp_v2.json` 的 `ablation_format_*` 系列。

---

### 表4-7　路径重排策略消融实验结果（%）

正文结果：
- 训练 × 推理 ×：Hit@1=75.59、Hit=87.22、Macro-F1=70.23、EM=49.15、引用精确率=72.10、OPER=0.05；
- 训练 × 推理 ✓：Hit@1=36.56、Hit=74.57、Macro-F1=38.53、EM=9.68、引用精确率=38.24、OPER=0.11；
- 训练 ✓ 推理 ×（主实验）：Hit@1=86.21、Hit=90.77、Macro-F1=79.60、EM=64.77、引用精确率=84.08、OPER=0.00；
- 训练 ✓ 推理 ✓：Hit@1=83.43、Hit=89.69、Macro-F1=79.21、EM=63.76、引用精确率=83.79、OPER=0.00。

| 训练重排 | 推理扰动 | 评测汇总文件 | 逐样本预测数据 |
|:---:|:---:|---|---|
| × | × | `CH4_WEBQSP/关闭路径打乱/seed_17/eval/summary.json` | `CH4_WEBQSP/关闭路径打乱/seed_17/eval/predictions.jsonl` |
| × | ✓ | `CH4_WEBQSP/关闭路径打乱_推理期扰动/seed_17/eval/summary.json` | `CH4_WEBQSP/关闭路径打乱_推理期扰动/seed_17/eval/predictions.jsonl` |
| ✓ | × | `CH4_WEBQSP/主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/主实验/seed_17/eval/predictions.jsonl` |
| ✓ | ✓ | `CH4_WEBQSP/推理期扰动_微调/seed_17/eval/summary.json` | `CH4_WEBQSP/推理期扰动_微调/seed_17/eval/predictions.jsonl` |

- 配置入口：`experiments/configs/ch4/webqsp_v2.json`（项：`ablation_no_shuffle`、`infer_perturb_m1` 等）。

---

### 表4-8　干扰路径训练与推理期噪声注入实验结果（%）

正文结果：
- 干扰比例 30%：Hit@1=75.40、Hit=88.43、Macro-F1=56.25、EM=25.17、引用精确率=51.40、OPER=0.02；
- 干扰比例 50%：Hit@1=77.55、Hit=87.79、Macro-F1=65.13、EM=40.48、引用精确率=63.17、OPER=0.03；
- 干扰比例 100%（全量保留，主实验）：Hit@1=86.21、Hit=90.77、Macro-F1=79.60、EM=64.77、引用精确率=84.08、OPER=0.00。

| 干扰路径保留比例 | 评测汇总文件 | 逐样本预测数据 |
|---|---|---|
| 30% 干扰保留 | `CH4_WEBQSP/干扰比例30/seed_17/eval/summary.json` | `CH4_WEBQSP/干扰比例30/seed_17/eval/predictions.jsonl` |
| 50% 干扰保留 | `CH4_WEBQSP/干扰比例50/seed_17/eval/summary.json` | `CH4_WEBQSP/干扰比例50/seed_17/eval/predictions.jsonl` |
| 100% 全量保留（主实验） | `CH4_WEBQSP/主实验/seed_17/eval/summary.json` | `CH4_WEBQSP/主实验/seed_17/eval/predictions.jsonl` |

- 补充实验：推理期合成噪声注入实验产物位于 `CH4_WEBQSP/噪声路径注入/seed_17/eval/`（Hit@1=83.48、EM=60.24、OPER=0.04）。

---

### 表4-9　引用路径干预前后的平均Jaccard相似度（%）

正文结果（正文表 4-9 聚焦展示 G0/G1/G2 三项核心反差）：
- 全部保留（G0）：答案 Jaccard=100.00、引用 Jaccard=100.00；
- 仅保留被引用路径（G1）：答案 Jaccard=98.49、引用 Jaccard=98.69；
- 删除全部被引用路径（G2）：答案 Jaccard=2.91、引用 Jaccard=0.00；
- 删除等量未引用路径（G3，底稿备查）：答案 Jaccard=97.60、引用 Jaccard=97.77。

| 干预方式 | 干预评测产物目录 | 对比报告与逐样本对齐数据 |
|---|---|---|
| 全部保留（G0 基线） | `CH4_WEBQSP/主实验/seed_17/eval/` | `data/analysis/20260815_0250__citation_intervention/comparison_report.txt` |
| 删除等量未引用路径（G3） | `CH4_WEBQSP/引用干预_删除等量未引用/eval/` | 同上（共同样本 N=1581） |
| 仅保留被引用路径（G1） | `CH4_WEBQSP/引用干预_只留引用/eval/` | 同上（共同样本 N=1581） |
| 删除全部被引用路径（G2） | `CH4_WEBQSP/引用干预_删除引用/eval/` | 同上（共同样本 N=1581） |

- 配对统计分析脚本：`scripts/compare_citation_intervention.py`
- 详细归档：`data/analysis/20260815_0250__citation_intervention/`

---

## 3. 非实验图说明

### 图4-1　路径忠实指令微调方法整体框架

该图系统展示面向知识图谱问答的路径忠实指令微调（PFIT）的整体技术架构，包括：
1. **弱监督微调数据集自动化构建**：基于启发式答案匹配自动完成支持路径与干扰路径划分，并显式构建拒答监督样本；
2. **抗偏置训练增强机制**：训练期候选路径拓扑重排置换与全量干扰路径保留；
3. **轻量化联合监督微调**：引用编号与答案实体联合生成目标，基于 QLoRA 实施参数高效微调。

- 图片文件：`docs/experiments/ch4/images/fig4-1-overall-framework.drawio.svg`
- 生成与维护脚本：`scripts/build_ch4_fig41_drawio.py`
- 矢量源文件：Draw.io SVG 格式，支持无损放大与修改。

---

## 4. 使用与更新规则

1. 论文中表格数据必须严格以本索引列出的 `summary.json` 中的 `overall` 与 `rejection` 统计为唯一事实来源，禁止口头估算或手动编造。
2. 复核逐题细节或因果翻转样本时，必须以对应目录下的 `predictions.jsonl` 为准，按 `sample_index` 对齐。
3. 表 4-3 至 4-9 中的实验条件除明确声明的 CWQ（表 4-5）外，均基于 WebQSP 1,581 条测试样本同口径运行。
4. 若后续对微调超参数、产物路径或实验分组进行更新，必须同步更新本文档对应的产物路径与检验哈希。
