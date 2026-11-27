# 开发视图

代码采用自上而下三层结构：`entry_and_spine`（入口与实验编排）、`domain`（领域能力）与 `foundation_and_infra`（基础契约与基础设施）。

![模块依赖](diagrams/development-packages.svg)

<sub>源文件: [development-packages.mmd](diagrams/development-packages.mmd)</sub>

## 目录与职责

| 包 / 目录 | 职责 | 可依赖层级 |
|---|---|---|
| `experiments/`、`kgqa.*.cli`、`*.server` | 参数解析、进程调度与 HTTP 入口 | 全三层 |
| `kgqa.retrieve/`、`kgqa.pfit/`、`kgqa.agent/` | 路径检索、PFIT 样本构造/训练、Agent 与工作流 | `domain` 及以下 |
| `kgqa.serving.graph_score` | TransferNet 外部子图在线打分领域适配 | `domain` 及以下 |
| `kgqa.core/`、`kgqa.backbone/`、`kgqa.serving.llm/`、`kgqa.runtime/` | 跨模块契约、模型前向接口、LLM 引擎、日志清单 | 仅 `foundation_and_infra` |
| `WebQSP/`、`CompWebQ/`、`MetaQA_KB/`、`MetaQA-Text/`、`utils/` | 旧论文基线训练代码（规则豁免区） | 独立保留 |

## 依赖规则

- 上层可依赖同层或下层，下层严禁反向导入上层（由 `.clean-arch/rules.toml` 强制约束）。
- `kgqa.core.*` 禁止导入 `requests` 或 `fastapi`，保持纯领域计算与数据模型定义。
- `kgqa.serving.*`（除 `graph_score` 与服务入口外）禁止反向依赖 `kgqa.agent.*`；`kgqa.pfit.parsing` 禁止导入 `unsloth`。

## 新代码放哪里

| 新增功能 | 目标位置 | 参照 |
|---|---|---|
| 新数据集适配器或检索参数 | `kgqa/retrieve/datasets/` / `engine.py` | [`webqsp.py`](../../kgqa/retrieve/datasets/webqsp.py) |
| 新 Prompt / 路径格式或指标 | `kgqa/pfit/formats.py` / `kgqa/core/answer_metrics.py` | [`contracts.py`](../../kgqa/pfit/contracts.py) |
| 新工作流工具分支 | `kgqa/agent/workflow/tools/` | [`rescue.py`](../../kgqa/agent/workflow/tools/rescue.py) |
| 新 HTTP 接口 / 模型适配器 | `kgqa/retrieve/api/` / `kgqa/serving/llm/` | [`service.py`](../../kgqa/retrieve/api/service.py) |

## 已知违规

- 层级违规、禁令依赖、包级/模块级循环依赖：均 **0 条**。
- 复杂度预算：现役代码在单函数行数/参数/嵌套上限下共 35 条历史超标记录（集中在 `retrieve_one`、`run_train`、`MasterQAWorkflow.answer` 等核心内核或保留入口，明细见本机 `.clean-arch/modules.md`）。
