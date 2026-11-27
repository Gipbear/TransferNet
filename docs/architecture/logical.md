# 逻辑视图

展示贯穿全流程的核心显式数据契约（`@dataclass`）、数据集适配器及各章核心编排类。

![核心类与数据模型图](diagrams/logical-classes.svg)

<sub>源文件: [logical-classes.mmd](diagrams/logical-classes.mmd)</sub>

## 核心数据契约与组件

| 名称 | 类型 | 职责与关键字段 | 位置 |
|---|---|---|---|
| `QASample` | `@dataclass` | 统一问答输入（`question`、`topic_ids`、`gold_ids`） | [`contracts.py`](../../kgqa/core/contracts.py) |
| `ScoreBundle` | `@dataclass` | 得分缓存载体（`CacheMeta` + `list[SampleScore]`） | [`contracts.py`](../../kgqa/core/contracts.py) |
| `RetrieveResult` | `@dataclass` | 单样本检索输出（`paths`、`prediction`、`elapsed_ms`） | [`contracts.py`](../../kgqa/core/contracts.py) |
| `DatasetAdapter` | 抽象基类 | 数据集适配（WebQSP / MetaQA / CWQ），内置 `load_scores` | [`base.py`](../../kgqa/retrieve/datasets/base.py) |
| `BundleRetriever` | 能力类 | 统一离线 `from_cache` 与在线 `from_producer` 检索 | [`base.py`](../../kgqa/retrieve/backends/base.py) |
| `PfitBuildConfig` / `PfitEvalConfig` | `@dataclass` | Ch4 SFT 构造与评测流水线强类型配置 | [`contracts.py`](../../kgqa/pfit/contracts.py) |
| `CheckedBatchConfig` | `@dataclass` | Ch5 批答检索、早停与扩展参数契约 | [`checked_batch.py`](../../kgqa/agent/checked_batch.py) |
| `CheckedBatchAgent` | 编排类 | 分批答题、拒绝校验与关系扩展循环 | [`checked_batch.py`](../../kgqa/agent/checked_batch.py) |
| `MasterQAWorkflow` | 编排类 | CWQ 路由→分支工具→救援与重算主控 | [`orchestrator.py`](../../kgqa/agent/workflow/orchestrator.py) |
| `WorkflowConfig` | `@dataclass` | 三路工作流超参、预算与工具开关 | [`config.py`](../../kgqa/agent/workflow/config.py) |

## 关系与边界说明

- `DatasetAdapter` 通过不可变注册表 `ADAPTERS`（[`registry.py`](../../kgqa/retrieve/datasets/registry.py)）映射 `webqsp`、`metaqa`、`cwq` 三个具体适配器。
- `MasterQAWorkflow` 仅通过 [`interfaces.py`](../../kgqa/agent/workflow/interfaces.py) 的 `Answerer`、`Router`、`KnowledgeSource` 与 `WorkflowTool` 协作者交互，便于离线单测替换。
