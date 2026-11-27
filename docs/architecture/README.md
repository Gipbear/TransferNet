# TransferNet / KGQA 架构概览

多跳知识图谱问答（KGQA）实验平台，包含第 3 章 MMR 多样性路径检索、第 4 章路径监督微调（PFIT），以及第 5 章渐进验证（PV-GAC）与三路工作流推理。

![系统上下文](diagrams/overview-context.svg)

<sub>源文件: [overview-context.mmd](diagrams/overview-context.mmd)</sub>

## 主要流程

| 流程 | 入口 | 说明 |
|---|---|---|
| Ch3 检索实验 | [`experiments/ch3/run.py`](../../experiments/ch3/run.py) | 得分缓存生成、MMR 参数扫描与消融评测 |
| Ch4 PFIT 实验 | [`experiments/ch4/run.py`](../../experiments/ch4/run.py) | 串联 `build -> train -> eval` 路径监督微调矩阵 |
| Ch5 PV-GAC / 工作流 | [`experiments/ch5/run.py`](../../experiments/ch5/run.py) | Checked-Batch 批答校验与 CWQ 三路工作流 |
| 常驻检索与模型服务 | [`scripts/path_retrieve_server.sh`](../../scripts/path_retrieve_server.sh) | 托管 `:8789` 检索、`:8788` LLM、`:8791` 图评分 |

## 视图导航

| 视图 | 回答的问题 |
|---|---|
| [逻辑视图](logical.md) | 核心数据契约（`@dataclass`）与检索/微调/推理核心类 |
| [开发视图](development.md) | 自上而下三层边界、依赖规则与模块归属 |
| [进程视图](process.md) | 运行时批处理子进程与 HTTP 常驻服务通信 |
| [物理视图](physical.md) | 本地 Conda 工作站、GPU 显存、离线 HF 缓存与磁盘布局 |
| [场景视图](scenarios.md) | Ch3→Ch4 流水线与 Ch5 Agent 混合推理时序 |
| [数据视图](data.md) | QA 数据、`.pt` 得分缓存、SFT 训练集与 LoRA 产物 |
| [设计决策](decisions.md) | 架构收口与关键权衡记录 |

## 关键约束

- 离线推理优先：`scripts/llm_server.sh` 与 `kgqa.pfit` 默认设置 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。
- 本地 Conda 运行环境固定为 `qwen35_unsloth`（Python 3.12），不混入业务源码开关脚本。
- 实验设计细节见 [experiments/README.md](../../experiments/README.md) 与 [experiments_kgqa_reproducible_layout.md](../experiments/experiments_kgqa_reproducible_layout.md)。

<sub>本目录描述代码当前状态，生成于 2026-11-27 / `56e5696`。</sub>
