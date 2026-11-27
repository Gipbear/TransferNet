# 设计决策

记录影响仓库边界、代码组织和实验复现的结构性决策（来源于 `AGENTS.md` 与架构整改评审记录）。

| ID | 日期 | 决策 | 原因 | 代价 / 放弃的方案 | 状态 |
|---|---|---|---|---|---|
| D1 | 2026-11-27 | 删除遗留参考目录 `oh_my_agent/` | 功能已完成迁移到 `kgqa/agent/` 与 `kgqa/retrieve/api/` 并通过等价验证，避免双份服务与测试混淆（`AGENTS.md` + Round 1 评审） | 放弃在工作树长期只读保留；需回看旧实现时查阅 git 历史 | 生效 |
| D2 | 2026-11-27 | 移除 `kgqa/agent/common/` 与 `kgqa/backbone/base.py` 兼容垫片，统一指标至 `kgqa/core/answer_metrics.py` | 消除转发层与多份重复指标/拒绝判定实现，收敛跨域契约到 `kgqa.core`（Round 1 方案） | 测试与内部脚本同步改为直接导入规范模块路径 | 生效 |
| D3 | 2026-11-27 | 将 `TransferNetGraphScorer` 与 `load_unsloth_model` 收拢进 `kgqa/serving/` | 将重型模型加载与外部子图评分从 `agent.workflow` 和 `pfit` 主逻辑剥离到服务与基础设施边界（Round 2 S1） | `kgqa.serving.graph_score` 归入 `domain` 层以避免基础设施反向依赖 `kgqa.retrieve` | 生效 |
| D4 | 2026-11-27 | 引入 `PfitBuildConfig`、`PfitEvalConfig`、`CheckedBatchConfig` 强类型契约，拆分 `pfit.parsing` / `labeling` | 消除跨函数超长参数袋与重复结果解析/标签构造逻辑（Round 2 S2-S4） | CLI 仍保留底层参数透传以兼容实验脚本参数面 | 生效 |
| D5 | 2026-11-27 | 用具体类 `BundleRetriever` 合并 `OfflineBackend`/`OnlineBackend`，删除单行 `ScoreLoader` 子类及 `WorkflowAblations` 伪类 | 消除单实现 ABC 与逐字重复的检索封装，改用 `DatasetAdapter.load_scores` 与 `ADAPTERS` 不可变映射（Round 2 S5） | 调用方直接依赖 `BundleRetriever` 工厂方法，不保留冗余抽象基类 | 生效 |
| D6 | 2026-11-27 | 隔离保留 `WebQSP/`、`CompWebQ/`、`MetaQA_KB/`、`MetaQA-Text/` 与 `utils/`，锁定 `engine.py` 核心数学算子 | 旧论文实验脚本仅作底层对照与 ckpt 复现用，重写收益低且有数值回归风险（Round 2 Out-of-Scope） | `.clean-arch/rules.toml` 对上述旧目录豁免复杂度预算审计 | 生效 |
