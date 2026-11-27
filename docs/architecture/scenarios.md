# 场景视图

用两个端到端场景串起静态契约与运行时进程协作；参与者命名与逻辑视图、进程视图一致。

## 场景 1：Ch3→Ch4 检索产物构建与 PFIT 微调评测

确认 Ch3 检索 Profile 后，`experiments.ch4.run` 依次拉起 `build`、`train` 与 `eval` 子进程产出并评测 LoRA 适配器。

![场景 1](diagrams/scenario-ch3-ch4.svg)

<sub>源文件: [scenario-ch3-ch4.mmd](diagrams/scenario-ch3-ch4.mmd)</sub>

涉及代码：[`experiments/ch4/run.py`](../../experiments/ch4/run.py) → [`kgqa/pfit/build.py`](../../kgqa/pfit/build.py) → [`kgqa/pfit/train.py`](../../kgqa/pfit/train.py) → [`kgqa/pfit/eval.py`](../../kgqa/pfit/eval.py)

## 场景 2：Ch5 Checked-Batch 与三路工作流推理

`CheckedBatchAgent` 通过常驻服务分批问答并逐批拒绝校验；针对 CWQ 复杂问题由 `MasterQAWorkflow` 按路由分派对比/联合/救援工具。

![场景 2](diagrams/scenario-ch5-agent.svg)

<sub>源文件: [scenario-ch5-agent.mmd](diagrams/scenario-ch5-agent.mmd)</sub>

涉及代码：[`kgqa/agent/checked_batch.py`](../../kgqa/agent/checked_batch.py) → [`kgqa/agent/workflow/orchestrator.py`](../../kgqa/agent/workflow/orchestrator.py) → [`kgqa/agent/workflow/tools/`](../../kgqa/agent/workflow/tools/)
