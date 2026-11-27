# 数据视图

系统以实验章节为单位逐级产出不可变工件，所有运行目录通过 `manifest.json` 记录指纹与配置以便断点续跑。

![数据流](diagrams/data-flow.svg)

<sub>源文件: [data-flow.mmd](diagrams/data-flow.mmd)</sub>

| 数据 / 产物 | 格式 | 位置 | 产生方 | 使用方 |
|---|---|---|---|---|
| 原始 QA 与 KG 图 | `.txt` / `.json` / `.pt` / `.npy` | `data/input/` | 预处理 CLI | `DatasetAdapter`、`dump_scores` |
| 得分缓存（含 `meta`/`samples`） | PyTorch `.pt` | `data/output/kgqa/shared/<ds>/backbones/<bb>/scores/` | `kgqa.retrieve.cli.dump_scores` | `BundleRetriever`、`path_retrieve_server` |
| 检索候选路径集 | JSONL（`mmr_reason_paths`） | `data/output/kgqa/ch3_retrieval/` | `kgqa.retrieve.cli.eval` | `kgqa.pfit.build`、`InputPreparation` |
| PFIT 训练集与适配器 | JSONL + PEFT `adapter/` | `data/output/kgqa/ch4_pfit/` | `kgqa.pfit.build` / `train` | `kgqa.pfit.eval`、`llm_server` |
| Ch5 评测与无金标工作流产物 | JSONL + `summary.json` | `data/output/kgqa/ch5_pv_gac/` | `eval_checked_batch` / `WorkflowRunner` | `score_workflow`、Demo 回放页 |

## 实验与可复现

| 实验 | 配置 | 运行入口 | 产物目录 | 清单文件 |
|---|---|---|---|---|
| Ch3 检索与确认 | `experiments/configs/ch3/` | `python -m experiments.ch3.run` | `data/output/kgqa/ch3_retrieval/` | `run_manifest.json` |
| Ch4 路径监督微调 | `experiments/configs/ch4/` | `python -m experiments.ch4.run` | `data/output/kgqa/ch4_pfit/` | `manifest.json` / `train_manifest.json` |
| Ch5 渐进验证与工作流 | `experiments/configs/ch5/` | `python -m experiments.ch5.run` | `data/output/kgqa/ch5_pv_gac/` | `run_manifest.json` / `preparation_manifest.json` |

## 兼容性

- `.pt` 得分缓存内字段结构（`version`、`meta`、`samples`）与 HTTP `/retrieve`、`/generate` JSON schema 属于跨进程契约，修改须同步更新服务端、客户端与回归测试。
