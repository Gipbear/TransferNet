# 进程视图

实验编排通过子进程拉起离线批任务，Ch5 推理与展示页通过 HTTP 调用三个常驻模型/检索服务。

![运行时进程](diagrams/process-runtime.svg)

<sub>源文件: [process-runtime.mmd](diagrams/process-runtime.mmd)</sub>

## 进程与通信

| 进程 / 服务 | 启动方式 | 通信 | 并发模型 |
|---|---|---|---|
| `path_retrieve_server` | `./scripts/path_retrieve_server.sh start` | HTTP `0.0.0.0:8789` | Uvicorn 常驻进程 |
| `llm_server` | `./scripts/llm_server.sh start` | HTTP `0.0.0.0:8788` | Uvicorn + 微批推理（默认 `MAX_BATCH_SIZE=4`） |
| `graph_server` | `python -m kgqa.serving.graph_server` | HTTP `127.0.0.1:8791` | FastAPI 单进程 |
| `kgqa.agent.web.server` | `python -m kgqa.agent.web.server` | HTTP `127.0.0.1:8000` (推断) | FastAPI + 静态前端 |
| `experiments.ch3/4/5` | `python -m experiments.ch<N>.run` | 子进程 + 文件读写 | 串行编排，Ch5 支持断点续跑 |
| `WorkflowRunner` | `python -m kgqa.agent.cli.run_workflow` | HTTP + 文件锁 `.predictions.lock` | `ThreadPoolExecutor`（默认 4 workers） |

## 注意事项

- 常驻服务启动后优先通过 `PathRetrieveClient` / `LLMClient` 复用，避免重复加载大模型与全量 KG。
- 端口冲突可通过 `PORT_BUSY_ACTION=kill` 或脚本自动清理后重启。
