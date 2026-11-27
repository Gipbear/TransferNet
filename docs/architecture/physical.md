# 物理视图

系统在本地 WSL / Linux 工作站运行，以下节点、资源与环境变量映射根据脚本与代码配置整理。

![部署](diagrams/physical-deployment.svg)

<sub>源文件: [physical-deployment.mmd](diagrams/physical-deployment.mmd)</sub>

## 节点与资源

| 节点 | 运行内容 | 资源与端口 |
|---|---|---|
| WSL / Linux 本地主机 | 实验 CLI 与常驻 HTTP 服务 | Conda 环境 `qwen35_unsloth`（Python 3.12）；GPU 托管 LLM 与 TransferNet (推断) |
| 外部知识库 / API | QLever SPARQL、SiliconFlow OpenAI 兼容接口 | 按 `WorkflowConfig` 超时/重试与环境变量按需访问 |

## 配置与密钥

| 配置 / 环境变量 | 读取方 | 说明 |
|---|---|---|
| `experiments/configs/ch{3,4,5}/` | `experiments.ch*`、`WorkflowConfig` | 实验矩阵、检索 Profile 与三路工作流参数 |
| `HF_HUB_OFFLINE`、`TRANSFORMERS_OFFLINE` | `scripts/llm_server.sh`、`kgqa.pfit` | 默认置 `1`，强制走本地 `~/.cache/huggingface/hub` |
| `SILICONFLOW_API_KEY` | `scripts/llm_server.sh`、`eval_checked_batch` | 可选远程校验模型 API 密钥（仅列变量名，无明文） |
| `PATH_RETRIEVE_URL` / `LLM_SERVER_URL` | `kgqa.agent.*`、`web/server.py` | 默认 `http://localhost:8789` 与 `http://localhost:8788` |

## 存储

| 路径 | 内容 | 产生方 → 使用方 |
|---|---|---|
| `data/input/` & `data/resources/` | WebQSP / MetaQA / CWQ QA 数据与实体映射表 | 预处理脚本 → `DatasetAdapter` |
| `data/ckpt/` | TransferNet 训练检查点 | 骨干训练 → `dump_scores` / `graph_server` |
| `data/output/kgqa/` | 得分缓存、SFT 数据集、LoRA adapter 与 Ch5 评测产物 | `ch3` → `ch4` → `ch5` |
