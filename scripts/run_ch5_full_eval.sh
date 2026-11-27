#!/usr/bin/env bash
# 第五章双数据集 (WebQSP + CWQ) 全量基准评测自动化串行流水线
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

LOG_DIR="${PROJECT_DIR}/data/output/kgqa/ch5_full_eval_logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PIPELINE_LOG="${LOG_DIR}/pipeline_${TIMESTAMP}.log"

echo "==========================================================" | tee -a "${PIPELINE_LOG}"
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 启动第五章全量评测自动化流水线" | tee -a "${PIPELINE_LOG}"
echo "流水线日志: ${PIPELINE_LOG}" | tee -a "${PIPELINE_LOG}"
echo "==========================================================" | tee -a "${PIPELINE_LOG}"

# 确保检索服务运行
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 检查检索服务 (8789)..." | tee -a "${PIPELINE_LOG}"
if curl -s http://127.0.0.1:8789/health | grep -q '"status":"ok"'; then
  echo "[$(date +'%Y-%m-%d %H:%M:%S')] path_retrieve_server 已经在健康运行中" | tee -a "${PIPELINE_LOG}"
else
  PORT_BUSY_ACTION=kill ./scripts/path_retrieve_server.sh restart
fi

# 确保 WebQSP LLM 服务处于健康状态
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 启动 WebQSP 专用 LLM 服务 (8788)..." | tee -a "${PIPELINE_LOG}"
PORT_BUSY_ACTION=kill ADAPTER_PATH="${PROJECT_DIR}/data/output/kgqa/ch4_pfit/webqsp/transfernet_v2/主实验/seed_17/adapter" ./scripts/llm_server.sh restart

echo "----------------------------------------------------------" | tee -a "${PIPELINE_LOG}"
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 【阶段一】开始运行 WebQSP 全量 Benchmark (1,581 题)..." | tee -a "${PIPELINE_LOG}"
echo "----------------------------------------------------------" | tee -a "${PIPELINE_LOG}"

python -m experiments.ch5.run \
  --dataset webqsp \
  --config experiments/configs/ch5/webqsp_v1.json \
  --profile experiments/configs/ch3/webqsp_transfernet_v2.json \
  --phase benchmark \
  --run_tag official_full_run 2>&1 | tee -a "${PIPELINE_LOG}"

echo "[$(date +'%Y-%m-%d %H:%M:%S')] WebQSP 全量 Benchmark 运行完毕！" | tee -a "${PIPELINE_LOG}"

echo "----------------------------------------------------------" | tee -a "${PIPELINE_LOG}"
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 【阶段二】切换 LLM 服务适配器至 CWQ 官方模型..." | tee -a "${PIPELINE_LOG}"
echo "----------------------------------------------------------" | tee -a "${PIPELINE_LOG}"

PORT_BUSY_ACTION=kill ADAPTER_PATH="${PROJECT_DIR}/data/output/kgqa/ch4_pfit/cwq/rog_transfernet_v1/全量拒答_1ep/seed_17/adapter" ./scripts/llm_server.sh restart

echo "----------------------------------------------------------" | tee -a "${PIPELINE_LOG}"
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 【阶段三】开始运行 CWQ 全量 Benchmark (3,531 题)..." | tee -a "${PIPELINE_LOG}"
echo "----------------------------------------------------------" | tee -a "${PIPELINE_LOG}"

python -m experiments.ch5.run \
  --dataset cwq \
  --config experiments/configs/ch5/cwq_workflow_expansion.json \
  --profile experiments/configs/ch3/cwq_rog_transfernet_v1.json \
  --phase benchmark \
  --run_tag official_full_run 2>&1 | tee -a "${PIPELINE_LOG}"

echo "==========================================================" | tee -a "${PIPELINE_LOG}"
echo "[$(date +'%Y-%m-%d %H:%M:%S')] 恭喜大王！WebQSP 与 CWQ 全量正式评测全部圆满完成！" | tee -a "${PIPELINE_LOG}"
echo "==========================================================" | tee -a "${PIPELINE_LOG}"
