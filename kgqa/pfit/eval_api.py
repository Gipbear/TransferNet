"""OpenAI 兼容 API 版路径监督评测。

与 kgqa.pfit.eval 的差异只有"谁来生成":提示词构造、输出解析、逐样本指标和汇总
全部复用同一批函数,产物 schema 也一致,可直接与本地评测结果同口径比较。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from kgqa.core.answer_metrics import (
    compute_answer_metrics,
    compute_faithfulness,
    label_golden_indices,
)
from kgqa.core.entity_map import get_all_path_entities
from kgqa.pfit.contracts import PfitApiEvalConfig
from kgqa.pfit.eval import summarize, truncate_paths_by_score
from kgqa.pfit.formats import build_user_content
from kgqa.pfit.parsing import build_prediction_record, parse_output
from kgqa.pfit.specs import get_pfit_spec
from kgqa.runtime import (
    add_runtime_arguments,
    configure_runtime,
    emit_event,
    update_progress,
)

DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"


def call_chat(cfg: PfitApiEvalConfig, api_key: str, messages: list) -> tuple[str, dict]:
    """返回 (正文, usage)。失败重试用指数退避 + 抖动。"""
    import requests

    payload = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "enable_thinking": cfg.enable_thinking,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(cfg.max_retries + 1):
        try:
            r = requests.post(f"{cfg.base_url}/chat/completions", json=payload,
                              headers=headers, timeout=cfg.timeout)
            if r.status_code == 200:
                d = r.json()
                return (d["choices"][0]["message"].get("content") or ""), d.get("usage", {})
            if r.status_code not in (408, 429, 500, 502, 503, 504):
                return "", {"error": f"HTTP {r.status_code}: {r.text[:200]}"}
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
        if attempt < cfg.max_retries:
            time.sleep(min(2 ** attempt, 20) + random.random())
    return "", {"error": f"重试 {cfg.max_retries} 次仍失败: {last_err}"}


def _build_api_messages(sample: dict, spec, system_prompt: str, cfg: PfitApiEvalConfig) -> tuple[list, list]:
    question = spec.clean_question(sample.get("question", ""), sample.get("topics", []))
    mmr_paths = truncate_paths_by_score(sample.get("mmr_reason_paths", []), cfg.max_paths)
    paths_with_meta = [(p.get("path", []), p.get("log_score", 0.0), i + 1) for i, p in enumerate(mmr_paths)]
    user_content = build_user_content(paths_with_meta, question, show_score=False, path_format=cfg.path_format)
    return ([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}], mmr_paths)


def _score_api_sample(sample: dict, mmr_paths: list, raw: str, fmt: str) -> dict:
    golden = sample.get("golden", [])
    parsed = parse_output(raw, fmt)
    golden_indices = label_golden_indices(mmr_paths, golden)
    path_entities = get_all_path_entities(mmr_paths)
    answer_m = compute_answer_metrics(parsed["answers"], golden)
    faith_m = compute_faithfulness(parsed["cited_indices"], golden_indices, parsed["answers"], path_entities)
    return build_prediction_record(
        sample, raw_text=raw, parsed=parsed,
        golden_indices=golden_indices, answer_m=answer_m, faith_m=faith_m,
    )


def run_eval_api(cfg: PfitApiEvalConfig) -> dict:
    """运行 OpenAI 兼容 API 评测并写出 predictions.jsonl 与 summary.json。"""
    api_key = os.environ.get(cfg.api_key_env, "").strip()
    if not api_key:
        raise ValueError(f"环境变量 {cfg.api_key_env} 未设置")
    spec = get_pfit_spec(cfg.dataset)
    if spec.entity_map_path:
        raise ValueError(f"{cfg.dataset} 需要 MID→Name 映射,本 API 评测器暂不支持;请用 kgqa.pfit.eval 本地评测")
    system_prompt = open(cfg.system_prompt_file, encoding="utf-8").read().strip()
    if not system_prompt:
        raise ValueError(f"system prompt 文件为空: {cfg.system_prompt_file}")

    with open(cfg.input_path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if cfg.limit > 0:
        samples = samples[:cfg.limit]

    eval_dir = os.path.join(cfg.exp_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    done, usages = [0], []

    def work(sample: dict) -> dict:
        messages, mmr_paths = _build_api_messages(sample, spec, system_prompt, cfg)
        raw, usage = call_chat(cfg, api_key, messages)
        done[0] += 1
        usages.append(usage)
        if done[0] % 25 == 0 or done[0] == len(samples):
            update_progress(cfg.run_dir, completed=done[0], total=len(samples),
                            status="running", phase="API 路径监督评测")
        return _score_api_sample(sample, mmr_paths, raw, cfg.fmt)

    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        results = list(pool.map(work, samples))

    with open(os.path.join(eval_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = summarize(results, group_by_hop=spec.group_by_hop)
    summary["api"] = {
        "model": cfg.model, "base_url": cfg.base_url, "enable_thinking": cfg.enable_thinking,
        "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
        "system_prompt_file": os.path.abspath(cfg.system_prompt_file),
        "failed_calls": sum(1 for u in usages if "error" in u),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usages),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usages),
    }
    with open(os.path.join(eval_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def build_parser():
    p = argparse.ArgumentParser(description="API 版路径监督评测(与本地 eval 同口径)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--system_prompt_file", required=True)
    p.add_argument("--format", default="v2", dest="fmt")
    p.add_argument("--path_format", default="chain")
    p.add_argument("--entity_repr", default=None)
    p.add_argument("--base_url", default=DEFAULT_BASE_URL)
    p.add_argument("--api_key_env", default="SILICONFLOW_API_KEY", help="读取密钥的环境变量名;密钥不接受命令行传入")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max_paths", type=int, default=0, help="按检索得分保留前 N 条路径(≤0=不截断)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--enable_thinking", action="store_true")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--max_retries", type=int, default=4)
    add_runtime_arguments(p)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    run_dir = a.run_dir or a.exp_dir
    configure_runtime(a, command="API 路径监督评测",
                      manifest={"dataset": a.dataset, "input": a.input, "model": a.model})
    cfg = PfitApiEvalConfig(
        dataset=a.dataset, input_path=a.input, exp_dir=a.exp_dir, model=a.model,
        system_prompt_file=a.system_prompt_file, fmt=a.fmt, path_format=a.path_format,
        entity_repr=a.entity_repr, base_url=a.base_url, api_key_env=a.api_key_env,
        limit=a.limit, max_paths=a.max_paths, concurrency=a.concurrency,
        max_tokens=a.max_tokens, temperature=a.temperature, enable_thinking=a.enable_thinking,
        timeout=a.timeout, max_retries=a.max_retries, run_dir=str(run_dir),
    )
    summary = run_eval_api(cfg)
    update_progress(run_dir, completed=1, total=1, status="completed", phase="API 路径监督评测")
    emit_event(run_dir, "phase_end", phase="API 路径监督评测")
    print(json.dumps(summary.get("overall", summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
