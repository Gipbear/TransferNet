"""针对合取题中由于脱离 SPARQL 属性预测器产生变化的样本，在线调用大模型生成并全量重算第五章指标。"""

import csv
import io
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from kgqa.agent.workflow.config import WorkflowConfig
from kgqa.agent.workflow.models import AnswerResult, QueryResult, RuntimeQuestion
from kgqa.agent.workflow.pfit import PfitAnswerer
from kgqa.agent.workflow.qlever import QLeverClient, parse_term
from kgqa.agent.workflow.scoring import WorkflowScorer
from kgqa.agent.workflow.templates import TemplateLibrary
from kgqa.agent.workflow.tools.conjunction import AttributeTagger


class OfflineQLeverClient(QLeverClient):
    """纯离线 QLever 客户端：仅使用本地磁盘已有缓存，不进行任何网络重试阻塞。"""

    def query(self, query: str, limit: int):
        started = perf_counter()
        key = self.query_key(query)
        cache_path = self.cache_dir / f"{key}.tsv"
        if not cache_path.exists():
            return QueryResult("empty", (), key, False, (perf_counter() - started) * 1000, "")

        text = cache_path.read_text(encoding="utf-8", errors="ignore")
        records = list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
        rows = tuple({k.lstrip("?"): parse_term(v or "") for k, v in row.items()} for row in records[:limit])
        status = "truncated" if len(records) > limit else ("ok" if rows else "empty")
        return QueryResult(status, rows, key, True, (perf_counter() - started) * 1000, "")


def main() -> None:
    output_dir = Path("data/analysis/20261024_1715__ch5_sparql_free_recomputation")
    output_dir.mkdir(parents=True, exist_ok=True)

    config_dict = json.load(open("experiments/configs/ch5/cwq_workflow_v1.json"))["workflow"]
    config = WorkflowConfig.from_dict(config_dict)
    cache_dir = Path("data/analysis/20261009_0131__cwq_workflow_implementation/cache")
    qlever = OfflineQLeverClient(config, cache_dir / "qlever")

    lib = TemplateLibrary()
    lib._fit_attributes([])
    tagger = AttributeTagger(config, lib, qlever)

    model_path = "/home/jsh_wsl_smi/.cache/huggingface/hub/models--unsloth--meta-llama-3.1-8b-instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
    adapter_path = "data/output/kgqa/ch4_pfit/cwq/rog_transfernet_v1/全量拒答_1ep/seed_17/adapter"
    cache_pfit = Path("data/output/kgqa/ch5_workflow/cwq/clean_eval/cache/pfit")

    print("Connecting to LLM Server at http://127.0.0.1:8788...")
    answerer = PfitAnswerer(config, model_path, adapter_path, cache_pfit, url="http://127.0.0.1:8788")
    print("Connected successfully. Model and adapter verified.")

    # 1. 加载此前重算的 3,531 条记录 (含已重排的比较题)
    pred_path = output_dir / "predictions_recomputed.jsonl"
    labels_path = Path("data/output/kgqa/ch4_pfit/cwq/rog_transfernet_v1/全量拒答_1ep/seed_17/eval/predictions.jsonl")

    records = [json.loads(line) for line in pred_path.open() if line.strip()]
    labels = {r["sample_index"]: r for r in [json.loads(line) for line in labels_path.open() if line.strip()]}

    print(f"Loaded {len(records)} test records and {len(labels)} golden labels.")

    updated_records = []
    conjunction_llm_calls = 0
    conjunction_retained = 0
    conjunction_new_applied = 0
    conjunction_lost = 0

    for idx, r in enumerate(records):
        new_r = deepcopy(r)
        kind = r.get("route", {}).get("kind")

        if kind != "conjunction":
            updated_records.append(new_r)
            continue

        rq = RuntimeQuestion.from_record(r["question"])
        initial_res = AnswerResult(
            answers=tuple(r["initial"]["answers"]),
            is_rejection=r["initial"]["is_rejection"],
            format_ok=True,
            cited_indices=(),
            raw_output="",
        )

        outcome = tagger.run(rq, initial_res)
        old_tool = r.get("tool", {})
        old_applied = old_tool.get("applied", False)

        if outcome.applied:
            if outcome.answers is not None:
                new_r["final"]["answers"] = list(outcome.answers)
                new_r["source"] = "conjunction"
                new_r["reason"] = outcome.reason
                new_r["tool"] = {
                    "applied": True,
                    "reason": outcome.reason,
                    "answers": list(outcome.answers),
                    "evidence": list(outcome.evidence),
                    "stats": outcome.stats,
                }
            elif outcome.paths:
                # 检查 evidence 是否与原先完全一致
                old_ev = tuple(old_tool.get("evidence", ()))
                if old_applied and tuple(outcome.evidence) == old_ev:
                    # 完全一致，复用原结果
                    conjunction_retained += 1
                else:
                    # 路径发生更新或新增，在线调用 LLM 生成
                    conjunction_llm_calls += 1
                    if not old_applied:
                        conjunction_new_applied += 1
                    print(f"[{conjunction_llm_calls}] Calling LLM for conjunction sample {rq.sample_index}: {rq.question[:60]}...")
                    followup = answerer.answer(rq.question, outcome.paths)
                    if followup.format_ok:
                        new_r["final"]["answers"] = list(followup.answers)
                        new_r["final"]["is_rejection"] = followup.is_rejection
                        new_r["source"] = "conjunction"
                        new_r["reason"] = "numeric_match"
                    else:
                        new_r["final"]["answers"] = list(r["initial"]["answers"])
                        new_r["source"] = "baseline"
                        new_r["reason"] = "followup_error"

                new_r["tool"] = {
                    "applied": True,
                    "reason": outcome.reason,
                    "paths": [p for p in outcome.paths],
                    "evidence": list(outcome.evidence),
                    "stats": outcome.stats,
                }
        else:
            if old_applied:
                conjunction_lost += 1
                new_r["final"]["answers"] = list(r["initial"]["answers"])
                new_r["final"]["is_rejection"] = r["initial"]["is_rejection"]
                new_r["source"] = "baseline"
                new_r["reason"] = outcome.reason
                new_r["tool"] = {
                    "applied": False,
                    "reason": outcome.reason,
                    "answers": None,
                    "stats": outcome.stats,
                }

        updated_records.append(new_r)

    print(f"\nConjunction Execution Summary:")
    print(f"  Retained Identical Tool Matches: {conjunction_retained}")
    print(f"  Newly Applied Matches (LLM Called): {conjunction_new_applied}")
    print(f"  Total LLM Invocations: {conjunction_llm_calls}")
    print(f"  Lost Matches (Safely Fallback to Base): {conjunction_lost}")

    # 3. 落盘更新后的终局预测
    final_pred_path = output_dir / "predictions_final_sparql_free.jsonl"
    with final_pred_path.open("w", encoding="utf-8") as f:
        for r in updated_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved final sparql-free predictions to {final_pred_path}")

    # 同时覆盖 predictions_recomputed.jsonl
    with pred_path.open("w", encoding="utf-8") as f:
        for r in updated_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. 官方评分
    print("\nScoring full records with WorkflowScorer...")
    new_report = WorkflowScorer.score_records(updated_records, labels)
    old_report = WorkflowScorer.score_records(records, labels)

    final_metrics_path = output_dir / "final_sparql_free_metrics.json"
    with final_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(new_report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("ULTIMATE SPARQL-FREE GLOBAL METRICS (N=3,531):")
    print(f"  [Metric]           [Before Conjunction]   [After Full Closure]     [Delta]")
    for m in ["hit_any", "hit1", "exact_match", "macro_f1", "micro_f1"]:
        old_val = old_report["overall"][m] * 100
        new_val = new_report["overall"][m] * 100
        diff = new_val - old_val
        print(f"  {m:16s}   {old_val:6.2f}%                 {new_val:6.2f}%                {diff:+5.2f}%")

    print("\nPAIRED HIT BREAKDOWN:")
    print(f"  Before: Rescue={old_report['paired_hit']['rescue']}, Harm={old_report['paired_hit']['harm']}, Net={old_report['paired_hit']['net']}")
    print(f"  Final : Rescue={new_report['paired_hit']['rescue']}, Harm={new_report['paired_hit']['harm']}, Net={new_report['paired_hit']['net']}")

    print("\nBY-ROUTE BREAKDOWN:")
    for kind in ["composition", "conjunction", "comparative", "superlative"]:
        k_rep = new_report["by_route"].get(kind, {})
        overall = k_rep.get("overall", {})
        paired = k_rep.get("paired_hit", {})
        print(f"  {kind:12s} N={k_rep.get('total_evaluated', 0):4d} | HitAny={overall.get('hit_any', 0)*100:5.2f}% | Hit@1={overall.get('hit1', 0)*100:5.2f}% | Rescue={paired.get('rescue', 0):3d} | Harm={paired.get('harm', 0):2d} | Net={paired.get('net', 0):+4d}")
    print("=" * 80)


if __name__ == "__main__":
    main()
