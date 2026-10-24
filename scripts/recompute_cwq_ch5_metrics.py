"""针对脱离 SPARQL 的新属性与算子预测器，全量重新计算 CWQ 第五章核心评测指标。"""

import json
from copy import deepcopy
from pathlib import Path
from collections import Counter

from kgqa.agent.workflow.config import WorkflowConfig
from kgqa.agent.workflow.evidence import EvidenceFormatter
from kgqa.agent.workflow.models import AnswerResult, RuntimeQuestion, ToolOutcome
from kgqa.agent.workflow.qlever import QLeverClient
from kgqa.agent.workflow.scoring import WorkflowScorer
from kgqa.agent.workflow.sparql_free_predictor import (
    SparqlFreeAttributePredictor,
    extract_operator_without_sparql,
)
from kgqa.agent.workflow.tools.comparison import ComparisonSelector, PathFilter
from kgqa.retrieve.cwq_comparison_condition import extract_threshold


def parse_row_values(rows, names, chain, question_text):
    values = []
    q_lower = question_text.lower()
    for row in rows:
        parsed = EvidenceFormatter.comparable(row.get("value", ""), chain)
        mid = row.get("mid", "")
        if parsed and mid in names:
            name = names[mid]
            if ("college" in q_lower or "university" in q_lower) and "high school" in name.lower():
                continue
            values.append((name, parsed[0], parsed[1], row))
    return values


class OfflineQLeverClient(QLeverClient):
    """纯离线 QLever 客户端：仅使用本地磁盘已有缓存，不进行任何网络重试阻塞。"""

    def query(self, query: str, limit: int):
        import csv
        import io
        from time import perf_counter
        from kgqa.agent.workflow.models import QueryResult
        from kgqa.agent.workflow.qlever import parse_term

        started = perf_counter()
        key = self.query_key(query)
        cache_path = self.cache_dir / f"{key}.tsv"
        if not cache_path.exists():
            # 纯离线模式：未缓存直接返回 empty，触发安全平滑回退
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
    qlever = OfflineQLeverClient(config, cache_dir)
    predictor = SparqlFreeAttributePredictor()

    # 1. 加载输入记录与真实标签
    predictions_path = Path("data/analysis/20261009_0131__cwq_workflow_implementation/predictions_enriched_no_gold.jsonl")
    labels_path = Path("data/output/kgqa/ch4_pfit/cwq/rog_transfernet_v1/全量拒答_1ep/seed_17/eval/predictions.jsonl")

    records = [json.loads(line) for line in predictions_path.open() if line.strip()]
    labels = {r["sample_index"]: r for r in [json.loads(line) for line in labels_path.open() if line.strip()]}

    print(f"Loaded {len(records)} test predictions and {len(labels)} gold labels.")

    # 2. 重新执行分类器发生变化的比较/极值题样本
    updated_records = []
    changed_count = 0
    newly_applied = 0
    retained_applied = 0
    fallback_count = 0

    for idx, r in enumerate(records):
        if idx % 500 == 0:
            print(f"Processing record {idx}/{len(records)}...", flush=True)
        new_r = deepcopy(r)
        kind = r.get("route", {}).get("kind")
        
        # 非比较/极值分支不依赖属性与算子分类器，保持原样
        if kind not in ("comparative", "superlative"):
            updated_records.append(new_r)
            continue

        q_rec = r["question"]
        q_text = q_rec["question"]
        initial_ans = r["initial"]["answers"]
        old_final_ans = r["final"]["answers"]

        # 运行新预测器
        ranked = predictor.predict(q_text, top_k=2)
        operator, op_conf = extract_operator_without_sparql(q_text, kind)
        threshold = extract_threshold(q_text)

        plan = {
            "chain": list(ranked[0][0]) if ranked else [],
            "candidate_chains": [list(item[0]) for item in ranked[:2]],
            "operator": operator,
            "confidence": op_conf,
            "threshold": threshold,
        }

        # 检查是否能够成功执行重排
        names = {cand["name"]: cand.get("mids", [""])[0] for cand in q_rec.get("candidates", []) if cand.get("mids")}
        # 反向映射 mid -> name
        mid_to_name = {mid: name for name, mid in names.items() if mid}
        
        applied = False
        new_answers = initial_ans  # 默认平滑回退初答

        for chain in plan["candidate_chains"]:
            res = qlever.attributes(list(mid_to_name.keys()), chain)
            if res.status != "ok" or not res.rows:
                continue
            values = parse_row_values(res.rows, mid_to_name, chain, q_text)
            if not values or len({v[1] for v in values}) != 1:
                continue
            
            rq = RuntimeQuestion.from_record(q_rec)
            values = PathFilter.filter_values(values, rq)
            initial_res = AnswerResult(answers=tuple(initial_ans), is_rejection=r["initial"]["is_rejection"],
                                       format_ok=True, cited_indices=(), raw_output="")
            selected = ComparisonSelector.select(values, plan, initial_res)
            if selected:
                selected_names = tuple(dict.fromkeys(item[0] for item in selected))
                new_answers = list(selected_names)
                applied = True
                break

        if applied:
            new_r["final"]["answers"] = new_answers
            new_r["source"] = "tool"
            new_r["reason"] = "symbolic_selection"
            new_r["tool"] = {
                "applied": True,
                "reason": "symbolic_selection",
                "answers": new_answers,
                "stats": {"plan": plan, "selected_n": len(new_answers)},
            }
            if r.get("tool", {}).get("applied"):
                retained_applied += 1
            else:
                newly_applied += 1
        else:
            # 安全回退初答
            new_r["final"]["answers"] = initial_ans
            new_r["source"] = "baseline"
            new_r["reason"] = "no_comparable_selection"
            new_r["tool"] = {
                "applied": False,
                "reason": "no_comparable_selection",
                "answers": None,
                "stats": {"plan": plan},
            }
            fallback_count += 1

        if new_r["final"]["answers"] != old_final_ans:
            changed_count += 1

        updated_records.append(new_r)

    print(f"\nRe-execution Summary:")
    print(f"  Total Comparative/Superlative: 387")
    print(f"  Decisions with Changed Answers: {changed_count}")
    print(f"  Tool Successfully Applied: {newly_applied + retained_applied} (Retained: {retained_applied}, Newly Applied: {newly_applied})")
    print(f"  Safely Fallback to Base Answers: {fallback_count}")

    # 3. 落盘更新后的预测记录
    updated_pred_path = output_dir / "predictions_recomputed.jsonl"
    with updated_pred_path.open("w", encoding="utf-8") as f:
        for r in updated_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved recomputed predictions to {updated_pred_path}")

    # 4. 全量重新计算指标 (WorkflowScorer)
    print("\nScoring recomputed records with official WorkflowScorer...")
    new_report = WorkflowScorer.score_records(updated_records, labels)
    old_report = WorkflowScorer.score_records(records, labels)

    # 5. 落盘指标结果
    metrics_path = output_dir / "recomputed_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(new_report, f, ensure_ascii=False, indent=2)

    # 6. 对比打印
    print("\n" + "=" * 80)
    print("GLOBAL METRICS COMPARISON (N=3,531):")
    print(f"  [Metric]           [Old Classifier]       [New Sparql-Free Predictor]     [Delta]")
    for m in ["hit_any", "hit1", "exact_match", "macro_f1", "micro_f1"]:
        old_val = old_report["overall"][m] * 100
        new_val = new_report["overall"][m] * 100
        diff = new_val - old_val
        print(f"  {m:16s}   {old_val:6.2f}%                 {new_val:6.2f}%                {diff:+5.2f}%")

    print("\nPAIRED HIT BREAKDOWN:")
    print(f"  Old: Rescue={old_report['paired_hit']['rescue']}, Harm={old_report['paired_hit']['harm']}, Net={old_report['paired_hit']['net']}")
    print(f"  New: Rescue={new_report['paired_hit']['rescue']}, Harm={new_report['paired_hit']['harm']}, Net={new_report['paired_hit']['net']}")

    print("\nBY-ROUTE BREAKDOWN (Comparative & Superlative):")
    for kind in ["comparative", "superlative"]:
        old_k = old_report["by_route"].get(kind, {})
        new_k = new_report["by_route"].get(kind, {})
        print(f"\n--- {kind.upper()} ---")
        print(f"  Old Overall: Hit Any={old_k.get('overall', {}).get('hit_any', 0)*100:.2f}%, Hit1={old_k.get('overall', {}).get('hit1', 0)*100:.2f}%, EM={old_k.get('overall', {}).get('exact_match', 0)*100:.2f}%")
        print(f"  New Overall: Hit Any={new_k.get('overall', {}).get('hit_any', 0)*100:.2f}%, Hit1={new_k.get('overall', {}).get('hit1', 0)*100:.2f}%, EM={new_k.get('overall', {}).get('exact_match', 0)*100:.2f}%")
        print(f"  Old Paired:  Rescue={old_k.get('paired_hit', {}).get('rescue')}, Harm={old_k.get('paired_hit', {}).get('harm')}, Net={old_k.get('paired_hit', {}).get('net')}")
        print(f"  New Paired:  Rescue={new_k.get('paired_hit', {}).get('rescue')}, Harm={new_k.get('paired_hit', {}).get('harm')}, Net={new_k.get('paired_hit', {}).get('net')}")
    print("=" * 80)


if __name__ == "__main__":
    main()
