"""Batch evaluation entrypoint for the checked-batch KGQA agent."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

from kgqa.agent import CheckedBatchAgent, CheckedBatchConfig
from kgqa.agent.common import (
    build_eval_record,
    build_initial_answer_record,
    build_initial_retrieval_record,
    build_reverse_entity_map,
    cited_indices_for_answers,
    compute_answer_metrics,
    compute_faithfulness,
    get_all_path_entities,
    label_golden_indices,
    llm_produced_answers,
    mean_metric,
    record_answer_counts,
    summarize_checked_batch_records,
)
from kgqa.agent.comparison_answer import (
    ComparisonAnswerDecision,
    CWQComparisonAnswerTool,
    apply_comparison_decision,
)
from kgqa.agent.specs import AgentQASample, get_agent_spec
from kgqa.agent.tools import (
    AnswerWithPathsTool,
    PathRetrieveTool,
    RejectedAnswerCheckTool,
)
from kgqa.core.qa_formats import WebQSPQASample
from kgqa.runtime import (
    add_runtime_arguments,
    configure_runtime,
    emit_event,
    update_progress,
)
from kgqa.serving.llm.client import SILICONFLOW_MODEL, LLMClient, SiliconFlowLLMClient

DEFAULT_INPUT_PATHS = {
    "webqsp": "data/input/WebQSP/QA_data/WebQuestionsSP/qa_test_webqsp_fixed_1581.txt",
}
RESULT_FILENAME = "checked_batch_eval.jsonl"
SUMMARY_FILENAME = "checked_batch_eval_summary.json"
INITIAL_RETRIEVAL_FILENAME = "initial_retrieval.jsonl"
INITIAL_ANSWER_FILENAME = "initial_answer.jsonl"


def _default_output_dir(dataset: str) -> str:
    return f"data/output/kgqa/{dataset}/agent/checked_batch_eval_{time.strftime('%Y%m%d_%H%M')}"


def _add_io_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=["webqsp", "metaqa", "cwq"], default="webqsp")
    parser.add_argument("--input", default="", help="QA input file; defaults per dataset")
    parser.add_argument("--output", default="", help="Output directory")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample_index", type=int, default=None)
    parser.add_argument("--sample_indices", default="")
    parser.add_argument("--entity_map", default="", help="ID->name mapping file")
    parser.add_argument("--cwq_comparison_answers", default="")


def _add_retrieval_and_batch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--eta", type=float, default=1.0, help="终点实体分数融合权重 η")
    parser.add_argument("--path_threshold", type=float, default=0.01)
    parser.add_argument("--beam_size", type=int, default=50)
    parser.add_argument("--lambda_val", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--dedupe_tail_paths", action="store_true")
    parser.add_argument("--score_margin", type=float, default=None)
    parser.add_argument("--no_relation_expansion", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--hop_filter", action="store_true")
    parser.add_argument("--no_topic_guard", action="store_true")
    parser.add_argument("--large_answer_expansion", action="store_true")
    parser.add_argument("--expansion_min_answers", type=int, default=8)
    parser.add_argument("--expansion_top_groups", type=int, default=1)
    parser.add_argument("--no_early_stop", action="store_true")
    parser.add_argument("--mixed_stop_ratio", type=float, default=1.0 / 3.0)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--stop_after_no_new_batches", type=int, default=0)
    parser.add_argument("--no_all_wrong_after_answer_stop", action="store_true")


def _add_check_and_server_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--check_mode",
        choices=["reject-answer-list", "hybrid-reject-list", "strict-reject-list"],
        default="reject-answer-list",
    )
    parser.add_argument("--check_max_new_tokens", type=int, default=0)
    parser.add_argument("--check_use_adapter", action="store_true")
    parser.add_argument("--check_constrained_decoding", action="store_true")
    parser.add_argument("--path_retrieve_url", default="http://localhost:8789")
    parser.add_argument("--llm_server_url", default="http://localhost:8788")
    parser.add_argument("--check_backend", choices=["server", "siliconflow"], default="server")
    parser.add_argument("--check_llm_server_url", default="")
    parser.add_argument("--check_siliconflow_model", default=SILICONFLOW_MODEL)
    parser.add_argument("--no_adapter", action="store_true")
    parser.add_argument("--skip_server_check", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="第五章 checked-batch KGQA 智能体评测")
    _add_io_args(parser)
    _add_retrieval_and_batch_args(parser)
    _add_check_and_server_args(parser)
    add_runtime_arguments(parser)
    return parser


def _resolve_output_paths(output: str) -> dict[str, str]:
    output_dir = os.path.splitext(output)[0] if output.endswith(".jsonl") else output
    return {
        "dir": output_dir,
        "records": os.path.join(output_dir, RESULT_FILENAME),
        "summary": os.path.join(output_dir, SUMMARY_FILENAME),
        "initial_retrieval": os.path.join(output_dir, INITIAL_RETRIEVAL_FILENAME),
        "initial_answer": os.path.join(output_dir, INITIAL_ANSWER_FILENAME),
    }


def _load_resumable_records(path: str, sample_items: list[tuple[int, AgentQASample]]) -> dict[int, dict[str, Any]]:
    """读取同一输出目录中已完整写入的样本记录，供中断后续跑复用。"""
    if not os.path.isfile(path):
        return {}
    expected_questions = {idx: sample.question_raw for idx, sample in sample_items}
    records: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            sample_index = record.get("sample_index")
            if sample_index not in expected_questions:
                continue
            if record.get("question_raw") != expected_questions[sample_index]:
                raise ValueError(
                    f"existing output sample {sample_index} does not match current input "
                    f"(line {line_number}); choose a new --output directory"
                )
            records[sample_index] = record
    return records


def _parse_sample_indices(raw_value: str) -> list[int]:
    indices, seen = [], set()
    for item in raw_value.replace(",", " ").split():
        index = int(item)
        if index < 0:
            raise ValueError(f"sample index must be non-negative: {index}")
        if index not in seen:
            indices.append(index)
            seen.add(index)
    return indices


def _requested_sample_indices(args: argparse.Namespace) -> list[int]:
    indices, seen = [], set()
    if args.sample_index is not None:
        if args.sample_index < 0:
            raise ValueError(f"sample_index must be non-negative: {args.sample_index}")
        indices.append(args.sample_index)
        seen.add(args.sample_index)
    for index in _parse_sample_indices(args.sample_indices):
        if index not in seen:
            indices.append(index)
            seen.add(index)
    return indices


def _resolve_check_max_new_tokens(args: argparse.Namespace) -> int:
    return args.check_max_new_tokens if args.check_max_new_tokens > 0 else 48


def _build_check_client(args: argparse.Namespace):
    if args.check_backend == "siliconflow":
        return SiliconFlowLLMClient(model=args.check_siliconflow_model)
    return LLMClient(args.check_llm_server_url or args.llm_server_url)


def _record_sample(sample: AgentQASample) -> WebQSPQASample:
    return WebQSPQASample(
        question_raw=sample.question_raw, question=sample.question,
        topic_mid=sample.topic_id, gold_mids=list(sample.gold_ids),
    )


def _build_comparison_tool(args: argparse.Namespace) -> CWQComparisonAnswerTool | None:
    if not args.cwq_comparison_answers:
        return None
    if args.dataset != "cwq":
        raise ValueError("--cwq_comparison_answers is only valid with --dataset cwq")
    return CWQComparisonAnswerTool(args.cwq_comparison_answers)


def _validate_comparison_resume(
    records: dict[int, dict[str, Any]], tool: CWQComparisonAnswerTool | None,
) -> None:
    expected_artifact = tool.artifact_path if tool is not None else None
    for sample_index, record in records.items():
        trace = record.get("comparison_tool") or {}
        actual = trace.get("artifact_path") if trace.get("enabled") else None
        if actual != expected_artifact:
            raise ValueError(
                f"existing output sample {sample_index} used different comparison answers; choose a new --output directory"
            )


def _comparison_trace(
    tool: CWQComparisonAnswerTool | None, decision: ComparisonAnswerDecision | None, original_answers: list[str],
) -> dict[str, Any]:
    if tool is None or decision is None:
        return {
            "enabled": False, "artifact_path": None, "applied": False,
            "reason": "disabled", "original_answers": list(original_answers),
        }
    return {"enabled": True, "artifact_path": tool.artifact_path, **decision.to_dict(),
            "original_answers": list(original_answers)}


def _select_sample_items(args: argparse.Namespace) -> tuple[str, list[int], list[tuple[int, AgentQASample]]]:
    spec = get_agent_spec(args.dataset)
    input_path = args.input or DEFAULT_INPUT_PATHS.get(args.dataset, "")
    if not input_path:
        raise ValueError(f"--input is required for dataset {args.dataset!r}")
    selected = _requested_sample_indices(args)
    if not selected:
        return input_path, selected, list(enumerate(spec.load_qa(input_path, limit=args.limit)))
    samples = spec.load_qa(input_path, limit=max(selected) + 1)
    missing = [idx for idx in selected if idx >= len(samples)]
    if missing:
        raise ValueError(f"sample_index out of range: {missing[0]}")
    return input_path, selected, [(idx, samples[idx]) for idx in selected]


def _build_agent(args: argparse.Namespace) -> tuple[CheckedBatchAgent, dict[str, set[str]]]:
    path_tool = PathRetrieveTool(
        base_url=args.path_retrieve_url, entity_map_path=args.entity_map or None, dataset=args.dataset,
    )
    answer_tool = AnswerWithPathsTool(
        base_url=args.llm_server_url, default_use_adapter=not args.no_adapter, default_max_new_tokens=args.max_new_tokens,
    )
    check_client = _build_check_client(args)
    check_max_tokens = _resolve_check_max_new_tokens(args)

    def make_check(policy: str) -> RejectedAnswerCheckTool:
        return RejectedAnswerCheckTool(
            client=check_client, default_use_adapter=args.check_use_adapter,
            default_max_new_tokens=check_max_tokens, reject_policy=policy,
            constrained_decoding=args.check_constrained_decoding,
        )

    first_policy = "strict" if args.check_mode == "strict-reject-list" else "loose"
    after_first = make_check("strict") if args.check_mode == "hybrid-reject-list" else None
    if not args.skip_server_check:
        print("path_retrieve:", path_tool.client.health(), flush=True)
        print("llm         :", answer_tool.client.health(), flush=True)
        if args.check_backend != "server" or (args.check_llm_server_url and args.check_llm_server_url != args.llm_server_url):
            print("check_llm   :", check_client.health(), flush=True)
    agent = CheckedBatchAgent(
        path_tool=path_tool, answer_tool=answer_tool,
        check_tool=make_check(first_policy), check_tool_after_first=after_first,
    )
    return agent, build_reverse_entity_map(path_tool.entity_map)


def _agent_config(args: argparse.Namespace, run_sample_index: int | None) -> CheckedBatchConfig:
    return CheckedBatchConfig(
        eta=args.eta, threshold=args.path_threshold, beam_size=args.beam_size,
        lambda_val=args.lambda_val, batch_size=args.batch_size,
        sample_index=run_sample_index, dedupe_tail_paths=args.dedupe_tail_paths,
        score_margin=args.score_margin, enable_relation_expansion=not args.no_relation_expansion,
        hop_filter=args.hop_filter, large_answer_expansion=args.large_answer_expansion,
        drop_topic_self=not args.no_topic_guard, expansion_min_answers=args.expansion_min_answers,
        expansion_top_groups=args.expansion_top_groups, no_early_stop=args.no_early_stop,
        mixed_stop_ratio=args.mixed_stop_ratio, max_batches=args.max_batches or None,
        stop_after_no_new_batches=args.stop_after_no_new_batches or None,
        no_all_wrong_after_answer_stop=args.no_all_wrong_after_answer_stop,
    )


def _eval_one_sample(
    sample_index: int, qa_sample: AgentQASample, agent: CheckedBatchAgent,
    args: argparse.Namespace, comparison_tool: CWQComparisonAnswerTool | None, selected: list[int],
) -> tuple[WebQSPQASample, Any, dict[str, Any]]:
    sample = _record_sample(qa_sample)
    run_idx = qa_sample.sample_index if qa_sample.sample_index is not None else (sample_index if selected else None)
    checked_result = agent.run(sample.question, sample.topic_mid, _agent_config(args, run_idx))
    faith_metrics = compute_faithfulness(
        cited_indices=cited_indices_for_answers(
            set(checked_result.final_accepted_path_indices) | set(checked_result.relation_expanded_path_indices),
            checked_result.raw_mmr_reason_paths, checked_result.pred_answer_disambiguated_mids,
        ),
        golden_indices=label_golden_indices(checked_result.raw_mmr_reason_paths, sample.gold_mids),
        pred_answers=llm_produced_answers(
            checked_result.pred_answer_names, checked_result.pred_answer_disambiguated_mids,
            checked_result.large_answer_expanded_mids,
        ),
        path_entities=get_all_path_entities(checked_result.named_mmr_reason_paths),
    )
    comp_idx = qa_sample.sample_index if qa_sample.sample_index is not None else sample_index
    decision = comparison_tool(comp_idx, sample.question_raw) if comparison_tool is not None else None
    result = apply_comparison_decision(checked_result, decision) if decision is not None else checked_result
    answer_metrics = compute_answer_metrics(result.pred_answer_disambiguated_mids, sample.gold_mids)
    record = build_eval_record(sample_index, sample, result, answer_metrics, faith_metrics)
    trace = _comparison_trace(comparison_tool, decision, checked_result.pred_answer_names)
    record["answer_source"] = "cwq_comparison_tool" if trace["applied"] else "checked_batch"
    record["comparison_tool"] = trace
    record["path_faithfulness_scope"] = (
        "checked_batch_answer_before_override" if trace["applied"] else "final_checked_batch_answer"
    )
    return sample, checked_result, record


def _log_progress(progress_index: int, total: int, sample_index: int,
                  records: list[dict[str, Any]], t_start: float) -> None:
    n = len(records)
    eta_s = (time.monotonic() - t_start) / n * (total - n) if n else 0.0
    counts = record_answer_counts(records[-1])
    print(
        f"[{progress_index + 1}/{total}] sample={sample_index} "
        f"hit1={mean_metric(records, 'hit1'):.4f} hit_any={mean_metric(records, 'hit_any'):.4f} "
        f"P={mean_metric(records, 'precision'):.4f} R={mean_metric(records, 'recall'):.4f} "
        f"macro_f1={mean_metric(records, 'f1'):.4f} "
        f"A/A_ok={counts['model_answer_count']}/{counts['model_correct_count']} "
        f"B/B_ok={counts['cited_answer_count']}/{counts['cited_correct_count']} "
        f"C={counts['golden_answer_count']} batches={mean_metric(records, 'batches_used'):.2f} "
        f"accepted={mean_metric(records, 'accepted_paths_count'):.2f} ETA={time.strftime('%H:%M:%S', time.gmtime(eta_s))}",
        flush=True,
    )


def _build_eval_summary(
    args: argparse.Namespace, input_path: str, output_paths: dict[str, str],
    records: list[dict[str, Any]], selected: list[int],
    comparison_tool: CWQComparisonAnswerTool | None,
) -> dict[str, Any]:
    summary = summarize_checked_batch_records(records)
    summary.update({
        "dataset": args.dataset, "input_path": input_path, "output_dir": output_paths["dir"],
        "output_path": output_paths["records"], "initial_retrieval_path": output_paths["initial_retrieval"],
        "initial_answer_path": output_paths["initial_answer"], "eta": args.eta,
        "path_threshold": args.path_threshold, "beam_size": args.beam_size, "lambda_val": args.lambda_val,
        "batch_size": args.batch_size, "dedupe_tail_paths": args.dedupe_tail_paths,
        "score_margin": args.score_margin, "relation_expansion": not args.no_relation_expansion,
        "check_mode": args.check_mode, "check_backend": args.check_backend,
        "check_llm_server_url": args.check_llm_server_url or args.llm_server_url,
        "check_siliconflow_model": args.check_siliconflow_model if args.check_backend == "siliconflow" else None,
        "check_max_new_tokens": _resolve_check_max_new_tokens(args),
        "check_constrained_decoding": args.check_constrained_decoding,
        "hop_filter": args.hop_filter, "large_answer_expansion": args.large_answer_expansion,
        "expansion_min_answers": args.expansion_min_answers, "expansion_top_groups": args.expansion_top_groups,
        "no_early_stop": args.no_early_stop, "mixed_stop_ratio": args.mixed_stop_ratio,
        "max_batches": args.max_batches or None, "stop_after_no_new_batches": args.stop_after_no_new_batches or None,
        "no_all_wrong_after_answer_stop": args.no_all_wrong_after_answer_stop,
        "sample_index": args.sample_index, "sample_indices": selected,
        "cwq_comparison_answers": comparison_tool.artifact_path if comparison_tool else None,
        "comparison_override_count": sum(bool((r.get("comparison_tool") or {}).get("applied")) for r in records),
        "comparison_fallback_count": sum(
            bool((r.get("comparison_tool") or {}).get("enabled"))
            and not bool((r.get("comparison_tool") or {}).get("applied"))
            for r in records
        ),
    })
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    comparison_tool = _build_comparison_tool(args)
    input_path, selected, sample_items = _select_sample_items(args)
    output_paths = _resolve_output_paths(args.output or _default_output_dir(args.dataset))
    os.makedirs(output_paths["dir"], exist_ok=True)
    run_dir = configure_runtime(
        args, command="第五章渐进验证评测", fallback_run_dir=output_paths["dir"],
        manifest={"dataset": args.dataset, "input": input_path, "output": output_paths["dir"],
                  "check_mode": args.check_mode, "beam_size": args.beam_size, "lambda_val": args.lambda_val,
                  "batch_size": args.batch_size,
                  "cwq_comparison_answers": comparison_tool.artifact_path if comparison_tool else None},
    )
    existing = _load_resumable_records(output_paths["records"], sample_items)
    _validate_comparison_resume(existing, comparison_tool)
    agent, rev_entity_map = _build_agent(args)
    total, records, t_start = len(sample_items), [], time.monotonic()
    mode = "a" if existing else "w"
    if existing:
        print(f"[resume] reusing {len(existing)} completed samples", flush=True)
    update_progress(run_dir, completed=len(existing), total=total, phase="渐进验证评测")
    with open(output_paths["records"], mode, encoding="utf-8") as out_f, open(
        output_paths["initial_retrieval"], mode, encoding="utf-8"
    ) as ret_f, open(output_paths["initial_answer"], mode, encoding="utf-8") as ans_f:
        for idx, (sample_index, qa_sample) in enumerate(sample_items):
            if sample_index in existing:
                records.append(existing[sample_index])
                continue
            sample, checked_result, record = _eval_one_sample(
                sample_index, qa_sample, agent, args, comparison_tool, selected,
            )
            records.append(record)
            for fh, payload in (
                (out_f, record),
                (ret_f, build_initial_retrieval_record(sample, checked_result)),
                (ans_f, build_initial_answer_record(sample_index, sample, checked_result, args.batch_size, rev_entity_map)),
            ):
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                fh.flush()
            if (idx + 1) % 10 == 0 or idx == 0:
                _log_progress(idx, total, sample_index, records, t_start)
            if len(records) % max(1, args.progress_interval) == 0:
                update_progress(run_dir, completed=len(records), total=total, phase="渐进验证评测")
    summary = _build_eval_summary(args, input_path, output_paths, records, selected, comparison_tool)
    with open(output_paths["summary"], "w", encoding="utf-8") as summary_handle:
        json.dump(summary, summary_handle, ensure_ascii=False, indent=2)
    update_progress(run_dir, completed=len(records), total=total, status="completed", phase="渐进验证评测")
    emit_event(run_dir, "phase_end", phase="渐进验证评测", samples=len(records))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
