"""Batch-and-check KGQA agent using cached path retrieval."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from kgqa.agent.common import (
    build_reverse_entity_map,
    expand_pred_answers_with_path_constraint,
    tail_from_path_dict,
)
from kgqa.agent.tools import (
    AnswerWithPathsTool,
    PathRetrieveTool,
    PathRetrieveToolResult,
    RejectedAnswerCheckTool,
)
from kgqa.core.answer_metrics import norm_entity


@dataclass(frozen=True)
class CheckedBatchConfig:
    """Checked-batch 问答智能体的单题运行配置。"""

    eta: float = 1.0
    threshold: float = 0.01
    beam_size: int = 50
    lambda_val: float = 0.2
    batch_size: int = 20
    use_adapter: bool | None = None
    max_new_tokens: int | None = None
    check_use_adapter: bool | None = None
    check_max_new_tokens: int | None = None
    sample_index: int | None = None
    dedupe_tail_paths: bool = False
    score_margin: float | None = None
    enable_relation_expansion: bool = True
    hop_filter: bool = False
    large_answer_expansion: bool = False
    kg_group_tails: dict[str, list[str]] | None = None
    expansion_min_answers: int = 8
    expansion_top_groups: int = 1
    no_early_stop: bool = False
    mixed_stop_ratio: float | None = 1.0 / 3.0
    max_batches: int | None = None
    stop_after_no_new_batches: int | None = None
    no_all_wrong_after_answer_stop: bool = False
    drop_topic_self: bool = True
    expansion_guard: Callable[[str], bool] | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.mixed_stop_ratio is not None and self.mixed_stop_ratio < 0:
            raise ValueError("mixed_stop_ratio must be non-negative or None")
        if self.max_batches is not None and self.max_batches <= 0:
            raise ValueError("max_batches must be positive or None")
        if self.stop_after_no_new_batches is not None and self.stop_after_no_new_batches <= 0:
            raise ValueError("stop_after_no_new_batches must be positive or None")

    @classmethod
    def from_config(cls, config: CheckedBatchConfig | None = None, **overrides: Any) -> CheckedBatchConfig:
        base = config or cls()
        if not overrides:
            return base
        valid = {item.name for item in fields(cls)}
        unknown = set(overrides) - valid
        if unknown:
            raise TypeError(f"未知 CheckedBatchConfig 字段: {sorted(unknown)}")
        return replace(base, **overrides)


@dataclass(frozen=True)
class CheckedBatchIteration:
    """Trace for one checked path batch."""

    batch_index: int
    batch_start_rank: int
    batch_end_rank: int
    batch_size: int
    local_cited_path_indices: list[int]
    global_cited_path_indices: list[int]
    accepted_path_indices: list[int]
    batch_status: str
    answer_prompt: str
    raw_llm_output: str
    answer_names: list[str]
    format_ok: bool
    used_adapter: bool
    answer_tokens_generated: int
    answer_elapsed_ms: float
    path_check: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckedBatchAgentResult:
    """End-to-end result for the checked batch QA flow."""

    question: str
    topic_mid: str
    hop: int
    raw_topics: list[str]
    named_topics: list[str]
    raw_mmr_reason_paths: list[dict[str, Any]]
    named_mmr_reason_paths: list[dict[str, Any]]
    raw_prediction: dict[str, float]
    named_prediction: dict[str, float]
    iterations: list[CheckedBatchIteration] = field(default_factory=list)
    final_accepted_path_indices: list[int] = field(default_factory=list)
    cited_path_indices: list[int] = field(default_factory=list)
    pred_answer_names: list[str] = field(default_factory=list)
    pred_answer_expanded_mids: list[str] = field(default_factory=list)
    pred_answer_disambiguated_mids: list[str] = field(default_factory=list)
    relation_expanded_path_indices: list[int] = field(default_factory=list)
    large_answer_expanded_mids: list[str] = field(default_factory=list)
    # 检索期算出的"(topic, 关系组) → 全 KG 尾"(prediction 过滤后),供离线回放复现
    group_tails: dict[str, list[str]] = field(default_factory=dict)
    batches_used: int = 0
    checked_paths_count: int = 0
    accepted_paths_count: int = 0
    final_answer_count: int = 0
    stop_reason: str = "path_exhausted"
    format_ok: bool = True
    used_adapter: bool = True
    tokens_generated: int = 0
    answer_tokens_generated: int = 0
    check_tokens_generated: int = 0
    retrieval_elapsed_ms: float = 0.0
    llm_elapsed_ms: float = 0.0
    check_elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["iterations"] = [item.to_dict() for item in self.iterations]
        return data


def _path_entity_sequence(path_dict: dict[str, Any]) -> list[str]:
    edges = path_dict.get("path", [])
    if not edges:
        return []
    entities = [str(edges[0][0])]
    for edge in edges:
        if len(edge) < 3:
            continue
        head, tail = str(edge[0]), str(edge[2])
        if norm_entity(entities[-1]) != norm_entity(head):
            entities.append(head)
        entities.append(tail)
    return entities


def _answer_pair_from_paths(
    named_path_dict: dict[str, Any],
    raw_path_dict: dict[str, Any] | None,
    *,
    answer_names: list[str],
) -> tuple[str, str]:
    raw_path_dict = raw_path_dict or named_path_dict
    named_answer = tail_from_path_dict(named_path_dict)
    raw_answer = tail_from_path_dict(raw_path_dict)
    answer_keys = {norm_entity(answer) for answer in answer_names if norm_entity(answer)}
    if not answer_keys:
        return named_answer, raw_answer

    named_entities = _path_entity_sequence(named_path_dict)
    raw_entities = _path_entity_sequence(raw_path_dict)
    for offset, named_entity in list(enumerate(named_entities))[1:] + list(enumerate(named_entities))[:1]:
        if norm_entity(named_entity) not in answer_keys:
            continue
        raw_entity = raw_entities[offset] if offset < len(raw_entities) else named_entity
        return named_entity, raw_entity
    return named_answer, raw_answer


def _tail_entity_count(paths: list[dict[str, Any]]) -> int:
    return len({norm_entity(tail_from_path_dict(path)) for path in paths if tail_from_path_dict(path)})


def _tail_entity_count_for_indices(raw_paths: list[dict[str, Any]], indices: set[int]) -> int:
    tails: set[str] = set()
    for index in indices:
        if 0 <= index - 1 < len(raw_paths):
            tail = tail_from_path_dict(raw_paths[index - 1])
            if tail:
                tails.add(norm_entity(tail))
    return len(tails)


def _dedupe_paths_by_tail(
    raw_paths: list[dict[str, Any]], named_paths: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    deduped_raw, deduped_named, seen_tails = [], [], set()
    for raw_path, named_path in zip(raw_paths, named_paths):
        raw_tail = norm_entity(tail_from_path_dict(raw_path))
        if raw_tail:
            if raw_tail in seen_tails:
                continue
            seen_tails.add(raw_tail)
        deduped_raw.append(raw_path)
        deduped_named.append(named_path)
    return deduped_raw, deduped_named


def _relation_sequence_from_path(path_dict: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(edge[1]) for edge in path_dict.get("path", [])
        if isinstance(edge, (list, tuple)) and len(edge) >= 2
    )


def _classify_batch(batch_size: int, accepted_count: int) -> str:
    if accepted_count == 0:
        return "all_wrong"
    if accepted_count == batch_size:
        return "all_correct"
    return "mixed"


def _prediction_mid_set(prediction: dict[str, float]) -> set[str]:
    return {norm_entity(mid) for mid in prediction if norm_entity(str(mid))}


@dataclass
class _CheckedBatchState:
    iterations: list[CheckedBatchIteration] = field(default_factory=list)
    cited_indices: list[int] = field(default_factory=list)
    accepted_indices: list[int] = field(default_factory=list)
    relation_expanded_indices: list[int] = field(default_factory=list)
    final_names: list[str] = field(default_factory=list)
    final_mids: list[str] = field(default_factory=list)
    seen_answer_keys: set[str] = field(default_factory=set)
    large_answer_expanded_mids: list[str] = field(default_factory=list)
    answer_tokens: int = 0
    check_tokens: int = 0
    answer_elapsed_ms: float = 0.0
    check_elapsed_ms: float = 0.0
    stop_reason: str = "path_exhausted"


@dataclass(frozen=True)
class _RunContext:
    question: str
    topic_mid: str
    cfg: CheckedBatchConfig
    retrieval: PathRetrieveToolResult
    raw_paths: list[dict[str, Any]]
    named_paths: list[dict[str, Any]]
    raw_prediction_mids: set[str]
    group_tails: dict[str, list[str]]


class CheckedBatchAgent:
    """Retrieve top paths, answer in batches, and keep checked path tails."""

    def __init__(
        self,
        *,
        path_tool: PathRetrieveTool,
        answer_tool: AnswerWithPathsTool,
        check_tool: RejectedAnswerCheckTool,
        check_tool_after_first: RejectedAnswerCheckTool | None = None,
    ) -> None:
        self.path_tool = path_tool
        self.answer_tool = answer_tool
        self.check_tool = check_tool
        self.check_tool_after_first = check_tool_after_first
        self.entity_map = path_tool.entity_map
        self.reverse_entity_map = build_reverse_entity_map(self.entity_map)

    def run(
        self,
        question: str,
        topic_mid: str,
        config: CheckedBatchConfig | None = None,
        **overrides: Any,
    ) -> CheckedBatchAgentResult:
        cfg = CheckedBatchConfig.from_config(config, **overrides)
        retrieval = self.path_tool(
            question, topic_mid, eta=cfg.eta, threshold=cfg.threshold,
            beam_size=cfg.beam_size, lambda_val=cfg.lambda_val, sample_index=cfg.sample_index,
        )
        group_tails = getattr(retrieval, "group_tails", None) or cfg.kg_group_tails or {}
        raw_paths, named_paths = retrieval.raw_mmr_reason_paths, retrieval.named_mmr_reason_paths
        if cfg.dedupe_tail_paths:
            raw_paths, named_paths = _dedupe_paths_by_tail(raw_paths, named_paths)
        ctx = _RunContext(
            question=question, topic_mid=topic_mid, cfg=cfg, retrieval=retrieval,
            raw_paths=raw_paths, named_paths=named_paths,
            raw_prediction_mids=_prediction_mid_set(retrieval.raw_prediction),
            group_tails=group_tails,
        )
        state = self._run_batches(ctx)
        self._postprocess_state(state, ctx)
        return self._build_result(state, ctx)

    def _run_batches(self, ctx: _RunContext) -> _CheckedBatchState:
        cfg, state, no_new_batches = ctx.cfg, _CheckedBatchState(), 0
        for start in range(0, len(ctx.named_paths), cfg.batch_size):
            if not ctx.named_paths[start : start + cfg.batch_size]:
                break
            prev_count = len(state.seen_answer_keys)
            batch_status, accepted_cnt, batch_cnt = self._run_checked_batch(ctx, start, state)
            no_new_batches = no_new_batches + 1 if len(state.seen_answer_keys) == prev_count else 0
            more_paths = start + cfg.batch_size < len(ctx.named_paths)
            stop = self._stop_reason(
                cfg, state, (start, batch_status, accepted_cnt, batch_cnt, no_new_batches, more_paths),
            )
            if stop:
                state.stop_reason = stop
                break
        return state

    def _stop_reason(self, cfg: CheckedBatchConfig, state: _CheckedBatchState, batch_info: tuple) -> str | None:
        start, batch_status, accepted_cnt, batch_cnt, no_new_batches, more_paths = batch_info
        if cfg.max_batches is not None and len(state.iterations) >= cfg.max_batches and more_paths:
            return "max_batches"
        if (not cfg.no_early_stop and cfg.mixed_stop_ratio is not None
                and batch_status == "mixed" and accepted_cnt <= batch_cnt * cfg.mixed_stop_ratio):
            return "mixed"
        if cfg.stop_after_no_new_batches is not None and no_new_batches >= cfg.stop_after_no_new_batches and more_paths:
            return "no_new_answers"
        if (not cfg.no_all_wrong_after_answer_stop and self.check_tool_after_first is not None
                and start > 0 and batch_status == "all_wrong" and state.accepted_indices):
            return "all_wrong_after_answer"
        return None

    def _run_checked_batch(self, ctx: _RunContext, start: int, state: _CheckedBatchState) -> tuple[str, int, int]:
        cfg = ctx.cfg
        batch_named = ctx.named_paths[start : start + cfg.batch_size]
        batch_raw = ctx.raw_paths[start : start + cfg.batch_size]
        answer = self.answer_tool(ctx.question, batch_named, use_adapter=cfg.use_adapter, max_new_tokens=cfg.max_new_tokens)
        state.answer_tokens += answer.tokens_generated
        state.answer_elapsed_ms += answer.elapsed_ms

        check_tool = self.check_tool_after_first if (state.iterations and self.check_tool_after_first) else self.check_tool
        check = check_tool(
            ctx.question, batch_named, cited_path_indices=answer.cited_path_indices,
            raw_paths=batch_raw, use_adapter=cfg.check_use_adapter, max_new_tokens=cfg.check_max_new_tokens,
        )
        state.check_tokens += check.total_tokens_generated
        state.check_elapsed_ms += check.total_elapsed_ms

        global_cited = [start + i for i in check.cited_path_indices]
        global_accepted = [start + i for i in check.accepted_path_indices]
        self._record_checked_paths(global_cited, global_accepted, ctx, answer.answer_names, state)
        expanded = self._add_relation_expanded_answers(
            global_cited, global_accepted, ctx, answer.answer_names, state
        ) if cfg.enable_relation_expansion else []
        accepted_set = set(global_accepted) | set(expanded)
        batch_status = _classify_batch(len(batch_named), len(accepted_set))
        state.iterations.append(CheckedBatchIteration(
            batch_index=len(state.iterations) + 1, batch_start_rank=start + 1,
            batch_end_rank=start + len(batch_named), batch_size=len(batch_named),
            local_cited_path_indices=check.cited_path_indices, global_cited_path_indices=global_cited,
            accepted_path_indices=global_accepted, batch_status=batch_status,
            answer_prompt=answer.prompt, raw_llm_output=answer.raw_output,
            answer_names=answer.answer_names, format_ok=answer.format_ok, used_adapter=answer.used_adapter,
            answer_tokens_generated=answer.tokens_generated, answer_elapsed_ms=answer.elapsed_ms,
            path_check=check.to_dict(),
        ))
        return batch_status, _tail_entity_count_for_indices(ctx.raw_paths, accepted_set), _tail_entity_count(batch_raw)

    def _record_checked_paths(
        self, global_cited: list[int], global_accepted: list[int],
        ctx: _RunContext, answer_names: list[str], state: _CheckedBatchState,
    ) -> None:
        for idx in global_cited:
            if idx not in state.cited_indices:
                state.cited_indices.append(idx)
        state.accepted_indices.extend(global_accepted)
        for idx in global_accepted:
            raw_path = ctx.raw_paths[idx - 1] if idx - 1 < len(ctx.raw_paths) else None
            named_ans, raw_ans = _answer_pair_from_paths(ctx.named_paths[idx - 1], raw_path, answer_names=answer_names)
            self._append_final_answer(named_ans, raw_ans, state)

    def _add_relation_expanded_answers(
        self, global_cited: list[int], global_accepted: list[int],
        ctx: _RunContext, answer_names: list[str], state: _CheckedBatchState,
    ) -> list[int]:
        accepted_set = set(global_accepted)
        accepted_seqs = {
            _relation_sequence_from_path(ctx.raw_paths[idx - 1])
            for idx in accepted_set if 0 < idx <= len(ctx.raw_paths)
        }
        accepted_seqs.discard(())
        expanded: list[int] = []
        for idx in global_cited:
            if idx in accepted_set or not (0 < idx <= len(ctx.raw_paths)):
                continue
            if _relation_sequence_from_path(ctx.raw_paths[idx - 1]) not in accepted_seqs:
                continue
            named_ans, raw_ans = _answer_pair_from_paths(
                ctx.named_paths[idx - 1], ctx.raw_paths[idx - 1], answer_names=answer_names,
            )
            if norm_entity(raw_ans) not in ctx.raw_prediction_mids:
                continue
            expanded.append(idx)
            state.relation_expanded_indices.append(idx)
            self._append_final_answer(named_ans, raw_ans, state)
        return expanded

    @staticmethod
    def _append_final_answer(named_answer: str, raw_answer: str, state: _CheckedBatchState) -> None:
        dedupe_key = norm_entity(raw_answer or named_answer)
        if not dedupe_key or dedupe_key in state.seen_answer_keys:
            return
        state.seen_answer_keys.add(dedupe_key)
        state.final_names.append(named_answer)
        state.final_mids.append(raw_answer or named_answer)

    @staticmethod
    def _support_paths(state: _CheckedBatchState, raw_paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            raw_paths[idx - 1]
            for idx in dict.fromkeys(state.accepted_indices + state.relation_expanded_indices)
            if 0 < idx <= len(raw_paths)
        ]

    @staticmethod
    def _keep_final_answers(state: _CheckedBatchState, kept_pairs: list[tuple[str, str]]) -> None:
        if not kept_pairs:
            return
        state.final_names = [name for name, _ in kept_pairs]
        state.final_mids = [mid for _, mid in kept_pairs]

    def _apply_hop_filter(self, state: _CheckedBatchState, raw_paths: list[dict[str, Any]], hop: int) -> None:
        if not state.final_mids:
            return
        mid_seq_lens: dict[str, set[int]] = {}
        for path_dict in self._support_paths(state, raw_paths):
            key = norm_entity(tail_from_path_dict(path_dict))
            seq = _relation_sequence_from_path(path_dict)
            if key and seq:
                mid_seq_lens.setdefault(key, set()).add(len(seq))
        self._keep_final_answers(
            state,
            [(n, m) for n, m in zip(state.final_names, state.final_mids) if hop in mid_seq_lens.get(norm_entity(m), {hop})],
        )

    def _apply_score_margin(self, state: _CheckedBatchState, raw_paths: list[dict[str, Any]], margin: float | None) -> None:
        if margin is None or not state.final_mids:
            return
        answer_score: dict[str, float] = {}
        for path_dict in self._support_paths(state, raw_paths):
            mid = norm_entity(tail_from_path_dict(path_dict))
            if mid:
                answer_score[mid] = max(answer_score.get(mid, float("-inf")), float(path_dict.get("log_score", float("-inf"))))
        scores = [answer_score.get(norm_entity(mid), float("-inf")) for mid in state.final_mids]
        top = max(scores)
        if top == float("-inf"):
            return
        self._keep_final_answers(
            state, [(n, m) for n, m, s in zip(state.final_names, state.final_mids, scores) if s >= top - margin]
        )

    def _apply_large_answer_expansion(self, state: _CheckedBatchState, ctx: _RunContext) -> None:
        cfg = ctx.cfg
        if not ctx.group_tails or not state.final_mids or len(state.final_mids) < cfg.expansion_min_answers:
            return
        if cfg.expansion_guard is not None and cfg.expansion_guard(ctx.question):
            return
        final_keys = {norm_entity(mid) for mid in state.final_mids}
        seq_counts: Counter[tuple[str, ...]] = Counter()
        for path_dict in self._support_paths(state, ctx.raw_paths):
            seq = _relation_sequence_from_path(path_dict)
            if seq and norm_entity(tail_from_path_dict(path_dict)) in final_keys:
                seq_counts[seq] += 1
        if not seq_counts:
            return
        prediction_keys = ctx.raw_prediction_mids
        for winning_seq, _ in seq_counts.most_common(cfg.expansion_top_groups):
            for mid in ctx.group_tails.get("|".join((ctx.topic_mid, *winning_seq)), []):
                mid_str, key = str(mid), norm_entity(str(mid))
                if not key or key not in prediction_keys or key in state.seen_answer_keys:
                    continue
                state.seen_answer_keys.add(key)
                state.final_names.append(self.entity_map.get(mid_str, mid_str))
                state.final_mids.append(mid_str)
                state.large_answer_expanded_mids.append(mid_str)

    @staticmethod
    def _drop_topic_self_answers(state: _CheckedBatchState, topic_mid: str) -> None:
        topic_key = norm_entity(topic_mid)
        if not topic_key or not state.final_mids:
            return
        kept = [(n, m) for n, m in zip(state.final_names, state.final_mids) if norm_entity(m) != topic_key]
        state.final_names = [n for n, _ in kept]
        state.final_mids = [m for _, m in kept]
        state.large_answer_expanded_mids = [m for m in state.large_answer_expanded_mids if norm_entity(m) != topic_key]

    def _postprocess_state(self, state: _CheckedBatchState, ctx: _RunContext) -> None:
        if ctx.cfg.hop_filter:
            self._apply_hop_filter(state, ctx.raw_paths, ctx.retrieval.hop)
        self._apply_score_margin(state, ctx.raw_paths, ctx.cfg.score_margin)
        if ctx.cfg.large_answer_expansion:
            self._apply_large_answer_expansion(state, ctx)
        if ctx.cfg.drop_topic_self:
            self._drop_topic_self_answers(state, ctx.topic_mid)

    def _build_result(self, state: _CheckedBatchState, ctx: _RunContext) -> CheckedBatchAgentResult:
        expanded_mids, disambiguated_mids = expand_pred_answers_with_path_constraint(
            pred_answers=state.final_names,
            rev_entity_map=self.reverse_entity_map,
            path_mid_entities={norm_entity(mid) for mid in state.final_mids},
        )
        if state.final_mids:
            disambiguated_mids = state.final_mids
        return CheckedBatchAgentResult(
            question=ctx.question, topic_mid=ctx.topic_mid, hop=ctx.retrieval.hop,
            raw_topics=ctx.retrieval.raw_topics, named_topics=ctx.retrieval.named_topics,
            raw_mmr_reason_paths=ctx.raw_paths, named_mmr_reason_paths=ctx.named_paths,
            raw_prediction=ctx.retrieval.raw_prediction, named_prediction=ctx.retrieval.named_prediction,
            iterations=state.iterations, final_accepted_path_indices=state.accepted_indices,
            cited_path_indices=state.cited_indices, pred_answer_names=state.final_names,
            pred_answer_expanded_mids=expanded_mids, pred_answer_disambiguated_mids=disambiguated_mids,
            relation_expanded_path_indices=state.relation_expanded_indices,
            large_answer_expanded_mids=state.large_answer_expanded_mids,
            group_tails=ctx.group_tails, batches_used=len(state.iterations),
            checked_paths_count=sum(len(item.local_cited_path_indices) for item in state.iterations),
            accepted_paths_count=len(state.accepted_indices), final_answer_count=len(state.final_names),
            stop_reason=state.stop_reason,
            format_ok=all(item.format_ok for item in state.iterations) if state.iterations else False,
            used_adapter=any(item.used_adapter for item in state.iterations),
            tokens_generated=state.answer_tokens + state.check_tokens,
            answer_tokens_generated=state.answer_tokens, check_tokens_generated=state.check_tokens,
            retrieval_elapsed_ms=ctx.retrieval.elapsed_ms, llm_elapsed_ms=state.answer_elapsed_ms,
            check_elapsed_ms=state.check_elapsed_ms,
        )
