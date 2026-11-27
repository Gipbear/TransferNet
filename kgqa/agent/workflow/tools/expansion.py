"""多答案关系组展开工具：基于分类器门控与路径拓扑支撑展开同组实体，杜绝正则词表。"""

import re
from collections import Counter

from kgqa.agent.workflow.config import WorkflowConfig
from kgqa.agent.workflow.interfaces import KnowledgeSource, WorkflowTool
from kgqa.agent.workflow.models import AnswerResult, RuntimeQuestion, ToolOutcome
from kgqa.agent.workflow.templates import TemplateLibrary
from kgqa.core.answer_metrics import norm_entity

_MID_RE = re.compile(r"^[mg]\.[A-Za-z0-9_]+$")


class RelationExpander(WorkflowTool):
    """根据拓扑支撑关系统计展开候选尾实体，由题型分类器与结构门控守护。"""

    def __init__(self, config: WorkflowConfig, library: TemplateLibrary | None,
                 kg: KnowledgeSource, names: dict[str, str] | None = None) -> None:
        self.config = config
        self.library = library
        self.kg = kg
        self.names = dict(names or {})

    def run(self, question: RuntimeQuestion, initial: AnswerResult) -> ToolOutcome:
        gate_outcome = self._check_guard(question, initial)
        if gate_outcome is not None:
            return gate_outcome

        winning_seqs = self._find_winning_sequences(question, initial.answers)
        if not winning_seqs:
            return ToolOutcome(False, "no_supporting_relation_sequence")

        expanded = self._collect_expanded_answers(question, winning_seqs, initial.answers)
        if len(expanded) <= len(initial.answers):
            return ToolOutcome(False, "no_new_entities_expanded")

        stats = {
            "initial_answer_n": len(initial.answers),
            "expanded_answer_n": len(expanded),
            "winning_sequences": [list(seq) for seq in winning_seqs],
        }
        return ToolOutcome(True, "relation_expanded", answers=expanded, stats=stats)

    def _check_guard(self, question: RuntimeQuestion, initial: AnswerResult) -> ToolOutcome | None:
        if not self.config.expansion_enabled:
            return ToolOutcome(False, "expansion_disabled")
        if initial.is_rejection or not initial.format_ok or not initial.answers:
            return ToolOutcome(False, "initial_rejected_or_invalid")
        if len(initial.answers) < self.config.expansion_min_answers:
            return ToolOutcome(False, "answers_below_threshold")
        if self.library is not None:
            route = self.library.classify(question.question)
            if (route.kind in ("comparative", "superlative")
                    and route.confidence >= self.config.type_confidence):
                return ToolOutcome(False, f"guarded_by_classifier_{route.kind}")
        return None

    def _find_winning_sequences(self, question: RuntimeQuestion,
                                answers: tuple[str, ...]) -> list[tuple[str, ...]]:
        answer_keys = {norm_entity(ans) for ans in answers if norm_entity(ans)}
        candidate_mid_to_name = {
            m: cand["name"]
            for cand in question.candidates
            for m in cand.get("mids", [])
        }
        seq_counts: Counter[tuple[str, ...]] = Counter()

        for path_item in question.paths:
            path_steps = path_item.get("path", [])
            if not path_steps:
                continue
            step_tail = path_steps[-1][2] if path_steps else ""
            tail_mid = path_item.get("tail_mid") or step_tail
            canonical = path_item.get("canonical_tail") or ""
            tail_name = (
                candidate_mid_to_name.get(tail_mid, "")
                or self.names.get(tail_mid, "")
                or self.names.get(step_tail, "")
            )

            cand_keys = {norm_entity(t) for t in (tail_mid, canonical, step_tail, tail_name) if t}
            if cand_keys & answer_keys:
                seq = tuple(step[1] for step in path_steps if len(step) >= 2)
                if seq:
                    seq_counts[seq] += 1

        top_k = self.config.expansion_top_groups
        return [seq for seq, _ in seq_counts.most_common(top_k)]

    def _collect_expanded_answers(
        self,
        question: RuntimeQuestion,
        winning_seqs: list[tuple[str, ...]],
        initial_answers: tuple[str, ...],
    ) -> tuple[str, ...]:
        topic_keys = {norm_entity(t) for t in question.topic_mids if norm_entity(t)}
        expanded_answers = list(initial_answers)
        seen_keys = {norm_entity(ans) for ans in initial_answers if norm_entity(ans)}

        # 1. 优先从全 KG 同构尾实体表打捞（未导出该表时为空，自动退化为路径池）
        group_tails = getattr(question, "group_tails", None) or getattr(self.kg, "group_tails", None)
        if group_tails and isinstance(group_tails, dict):
            kg_added = self._expand_from_group_tails(
                question, winning_seqs, group_tails, seen_keys, topic_keys
            )
            expanded_answers.extend(kg_added)

        # 2. 路径池内同构打捞始终执行，与全图结果按名称去重合并
        paths_added = self._expand_from_paths(question, winning_seqs, seen_keys, topic_keys)
        expanded_answers.extend(paths_added)

        return tuple(expanded_answers)

    def _expand_from_group_tails(
        self,
        question: RuntimeQuestion,
        winning_seqs: list[tuple[str, ...]],
        group_tails: dict[str, list[str]],
        seen_keys: set[str],
        topic_keys: set[str],
    ) -> list[str]:
        candidate_mid_to_name = {
            m: cand["name"]
            for cand in question.candidates
            for m in cand.get("mids", [])
        }
        collected_mids: list[str] = []
        seen_mids: set[str] = set()

        limit = self.config.expansion_max_group_tails
        for topic in question.topic_mids:
            for seq in winning_seqs:
                group_key = "|".join([topic, *seq])
                tails = group_tails.get(group_key, [])
                if limit and len(tails) > limit:
                    continue
                for mid in tails:
                    mid_str = str(mid)
                    mid_key = norm_entity(mid_str)
                    if not mid_key or mid_key in topic_keys or mid_key in seen_mids:
                        continue
                    known_name = self.names.get(mid_str) or candidate_mid_to_name.get(mid_str)
                    if known_name and norm_entity(known_name) in topic_keys:
                        continue
                    seen_mids.add(mid_key)
                    collected_mids.append(mid_str)

        unresolved = [
            mid for mid in collected_mids
            if mid not in self.names and mid not in candidate_mid_to_name
        ]
        self._resolve_names(unresolved)

        added_names: list[str] = []
        for mid in collected_mids:
            name = self.names.get(mid) or candidate_mid_to_name.get(mid)
            if not name:
                continue
            name = name.strip()
            name_key = norm_entity(name)
            if not name_key or name_key in topic_keys or _MID_RE.fullmatch(name):
                continue
            if name_key in seen_keys:
                continue
            seen_keys.add(name_key)
            added_names.append(name)
        return added_names

    def _resolve_names(self, mids: list[str]) -> None:
        if not mids or not hasattr(self.kg, "labels"):
            return
        result = self.kg.labels(mids)
        for row in getattr(result, "rows", ()) or ():
            mid = row.get("mid")
            name = row.get("name")
            if mid and name:
                self.names[str(mid)] = str(name).strip()

    def _expand_from_paths(
        self,
        question: RuntimeQuestion,
        winning_seqs: list[tuple[str, ...]],
        seen_keys: set[str],
        topic_keys: set[str],
    ) -> list[str]:
        paths_added: list[str] = []
        for path_item in question.paths:
            path_steps = path_item.get("path", [])
            if not path_steps:
                continue
            seq = tuple(step[1] for step in path_steps if len(step) >= 2)
            if seq not in winning_seqs:
                continue
            tail_mid = path_item.get("tail_mid") or ""
            tail_name = path_item.get("canonical_tail") or path_steps[-1][2]
            if norm_entity(tail_mid) in topic_keys or norm_entity(tail_name) in topic_keys:
                continue
            key = norm_entity(tail_name)
            if not key or key in seen_keys or _MID_RE.fullmatch(str(tail_name)):
                continue
            seen_keys.add(key)
            paths_added.append(tail_name)
        return paths_added
