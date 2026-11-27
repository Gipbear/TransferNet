"""PFIT 训练样本的路径标注、数据增强与目标输出序列化原语。"""
from __future__ import annotations

import json
import random
from typing import Optional


def label_paths(mmr_reason_paths: list, golden: list) -> list:
    """对每条路径打 Golden/Distractor 标签(尾实体命中 golden 即 Golden)。"""
    golden_set = {g.lower().strip() for g in golden}
    result = []
    for p in mmr_reason_paths:
        edges = p.get("path", [])
        log_score = p.get("log_score", 0.0)
        tail = edges[-1][2].lower().strip() if edges else None
        is_golden = tail in golden_set if tail else False
        result.append((edges, log_score, is_golden))
    return result


def dedupe_labeled_paths_by_tail(labeled: list) -> list:
    """按原始 tail entity 去重,保留首次出现的路径;空 tail 不去重。"""
    result = []
    seen_tails = set()
    for edges, log_score, is_golden in labeled:
        tail = edges[-1][2].lower().strip() if edges else ""
        if tail:
            if tail in seen_tails:
                continue
            seen_tails.add(tail)
        result.append((edges, log_score, is_golden))
    return result


def augment(labeled: list, shuffle: bool, distractor_ratio: Optional[float],
            rng: random.Random) -> list:
    """shuffle=完全随机打乱防位置先验;distractor_ratio=干扰路径占比上限。"""
    golden_paths = [p for p in labeled if p[2]]
    distractor_paths = [p for p in labeled if not p[2]]

    if distractor_ratio is not None and 0 < distractor_ratio < 1:
        n_g = len(golden_paths)
        if n_g > 0 and distractor_paths:
            n_d_target = max(1, round(n_g * distractor_ratio / (1 - distractor_ratio)))
            if len(distractor_paths) > n_d_target:
                distractor_paths = rng.sample(distractor_paths, n_d_target)

    result = golden_paths + distractor_paths
    if shuffle:
        rng.shuffle(result)
    return result


def output_v1(answers: list) -> str:
    return "Answer: " + " | ".join(answers)


def output_v2(golden_indices: list, answers: list) -> str:
    cited = ", ".join(str(i) for i in sorted(golden_indices))
    return f"Supporting Paths: {cited}\nAnswer: {' | '.join(answers)}"


def output_v2_reject() -> str:
    return "Supporting Paths: None\nAnswer: None"


def output_v3(golden_indices: list, answers: list) -> str:
    return json.dumps(
        {"reasoning": [f"Path {i}" for i in sorted(golden_indices)],
         "answer": answers},
        ensure_ascii=False,
    )


def output_v4(paths_with_meta: list, golden_indices: list, answers: list) -> str:
    golden_set = set(golden_indices)
    relations = list(dict.fromkeys(
        e[1] for edges, _, didx in paths_with_meta
        if didx in golden_set
        for e in edges
    ))
    cited = ", ".join(str(i) for i in sorted(golden_indices))
    rel_str = ", ".join(f'"{r}"' for r in relations[:3])
    reasoning = f"Paths {cited} lead to the answer via {rel_str}."
    return (
        f"Reasoning: {reasoning}\n"
        f"Supporting Paths: {cited}\n"
        f"Answer: {' | '.join(answers)}"
    )


def output_v11(paths_with_meta: list, golden_indices: list, answers: list) -> str:
    golden_set = set(golden_indices)
    reasoning_lines = []
    for edges, _log_score, display_idx in paths_with_meta:
        if display_idx in golden_set and edges:
            relations = " -> ".join(f"[{e[1]}]" for e in edges)
            tail = edges[-1][2]
            reasoning_lines.append(f"{display_idx} → {tail} via {relations}")
    reasoning = "\n".join(reasoning_lines) if reasoning_lines else "No supporting path found."
    cited = ", ".join(str(i) for i in sorted(golden_indices))
    return (
        f"[Reasoning]\n{reasoning}\n\n"
        f"[Answer]\n"
        f"Supporting Paths: {cited}\n"
        f"Answer: {' | '.join(answers)}"
    )
