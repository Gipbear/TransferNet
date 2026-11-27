"""按已记录的分支输出执行确定性的模块关闭回放。"""
from __future__ import annotations

from copy import deepcopy
from types import MappingProxyType

WORKFLOW_ABLATION_VARIANTS: MappingProxyType[str, frozenset[str]] = MappingProxyType({
    "baseline": frozenset({"comparative", "superlative", "conjunction", "composition"}),
    "without_comparison": frozenset({"comparative", "superlative"}),
    "without_conjunction": frozenset({"conjunction"}),
    "without_rescue": frozenset({"composition"}),
    "full": frozenset(),
})


def replay_workflow_ablation(records: list[dict], variant: str) -> list[dict]:
    """按指定消融开关回放轨迹记录，将命中分支还原为初始预测。"""
    if variant not in WORKFLOW_ABLATION_VARIANTS:
        raise ValueError(f"未知回放组: {variant}")
    disabled_kinds = WORKFLOW_ABLATION_VARIANTS[variant]
    rows = deepcopy(records)
    for row in rows:
        if row["route"]["kind"] not in disabled_kinds:
            continue
        row["final"] = deepcopy(row["initial"])
        row["final_paths"] = deepcopy(row.get("initial_paths", row["question"]["paths"]))
        row["source"], row["reason"], row["tool"] = "baseline", "replay_disabled", None
        row["pfit_calls"], row["call_results"] = 1, [deepcopy(row["initial"])]
    return rows
