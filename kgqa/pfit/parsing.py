"""PFIT 模型输出解析与拒答判定（纯函数，无模型推理框架依赖）。"""
from __future__ import annotations

import json
import re

from kgqa.core.answer_metrics import is_rejection_text

_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"Answer\s*[:：]\s*(.+)", re.IGNORECASE)
_CITE_RE = re.compile(r"Supporting\s*Paths?\s*[:：]\s*([\d,\s]+)", re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_REJECT_CITE_RE = re.compile(r"Supporting\s*Paths?\s*[:：]\s*([^\n\r]*)", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"^entity\d*$", re.IGNORECASE)

REJECTION_SENTINEL = "None"


def is_rejection_response(parsed: dict) -> bool:
    """所有答案均为拒答表达时视为主动拒答;空答案视为格式错误。"""
    answers = parsed.get("answers", [])
    if not answers:
        return False
    return all(is_rejection_text(a) for a in answers)


def _dedup(lst: list) -> list:
    return list(dict.fromkeys(lst))


def _parse_answers(ans_raw: str) -> list:
    return _dedup([
        e.strip().strip('"\'[]') for e in ans_raw.split("|")
        if e.strip() and not _PLACEHOLDER_RE.match(e.strip().strip('"\'[]'))
    ])


def _parse_cited_indices(cite_match: re.Match | None) -> set[int]:
    if not cite_match:
        return set()
    cited: set[int] = set()
    for tok in re.split(r"[,\s]+", cite_match.group(1)):
        tok = tok.strip()
        if tok.isdigit():
            cited.add(int(tok))
    return cited


def _first_answer_line(raw: str) -> tuple[re.Match | None, str]:
    answer_m = _ANSWER_RE.search(raw)
    line = answer_m.group(1).strip().splitlines()[0] if answer_m else ""
    return answer_m, line


def _parse_v0_v1(raw: str) -> dict:
    answer_m, answer_line = _first_answer_line(raw)
    if answer_m:
        return {"answers": _parse_answers(answer_line), "cited_indices": set(), "format_ok": True}
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    answers = _parse_answers(lines[-1]) if lines else []
    return {"answers": answers, "cited_indices": set(), "format_ok": False}


def _parse_v2(raw: str) -> dict:
    cite_m = _CITE_RE.search(raw)
    reject_m = _REJECT_CITE_RE.search(raw)
    reject_cite = bool(reject_m and is_rejection_text(reject_m.group(1)))
    answer_m, answer_line = _first_answer_line(raw)
    format_ok = bool((cite_m or reject_cite) and answer_m)
    cited_indices = set() if reject_cite else _parse_cited_indices(cite_m)
    # 各种拒答写法统一规范化成 sentinel,下游统计口径不变
    answers = [REJECTION_SENTINEL] if (reject_cite and is_rejection_text(answer_line)) else _parse_answers(answer_line)
    return {"answers": answers, "cited_indices": cited_indices, "format_ok": format_ok}


def _parse_v3(raw: str) -> dict:
    jm = _JSON_RE.search(raw)
    if jm:
        try:
            obj = json.loads(jm.group())
            answers = _dedup(obj.get("answer", []))
            cited_indices = {
                int(num) for rs in obj.get("reasoning", []) for num in re.findall(r"\d+", str(rs))
            }
            return {"answers": answers, "cited_indices": cited_indices, "format_ok": True}
        except json.JSONDecodeError:
            pass
    _, answer_line = _first_answer_line(raw)
    return {"answers": _parse_answers(answer_line) if answer_line else [], "cited_indices": set(), "format_ok": False}


def _parse_v4(raw: str) -> dict:
    cite_m = _CITE_RE.search(raw)
    answer_m, answer_line = _first_answer_line(raw)
    has_reasoning = bool(re.search(r"Reasoning\s*[:：]", raw, re.IGNORECASE))
    return {
        "answers": _parse_answers(answer_line) if answer_m else [],
        "cited_indices": _parse_cited_indices(cite_m),
        "format_ok": bool(cite_m and answer_m and has_reasoning),
    }


def _parse_v11(raw: str) -> dict:
    cite_m = _CITE_RE.search(raw)
    answer_m, answer_line = _first_answer_line(raw)
    has_reasoning = "[Reasoning]" in raw or "[reasoning]" in raw.lower()
    return {
        "answers": _parse_answers(answer_line) if answer_m else [],
        "cited_indices": _parse_cited_indices(cite_m),
        "format_ok": bool(cite_m and answer_m and has_reasoning),
    }


_FORMAT_PARSERS = {
    "v0": _parse_v0_v1,
    "v1": _parse_v0_v1,
    "v2": _parse_v2,
    "v3": _parse_v3,
    "v4": _parse_v4,
    "v11": _parse_v11,
}


def parse_output(raw: str, fmt: str) -> dict:
    """解析模型输出 → answers / cited_indices(1-based)/ format_ok。

    先剥掉推理型模型(如 R1-Distill)的 <think> 段:_ANSWER_RE 用的是 search,
    思考过程里出现的 "Answer:" 会被误当成最终答案。
    """
    cleaned = _THINK_RE.sub("", raw).strip()
    parser = _FORMAT_PARSERS.get(fmt)
    if parser is None:
        raise ValueError(f"未知格式: {fmt}")
    return parser(cleaned)


def build_prediction_record(
    sample: dict,
    *,
    raw_text: str,
    parsed: dict,
    golden_indices: set[int],
    answer_m: dict,
    faith_m: dict,
    extra: dict | None = None,
) -> dict:
    """构造统一的 PFIT 逐样本评测记录（本地评测与 API 评测共用）。"""
    record = {
        "sample_index": sample.get("sample_index", -1),
        "question": sample.get("question", ""),
        "hop": sample.get("hop"),
        "golden": sample.get("golden", []),
        "mmr_answer_path_hit": bool(golden_indices),
        "llm_raw_output": raw_text,
        "llm_pred": parsed["answers"],
        "is_rejection": is_rejection_response(parsed),
        "llm_pred_expanded_mids": None,
        "llm_pred_disambiguated_mids": None,
        "cited_indices": sorted(parsed["cited_indices"]),
        "golden_path_indices": sorted(golden_indices),
        "format_ok": parsed["format_ok"],
        "hit1": answer_m["hit1"],
        "hit_any": answer_m["hit_any"],
        "precision": round(answer_m["precision"], 4),
        "recall": round(answer_m["recall"], 4),
        "f1": round(answer_m["f1"], 4),
        "exact_match": answer_m["exact_match"],
        "tp": answer_m["tp"],
        "pred_n": answer_m["pred_n"],
        "gold_n": answer_m["gold_n"],
        "citation_accuracy": faith_m["citation_accuracy"],
        "citation_recall": faith_m["citation_recall"],
        "hallucination_rate": faith_m["hallucination_rate"],
        "hallucinated_entities": faith_m["hallucinated_entities"],
    }
    if extra:
        record.update(extra)
    return record

