"""pfit 建集:kgqa.retrieve.cli.retrieve 输出 JSONL → Unsloth SFT messages JSONL。

迁自 llm_infer/build_kgcot_dataset.py。同输入 + 同配置 + 同 seed 时与 legacy
产物 messages 逐条一致(RNG 调用序列严格复刻);数据集差异全部经 PfitDatasetSpec。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
from collections import Counter
from dataclasses import dataclass
from math import ceil, floor
from typing import Any, Callable, Optional

from kgqa.pfit import manifest as manifest_mod
from kgqa.pfit.blocks import BlockBuilder, BlockSpec, block_stats, build_group_samples
from kgqa.pfit.contracts import PfitBuildConfig
from kgqa.pfit.formats import (
    build_user_content,
    load_entity_map,
    map_answers,
    select_format_prompt,
)
from kgqa.pfit.labeling import (
    augment,
    dedupe_labeled_paths_by_tail,
    label_paths,
    output_v1,
    output_v11,
    output_v2,
    output_v2_reject,
    output_v3,
    output_v4,
)
from kgqa.pfit.specs import get_pfit_spec
from kgqa.runtime import add_runtime_arguments, configure_runtime, emit_event, update_progress

log = logging.getLogger("pfit.build")


@dataclass(frozen=True)
class SampleBuildOptions:
    """单样本构建共用选项，避免跨层传递十余个散落参数。"""

    fmt: str
    shuffle: bool
    distractor_ratio: Optional[float]
    show_score: bool
    clean_question: Callable[[str, list], str]
    use_entity_names: bool
    path_format: str = "arrow"
    entity_map: Optional[dict] = None
    include_rejection: bool = False
    dedupe_tail_paths: bool = False
    system_prompt: Optional[str] = None


def _build_rejection_sample(
    record: dict,
    question: str,
    golden: list,
    paths_labeled: list,
    opts: SampleBuildOptions,
    *,
    synthetic: bool,
) -> dict:
    paths_with_meta = [(edges, score, i + 1) for i, (edges, score, _) in enumerate(paths_labeled)]
    user_content = build_user_content(
        paths_with_meta, question, show_score=opts.show_score,
        path_format=opts.path_format, entity_map=opts.entity_map,
    )
    prompt = opts.system_prompt or select_format_prompt("v2", opts.use_entity_names, reject_prompt=True)
    meta = {
        "question": question, "golden": golden, "path_answers": [], "golden_path_indices": [],
        "n_golden": 0, "n_distractor": len(paths_labeled), "format": "v2",
        "show_score": opts.show_score, "path_format": opts.path_format,
        "entity_map_used": bool(opts.entity_map), "hop": record.get("hop"), "is_rejection": True,
    }
    if synthetic:
        meta["synthetic_rejection"] = True
    return {
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output_v2_reject()},
        ],
        "_meta": meta,
    }


def _format_assistant_reply(fmt: str, paths_with_meta: list, golden_indices: list, answer_entities: list) -> str:
    if fmt == "v1":
        return output_v1(answer_entities)
    if fmt == "v2":
        return output_v2(golden_indices, answer_entities)
    if fmt == "v3":
        return output_v3(golden_indices, answer_entities)
    if fmt == "v4":
        return output_v4(paths_with_meta, golden_indices, answer_entities)
    if fmt == "v11":
        return output_v11(paths_with_meta, golden_indices, answer_entities)
    raise ValueError(f"未知格式: {fmt}")


def make_sample(record: dict, opts: SampleBuildOptions, rng: random.Random,
                *, synthetic_rejection: bool = False) -> Optional[dict]:
    """从一条 retrieve JSONL 记录构造训练样本;None 表示无效或 Hit@K=0 且未启拒答。"""
    question = opts.clean_question(record.get("question", ""), record.get("topics", []))
    golden = record.get("golden", [])
    if not question or not golden:
        return None

    labeled = label_paths(record.get("mmr_reason_paths", []), golden)
    if opts.dedupe_tail_paths:
        labeled = dedupe_labeled_paths_by_tail(labeled)
    has_golden = any(is_g for _, _, is_g in labeled)

    if synthetic_rejection:
        if not opts.include_rejection or not has_golden:
            return None
        distractor_only = [p for p in labeled if not p[2]]
        if not distractor_only:
            return None
        augmented = augment(distractor_only, opts.shuffle, opts.distractor_ratio, rng)
        return _build_rejection_sample(record, question, golden, augmented, opts, synthetic=True)

    if not has_golden:
        if not opts.include_rejection:
            return None
        augmented = augment(labeled, opts.shuffle, opts.distractor_ratio, rng)
        return _build_rejection_sample(record, question, golden, augmented, opts, synthetic=False)

    labeled = augment(labeled, opts.shuffle, opts.distractor_ratio, rng)
    paths_with_meta = [(edges, score, i + 1) for i, (edges, score, _) in enumerate(labeled)]
    golden_indices = [i + 1 for i, (_, _, is_g) in enumerate(labeled) if is_g]
    path_answers = list(dict.fromkeys(edges[-1][2] for edges, _, is_g in labeled if is_g and edges))
    answer_entities = path_answers if path_answers else golden
    if opts.entity_map:
        answer_entities = map_answers(answer_entities, opts.entity_map)

    user_content = build_user_content(
        paths_with_meta, question, show_score=opts.show_score,
        path_format=opts.path_format, entity_map=opts.entity_map,
    )
    sys_prompt = opts.system_prompt or select_format_prompt(
        "v2" if opts.include_rejection else opts.fmt, opts.use_entity_names, reject_prompt=opts.include_rejection,
    )
    return {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": _format_assistant_reply(
                opts.fmt, paths_with_meta, golden_indices, answer_entities)},
        ],
        "_meta": {
            "question": question, "golden": golden, "path_answers": answer_entities,
            "golden_path_indices": golden_indices, "n_golden": len(golden_indices),
            "n_distractor": len(labeled) - len(golden_indices), "format": opts.fmt,
            "show_score": opts.show_score, "path_format": opts.path_format,
            "entity_map_used": bool(opts.entity_map), "hop": record.get("hop"),
        },
    }


def stratified_sample_by_hop(records: list, sample_n: int, rng: random.Random) -> list:
    """按 hop 分层采样,各层配额按原分布比例(最大余数法凑整)。"""
    groups: dict = {}
    for rec in records:
        groups.setdefault(rec.get("hop"), []).append(rec)
    total = len(records)
    quotas = {h: sample_n * len(g) / total for h, g in groups.items()}
    alloc = {h: floor(q) for h, q in quotas.items()}
    remainder = sample_n - sum(alloc.values())
    for h in sorted(quotas, key=lambda h: quotas[h] - alloc[h], reverse=True):
        if remainder <= 0:
            break
        alloc[h] += 1
        remainder -= 1
    sampled = []
    for h in sorted(groups, key=lambda x: (x is None, x)):
        n_h = min(alloc.get(h, 0), len(groups[h]))
        sampled.extend(rng.sample(groups[h], n_h))
    return sampled


def _append_synthetic_rejections(
    samples: list,
    synthetic_candidates: list,
    opts: SampleBuildOptions,
    rng: random.Random,
    *,
    current_rej: int,
    ratio: float,
) -> int:
    if not 0 < ratio < 1:
        raise ValueError("synthetic_rejection_ratio 必须在 0 到 1 之间")
    remaining = max(0, ceil((ratio * len(samples) - current_rej) / (1 - ratio)))
    n_synthetic = 0
    while remaining > 0:
        batch = list(synthetic_candidates)
        rng.shuffle(batch)
        produced = 0
        for rec in batch:
            s = make_sample(rec, opts, rng, synthetic_rejection=True)
            if s is None:
                continue
            samples.append(s)
            n_synthetic += 1
            remaining -= 1
            produced += 1
            if remaining == 0:
                break
        if produced == 0:
            break
    if n_synthetic:
        rng.shuffle(samples)
    return n_synthetic


def _build_samples(records: list, cfg: PfitBuildConfig, opts: SampleBuildOptions,
                   rng: random.Random) -> tuple[list, dict]:
    """逐条构样 + 拒答上采样/合成(RNG 调用序列与 legacy build 一致)。"""
    samples, skipped, n_rejection = [], 0, 0
    rejection_records, synthetic_candidates = [], []

    for rec in records:
        s = make_sample(rec, opts, rng)
        if s is None:
            skipped += 1
        else:
            if s.get("_meta", {}).get("is_rejection"):
                n_rejection += 1
                rejection_records.append(rec)
            else:
                synthetic_candidates.append(rec)
            samples.append(s)

    n_oversampled = 0
    if cfg.include_rejection and cfg.rejection_oversample > 1 and rejection_records:
        for _ in range(cfg.rejection_oversample - 1):
            for rec in rejection_records:
                s = make_sample(rec, opts, rng)
                if s is not None:
                    samples.append(s)
                    n_oversampled += 1
        rng.shuffle(samples)

    n_synthetic = 0
    if cfg.include_rejection and cfg.synthetic_rejection_ratio > 0 and synthetic_candidates:
        n_synthetic = _append_synthetic_rejections(
            samples, synthetic_candidates, opts, rng,
            current_rej=n_rejection + n_oversampled, ratio=cfg.synthetic_rejection_ratio,
        )
    return samples, {"skipped": skipped, "n_rejection": n_rejection + n_oversampled + n_synthetic,
                     "n_synthetic_rejection": n_synthetic}


def _summarize(samples: list, fmt: str, stats_extra: dict) -> dict:
    n = len(samples)
    if n == 0:
        return {"format": fmt, "total": 0, **stats_extra, "avg_golden": 0, "avg_distractor": 0}
    avg_golden = round(sum(s["_meta"]["n_golden"] for s in samples) / n, 2)
    avg_distractor = round(sum(s["_meta"]["n_distractor"] for s in samples) / n, 2)
    seq_lens = sorted((len(s["messages"][1]["content"]) + len(s["messages"][2]["content"])) // 4 for s in samples)
    hop_dist = Counter(str(s["_meta"].get("hop", "?")) for s in samples)
    return {
        "format": fmt, "total": n, **stats_extra, "avg_golden": avg_golden, "avg_distractor": avg_distractor,
        "seq_len_avg": sum(seq_lens) // n, "seq_len_p90": seq_lens[int(n * 0.9)],
        "seq_len_max": seq_lens[-1], "hop_dist": dict(hop_dist),
    }


def build_block_samples(records: list, cfg: PfitBuildConfig, entity_repr: str,
                        resolved_map_path: Optional[str], clean_question: Callable) -> tuple[list, dict]:
    """分块建集入口：把长候选池按排名切块构样（P2 分段拒答）。"""
    entity_map = load_entity_map(resolved_map_path) if resolved_map_path else None
    builder = BlockBuilder(
        BlockSpec(block_size=cfg.block_size, max_blocks=cfg.block_blocks),
        fmt=cfg.fmt, path_format=cfg.path_format,
        use_entity_names=(entity_repr == "name"), entity_map=entity_map,
        clean_question=clean_question, seed=cfg.seed,
    )
    samples = build_group_samples(builder, records, cfg.block_group)
    stats = block_stats(samples)
    stats["skipped"] = len(records) - len({s["_meta"]["group"] for s in samples})
    return samples, stats


def _resolve_build_context(cfg: PfitBuildConfig) -> tuple[Any, str, Optional[str], Optional[str]]:
    spec = get_pfit_spec(cfg.dataset)
    entity_repr = cfg.entity_repr or spec.default_entity_repr
    if entity_repr not in spec.entity_reprs:
        raise ValueError(f"{cfg.dataset} 不支持 entity_repr={entity_repr!r},可用:{spec.entity_reprs}")
    if cfg.include_rejection and not spec.supports_rejection:
        raise ValueError(f"{cfg.dataset} 不支持拒答样本构造(检索天花板过高,构造不出有效拒答)")
    system_prompt = None
    if cfg.system_prompt_file:
        system_prompt = open(cfg.system_prompt_file, encoding="utf-8").read().strip()
        if not system_prompt:
            raise ValueError(f"system prompt 文件为空: {cfg.system_prompt_file}")
    resolved_map_path = (cfg.entity_map_path or spec.entity_map_path) if entity_repr == "name" else None
    return spec, entity_repr, resolved_map_path, system_prompt


def _build_manifest_section(cfg: PfitBuildConfig, entity_repr: str, resolved_map_path: Optional[str],
                            system_prompt: Optional[str]) -> dict:
    config = {
        "dataset": cfg.dataset, "format": cfg.fmt, "path_format": cfg.path_format,
        "entity_repr": entity_repr, "entity_map_path": resolved_map_path,
        "shuffle": cfg.shuffle, "show_score": cfg.show_score, "distractor_ratio": cfg.distractor_ratio,
        "dedupe_tail_paths": cfg.dedupe_tail_paths, "sample_n": cfg.sample_n,
        "stratify_by_hop": cfg.stratify_by_hop, "include_rejection": cfg.include_rejection,
        "rejection_oversample": cfg.rejection_oversample,
        "synthetic_rejection_ratio": cfg.synthetic_rejection_ratio,
        "block_group": cfg.block_group, "block_size": cfg.block_size if cfg.block_group else None,
        "seed": cfg.seed, "output_name": cfg.output_name, "system_prompt": system_prompt,
    }
    inputs = {"retrieve": cfg.input_path}
    if resolved_map_path:
        inputs["entity_map"] = resolved_map_path
    return manifest_mod.make_section(config, inputs)


def _load_build_records(input_path: str, sample_n: int, stratify_by_hop: bool, rng: random.Random) -> list:
    with open(input_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    missing_golden = sum(1 for r in records if "golden" not in r)
    if missing_golden:
        raise ValueError(f"输入缺 golden 字段({missing_golden}/{len(records)} 条);请用带 golden 输出的 kgqa.retrieve.cli.retrieve 重跑检索")
    if sample_n > 0 and len(records) > sample_n:
        records = stratified_sample_by_hop(records, sample_n, rng) if stratify_by_hop else rng.sample(records, sample_n)
    return records


def run_build(cfg: PfitBuildConfig) -> str:
    """建集主入口。返回产物路径;同配置重跑直接跳过(断点续跑)。"""
    spec, entity_repr, resolved_map_path, system_prompt = _resolve_build_context(cfg)
    out_path = os.path.join(cfg.exp_dir, cfg.output_name)
    manifest_path = os.path.join(cfg.exp_dir, "manifest.json")
    section = _build_manifest_section(cfg, entity_repr, resolved_map_path, system_prompt)
    existing = manifest_mod.load(manifest_path).get("build")
    if existing is not None:
        if manifest_mod.sections_compatible(existing, section) and os.path.isfile(out_path):
            log.info("build 已完成且配置一致,跳过:%s", out_path)
            return out_path
        if not manifest_mod.sections_compatible(existing, section):
            raise RuntimeError(f"{cfg.exp_dir} 已有不同配置的 build 产物;一目录一实验,请换 exp_dir 或删除旧目录后重跑")

    rng = random.Random(cfg.seed)
    records = _load_build_records(cfg.input_path, cfg.sample_n, cfg.stratify_by_hop, rng)
    if cfg.block_group:
        samples, stats_extra = build_block_samples(records, cfg, entity_repr, resolved_map_path, spec.clean_question)
    else:
        entity_map = load_entity_map(resolved_map_path) if resolved_map_path else None
        opts = SampleBuildOptions(
            fmt=cfg.fmt, shuffle=cfg.shuffle, distractor_ratio=cfg.distractor_ratio,
            show_score=cfg.show_score, clean_question=spec.clean_question,
            use_entity_names=(entity_repr == "name"), path_format=cfg.path_format,
            entity_map=entity_map, include_rejection=cfg.include_rejection,
            dedupe_tail_paths=cfg.dedupe_tail_paths, system_prompt=system_prompt,
        )
        samples, stats_extra = _build_samples(records, cfg, opts, rng)

    os.makedirs(cfg.exp_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    section["stats"] = _summarize(samples, cfg.fmt, stats_extra)
    manifest_mod.merge_section(manifest_path, "build", section)
    log.info("有效样本 %d  丢弃 %d  输出:%s", section["stats"]["total"], section["stats"]["skipped"], out_path)
    return out_path


def build_parser():
    p = argparse.ArgumentParser(description="pfit 建集:retrieve JSONL → SFT JSONL")
    p.add_argument("--dataset", required=True, help="webqsp | metaqa | cwq")
    p.add_argument("--input", required=True, help="kgqa.retrieve.cli.retrieve 输出 JSONL")
    p.add_argument("--exp_dir", required=True, help="实验目录(产物+manifest)")
    p.add_argument("--format", default="v2", dest="fmt", choices=["v1", "v2", "v3", "v4", "v11"])
    p.add_argument("--path_format", default="chain", choices=["arrow", "nl", "tuple", "chain"])
    p.add_argument("--entity_repr", default=None, help="mid | name(默认取数据集 spec)")
    p.add_argument("--entity_map", default=None, dest="entity_map_path", help="覆盖 spec 默认的 MID→Name 映射文件")
    p.add_argument("--no_shuffle", action="store_true")
    p.add_argument("--show_score", action="store_true")
    p.add_argument("--distractor_ratio", type=float, default=None)
    p.add_argument("--dedupe_tail_paths", action="store_true")
    p.add_argument("--sample", type=int, default=0, dest="sample_n")
    p.add_argument("--stratify_by_hop", action="store_true", help="按 hop 分层采样(配额按原分布,MetaQA 用)")
    p.add_argument("--include_rejection", action="store_true")
    p.add_argument("--rejection_oversample", type=int, default=1)
    p.add_argument("--synthetic_rejection_ratio", type=float, default=0.0)
    p.add_argument("--block_group", default=None, choices=["natural", "blocks", "synthetic"], help="分块构样组别")
    p.add_argument("--block_size", type=int, default=20, help="每块的路径数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_name", default="sft_train.jsonl")
    p.add_argument("--system_prompt_file", default=None, help="用文件内容覆盖 system prompt")
    add_runtime_arguments(p)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    run_dir = configure_runtime(a, command="第四章构建训练集", fallback_run_dir=a.exp_dir,
                                manifest={"dataset": a.dataset, "input": a.input})
    cfg = PfitBuildConfig(
        dataset=a.dataset, input_path=a.input, exp_dir=a.exp_dir, fmt=a.fmt,
        path_format=a.path_format, entity_repr=a.entity_repr, entity_map_path=a.entity_map_path,
        shuffle=not a.no_shuffle, show_score=a.show_score, distractor_ratio=a.distractor_ratio,
        dedupe_tail_paths=a.dedupe_tail_paths, sample_n=a.sample_n, stratify_by_hop=a.stratify_by_hop,
        include_rejection=a.include_rejection, rejection_oversample=a.rejection_oversample,
        synthetic_rejection_ratio=a.synthetic_rejection_ratio, block_group=a.block_group,
        block_size=a.block_size, seed=a.seed, output_name=a.output_name,
        system_prompt_file=a.system_prompt_file,
    )
    output = run_build(cfg)
    update_progress(run_dir, completed=1, total=1, status="completed", phase="构建训练集")
    emit_event(run_dir, "phase_end", phase="构建训练集", output=output)


if __name__ == "__main__":
    main()
