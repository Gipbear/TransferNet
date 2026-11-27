"""pfit 推理 + 忠实度评测(迁自 llm_infer/eval_faithfulness.py)。

答案指标:Hit@1 / Hit_any / macro+micro P/R/F1 / EM;
忠实度指标:Citation Accuracy / Citation Recall / Hallucination / Format Compliance;
拒答指标:rejection P/R/F1(混淆矩阵)。
数据集分组:spec.group_by_hop=True 时 summary 含 overall + by_hop。

推理三形态:adapter(微调)/ base 零样本(--adapter 缺省)/ --no_paths(无路径基线)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)

from kgqa.core.answer_metrics import (
    aggregate_metrics,
    compute_answer_metrics,
    compute_faithfulness,
    label_golden_indices,
)
from kgqa.core.entity_map import expand_pred_answers_with_path_constraint, get_all_path_entities
from kgqa.pfit import manifest as manifest_mod
from kgqa.pfit.contracts import PfitEvalConfig
from kgqa.pfit.formats import (
    FORMAT_PROMPTS,
    apply_entity_map,
    build_reverse_entity_map,
    build_user_content,
    build_user_content_no_paths,
    load_entity_map,
    select_format_prompt,
)
from kgqa.pfit.parsing import build_prediction_record, parse_output
from kgqa.pfit.specs import get_pfit_spec
from kgqa.runtime import add_runtime_arguments, configure_runtime, emit_event, update_progress

log = logging.getLogger("pfit.eval")


def _configure_hf_env() -> None:
    """在导入 transformers/unsloth 前设置镜像与离线环境参数。"""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("UNSLOTH_DISABLE_STATS", "1")
    os.environ.setdefault("PYTHONHASHSEED", "0")


def set_global_seed(seed: int = 0) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def shuffled_path_order(question: str, path_count: int, *, seed: int, run_idx: int) -> list[int]:
    payload = f"{seed}\0{run_idx}\0{question}".encode("utf-8")
    shuffle_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    order = list(range(path_count))
    random.Random(shuffle_seed).shuffle(order)
    return order


def dedupe_paths_by_tail(mmr_paths: list) -> list:
    """按原始 tail entity 去重,保留首次出现的路径;空 tail 不去重。"""
    result = []
    seen_tails = set()
    for path_item in mmr_paths:
        edges = path_item.get("path", [])
        tail = edges[-1][2].lower().strip() if edges else ""
        if tail:
            if tail in seen_tails:
                continue
            seen_tails.add(tail)
        result.append(path_item)
    return result


def truncate_paths_by_score(mmr_paths: list, max_paths: int) -> list:
    """按 log_score 降序截断到前 max_paths 条(≤0 表示不截断)。"""
    if not max_paths or max_paths <= 0:
        return list(mmr_paths)
    ranked = sorted(mmr_paths, key=lambda p: p.get("log_score", 0.0), reverse=True)
    return ranked[:max_paths]


def apply_intervention(mmr_paths: list, intervention: str | None, cited: set,
                       question: str) -> tuple[list, list]:
    """按 round1 引用编号干预路径集(引用因果验证实验)。"""
    orig_idx = list(range(1, len(mmr_paths) + 1))
    if not intervention:
        return list(mmr_paths), orig_idx
    if intervention == "keep_cited":
        kept = [i for i in orig_idx if i in cited]
    elif intervention == "drop_cited":
        kept = [i for i in orig_idx if i not in cited]
    elif intervention == "drop_uncited_matched":
        uncited = [i for i in orig_idx if i not in cited]
        n_drop = min(len(cited), len(uncited))
        _rng = random.Random(hash(question) % (2 ** 31))
        drop = set(_rng.sample(uncited, n_drop))
        kept = [i for i in orig_idx if i not in drop]
    else:
        raise ValueError(f"未知干预模式: {intervention!r}")
    return [mmr_paths[i - 1] for i in kept], kept


def load_cite_src(cite_src: str | None) -> dict:
    """读 round1 predictions.jsonl,返回 {sample_index: set(cited_indices)}。"""
    if not cite_src:
        return {}
    cite_map = {}
    with open(cite_src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            idx = rec.get("sample_index")
            if idx is not None:
                cite_map[idx] = set(rec.get("cited_indices", []))
    return cite_map


def compute_rejection_metrics(results: list) -> dict:
    """拒答混淆矩阵与 P/R/F1(path_hit × model_rejected)。"""
    correct_rej = missed_rej = false_rej = correct_ans = 0
    for r in results:
        path_hit = bool(r.get("mmr_answer_path_hit", False))
        model_rejected = bool(r.get("is_rejection", False))
        if path_hit and not model_rejected:
            correct_ans += 1
        elif path_hit and model_rejected:
            false_rej += 1
        elif not path_hit and model_rejected:
            correct_rej += 1
        else:
            missed_rej += 1

    total_rej = correct_rej + false_rej
    unanswerable = correct_rej + missed_rej
    rej_prec = correct_rej / total_rej if total_rej > 0 else 0.0
    rej_rec = correct_rej / unanswerable if unanswerable > 0 else 0.0
    rej_f1 = 2 * rej_prec * rej_rec / (rej_prec + rej_rec) if (rej_prec + rej_rec) > 0 else 0.0
    return {
        "answerable_n": correct_ans + false_rej,
        "unanswerable_n": unanswerable,
        "correct_rejections": correct_rej,
        "missed_rejections": missed_rej,
        "false_rejections": false_rej,
        "correct_answers": correct_ans,
        "rejection_precision": round(rej_prec, 4),
        "rejection_recall": round(rej_rec, 4),
        "rejection_f1": round(rej_f1, 4),
    }


def summarize(results: list, *, group_by_hop: bool) -> dict:
    """overall(+按 hop 分组)汇总;拒答混淆矩阵一并给出。"""
    summary = {"overall": aggregate_metrics(results)}
    if group_by_hop:
        groups: dict = {}
        for r in results:
            groups.setdefault(str(r.get("hop", "?")), []).append(r)
        summary["by_hop"] = {h: aggregate_metrics(g) for h, g in sorted(groups.items())}
    summary["rejection"] = compute_rejection_metrics(results)
    return summary


def summarize_runs(per_run_summaries: list) -> dict:
    """多轮推理时 overall 指标的 mean±std。"""
    from statistics import mean, pstdev

    keys = [k for k, v in per_run_summaries[0]["overall"].items()
            if isinstance(v, (int, float)) and k != "n"]
    return {
        k: {"mean": round(mean([s["overall"][k] for s in per_run_summaries]), 4),
            "std": round(pstdev([s["overall"][k] for s in per_run_summaries]), 4)}
        for k in keys
    }


@dataclass(frozen=True)
class EvalRunContext:
    """单轮评测共享只读上下文。"""

    spec: Any
    system_prompt: str
    entity_map_dict: dict | None = None
    rev_entity_map: dict | None = None
    cite_map: dict | None = None


def _inject_noise_paths(mmr_paths: list, path_orig_idx: list, noise_paths: int) -> None:
    if noise_paths <= 0 or not mmr_paths:
        return
    existing = list(mmr_paths)
    for i in range(noise_paths):
        base = existing[i % len(existing)]
        fake = [[f"noise_{i}_{j}", e[1], f"noise_{i}_{j+1}"] for j, e in enumerate(base.get("path", []))]
        mmr_paths.append({"path": fake, "log_score": -99.0})
        path_orig_idx.append(None)


def _prepare_sample(sample: dict, tokenizer: Any, cfg: PfitEvalConfig,
                    ctx: EvalRunContext, run_idx: int) -> tuple:
    question = ctx.spec.clean_question(sample.get("question", ""), sample.get("topics", []))
    mmr_paths = truncate_paths_by_score(sample.get("mmr_reason_paths", []), cfg.max_paths)
    golden = sample.get("golden", [])
    if cfg.intervention:
        cited = (ctx.cite_map or {}).get(sample.get("sample_index"), set())
        mmr_paths, path_orig_idx = apply_intervention(mmr_paths, cfg.intervention, cited, question)
    else:
        path_orig_idx = list(range(1, len(mmr_paths) + 1))

    if cfg.no_paths:
        mmr_paths, path_orig_idx = [], []
        user_content = build_user_content_no_paths(question)
    else:
        _inject_noise_paths(mmr_paths, path_orig_idx, cfg.noise_paths)
        if cfg.dedupe_tail_paths:
            idx_by_id = {id(p): oi for p, oi in zip(mmr_paths, path_orig_idx)}
            mmr_paths = dedupe_paths_by_tail(mmr_paths)
            path_orig_idx = [idx_by_id[id(p)] for p in mmr_paths]
        if cfg.shuffle_paths:
            order = shuffled_path_order(question, len(mmr_paths), seed=cfg.seed, run_idx=run_idx)
            mmr_paths = [mmr_paths[i] for i in order]
            path_orig_idx = [path_orig_idx[i] for i in order]
        paths_with_meta = [(p.get("path", []), p.get("log_score", 0.0), i + 1) for i, p in enumerate(mmr_paths)]
        user_content = build_user_content(
            paths_with_meta, question, show_score=cfg.show_score,
            path_format=cfg.path_format, entity_map=ctx.entity_map_dict or None,
        )

    messages = [{"role": "system", "content": ctx.system_prompt}, {"role": "user", "content": user_content}]
    template_kwargs = {"enable_thinking": False} if cfg.direct_answer else {}
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **template_kwargs)
    input_ids = encoded["input_ids"] if hasattr(encoded, "__getitem__") and not isinstance(encoded, list) else encoded
    return input_ids, mmr_paths, golden, sample, path_orig_idx


def _path_entities_for_sample(mmr_paths: list, entity_map_dict: dict | None) -> set[str]:
    if not entity_map_dict:
        return get_all_path_entities(mmr_paths)
    entities: set[str] = set()
    for p in mmr_paths:
        for edge in apply_entity_map(p.get("path", []), entity_map_dict):
            entities.add(edge[0].lower().strip())
            entities.add(edge[2].lower().strip())
    return entities


def _score_eval_item(raw_text: str, item_meta: tuple, cfg: PfitEvalConfig, ctx: EvalRunContext) -> dict:
    _, mmr_paths, golden, orig_sample, path_orig_idx = item_meta
    parsed = parse_output(raw_text, cfg.fmt)
    golden_indices = label_golden_indices(mmr_paths, golden)
    path_entities = _path_entities_for_sample(mmr_paths, ctx.entity_map_dict)
    expanded_pred = constrained_pred = None
    if ctx.entity_map_dict:
        expanded_pred, constrained_pred = expand_pred_answers_with_path_constraint(
            pred_answers=parsed["answers"],
            rev_entity_map=ctx.rev_entity_map,
            path_mid_entities=get_all_path_entities(mmr_paths),
        )
        answer_m = compute_answer_metrics(constrained_pred, golden)
    else:
        answer_m = compute_answer_metrics(parsed["answers"], golden)
    faith_m = compute_faithfulness(parsed["cited_indices"], golden_indices, parsed["answers"], path_entities)
    return build_prediction_record(
        orig_sample,
        raw_text=raw_text,
        parsed=parsed,
        golden_indices=golden_indices,
        answer_m=answer_m,
        faith_m=faith_m,
        extra={
            "llm_pred_expanded_mids": expanded_pred if ctx.entity_map_dict else None,
            "llm_pred_disambiguated_mids": constrained_pred if ctx.entity_map_dict else None,
            "intervention": cfg.intervention,
            "path_orig_indices": path_orig_idx,
            "round1_cited_indices": sorted((ctx.cite_map or {}).get(orig_sample.get("sample_index"), set())),
        },
    )


def run_single(samples: list, model: Any, tokenizer: Any, cfg: PfitEvalConfig,
               ctx: EvalRunContext, run_idx: int) -> list:
    """单轮批量推理;shuffle_paths 时 run_idx 作为 shuffle 偏移。"""
    import torch
    from tqdm import tqdm

    prepared = [_prepare_sample(s, tokenizer, cfg, ctx, run_idx) for s in samples]
    indexed = sorted(enumerate(prepared), key=lambda x: len(x[1][0]))
    results: list = [None] * len(prepared)
    bs = cfg.batch_size
    interval = max(1, cfg.progress_interval)
    for batch_start in tqdm(range(0, len(indexed), bs), desc=f"Run {run_idx} / Inference (batch={bs})",
                            total=(len(indexed) + bs - 1) // bs, disable=not cfg.show_progress):
        batch = indexed[batch_start: batch_start + bs]
        inputs = tokenizer.pad([{"input_ids": b[1][0]} for b in batch],
                               return_tensors="pt", padding=True, padding_side="left").to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=cfg.max_new_tokens,
                                        do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        raw_texts = tokenizer.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for (orig_idx, meta), raw_text in zip(batch, raw_texts):
            results[orig_idx] = _score_eval_item(raw_text, meta, cfg, ctx)
        completed = min(batch_start + len(batch), len(indexed))
        if completed % interval == 0 or completed == len(indexed):
            update_progress(cfg.run_dir, completed=completed, total=len(indexed), phase="路径监督评测")
    return results


def load_inference_model(*, model: str, max_seq_length: int, adapter: str | None,
                         model_precision: str = "4bit", text_only: bool = False):
    """加载一次基座模型及可选 adapter，供同配置的多输入评测复用。"""
    _configure_hf_env()
    from kgqa.serving.llm.loader import ModelLoadConfig, load_unsloth_model
    from utils.huggingface import resolve_model_path_local_first

    load_cfg = ModelLoadConfig(
        model_name=resolve_model_path_local_first(model),
        max_seq_length=max_seq_length,
        model_precision=model_precision,
        text_only=text_only,
    )
    return load_unsloth_model(load_cfg, adapter_path=adapter, for_inference=True)


def _read_custom_system_prompt(path: str | None) -> str | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError(f"system prompt 文件为空: {path}")
    return text


def _build_eval_manifest(cfg: PfitEvalConfig, entity_repr: str, resolved_map_path: str | None,
                         system_prompt: str | None) -> dict:
    config = {
        "dataset": cfg.dataset, "adapter": os.path.abspath(cfg.adapter) if cfg.adapter else None,
        "model": cfg.model, "model_precision": cfg.model_precision, "text_only": cfg.text_only,
        "direct_answer": cfg.direct_answer, "fmt": cfg.fmt, "path_format": cfg.path_format,
        "entity_repr": entity_repr, "entity_map_path": resolved_map_path,
        "show_score": cfg.show_score, "noise_paths": cfg.noise_paths,
        "dedupe_tail_paths": cfg.dedupe_tail_paths, "shuffle_paths": cfg.shuffle_paths,
        "max_paths": cfg.max_paths, "num_runs": cfg.num_runs, "seed": cfg.seed,
        "reject_prompt": cfg.reject_prompt, "no_paths": cfg.no_paths, "limit": cfg.limit,
        "intervention": cfg.intervention,
        "cite_src": os.path.abspath(cfg.cite_src) if cfg.cite_src else None,
        "max_seq_length": cfg.max_seq_length, "max_new_tokens": cfg.max_new_tokens,
        "system_prompt": system_prompt,
    }
    inputs = {"retrieve": cfg.input_path}
    if cfg.cite_src:
        inputs["cite_src"] = cfg.cite_src
    if cfg.adapter:
        for cand in ("adapter_model.safetensors", "adapter_config.json"):
            p = os.path.join(cfg.adapter, cand)
            if os.path.isfile(p):
                inputs["adapter"] = p
                break
    return manifest_mod.make_section(config, inputs)


def _resolve_system_prompt(cfg: PfitEvalConfig, use_entity_names: bool, custom_prompt: str | None) -> str:
    if custom_prompt:
        return custom_prompt
    if cfg.no_paths:
        return FORMAT_PROMPTS["no_paths"]
    if cfg.reject_prompt:
        return select_format_prompt("v2", use_entity_names, reject_prompt=True)
    return select_format_prompt(cfg.fmt, use_entity_names)


def _load_eval_samples(input_path: str, limit: int) -> list[dict]:
    with open(input_path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if limit > 0:
        samples = samples[:limit]
    missing = sum(1 for s in samples if "golden" not in s)
    if missing:
        raise ValueError(f"输入缺 golden 字段({missing}/{len(samples)} 条);请用带 golden 输出的 kgqa.retrieve.cli.retrieve 重跑检索")
    return samples


def _write_run_predictions(results: list, predictions_path: str, run_idx: int, num_runs: int) -> None:
    stem, ext = os.path.splitext(predictions_path)
    run_path = predictions_path if num_runs == 1 else f"{stem}_run{run_idx}{ext}"
    with open(run_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_eval(cfg: PfitEvalConfig, *, loaded_model: Any = None, loaded_tokenizer: Any = None) -> dict:
    """评测主入口:写 exp_dir/eval/{predictions.jsonl,summary.json};同配置跳过。"""
    spec = get_pfit_spec(cfg.dataset)
    entity_repr = cfg.entity_repr or spec.default_entity_repr
    if entity_repr not in spec.entity_reprs:
        raise ValueError(f"{cfg.dataset} 不支持 entity_repr={entity_repr!r},可用:{spec.entity_reprs}")
    if cfg.intervention and not cfg.cite_src:
        raise ValueError("干预模式(--intervention)必须同时提供 --cite_src")
    resolved_map_path = (cfg.entity_map_path or spec.entity_map_path) if entity_repr == "name" else None
    custom_prompt = _read_custom_system_prompt(cfg.system_prompt_file)
    eval_dir = os.path.join(cfg.exp_dir, "eval")
    summary_path = os.path.join(eval_dir, "summary.json")
    manifest_path = os.path.join(cfg.exp_dir, "manifest.json")
    section = _build_eval_manifest(cfg, entity_repr, resolved_map_path, custom_prompt)
    existing = manifest_mod.load(manifest_path).get("eval")
    if existing is not None:
        if manifest_mod.sections_compatible(existing, section) and os.path.isfile(summary_path):
            log.info("eval 已完成且配置一致,跳过:%s", summary_path)
            return json.loads(open(summary_path, encoding="utf-8").read())
        if not manifest_mod.sections_compatible(existing, section):
            raise RuntimeError(f"{cfg.exp_dir} 已有不同配置的 eval 记录;请换 exp_dir 或删除旧目录后重跑")

    set_global_seed(cfg.seed)
    samples = _load_eval_samples(cfg.input_path, cfg.limit)
    entity_map_dict = load_entity_map(resolved_map_path) if resolved_map_path else None
    rev_entity_map = build_reverse_entity_map(entity_map_dict) if entity_map_dict else None
    if (loaded_model is None) != (loaded_tokenizer is None):
        raise ValueError("loaded_model 与 loaded_tokenizer 必须同时提供")
    model_obj, tokenizer = (
        (loaded_model, loaded_tokenizer) if loaded_model is not None else load_inference_model(
            model=cfg.model, max_seq_length=cfg.max_seq_length, adapter=cfg.adapter,
            model_precision=cfg.model_precision, text_only=cfg.text_only,
        )
    )
    ctx = EvalRunContext(
        spec=spec, system_prompt=_resolve_system_prompt(cfg, entity_repr == "name", custom_prompt),
        entity_map_dict=entity_map_dict, rev_entity_map=rev_entity_map, cite_map=load_cite_src(cfg.cite_src),
    )
    import torch

    os.makedirs(eval_dir, exist_ok=True)
    predictions_path = os.path.join(eval_dir, "predictions.jsonl")
    per_run = []
    for run_idx in range(cfg.num_runs):
        results = run_single(samples, model_obj, tokenizer, cfg, ctx, run_idx)
        _write_run_predictions(results, predictions_path, run_idx, cfg.num_runs)
        per_run.append(summarize(results, group_by_hop=spec.group_by_hop))
        torch.cuda.empty_cache()

    summary = per_run[0] if cfg.num_runs == 1 else {
        "runs": per_run, "mean_std": summarize_runs(per_run), "overall": per_run[0]["overall"],
    }
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    manifest_mod.merge_section(manifest_path, "eval", section)
    log.info("summary: %s", summary_path)
    return summary


def build_parser():
    p = argparse.ArgumentParser(description="pfit 推理 + 忠实度评测")
    p.add_argument("--dataset", required=True, help="webqsp | metaqa | cwq")
    p.add_argument("--input", required=True, help="kgqa.retrieve.cli.retrieve 输出 JSONL(test split)")
    p.add_argument("--exp_dir", required=True, help="实验目录(写 eval/ 与 manifest)")
    p.add_argument("--adapter", default=None, help="LoRA adapter 目录(缺省=base 零样本)")
    p.add_argument("--format", default="v2", dest="fmt", choices=["v0", "v1", "v2", "v3", "v4", "v11"])
    p.add_argument("--path_format", default="chain", choices=["arrow", "nl", "tuple", "chain"])
    p.add_argument("--entity_repr", default=None)
    p.add_argument("--entity_map", default=None, dest="entity_map_path")
    p.add_argument("--show_score", action="store_true")
    p.add_argument("--noise_paths", type=int, default=0)
    p.add_argument("--dedupe_tail_paths", action="store_true")
    p.add_argument("--shuffle_paths", action="store_true")
    p.add_argument("--seed", type=int, default=0, help="生成与路径乱序的可复现随机种子")
    p.add_argument("--max_paths", type=int, default=0, help="按检索得分保留前 N 条路径(≤0=不截断)")
    p.add_argument("--num_runs", type=int, default=1)
    p.add_argument("--reject_prompt", action="store_true")
    p.add_argument("--system_prompt_file", default=None, help="用文件内容覆盖 system prompt")
    p.add_argument("--no_paths", action="store_true")
    p.add_argument("--intervention", default=None, choices=["keep_cited", "drop_cited", "drop_uncited_matched"])
    p.add_argument("--cite_src", default=None, help="round1 predictions.jsonl 路径")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--model", default="unsloth/meta-llama-3.1-8b-instruct-bnb-4bit")
    p.add_argument("--model_precision", choices=["4bit", "16bit"], default="4bit")
    p.add_argument("--text_only", action="store_true", help="跳过视觉/音频塔，仅加载文本解码器")
    p.add_argument("--direct_answer", action="store_true", help="通过 chat template 关闭思考模式，直接生成最终答案")
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=4)
    add_runtime_arguments(p)
    return p


def main(argv=None):
    _configure_hf_env()
    a = build_parser().parse_args(argv)
    run_dir = configure_runtime(a, command="第四章路径监督评测", fallback_run_dir=a.exp_dir,
                                manifest={"dataset": a.dataset, "input": a.input, "adapter": a.adapter})
    cfg = PfitEvalConfig(
        dataset=a.dataset, input_path=a.input, exp_dir=a.exp_dir, adapter=a.adapter,
        fmt=a.fmt, path_format=a.path_format, entity_repr=a.entity_repr,
        entity_map_path=a.entity_map_path, show_score=a.show_score, noise_paths=a.noise_paths,
        dedupe_tail_paths=a.dedupe_tail_paths, shuffle_paths=a.shuffle_paths, max_paths=a.max_paths,
        num_runs=a.num_runs, reject_prompt=a.reject_prompt, no_paths=a.no_paths, seed=a.seed,
        intervention=a.intervention, cite_src=a.cite_src, system_prompt_file=a.system_prompt_file,
        limit=a.limit, model=a.model, model_precision=a.model_precision, text_only=a.text_only,
        direct_answer=a.direct_answer, max_seq_length=a.max_seq_length,
        max_new_tokens=a.max_new_tokens, batch_size=a.batch_size,
        show_progress=not a.no_progress, progress_interval=a.progress_interval,
        run_dir=str(run_dir) if run_dir else None,
    )
    summary = run_eval(cfg)
    update_progress(run_dir, completed=1, total=1, status="completed", phase="路径监督评测")
    emit_event(run_dir, "phase_end", phase="路径监督评测")
    print(json.dumps(summary.get("overall", summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
