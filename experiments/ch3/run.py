"""第三章检索实验编排：top-k 饱和性与人工确认检索配置。"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from experiments.common import ROOT, require_fields, resolve_path, run_command
from kgqa.experiments import ExperimentPaths, load_confirmed_config, load_json_config
from kgqa.retrieve.cli.dump_scores import materialize_truncated_score_cache
from kgqa.retrieve.engine import (
    validate_penalty_mode,
    validate_relation_normalization,
    validate_score_scheme,
)
from kgqa.runtime import configure_runtime, emit_event, update_progress


@dataclass(frozen=True)
class _Ch3Context:
    args: argparse.Namespace
    project_dir: Path
    config_path: Path
    config: dict[str, Any]
    paths: ExperimentPaths
    saturation_dir: Path
    profile_dir: Path
    score_ablation_dir: Path
    penalty_ablation_dir: Path
    shortest_path_dir: Path
    splits: list[str]
    scan_splits: list[str]
    topk_values: list[int]
    task_progress: tqdm


def _default_config(project_dir: Path, dataset: str, backbone: str) -> Path:
    return project_dir / "experiments" / "configs" / "ch3" / f"{dataset}_{backbone}_v1.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="第三章检索实验：top-k 饱和性与检索参数扫描")
    parser.add_argument("--dataset", choices=["webqsp", "metaqa", "cwq"], required=True)
    parser.add_argument("--backbone", default="transfernet", choices=["transfernet", "rearev"])
    parser.add_argument("--config", default="", help="版本化检索配置 JSON；默认按数据集与基础检索模型选择")
    parser.add_argument(
        "--phase",
        choices=["scores", "scan", "score_ablation", "penalty_ablation", "shortest_path", "publish", "all"],
        default="all",
    )
    parser.add_argument("--project_dir", default=str(ROOT), help="项目根目录，仅供实验编排定位配置与产物")
    parser.add_argument("--dry_run", action="store_true", help="只展示命令和目标目录，不执行模型")
    parser.add_argument("--no_progress", action="store_true", help="关闭全部 tqdm 进度条")
    parser.add_argument("--progress_interval", type=int, default=50, help="进度文件更新间隔，默认 50")
    return parser


def _score_source(config: dict[str, Any], split: str) -> dict[str, Any]:
    source = config.get("score_source", {})
    split_source = source.get("splits", {}).get(split, {})
    required = {
        "ckpt": source.get("ckpt", ""),
        "input_dir": source.get("input_dir", ""),
        "qa_file": split_source.get("qa_file", ""),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"得分缓存配置缺少 {split} 的字段: {', '.join(missing)}")
    if source.get("bert_name"):
        required["bert_name"] = source["bert_name"]
    if source.get("rev"):
        required["rev"] = True
    return required


def _retrieve_params(config: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    params = {**config["retrieve"], **override}
    params.setdefault("step_score_mode", "joint")
    params.setdefault("penalty_mode", "adaptive")
    params.setdefault("relation_normalization", "global")
    params.setdefault("exact_hop", False)
    allowed = {
        "beam_size", "lambda_val", "threshold", "eta",
        "step_score_mode", "penalty_mode", "relation_normalization", "exact_hop",
    }
    unsupported = set(params) - allowed
    if unsupported:
        raise ValueError(f"检索配置不接受字段: {', '.join(sorted(unsupported))}")
    missing = sorted(allowed - set(params))
    if missing:
        raise ValueError(f"检索配置缺少字段: {', '.join(missing)}")
    validate_score_scheme(params["step_score_mode"], params["eta"])
    validate_penalty_mode(params["penalty_mode"])
    validate_relation_normalization(params["relation_normalization"])
    return params


def _retrieve_args(config: dict[str, Any], override: dict[str, Any]) -> list[str]:
    params = _retrieve_params(config, override)
    return [
        "--beam_size", str(params["beam_size"]),
        "--lambda_val", str(params["lambda_val"]),
        "--threshold", str(params["threshold"]),
        "--eta", str(params["eta"]),
        "--step_score_mode", params["step_score_mode"],
        "--penalty_mode", params["penalty_mode"],
        "--relation_normalization", params["relation_normalization"],
        *(["--exact_hop"] if params["exact_hop"] else []),
    ]


def _runtime_args(args: argparse.Namespace) -> list[str]:
    return ["--progress_interval", str(args.progress_interval), *(["--no_progress"] if args.no_progress else [])]


def _scan_splits(config: dict[str, Any]) -> list[str]:
    split = config.get("selection_split", "test")
    if split not in config.get("score_source", {}).get("splits", {}):
        raise ValueError(f"参数扫描数据划分不存在: {split}")
    return [split]


def _write_console_note(args: argparse.Namespace, run_dir: Path, message: str) -> None:
    if args.dry_run:
        return
    path = run_dir / "logs" / "console.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def _configure_run(args: argparse.Namespace, run_dir: Path, *, command: str, manifest: dict[str, Any]) -> None:
    if not args.dry_run:
        configure_runtime(argparse.Namespace(run_dir=str(run_dir), log_level="INFO"), command=command, manifest=manifest)


def _finish_run(args: argparse.Namespace, run_dir: Path, phase: str, **fields: Any) -> None:
    if not args.dry_run:
        update_progress(run_dir, completed=1, total=1, status="completed", phase=phase)
        emit_event(run_dir, "phase_end", phase=phase, **fields)


def _parameter_scan_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    """读取显式参数组，或将 beam、λ、eta 三维网格展开为稳定候选编号。"""
    scan = config.get("parameter_scan")
    if not isinstance(scan, dict):
        raise ValueError("parameter_scan 必须是包含 beam_size、lambda_val 与 eta 列表的对象")
    unsupported = set(scan) - {"beam_size", "lambda_val", "eta", "items"}
    if unsupported:
        raise ValueError(f"parameter_scan 不接受字段: {', '.join(sorted(unsupported))}")

    def normalize(beam_size: Any, lambda_val: Any, eta: Any, *, source: str) -> dict[str, Any]:
        if not isinstance(beam_size, int) or beam_size <= 0:
            raise ValueError(f"{source}.beam_size 必须是正整数")
        if not isinstance(lambda_val, (int, float)) or lambda_val < 0:
            raise ValueError(f"{source}.lambda_val 必须是非负数")
        if not isinstance(eta, (int, float)) or eta < 0:
            raise ValueError(f"{source}.eta 必须是非负数")
        return {
            "id": f"beam{beam_size}_lambda{float(lambda_val):g}_eta{float(eta):g}".replace(".", ""),
            "label": f"beam={beam_size}，λ={lambda_val}，η={eta}",
            "retrieve": {"beam_size": beam_size, "lambda_val": lambda_val, "eta": eta},
        }

    if "items" in scan:
        if set(scan) != {"items"} or not isinstance(scan["items"], list) or not scan["items"]:
            raise ValueError("parameter_scan.items 必须是非空列表且不能与网格字段混用")
        items = []
        for idx, raw in enumerate(scan["items"]):
            if not isinstance(raw, dict) or set(raw) != {"beam_size", "lambda_val", "eta"}:
                raise ValueError(f"parameter_scan.items[{idx}] 必须且只能包含 beam_size、lambda_val 与 eta")
            items.append(normalize(raw["beam_size"], raw["lambda_val"], raw["eta"], source=f"parameter_scan.items[{idx}]"))
        if len({item["id"] for item in items}) != len(items):
            raise ValueError("parameter_scan.items 存在重复参数组")
        return items

    for field in ("beam_size", "lambda_val", "eta"):
        if not isinstance(scan.get(field), list) or not scan[field]:
            raise ValueError(f"parameter_scan.{field} 必须是非空列表")
    beam_sizes, lambda_values, eta_values = scan["beam_size"], scan["lambda_val"], scan["eta"]
    if any(not isinstance(v, int) or v <= 0 for v in beam_sizes):
        raise ValueError("parameter_scan.beam_size 必须是正整数列表")
    if any(not isinstance(v, (int, float)) or v < 0 for v in (*lambda_values, *eta_values)):
        raise ValueError("parameter_scan.lambda_val 与 eta 必须是非负数列表")
    return [normalize(b, l, e, source="parameter_scan") for b in beam_sizes for l in lambda_values for e in eta_values]


def _named_ablation_items(config: dict[str, Any], key: str, *, require_penalty_order: bool = False) -> list[dict[str, Any]]:
    items = config.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f"{key} 必须是实验项列表")
    normalized = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{key} 的每项必须是对象")
        unsupported = set(item) - {"id", "label", "retrieve"}
        if unsupported:
            raise ValueError(f"{key} 不接受字段: {', '.join(sorted(unsupported))}")
        if not isinstance(item.get("id"), str) or not item["id"] or not isinstance(item.get("label"), str) or not item["label"]:
            raise ValueError(f"{key} 每项必须提供非空 id 与中文 label")
        if not isinstance(item.get("retrieve"), dict):
            raise ValueError(f"{key} 每项的 retrieve 必须是对象")
        normalized.append({"id": item["id"], "label": item["label"], "retrieve": _retrieve_params(config, item["retrieve"])})
    if len({item["id"] for item in normalized}) != len(normalized):
        raise ValueError(f"{key} 存在重复 id")
    if require_penalty_order and normalized and [i["id"] for i in normalized] != ["none", "fixed", "adaptive"]:
        raise ValueError("penalty_ablation 必须按 none、fixed、adaptive 顺序定义三组")
    return normalized


def _shortest_path_params(config: dict[str, Any]) -> dict[str, Any] | None:
    raw = config.get("shortest_path_baseline")
    if raw is None:
        return None
    allowed = {"id", "label", "candidate_topk", "max_paths_per_pair", "path_budget", "max_hop_source", "drop_loopback"}
    if not isinstance(raw, dict) or (set(raw) - allowed) or (allowed - set(raw)):
        raise ValueError("shortest_path_baseline 字段非法或缺失")
    if not isinstance(raw["id"], str) or not raw["id"] or not isinstance(raw["label"], str) or not raw["label"]:
        raise ValueError("shortest_path_baseline 的 id 与 label 必须非空")
    if any(not isinstance(raw[k], int) or raw[k] <= 0 for k in ("candidate_topk", "max_paths_per_pair", "path_budget")):
        raise ValueError("shortest_path_baseline 预算参数必须是正整数")
    if raw["max_hop_source"] != "available_steps" or not isinstance(raw["drop_loopback"], bool):
        raise ValueError("shortest_path_baseline.max_hop_source 或 drop_loopback 非法")
    return raw


def _run_scores_phase(ctx: _Ch3Context) -> None:
    args, config, max_topk = ctx.args, ctx.config, max(ctx.topk_values)
    for split in ctx.splits:
        source = _score_source(config, split)
        caches = {k: ctx.paths.score_dir(args.dataset, args.backbone, f"topk{k}_{split}") / f"{split}.pt"
                  for k in ctx.topk_values}
        max_run_dir = ctx.saturation_dir / f"topk{max_topk}_{split}" / "score"
        _configure_run(args, max_run_dir, command="第三章 top-k 饱和性得分缓存",
                       manifest={"config_path": str(ctx.config_path), "topk": max_topk, "split": split, "output": str(caches[max_topk])})
        cmd = [sys.executable, "-m", "kgqa.retrieve.cli.dump_scores", "--dataset", args.dataset,
               "--ckpt", str(resolve_path(ctx.project_dir, source["ckpt"])),
               "--input_dir", str(resolve_path(ctx.project_dir, source["input_dir"])),
               "--qa_file", str(resolve_path(ctx.project_dir, source["qa_file"])),
               "--split", split, "--topk", str(max_topk), "--output", str(caches[max_topk]),
               "--run_dir", str(max_run_dir), *_runtime_args(args)]
        if source.get("bert_name"):
            cmd += ["--bert_name", source["bert_name"]]
        if source.get("rev"):
            cmd.append("--rev")
        run_command(cmd, max_run_dir, dry_run=args.dry_run)
        _finish_run(args, max_run_dir, "得分缓存")
        ctx.task_progress.update(1)
        for topk in ctx.topk_values:
            if topk != max_topk:
                score_run_dir = ctx.saturation_dir / f"topk{topk}_{split}" / "score"
                _configure_run(args, score_run_dir, command="第三章 top-k 饱和性得分缓存",
                               manifest={"config_path": str(ctx.config_path), "topk": topk, "split": split,
                                         "output": str(caches[topk]), "source_cache": str(caches[max_topk])})
                msg = f"[{'演练' if args.dry_run else 'INFO'}] 由 {caches[max_topk]} 裁剪 topk={topk} → {caches[topk]}"
                if args.dry_run:
                    print(msg)
                else:
                    materialize_truncated_score_cache(caches[max_topk], caches[topk], topk)
                _write_console_note(args, score_run_dir, msg)
                _finish_run(args, score_run_dir, "得分缓存", source_topk=max_topk)
                ctx.task_progress.update(1)
        _eval_saturation_splits(ctx, split, source, caches)


def _eval_saturation_splits(ctx: _Ch3Context, split: str, source: dict[str, Any], caches: dict[int, Path]) -> None:
    args, rp = ctx.args, _retrieve_params(ctx.config, {})
    for topk in ctx.topk_values:
        eval_dir = ctx.saturation_dir / f"topk{topk}_{split}" / "evaluation"
        _configure_run(args, eval_dir, command="第三章 top-k 饱和性检索评测",
                       manifest={"config_path": str(ctx.config_path), "topk": topk, "split": split,
                                 "cache": str(caches[topk]), "score_scheme": {"candidate_gate": "intersection",
                                 "step_score_mode": rp["step_score_mode"], "terminal_entity_eta": rp["eta"]}})
        cmd = [sys.executable, "-m", "kgqa.retrieve.cli.eval", "--dataset", args.dataset, "--backend", "offline",
               "--cache", str(caches[topk]), "--input_dir", str(resolve_path(ctx.project_dir, source["input_dir"])),
               "--output", str(ctx.saturation_dir / f"topk{topk}_{split}" / f"{split}.jsonl"),
               "--summary", str(ctx.saturation_dir / f"topk{topk}_{split}" / f"{split}_summary.json"),
               "--run_dir", str(eval_dir), *_retrieve_args(ctx.config, {}), *_runtime_args(args)]
        run_command(cmd, eval_dir, dry_run=args.dry_run)
        _finish_run(args, eval_dir, "top-k 饱和性评测")
        ctx.task_progress.update(1)


def _run_batch_eval_phase(ctx: _Ch3Context, items: list[dict[str, Any]], *,
                          run_root: Path, output_root: Path, label: str, include_scheme: bool) -> None:
    args, jobs = ctx.args, []
    for item in items:
        for split in ctx.scan_splits:
            cache_path = ctx.paths.score_dir(args.dataset, args.backbone, f"topk{ctx.config['topk']}_{split}") / f"{split}.pt"
            run_dir = run_root / item["id"] / split
            out_jsonl = output_root / item["id"] / f"{split}.jsonl"
            params = _retrieve_params(ctx.config, item.get("retrieve", {}))
            manifest = {"config_path": str(ctx.config_path), "split": split, "cache": str(cache_path),
                        "experiment": item["id"], "experiment_label": item["label"]}
            if include_scheme:
                manifest["score_scheme"] = {"candidate_gate": "intersection",
                                            "step_score_mode": params["step_score_mode"], "terminal_entity_eta": params["eta"]}
            _configure_run(args, run_dir, command=f"第三章{label}", manifest=manifest)
            _write_console_note(args, run_dir, f"[INFO] 该任务由批处理进程执行；输出见 {run_root / 'batch' / 'logs' / 'console.log'}")
            if args.dry_run and run_root != ctx.saturation_dir / "parameter_scan":
                print(f"[演练] {label} {item['label']}：{cache_path} → {out_jsonl}")
            jobs.append({"id": f"{item['id']}_{split}", "run_dir": str(run_dir), "output": str(out_jsonl),
                         "summary": str(output_root / item["id"] / f"{split}_summary.json"), **params})
    if not jobs:
        return
    batch_dir, jobs_file = run_root / "batch", run_root / "jobs.json"
    if not args.dry_run:
        jobs_file.parent.mkdir(parents=True, exist_ok=True)
        jobs_file.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    source = _score_source(ctx.config, ctx.scan_splits[0])
    cache_path = ctx.paths.score_dir(args.dataset, args.backbone, f"topk{ctx.config['topk']}_{ctx.scan_splits[0]}") / f"{ctx.scan_splits[0]}.pt"
    _configure_run(args, batch_dir, command=f"第三章{label}批处理",
                   manifest={"config_path": str(ctx.config_path), "jobs_file": str(jobs_file), "jobs": len(jobs), "cache": str(cache_path)})
    cmd = [sys.executable, "-m", "kgqa.retrieve.cli.eval", "--dataset", args.dataset, "--backend", "offline",
           "--cache", str(cache_path), "--input_dir", str(resolve_path(ctx.project_dir, source["input_dir"])),
           "--jobs_file", str(jobs_file), "--run_dir", str(batch_dir), *_runtime_args(args)]
    run_command(cmd, batch_dir, dry_run=args.dry_run)
    ctx.task_progress.update(len(jobs))


def _run_shortest_path_phase(ctx: _Ch3Context, params: dict[str, Any]) -> None:
    args = ctx.args
    for split in ctx.scan_splits:
        source = _score_source(ctx.config, split)
        cache_path = ctx.paths.score_dir(args.dataset, args.backbone, f"topk{ctx.config['topk']}_{split}") / f"{split}.pt"
        exp_dir = ctx.shortest_path_dir / params["id"]
        cmd = [
            sys.executable, "-m", "kgqa.retrieve.cli.shortest_path", "--dataset", args.dataset,
            "--backbone", args.backbone, "--cache", str(cache_path),
            "--input_dir", str(resolve_path(ctx.project_dir, source["input_dir"])),
            "--candidate_topk", str(params["candidate_topk"]),
            "--max_paths_per_pair", str(params["max_paths_per_pair"]),
            "--path_budget", str(params["path_budget"]),
            *(["--drop_loopback"] if params["drop_loopback"] else ["--no-drop_loopback"]),
            "--output", str(exp_dir / f"{split}.jsonl"), "--summary", str(exp_dir / f"{split}_summary.json"),
            "--run_dir", str(exp_dir / split), *_runtime_args(args),
        ]
        run_command(cmd, exp_dir / split, dry_run=args.dry_run)
        ctx.task_progress.update(1)


def _run_publish_phase(ctx: _Ch3Context) -> None:
    args, confirmed = ctx.args, load_confirmed_config(ctx.config_path)
    candidate_id = confirmed.get("selected_candidate")
    if not candidate_id:
        raise ValueError("已确认检索配置缺少 selected_candidate，无法发布正式检索结果")
    run_dir = ctx.profile_dir / "publish"
    _configure_run(args, run_dir, command="发布已确认检索配置",
                   manifest={"config_path": str(ctx.config_path), "selected_candidate": candidate_id})
    selected_item = None
    for split in confirmed.get("score_source", {}).get("splits", {}):
        source = ctx.profile_dir / "candidates" / candidate_id / f"{split}.jsonl"
        target = ctx.profile_dir / f"{split}.jsonl"
        if not source.is_file():
            selected_item = selected_item or next((i for i in _parameter_scan_items(ctx.config) if i["id"] == candidate_id), None)
            if selected_item is None:
                raise ValueError(f"已确认检索配置引用了未知参数组: {candidate_id}")
            src_cfg = _score_source(ctx.config, split)
            cache_path = ctx.paths.score_dir(args.dataset, args.backbone, f"topk{ctx.config['topk']}_{split}") / f"{split}.pt"
            cand_dir = ctx.saturation_dir / "parameter_scan" / candidate_id / split
            cmd = [sys.executable, "-m", "kgqa.retrieve.cli.eval", "--dataset", args.dataset, "--backend", "offline",
                   "--cache", str(cache_path), "--input_dir", str(resolve_path(ctx.project_dir, src_cfg["input_dir"])),
                   "--output", str(source), "--summary", str(ctx.profile_dir / "candidates" / candidate_id / f"{split}_summary.json"),
                   "--run_dir", str(cand_dir), *_retrieve_args(ctx.config, selected_item["retrieve"]), *_runtime_args(args)]
            if args.dry_run:
                print(f"[演练] 为已确认参数组补生成 {split} 检索结果")
            else:
                _configure_run(args, cand_dir, command="发布前补生成已确认检索结果",
                               manifest={"config_path": str(ctx.config_path), "candidate": candidate_id, "split": split})
                run_command(cmd, cand_dir, dry_run=False)
        if args.dry_run:
            print(f"[演练] 发布 {source} → {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        ctx.task_progress.update(1)
    if not args.dry_run:
        shutil.copy2(ctx.config_path, ctx.profile_dir / "confirmed_config.json")
    _finish_run(args, run_dir, "发布已确认检索配置", candidate=candidate_id)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_dir = Path(args.project_dir).resolve()
    config_path = Path(args.config) if args.config else _default_config(project_dir, args.dataset, args.backbone)
    config = load_json_config(config_path)
    require_fields(config, "dataset", "backbone", "config_id", "topk", "retrieve")
    if args.phase != "publish":
        require_fields(config["retrieve"], "beam_size", "lambda_val", "threshold", "eta")
    if config["dataset"] != args.dataset or config["backbone"] != args.backbone:
        raise ValueError("命令行数据集/基础检索模型与配置不一致")
    if args.backbone == "rearev" and args.phase in {"scores", "all"}:
        raise ValueError("ReaRev 当前只消费既有离线得分缓存，不能生成新的 score 缓存")

    paths = ExperimentPaths(project_dir)
    splits = list(config.get("score_source", {}).get("splits", {}))
    scan_splits = _scan_splits(config)
    topk_values = config.get("topk_candidates", [100, 250, 500, 1000])
    scan_items = _parameter_scan_items(config) if args.phase in {"scan", "all"} else []
    score_items = _named_ablation_items(config, "score_component_ablation") if args.phase in {"score_ablation", "all"} else []
    penalty_items = _named_ablation_items(config, "penalty_ablation", require_penalty_order=True) if args.phase in {"penalty_ablation", "all"} else []
    sp_params = _shortest_path_params(config)
    if args.phase == "score_ablation" and not score_items:
        raise ValueError("当前配置未定义 score_component_ablation，无法执行排序分数消融")
    if args.phase == "penalty_ablation" and not penalty_items:
        raise ValueError("当前配置未定义 penalty_ablation，无法执行冗余惩罚对照")
    if args.phase == "shortest_path" and sp_params is None:
        raise ValueError("当前配置未定义 shortest_path_baseline，无法执行最短路径后处理基线")

    total = (
        (len(topk_values) * len(splits) * 2 if args.phase in {"scores", "all"} else 0)
        + (len(scan_items) + len(score_items) + len(penalty_items)) * len(scan_splits)
        + (len(scan_splits) if args.phase == "shortest_path" or (args.phase == "all" and sp_params) else 0)
        + (len(splits) if args.phase == "publish" else 0)
    )
    ctx = _Ch3Context(
        args=args, project_dir=project_dir, config_path=config_path, config=config, paths=paths,
        saturation_dir=paths.ch3_saturation_dir(args.dataset, args.backbone, config["config_id"]),
        profile_dir=paths.ch3_profile_dir(args.dataset, args.backbone, config["config_id"]),
        score_ablation_dir=paths.ch3_score_ablation_dir(args.dataset, args.backbone, config["config_id"]),
        penalty_ablation_dir=paths.ch3_penalty_ablation_dir(args.dataset, args.backbone, config["config_id"]),
        shortest_path_dir=paths.ch3_shortest_path_dir(args.dataset, args.backbone, config["config_id"]),
        splits=splits, scan_splits=scan_splits, topk_values=topk_values,
        task_progress=tqdm(total=total, desc="第三章实验任务", unit="项", dynamic_ncols=True, disable=args.no_progress or args.dry_run),
    )
    if args.phase in {"scores", "all"}:
        _run_scores_phase(ctx)
    if args.phase in {"scan", "all"}:
        _run_batch_eval_phase(ctx, scan_items, run_root=ctx.saturation_dir / "parameter_scan",
                              output_root=ctx.profile_dir / "candidates", label="检索参数扫描", include_scheme=True)
    if args.phase in {"score_ablation", "all"}:
        _run_batch_eval_phase(ctx, score_items, run_root=ctx.score_ablation_dir,
                              output_root=ctx.score_ablation_dir, label="排序分数消融", include_scheme=True)
    if args.phase in {"penalty_ablation", "all"}:
        _run_batch_eval_phase(ctx, penalty_items, run_root=ctx.penalty_ablation_dir,
                              output_root=ctx.penalty_ablation_dir, label="关系冗余惩罚对照", include_scheme=False)
    if args.phase == "shortest_path" or (args.phase == "all" and sp_params is not None):
        assert sp_params is not None
        _run_shortest_path_phase(ctx, sp_params)
    if args.phase == "publish":
        _run_publish_phase(ctx)
    ctx.task_progress.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
