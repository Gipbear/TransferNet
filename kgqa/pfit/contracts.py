"""PFIT 构建、训练与评测流水线的显式数据契约。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PfitBuildConfig:
    """PFIT SFT 训练集构造配置。"""

    dataset: str
    input_path: str
    exp_dir: str
    fmt: str = "v2"
    path_format: str = "arrow"
    entity_repr: str | None = None
    entity_map_path: str | None = None
    shuffle: bool = True
    show_score: bool = False
    distractor_ratio: float | None = None
    dedupe_tail_paths: bool = False
    sample_n: int = 0
    stratify_by_hop: bool = False
    include_rejection: bool = False
    rejection_oversample: int = 1
    synthetic_rejection_ratio: float = 0.0
    block_group: str | None = None
    block_size: int = 20
    block_blocks: int = 2
    seed: int = 42
    output_name: str = "sft_train.jsonl"
    system_prompt_file: str | None = None


@dataclass(frozen=True)
class PfitEvalConfig:
    """PFIT 本地模型评测配置。"""

    dataset: str
    input_path: str
    exp_dir: str
    adapter: str | None = None
    fmt: str = "v2"
    path_format: str = "chain"
    entity_repr: str | None = None
    entity_map_path: str | None = None
    show_score: bool = False
    noise_paths: int = 0
    dedupe_tail_paths: bool = False
    shuffle_paths: bool = False
    max_paths: int = 0
    num_runs: int = 1
    reject_prompt: bool = False
    no_paths: bool = False
    limit: int = 0
    seed: int = 0
    intervention: str | None = None
    cite_src: str | None = None
    system_prompt_file: str | None = None
    model: str = "unsloth/meta-llama-3.1-8b-instruct-bnb-4bit"
    model_precision: str = "4bit"
    text_only: bool = False
    direct_answer: bool = False
    max_seq_length: int = 2048
    max_new_tokens: int = 256
    batch_size: int = 4
    show_progress: bool = True
    progress_interval: int = 50
    run_dir: str | None = None


@dataclass(frozen=True)
class PfitApiEvalConfig:
    """PFIT OpenAI 兼容 API 评测配置。"""

    dataset: str
    input_path: str
    exp_dir: str
    model: str
    system_prompt_file: str
    fmt: str = "v2"
    path_format: str = "chain"
    entity_repr: str | None = None
    base_url: str = "https://api.siliconflow.cn/v1"
    api_key_env: str = "SILICONFLOW_API_KEY"
    limit: int = 0
    max_paths: int = 0
    concurrency: int = 8
    max_tokens: int = 512
    temperature: float = 0.0
    enable_thinking: bool = False
    timeout: int = 120
    max_retries: int = 4
    run_dir: str | None = None
