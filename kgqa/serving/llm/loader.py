"""统一的 Unsloth LLM 模型加载契约与加载器。"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelLoadConfig:
    """base 模型与可选 LoRA adapter 的加载配置。"""

    model_name: str
    max_seq_length: int
    model_precision: str = "4bit"
    text_only: bool = False
    local_files_only: bool = True

    def to_unsloth_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model_name": self.model_name,
            "max_seq_length": self.max_seq_length,
            "dtype": None,
            "load_in_4bit": self.model_precision == "4bit",
            "load_in_16bit": self.model_precision == "16bit",
            "local_files_only": self.local_files_only,
        }
        if self.text_only:
            kwargs["text_only"] = True
        return kwargs


def load_unsloth_model(
    cfg: ModelLoadConfig,
    *,
    adapter_path: str | None = None,
    for_inference: bool = True,
) -> tuple[Any, Any]:
    """按统一配置加载 Unsloth 模型与 tokenizer，可选挂接 LoRA adapter。"""
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        sys.exit("[Error] unsloth 未安装。请运行: pip install unsloth")

    model_obj, tokenizer = FastLanguageModel.from_pretrained(**cfg.to_unsloth_kwargs())
    if cfg.text_only and not getattr(model_obj.config, "architectures", None):
        model_obj.config.architectures = [type(model_obj).__name__]
    if adapter_path:
        from peft import PeftModel
        model_obj = PeftModel.from_pretrained(model_obj, adapter_path)
    if for_inference:
        FastLanguageModel.for_inference(model_obj)
        model_obj.eval()
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    return model_obj, tokenizer
