"""统一路径检索器与检索超参定义。"""
from __future__ import annotations

from dataclasses import dataclass

from kgqa.core.contracts import RetrieveResult, ScoreBundle, ScoreProducer
from kgqa.retrieve import engine
from kgqa.retrieve.datasets.base import DatasetAdapter


@dataclass(frozen=True)
class RetrieveParams:
    eta: float = 1.0
    step_score_mode: str = "joint"
    threshold: float = 0.01
    beam_size: int = 50
    lambda_val: float = 0.2
    penalty_mode: str = "adaptive"
    relation_normalization: str = "global"
    exact_hop: bool = False
    drop_loopback: bool = True

    def as_kwargs(self) -> dict:
        return {
            "eta": self.eta,
            "step_score_mode": self.step_score_mode,
            "threshold": self.threshold,
            "beam_size": self.beam_size,
            "lambda_val": self.lambda_val,
            "penalty_mode": self.penalty_mode,
            "relation_normalization": self.relation_normalization,
            "exact_hop": self.exact_hop,
            "drop_loopback": self.drop_loopback,
        }


class BundleRetriever:
    """基于 ScoreBundle 的统一检索器，统一承载离线缓存与在线前向两条入口。"""

    def __init__(self, adapter: DatasetAdapter, bundle: ScoreBundle):
        self.adapter = adapter
        self.bundle = bundle

    @classmethod
    def from_cache(cls, adapter: DatasetAdapter, cache_path: str) -> BundleRetriever:
        return cls(adapter, adapter.load_scores(cache_path))

    @classmethod
    def from_producer(
        cls,
        adapter: DatasetAdapter,
        producer: ScoreProducer,
        *,
        ckpt_path: str,
        input_dir: str,
        qa_file: str,
        split: str = "test",
        batch_size: int = 16,
        topk: int = 500,
    ) -> BundleRetriever:
        producer.load_checkpoint(ckpt_path)
        bundle = producer.produce(input_dir, qa_file, split=split, batch_size=batch_size, topk=topk)
        return cls(adapter, bundle)

    def _one(self, sample, params: dict) -> RetrieveResult:
        return engine.retrieve_one(
            sample,
            self.adapter.kg_edge_source(sample),
            self.bundle.meta.id2ent,
            self.bundle.meta.id2rel,
            **params,
        )

    def retrieve(self, sample_index: int, **params) -> RetrieveResult:
        merged = {**RetrieveParams().as_kwargs(), **params}
        return self._one(self.bundle.samples[sample_index], merged)

    def retrieve_all(self, *, limit: int = 0, **params) -> list[RetrieveResult]:
        merged = {**RetrieveParams().as_kwargs(), **params}
        samples = self.bundle.samples[:limit] if limit else self.bundle.samples
        return [self._one(s, merged) for s in samples]
