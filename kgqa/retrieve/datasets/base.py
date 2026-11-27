"""数据集适配器接口（薄数据提供者）。"""
from __future__ import annotations

from abc import ABC, abstractmethod

from kgqa.core.contracts import MetricSpec, QASample, ScoreBundle
from kgqa.retrieve.cache.base import score_bundle_from_cache
from kgqa.retrieve.graph.base import KGEdgeSource


class DatasetAdapter(ABC):
    name: str
    max_hop: int
    default_cache_dataset: str

    @abstractmethod
    def load_qa(self, path: str, limit: int = 0) -> list[QASample]: ...

    @abstractmethod
    def entity_name(self, entity_id: str) -> str: ...

    @abstractmethod
    def kg_edge_source(self, sample=None) -> KGEdgeSource:
        """sample 为鸭子类型：逐样本子图数据集（CWQ）传带 .triples 的 SampleScore；
        全局图数据集（WebQSP/MetaQA）忽略该参数。"""

    def load_scores(self, cache_path: str) -> ScoreBundle:
        """加载与当前数据集对齐的得分缓存。"""
        return score_bundle_from_cache(cache_path, self.default_cache_dataset)

    @abstractmethod
    def metric_spec(self) -> MetricSpec: ...
