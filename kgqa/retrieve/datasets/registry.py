"""统一检索框架的数据集适配器注册表。"""
from __future__ import annotations

from types import MappingProxyType

from kgqa.retrieve.datasets.base import DatasetAdapter
from kgqa.retrieve.datasets.cwq import CWQAdapter
from kgqa.retrieve.datasets.metaqa import MetaQAAdapter
from kgqa.retrieve.datasets.webqsp import WebQSPAdapter

ADAPTERS: MappingProxyType[str, type[DatasetAdapter]] = MappingProxyType({
    "webqsp": WebQSPAdapter,
    "metaqa": MetaQAAdapter,
    "cwq": CWQAdapter,
})


def get_adapter(name: str, **kwargs) -> DatasetAdapter:
    if name not in ADAPTERS:
        raise KeyError(f"未注册的数据集适配器: {name}（已注册: {sorted(ADAPTERS)}）")
    return ADAPTERS[name](**kwargs)
