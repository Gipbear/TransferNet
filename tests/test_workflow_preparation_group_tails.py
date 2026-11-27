"""验证离线准备阶段按 Ch5 服务端口径导出关系组全图尾实体。"""

import unittest
from types import SimpleNamespace

import torch

from kgqa.agent.workflow.preparation import InputPreparation


def _source(threshold: float = 0.9) -> dict:
    edges = {1: [(10, 2), (10, 3)]}
    adapter = SimpleNamespace(
        kg_edge_source=lambda sample: SimpleNamespace(valid_edges_dict=edges)
    )
    sample = SimpleNamespace(
        e_score_indices=torch.tensor([2, 3]),
        e_score_values=torch.tensor([0.95, 0.50]),
    )
    return {
        "adapter": adapter, "samples": [sample],
        "id2ent": {1: "m.topic", 2: "m.alice", 3: "m.charlie"},
        "id2rel": {10: "film.film.starring"},
        "ent2id": {"m.topic": 1},
        "rel2id": {"film.film.starring": 10},
        "threshold": threshold,
    }


class TestPreparationGroupTails(unittest.TestCase):
    def setUp(self) -> None:
        self.preparation = InputPreparation.__new__(InputPreparation)

    def test_export_uses_prediction_threshold(self) -> None:
        self.preparation._group_tail_source = _source(0.9)
        paths = [{"path": [["m.topic", "film.film.starring", "Alice"]]}]
        tails = self.preparation._build_group_tails(0, ("m.topic",), paths)
        self.assertEqual(tails, {"m.topic|film.film.starring": ["m.alice"]})

    def test_export_keeps_both_tails_at_lower_threshold(self) -> None:
        self.preparation._group_tail_source = _source(0.4)
        paths = [{"path": [["m.topic", "film.film.starring", "Alice"]]}]
        tails = self.preparation._build_group_tails(0, ("m.topic",), paths)
        self.assertEqual(tails["m.topic|film.film.starring"], ["m.alice", "m.charlie"])

    def test_export_skips_unknown_relation(self) -> None:
        self.preparation._group_tail_source = _source(0.9)
        paths = [{"path": [["m.topic", "film.film.unknown", "Alice"]]}]
        self.assertEqual(self.preparation._build_group_tails(0, ("m.topic",), paths), {})

    def test_export_skips_paths_over_two_hops(self) -> None:
        self.preparation._group_tail_source = _source(0.9)
        paths = [{"path": [
            ["m.topic", "film.film.starring", "Alice"],
            ["Alice", "film.film.starring", "Bob"],
            ["Bob", "film.film.starring", "Charlie"],
        ]}]
        self.assertEqual(self.preparation._build_group_tails(0, ("m.topic",), paths), {})

    def test_export_without_cache_returns_empty(self) -> None:
        self.preparation._group_tail_source = None
        paths = [{"path": [["m.topic", "film.film.starring", "Alice"]]}]
        self.assertEqual(self.preparation._build_group_tails(0, ("m.topic",), paths), {})


if __name__ == "__main__":
    unittest.main()
