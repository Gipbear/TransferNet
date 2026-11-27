"""core 的跨域契约与辅助函数。"""
from __future__ import annotations

import unittest


class TestCoreContracts(unittest.TestCase):
    def test_contract_types_are_available_from_core(self):
        from kgqa.core.contracts import (
            CacheMeta,
            MetricSpec,
            QASample,
            ReasonPath,
            RetrieveResult,
            SampleScore,
            ScoreBundle,
            ScoreProducer,
        )
        self.assertEqual(QASample.__module__, "kgqa.core.contracts")
        self.assertEqual(ReasonPath.__module__, "kgqa.core.contracts")
        self.assertEqual(RetrieveResult.__module__, "kgqa.core.contracts")
        self.assertEqual(MetricSpec.__module__, "kgqa.core.contracts")
        self.assertEqual(SampleScore.__module__, "kgqa.core.contracts")
        self.assertEqual(CacheMeta.__module__, "kgqa.core.contracts")
        self.assertEqual(ScoreBundle.__module__, "kgqa.core.contracts")
        self.assertEqual(ScoreProducer.__module__, "kgqa.core.contracts")

    def test_compatibility_reexport_shims_are_removed(self):
        from pathlib import Path
        kgqa_root = Path(__file__).resolve().parents[2] / "kgqa"
        for rel in (
            "agent/common/entity_mapping.py",
            "agent/common/metrics.py",
            "agent/common/qa_data.py",
            "backbone/base.py",
        ):
            self.assertFalse((kgqa_root / rel).exists(), msg=f"不应保留兼容转发文件: {rel}")

    def test_core_qa_and_answer_helpers_preserve_behavior(self):
        from kgqa.core.answer_metrics import compute_answer_metrics
        from kgqa.core.qa_formats import parse_webqsp_qa_line

        sample = parse_webqsp_qa_line("what is this [m.topic]\tm.answer|m.answer\n")
        self.assertEqual(sample.question, "what is this")
        self.assertEqual(sample.topic_mid, "m.topic")
        self.assertEqual(sample.gold_mids, ["m.answer"])
        self.assertEqual(compute_answer_metrics(["M.Answer"], ["m.answer"])["hit1"], 1)


if __name__ == "__main__":
    unittest.main()
