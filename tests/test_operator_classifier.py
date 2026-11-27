"""单元测试：基于大模型弱监督蒸馏的零词表轻量算子分类器。"""

from __future__ import annotations

import unittest
from kgqa.agent.workflow.sparql_free_predictor import (
    OperatorClassifier,
    extract_operator_without_sparql,
)
import kgqa.agent.workflow.sparql_free_predictor as sfp_module


class OperatorClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = OperatorClassifier.get_default()

    def test_no_manual_lexicon_in_module(self) -> None:
        """验证已彻底清除人工硬编码词表属性，保证学术纯洁性。"""
        banned_attributes = [
            "ARGMAX_WORDS",
            "ARGMIN_WORDS",
            "LT_PATTERNS",
            "GT_PATTERNS",
        ]
        for attr in banned_attributes:
            self.assertFalse(
                hasattr(sfp_module, attr),
                f"模块中依然存在人工硬编码词表: {attr}",
            )

    def test_superlative_argmax_prediction(self) -> None:
        questions = [
            "What movie directed by Christopher Nolan has the longest runtime?",
            "What is the highest mountain in North America?",
            "Which city has the largest population in Texas?",
        ]
        for q in questions:
            op, conf = self.classifier.predict(q, "superlative")
            self.assertEqual(op, "argmax", f"问句预测失败: {q}")
            self.assertGreaterEqual(conf, 0.5)

    def test_superlative_argmin_prediction(self) -> None:
        questions = [
            "Which university Eleanor Roosevelt attended was founded earliest?",
            "What is the lowest elevation in California?",
            "Which state has the smallest area in the US?",
        ]
        for q in questions:
            op, conf = self.classifier.predict(q, "superlative")
            self.assertEqual(op, "argmin", f"问句预测失败: {q}")
            self.assertGreaterEqual(conf, 0.5)

    def test_comparative_gt_prediction(self) -> None:
        questions = [
            "Which actor born after 1990 is in Inception?",
            "What city has a population greater than 1000000?",
            "Which politician served in office for more than 10 years?",
        ]
        for q in questions:
            op, conf = self.classifier.predict(q, "comparative")
            self.assertEqual(op, "gt", f"问句预测失败: {q}")
            self.assertGreaterEqual(conf, 0.5)

    def test_comparative_lt_prediction(self) -> None:
        questions = [
            "Which athlete born before 1985 won a gold medal?",
            "What country has fewer than 500000 residents?",
            "Which building was constructed prior to 1900?",
        ]
        for q in questions:
            op, conf = self.classifier.predict(q, "comparative")
            self.assertEqual(op, "lt", f"问句预测失败: {q}")
            self.assertGreaterEqual(conf, 0.5)

    def test_unknown_kind_handling(self) -> None:
        op, conf = self.classifier.predict("Who is the president?", "composition")
        self.assertEqual(op, "unknown")
        self.assertEqual(conf, 0.5)

    def test_extract_operator_compatibility_function(self) -> None:
        op, conf = extract_operator_without_sparql(
            "What is the oldest university in the world?", "superlative"
        )
        self.assertEqual(op, "argmax")
        self.assertGreaterEqual(conf, 0.5)


if __name__ == "__main__":
    unittest.main()
