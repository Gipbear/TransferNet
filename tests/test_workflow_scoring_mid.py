import unittest

from kgqa.agent.workflow.scoring import WorkflowScorer


class TestWorkflowScorerMIDAlignment(unittest.TestCase):
    def test_text_matching_without_mids(self):
        answer = {
            "answers": ["Paris"],
            "cited_indices": [1],
            "format_ok": True,
        }
        paths = [
            {"path": [["France", "capital", "Paris"]], "canonical_tail": "Paris"}
        ]
        gold = ["Paris"]
        metrics = WorkflowScorer._metrics(answer, paths, gold)
        self.assertEqual(metrics["hit_any"], 1)
        self.assertEqual(metrics["hit1"], 1)
        self.assertEqual(metrics["exact_match"], 1)

    def test_mid_alignment_when_text_differs(self):
        # 大模型生成了演员真实姓名，但标签文本只记录了俗名或别名，两者通过 MID 对齐成功
        answer = {
            "answers": ["William Roache"],
            "cited_indices": [1],
            "format_ok": True,
        }
        paths = [
            {
                "path": [["Coronation Street", "actor", "William Roache"]],
                "canonical_tail": "William Roache",
                "tail_mid": "m.01j_gs",
            }
        ]
        # 标签文本未能完全字面匹配，但提供了 golden_mids
        gold = ["m.01j_gs"]
        gold_mids = ["m.01j_gs"]
        metrics = WorkflowScorer._metrics(answer, paths, gold, gold_mids)
        self.assertEqual(metrics["hit_any"], 1)
        self.assertEqual(metrics["hit1"], 1)
        self.assertEqual(metrics["exact_match"], 1)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["pred_n"], 1)
        self.assertEqual(metrics["gold_n"], 1)

    def test_symbolic_answers_excluded_from_faithfulness(self):
        """符号补全答案只进入答案指标，不计入 LLM 幻觉与引用。"""
        initial = {"answers": ["Paris", "Lyon"], "cited_indices": [1], "format_ok": True}
        final = {"answers": ["Paris", "Lyon", "Marseille"], "cited_indices": [], "format_ok": True}
        paths = [
            {"path": [["France", "capital", "Paris"]], "canonical_tail": "Paris"},
            {"path": [["France", "city", "Lyon"]], "canonical_tail": "Lyon"},
        ]
        metrics = WorkflowScorer._metrics(final, paths, ["Paris"], llm_answer=initial)
        self.assertEqual(metrics["hallucination_rate"], 0.0)
        self.assertEqual(metrics["citation_accuracy"], 1.0)
        raw = WorkflowScorer._metrics(final, paths, ["Paris"])
        self.assertGreater(raw["hallucination_rate"], 0.0)
        self.assertEqual(raw["citation_accuracy"], 0.0)

    def test_llm_output_skips_rejection(self):
        record = {
            "initial": {"answers": ["Paris"], "cited_indices": [1],
                        "format_ok": True, "is_rejection": False},
            "call_results": [
                {"answers": ["Paris"], "cited_indices": [1],
                 "format_ok": True, "is_rejection": False},
                {"answers": [], "cited_indices": [], "format_ok": True, "is_rejection": True},
            ],
        }
        output = WorkflowScorer._llm_output(record)
        self.assertEqual(output["answers"], ["Paris"])

    def test_mid_alignment_hit1_follows_answer_order(self):
        """MID 对齐后的 hit1 按答案顺序计算，不受集合迭代顺序影响。"""
        answer = {"answers": ["Bob", "Alice"], "cited_indices": [1], "format_ok": True}
        paths = [
            {"path": [["T", "r", "Alice"]], "canonical_tail": "Alice", "tail_mid": "m.a"},
            {"path": [["T", "r", "Bob"]], "canonical_tail": "Bob", "tail_mid": "m.b"},
        ]
        metrics = WorkflowScorer._metrics(answer, paths, ["m.b"], ["m.b"])
        self.assertEqual(metrics["hit1"], 1)

    def test_mid_hit1_survives_when_text_f1_is_high(self):
        """答案集合扩大抬高文本 F1 后，MID 口径的首位命中仍要保留。"""
        answer = {"answers": ["Alice", "Bob"], "cited_indices": [], "format_ok": True}
        paths = [
            {"path": [["T", "r", "Alice"]], "canonical_tail": "Alice", "tail_mid": "m.a"},
            {"path": [["T", "r", "Bob"]], "canonical_tail": "Bob", "tail_mid": "m.b"},
        ]
        metrics = {"hit_any": 1, "hit1": 0, "exact_match": 0, "f1": 0.9,
                   "precision": 0.9, "recall": 0.9, "tp": 1, "pred_n": 2, "gold_n": 1}
        WorkflowScorer._align_mid_metrics(metrics, answer["answers"], paths, ["m.a"])
        self.assertEqual(metrics["hit1"], 1)
        self.assertGreaterEqual(metrics["hit_any"], metrics["hit1"])


if __name__ == "__main__":
    unittest.main()
