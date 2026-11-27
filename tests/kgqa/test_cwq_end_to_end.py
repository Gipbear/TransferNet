import os
import tempfile
import unittest

import torch

from tests.kgqa.integration import ARTIFACT_TEST_SKIP_REASON, artifact_test_available

CKPT = "data/ckpt/RoG_CWQ/model-37-0.4803.pt"
INPUT_DIR = "data/input/RoG-CWQ"
QA_FILE = "data/input/RoG-CWQ/test_simple.json"


@unittest.skipUnless(artifact_test_available(CKPT, QA_FILE), ARTIFACT_TEST_SKIP_REASON)
class TestCWQEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kgqa.retrieve.cli.dump_scores import main as dump_main
        cls.cache = os.path.join(tempfile.mkdtemp(), "cwq_small.pt")
        dump_main(["--dataset", "cwq", "--ckpt", CKPT, "--input_dir", INPUT_DIR,
                   "--qa_file", QA_FILE, "--output", cls.cache, "--limit", "20",
                   "--bert_name", "BAAI/bge-base-en-v1.5", "--rev"])

    def _offline(self):
        from kgqa.retrieve.datasets.registry import get_adapter
        from kgqa.retrieve.backends import BundleRetriever
        adapter = get_adapter("cwq", input_dir=INPUT_DIR)
        return BundleRetriever.from_cache(adapter, cache_path=self.cache)

    def test_cache_contains_triples(self):
        cache = torch.load(self.cache, weights_only=False)
        self.assertEqual(len(cache["samples"]), 20)
        self.assertTrue(all(s.get("triples") for s in cache["samples"]))

    def test_offline_retrieves_paths(self):
        backend = self._offline()
        results = backend.retrieve_all()
        self.assertEqual(len(results), len(backend.bundle.samples))
        self.assertTrue(any(r.paths for r in results))

    def test_answer_eval_hit1_positive(self):
        from kgqa.retrieve.cli.eval import _gold_strings
        from kgqa.retrieve.eval.answer_eval import answer_record, answer_summary
        backend = self._offline()
        adapter = backend.adapter
        spec = adapter.metric_spec()
        id2ent = backend.bundle.meta.id2ent
        results = backend.retrieve_all()
        records = []
        for r, s in zip(results, backend.bundle.samples):
            gold = _gold_strings(s, adapter, id2ent, spec.gold_key)
            records.append(answer_record(pred=list(r.prediction.keys()),
                                         gold=sorted(gold), hop=s.hop))
        summary = answer_summary(records, spec)
        self.assertIn("hit1", summary["overall"])
        # 口径一致时 hit1 不应为 0（ckpt acc 0.42，20 条全 miss 概率约 1.8e-5）
        self.assertGreater(summary["overall"]["hit1"], 0.0)

    def test_online_offline_parity_first3(self):
        from kgqa.retrieve.datasets.registry import get_adapter
        from kgqa.backbone.cwq import CWQScoreProducer
        from kgqa.retrieve.backends import BundleRetriever
        adapter = get_adapter("cwq", input_dir=INPUT_DIR)
        producer = CWQScoreProducer(limit=20, bert_name="BAAI/bge-base-en-v1.5", rev=True)
        online = BundleRetriever.from_producer(
            adapter, producer, ckpt_path=CKPT, input_dir=INPUT_DIR, qa_file=QA_FILE
        )
        off = self._offline()
        for idx in range(3):
            ro = online.retrieve(idx)
            rf = off.retrieve(idx)
            self.assertEqual([p["path"] for p in ro.paths], [p["path"] for p in rf.paths])


if __name__ == "__main__":
    unittest.main()
