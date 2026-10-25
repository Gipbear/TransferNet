"""单元测试：完全脱离 SPARQL 的知识图谱属性链预测器。"""

from __future__ import annotations

import unittest
from pathlib import Path
from kgqa.agent.workflow.sparql_free_predictor import (
    SparqlFreeAttributePredictor,
    build_chain_document,
)


class SparqlFreeAttributePredictorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_chains = [
            ("film.film.runtime", "film.film_cut.runtime"),
            ("people.person.date_of_birth",),
            ("location.statistical_region.population",),
            ("sports.pro_athlete.career_start",),
            ("government.politician.government_positions_held", "government.government_position_held.from"),
        ]
        self.predictor_tfidf = SparqlFreeAttributePredictor(self.sample_chains)

    def test_build_chain_document_contains_expected_tokens(self) -> None:
        doc = build_chain_document(("film.film.runtime", "film.film_cut.runtime"))
        self.assertIn("film", doc)
        self.assertIn("runtime", doc)
        self.assertIn("cut", doc)

    def test_tfidf_prediction_matches_top_chain(self) -> None:
        ranked = self.predictor_tfidf.predict(
            "What movie directed by Christopher Nolan has the longest runtime?", top_k=2
        )
        self.assertEqual(ranked[0][0], ("film.film.runtime", "film.film_cut.runtime"))

        ranked_birth = self.predictor_tfidf.predict(
            "Which person with birth date after 1980 acted in Inception?", top_k=2
        )
        self.assertEqual(ranked_birth[0][0], ("people.person.date_of_birth",))

    def test_topology_pruning_filters_irrelevant_domains(self) -> None:
        # 问句同时提到 movie 和 people，但图谱拓扑已知当前候选实体为 film
        q = "Which film featuring young actors has the greatest runtime?"
        # 强制只允许 film 领域
        ranked = self.predictor_tfidf.predict(q, top_k=1, allowed_domains=["film"])
        self.assertEqual(ranked[0][0][0].split(".")[0], "film")

        # 强制只允许 people 领域
        ranked_person = self.predictor_tfidf.predict(q, top_k=1, allowed_domains=["people"])
        self.assertEqual(ranked_person[0][0][0].split(".")[0], "people")

    def test_dense_hybrid_initialization_if_model_present(self) -> None:
        model_path = Path(
            "/home/jsh_wsl_smi/.cache/huggingface/hub/"
            "models--sentence-transformers--all-MiniLM-L6-v2/snapshots/"
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        )
        if not model_path.exists():
            self.skipTest("本地未找到 MiniLM 权重目录，跳过 Dense 测试")

        predictor_hybrid = SparqlFreeAttributePredictor(
            self.sample_chains, dense_model_path=str(model_path), hybrid_alpha=0.65
        )
        # 测试完全不依赖人工词典的跨同义词向量泛化能力: born -> date_of_birth
        ranked_born = predictor_hybrid.predict("Which actor born after 1980 acted in Inception?", top_k=1)
        self.assertEqual(ranked_born[0][0], ("people.person.date_of_birth",))

        # 测试 began playing -> career_start
        ranked_career = predictor_hybrid.predict("Which player began playing in 2005?", top_k=1)
        self.assertEqual(ranked_career[0][0], ("sports.pro_athlete.career_start",))

    def test_template_library_sparql_free_integration(self) -> None:
        from kgqa.agent.workflow.templates import TemplateLibrary

        library = TemplateLibrary()
        library._fit_attributes([])
        plan = library.comparison_plan("What movie has the longest runtime?", "superlative")
        self.assertIn("candidate_chains", plan)
        self.assertEqual(plan["operator"], "argmax")
        self.assertGreater(plan["confidence"], 0.8)

        comp_plan = library.comparison_plan("Which actor born after 1990 is in Inception?", "comparative")
        self.assertEqual(comp_plan["operator"], "gt")
        self.assertIn("1990", str(comp_plan["threshold"]))


if __name__ == "__main__":
    unittest.main()
