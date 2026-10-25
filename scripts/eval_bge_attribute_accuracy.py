"""全量评估基于 BAAI/bge-base-en-v1.5 的纯无监督（零人工字典）属性链预测准确率。"""

import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from kgqa.agent.workflow.sparql_free_predictor import resolve_default_dense_model
from kgqa.retrieve.cwq_comparison import ComparisonParseError, extract_comparison_spec


def load_dataset(path: str):
    data = json.load(open(path, encoding="utf-8"))
    samples = []
    for d in data:
        q = d["question"]
        sparql = d.get("sparql", "")
        kind = d.get("compositionality_type", "")
        chain = None
        if kind in ("comparative", "superlative") and sparql:
            try:
                spec = extract_comparison_spec(kind, sparql)
                samples.append((kind, q, spec.attribute_chain))
            except ComparisonParseError:
                pass
        elif kind == "conjunction" and sparql:
            from kgqa.agent.workflow.templates import numeric_chain
            c = numeric_chain(sparql)
            if c:
                samples.append((kind, q, c))
    return samples


def eval_predictor(samples, dense_model, tfidf_vec, tfidf_mat, doc_embs, alpha=0.65):
    questions = [q for _, q, _ in samples]
    golds = [c for _, _, c in samples]

    bge_queries = [f"Represent this sentence for searching relevant passages: {q}" for q in questions]
    q_tfidf = tfidf_vec.transform(questions)
    q_embs = dense_model.encode(bge_queries, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

    tfidf_sim = q_tfidf @ tfidf_mat.T
    if hasattr(tfidf_sim, "toarray"):
        tfidf_sim = tfidf_sim.toarray()
    dense_sim = q_embs @ doc_embs.T

    # 1. 纯 TF-IDF
    # 2. 纯 BGE Dense
    # 3. 双塔 Hybrid
    sim_dict = {
        "bge_dense_raw": dense_sim,
        "bge_hybrid_raw": alpha * dense_sim + (1.0 - alpha) * tfidf_sim,
    }

    results = {}
    for mode, scores in sim_dict.items():
        top1, top3, top5 = 0, 0, 0
        by_kind = {}
        for (kind, _, gold), score_row in zip(samples, scores):
            ranked_idx = np.argsort(-score_row)
            chains_ranked = [all_chains[i] for i in ranked_idx[:5]]
            h1 = int(gold == chains_ranked[0])
            h3 = int(gold in chains_ranked[:3])
            h5 = int(gold in chains_ranked[:5])
            top1 += h1
            top3 += h3
            top5 += h5

            if kind not in by_kind:
                by_kind[kind] = {"top1": 0, "top3": 0, "top5": 0, "n": 0}
            by_kind[kind]["top1"] += h1
            by_kind[kind]["top3"] += h3
            by_kind[kind]["top5"] += h5
            by_kind[kind]["n"] += 1

        n = len(samples)
        results[mode] = {
            "top1": top1 / n * 100,
            "top3": top3 / n * 100,
            "top5": top5 / n * 100,
            "by_kind": {
                k: {
                    "top1": v["top1"] / v["n"] * 100,
                    "top3": v["top3"] / v["n"] * 100,
                    "top5": v["top5"] / v["n"] * 100,
                    "n": v["n"],
                }
                for k, v in by_kind.items()
            },
        }
    return results


def main() -> None:
    global all_chains
    train_samples = load_dataset("data/resources/CWQ/origin/ComplexWebQuestions_train.json")
    dev_samples = load_dataset("data/resources/CWQ/origin/ComplexWebQuestions_dev.json")
    print(f"Loaded Train: {len(train_samples)} samples, Dev: {len(dev_samples)} samples.")

    chains_path = Path("data/resources/CWQ/all_108_attribute_chains.json")
    all_chains = [tuple(c) for c in json.loads(chains_path.read_text(encoding="utf-8"))]
    print(f"Loaded {len(all_chains)} total unique candidate chains.")

    docs_raw = [" ".join([t for p in c for t in re.split(r"[._]", p)]) for c in all_chains]

    model_path = resolve_default_dense_model()
    print(f"Loading dense model from: {model_path}")
    dense_model = SentenceTransformer(str(model_path))

    doc_embs = dense_model.encode(docs_raw, normalize_embeddings=True)
    tfidf_raw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(docs_raw)
    mat_raw = tfidf_raw.transform(docs_raw)

    print("Evaluating Train (N=4,322)...")
    train_res = eval_predictor(train_samples, dense_model, tfidf_raw, mat_raw, doc_embs)
    print("Evaluating Dev (N=559)...")
    dev_res = eval_predictor(dev_samples, dense_model, tfidf_raw, mat_raw, doc_embs)

    print("\n" + "=" * 80)
    print("BGE-base-en-v1.5 纯零人工字典评测结果:")
    print("=" * 80)
    print(f"Train Hybrid: Top-1={train_res['bge_hybrid_raw']['top1']:.2f}%, Top-3={train_res['bge_hybrid_raw']['top3']:.2f}%, Top-5={train_res['bge_hybrid_raw']['top5']:.2f}%")
    print(f"Dev   Hybrid: Top-1={dev_res['bge_hybrid_raw']['top1']:.2f}%, Top-3={dev_res['bge_hybrid_raw']['top3']:.2f}%, Top-5={dev_res['bge_hybrid_raw']['top5']:.2f}%")

    out_file = Path("data/analysis/20261024_1715__ch5_sparql_free_recomputation/attribute_prediction_accuracy_report.json")
    cur_data = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    cur_data["bge_train_dense"] = train_res["bge_dense_raw"]
    cur_data["bge_train_hybrid"] = train_res["bge_hybrid_raw"]
    cur_data["bge_dev_dense"] = dev_res["bge_dense_raw"]
    cur_data["bge_dev_hybrid"] = dev_res["bge_hybrid_raw"]
    out_file.write_text(json.dumps(cur_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated accuracy report saved to {out_file}")


if __name__ == "__main__":
    main()
