"""全量评估不同配置下的属性链预测准确率（Top-1 / Top-3 / Top-5）。

涵盖：
1. 有监督 SPARQL 训练基线 (ChainIndex，5折交叉验证)
2. 纯 TF-IDF (无扩充词典)
3. 纯 TF-IDF (含本体常识别名扩充库)
4. 纯 Dense 预训练向量 (无扩充词典)
5. 纯 Dense 预训练向量 (含本体常识别名扩充库)
6. 双塔混合检索 Hybrid (无扩充词典)
7. 双塔混合检索 Hybrid (含本体常识别名扩充库)
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold

from kgqa.agent.workflow.templates import ChainIndex, numeric_chain
from kgqa.retrieve.cwq_comparison import ComparisonParseError, extract_comparison_spec


SCHEMA_EXP = {
    "birth": ["born", "birthday", "birth date", "age", "oldest", "youngest", "born in", "native of"],
    "death": ["died", "death date", "date of death", "deceased", "passed away", "killed in"],
    "runtime": ["running time", "duration", "how long", "length", "minutes", "hours", "longest film"],
    "population": ["inhabitants", "residents", "citizens", "how many people", "people live", "most populous"],
    "release": ["released", "premiere", "debut", "debuted", "came out", "movie released", "album release"],
    "founded": ["established", "created", "started", "began", "institution founded", "franchise founded"],
    "opened": ["structure opened", "building opened", "opened date", "inaugurated", "established", "park opened"],
    "elevation": ["altitude", "height", "high", "tall", "above sea level", "highest mountain", "meters high"],
    "area": ["square miles", "square kilometers", "sq mi", "sq km", "land area", "largest country"],
    "touchdowns": ["passing touchdowns", "touchdown passes", "tds", "thrown", "scored"],
    "calling_code": ["phone code", "dialing code", "telephone prefix", "country calling code"],
    "iso_numeric": ["iso code", "country number code", "numeric code"],
    "armed_forces": ["military size", "troops", "soldiers", "active army", "military personnel"],
    "undergraduates": ["undergraduate students", "undergrads", "bachelors", "undergraduate enrollment"],
    "postgraduates": ["graduate students", "postgrads", "masters phd", "postgraduate enrollment"],
    "child_labor": ["children working", "underage workers", "labor rate", "child employment percent"],
    "co2": ["carbon emissions", "greenhouse gas", "co2 per capita", "carbon footprint", "metric tons"],
    "gdp": ["gross domestic product", "economy size", "economic output", "real gdp", "gdp deflator"],
    "positions_held": ["held position", "office from", "served from", "took office", "became president"],
    "career_start": ["career start", "started pro career", "debuted in sports", "drafted in", "began career"],
    "career_end": ["career end", "retired in", "last game", "ended career in", "hung up jersey"],
    "episodes": ["total episodes", "how many episodes", "number of episodes", "episode count"],
    "seasons": ["total seasons", "how many seasons", "number of seasons", "season count"],
    "people_born_here": ["birthplace", "born here", "native athlete", "born in this city", "hometown"],
}


def load_dataset(path: str):
    data = json.load(open(path, encoding="utf-8"))
    samples = []
    for d in data:
        k = d.get("compositionality_type")
        q = d.get("question")
        sparql = d.get("sparql", "")
        if k in ("comparative", "superlative") and sparql:
            try:
                spec = extract_comparison_spec(k, sparql)
                samples.append((k, q, spec.attribute_chain))
            except ComparisonParseError:
                pass
        elif k == "conjunction" and sparql:
            c = numeric_chain(sparql)
            if c:
                samples.append((k, q, c))
    return samples


def main() -> None:
    train_samples = load_dataset("data/resources/CWQ/origin/ComplexWebQuestions_train.json")
    dev_samples = load_dataset("data/resources/CWQ/origin/ComplexWebQuestions_dev.json")
    print(f"Loaded Train: {len(train_samples)} samples, Dev: {len(dev_samples)} samples.")

    chains_path = Path("data/resources/CWQ/all_108_attribute_chains.json")
    all_chains = [tuple(c) for c in json.loads(chains_path.read_text(encoding="utf-8"))]
    print(f"Loaded {len(all_chains)} total unique candidate chains in Freebase.")

    # 1. 准备 Schema 文档
    # 纯拆词（零人工扩展）
    docs_raw = [" ".join([t for p in c for t in re.split(r"[._]", p)]) for c in all_chains]
    # 含本体常识扩展
    docs_exp = []
    for c in all_chains:
        base = " ".join([t for p in c for t in re.split(r"[._]", p)])
        extra = [w for k, v in SCHEMA_EXP.items() if any(k in p for p in c) for w in v]
        docs_exp.append(f"{base} {' '.join(extra)}")

    # 2. 向量模型与矩阵
    model_path = "/home/jsh_wsl_smi/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    dense_model = SentenceTransformer(model_path)

    print("Encoding schema candidate documents...")
    emb_raw = dense_model.encode(docs_raw, normalize_embeddings=True)
    emb_exp = dense_model.encode(docs_exp, normalize_embeddings=True)

    tfidf_raw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(docs_raw)
    mat_raw = tfidf_raw.transform(docs_raw)

    tfidf_exp = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(docs_exp)
    mat_exp = tfidf_exp.transform(docs_exp)

    # 3. 评估函数
    def eval_unsupervised(samples, emb, tfidf_vec, tfidf_mat, alpha=0.65, mode="hybrid"):
        questions = [q for _, q, _ in samples]
        golds = [c for _, _, c in samples]
        q_tfidf = tfidf_vec.transform(questions)
        q_embs = dense_model.encode(questions, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

        top1, top3, top5 = 0, 0, 0
        by_kind = defaultdict(lambda: {"top1": 0, "top3": 0, "top5": 0, "n": 0})

        for i, (k, _, gold) in enumerate(samples):
            by_kind[k]["n"] += 1
            if mode == "tfidf":
                scores = cosine_similarity(q_tfidf[i], tfidf_mat)[0]
            elif mode == "dense":
                scores = emb @ q_embs[i]
            else:  # hybrid
                d_scores = emb @ q_embs[i]
                t_scores = cosine_similarity(q_tfidf[i], tfidf_mat)[0]
                scores = alpha * d_scores + (1.0 - alpha) * t_scores

            ranked_idx = np.argsort(scores)[::-1]
            preds = [all_chains[idx] for idx in ranked_idx]

            if gold == preds[0]:
                top1 += 1
                by_kind[k]["top1"] += 1
            if gold in preds[:3]:
                top3 += 1
                by_kind[k]["top3"] += 1
            if gold in preds[:5]:
                top5 += 1
                by_kind[k]["top5"] += 1

        n = len(samples)
        return {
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

    # 4. 有监督基线 5 折交叉验证
    print("\nRunning 5-Fold Cross Validation for Supervised SPARQL Baseline (ChainIndex)...")
    examples = [(q, c) for _, q, c in train_samples]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    supervised_top1, supervised_top3, supervised_top5 = [], [], []
    for train_idx, val_idx in kf.split(examples):
        tr = [examples[i] for i in train_idx]
        val = [examples[i] for i in val_idx]
        idx = ChainIndex(tr)
        t1, t3, t5 = 0, 0, 0
        for q, gold in val:
            ranked = idx.rank(q, top_k=5)
            preds = [item[0] for item in ranked]
            if preds and gold == preds[0]:
                t1 += 1
            if gold in preds[:3]:
                t3 += 1
            if gold in preds[:5]:
                t5 += 1
        supervised_top1.append(t1 / len(val) * 100)
        supervised_top3.append(t3 / len(val) * 100)
        supervised_top5.append(t5 / len(val) * 100)

    sup_res = {
        "top1": np.mean(supervised_top1),
        "top3": np.mean(supervised_top3),
        "top5": np.mean(supervised_top5),
    }

    # 5. 无监督各配置评测
    print("Evaluating unsupervised configurations on all 4,322 CWQ train samples...")
    res_tfidf_raw = eval_unsupervised(train_samples, emb_raw, tfidf_raw, mat_raw, mode="tfidf")
    res_tfidf_exp = eval_unsupervised(train_samples, emb_exp, tfidf_exp, mat_exp, mode="tfidf")
    res_dense_raw = eval_unsupervised(train_samples, emb_raw, tfidf_raw, mat_raw, mode="dense")
    res_dense_exp = eval_unsupervised(train_samples, emb_exp, tfidf_exp, mat_exp, mode="dense")
    res_hyb_raw = eval_unsupervised(train_samples, emb_raw, tfidf_raw, mat_raw, alpha=0.65, mode="hybrid")
    res_hyb_exp = eval_unsupervised(train_samples, emb_exp, tfidf_exp, mat_exp, alpha=0.65, mode="hybrid")

    # 6. Dev 独立集测试
    print("Evaluating unsupervised configurations on 559 CWQ dev samples...")
    dev_hyb_raw = eval_unsupervised(dev_samples, emb_raw, tfidf_raw, mat_raw, alpha=0.65, mode="hybrid")
    dev_hyb_exp = eval_unsupervised(dev_samples, emb_exp, tfidf_exp, mat_exp, alpha=0.65, mode="hybrid")

    # 7. 打印对比总表
    print("\n" + "=" * 90)
    print("全量 4,322 条样本属性链预测准确率综合对比表 (All 108 Freebase Chains)")
    print("=" * 90)
    print(f"{'配置方案 / 评测模式':<38} | {'Top-1 准确率':<12} | {'Top-3 准确率':<12} | {'Top-5 准确率':<12}")
    print("-" * 90)
    print(f"{'0. 有监督 SPARQL 训练基线 (ChainIndex 5-Fold)':<38} | {sup_res['top1']:6.2f}%      | {sup_res['top3']:6.2f}%      | {sup_res['top5']:6.2f}%")
    print(f"{'1. 纯 TF-IDF (无扩充词典, 纯拆词)':<38} | {res_tfidf_raw['top1']:6.2f}%      | {res_tfidf_raw['top3']:6.2f}%      | {res_tfidf_raw['top5']:6.2f}%")
    print(f"{'2. 纯 TF-IDF (含本体常识别名扩充)':<38} | {res_tfidf_exp['top1']:6.2f}%      | {res_tfidf_exp['top3']:6.2f}%      | {res_tfidf_exp['top5']:6.2f}%")
    print(f"{'3. 纯 Dense 预训练向量 (无扩充词典, 纯拆词)':<38} | {res_dense_raw['top1']:6.2f}%      | {res_dense_raw['top3']:6.2f}%      | {res_dense_raw['top5']:6.2f}%")
    print(f"{'4. 纯 Dense 预训练向量 (含本体常识别名扩充)':<38} | {res_dense_exp['top1']:6.2f}%      | {res_dense_exp['top3']:6.2f}%      | {res_dense_exp['top5']:6.2f}%")
    print(f"{'5. ★ 双塔混合 Hybrid (无扩充词典, 零人工先验)':<38} | {res_hyb_raw['top1']:6.2f}%      | {res_hyb_raw['top3']:6.2f}%      | {res_hyb_raw['top5']:6.2f}%")
    print(f"{'6. ★ 双塔混合 Hybrid (含本体常识别名扩充)':<38} | {res_hyb_exp['top1']:6.2f}%      | {res_hyb_exp['top3']:6.2f}%      | {res_hyb_exp['top5']:6.2f}%")
    print("=" * 90)

    print("\n[细分题型表现：双塔 Hybrid 零人工先验 (方案 5) vs 双塔 Hybrid 含本体常识 (方案 6)]")
    for k in ["comparative", "superlative", "conjunction"]:
        k5 = res_hyb_raw["by_kind"][k]
        k6 = res_hyb_exp["by_kind"][k]
        print(f"  • {k:12s} (N={k5['n']:4d}):")
        print(f"      - 零人工先验 (无扩充) : Top-1={k5['top1']:5.2f}% | Top-3={k5['top3']:5.2f}% | Top-5={k5['top5']:5.2f}%")
        print(f"      - 含本体常识 (有扩充) : Top-1={k6['top1']:5.2f}% | Top-3={k6['top3']:5.2f}% | Top-5={k6['top5']:5.2f}%")

    print("\n[独立验证集 Dev (N=559) 泛化测试]")
    print(f"  • 双塔 Hybrid 零人工先验 (无扩充) : Top-1={dev_hyb_raw['top1']:5.2f}% | Top-3={dev_hyb_raw['top3']:5.2f}% | Top-5={dev_hyb_raw['top5']:5.2f}%")
    print(f"  • 双塔 Hybrid 含本体常识 (有扩充) : Top-1={dev_hyb_exp['top1']:5.2f}% | Top-3={dev_hyb_exp['top3']:5.2f}% | Top-5={dev_hyb_exp['top5']:5.2f}%")

    # 保存报告
    out_path = Path("data/analysis/20261024_1715__ch5_sparql_free_recomputation/attribute_prediction_accuracy_report.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({
            "supervised_5fold": sup_res,
            "tfidf_raw": res_tfidf_raw,
            "tfidf_exp": res_tfidf_exp,
            "dense_raw": res_dense_raw,
            "dense_exp": res_dense_exp,
            "hybrid_raw": res_hyb_raw,
            "hybrid_exp": res_hyb_exp,
            "dev_hybrid_raw": dev_hyb_raw,
            "dev_hybrid_exp": dev_hyb_exp,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved detailed evaluation report to {out_path}")


if __name__ == "__main__":
    main()
