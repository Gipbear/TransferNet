"""高级脱离 SPARQL 的知识图谱属性链预测实验。

探索多种不依赖 SPARQL 的方法：
1. 基于本体元数据扩展的 TF-IDF 检索 (Lexical Schema Search)
2. 基于 Sentence Transformer 密集向量语义匹配 (Dense Schema Search)
3. 密集与稀疏混合检索 (Hybrid Dense + Lexical Search)
4. 带有实体类型约束/聚焦项增强的语义检索
"""

import json
import re
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from kgqa.retrieve.cwq_comparison import extract_comparison_spec, ComparisonParseError
from kgqa.agent.workflow.templates import numeric_chain, ChainIndex
from sklearn.model_selection import KFold


# 谓词核心语义词扩充字典（无监督 Schema 本体知识库）
PRED_EXPANSIONS = {
    "birth": ["born", "birthday", "birth date", "age", "oldest", "youngest", "born in", "native of"],
    "death": ["died", "death date", "date of death", "deceased", "passed away", "killed in"],
    "runtime": ["running time", "duration", "how long", "length", "minutes", "hours", "longest film", "shortest film"],
    "population": ["inhabitants", "residents", "citizens", "how many people", "people live", "most populous"],
    "release": ["released", "premiere", "debut", "debuted", "came out", "movie released", "album release"],
    "founded": ["established", "created", "started", "began", "institution founded", "franchise founded"],
    "opened": ["structure opened", "building opened", "opened date", "inaugurated", "established", "park opened"],
    "elevation": ["altitude", "height", "high", "tall", "above sea level", "highest mountain", "meters high"],
    "area": ["square miles", "square kilometers", "sq mi", "sq km", "land area", "largest country", "surface area"],
    "touchdowns": ["passing touchdowns", "touchdown passes", "tds", "thrown", "scored"],
    "calling_code": ["phone code", "dialing code", "telephone prefix", "country calling code"],
    "iso_numeric": ["iso code", "country number code", "numeric code"],
    "armed_forces": ["military size", "troops", "soldiers", "active army", "military personnel", "armed forces"],
    "undergraduates": ["undergraduate students", "undergrads", "bachelors", "undergraduate enrollment"],
    "postgraduates": ["graduate students", "postgrads", "masters phd", "postgraduate enrollment"],
    "child_labor": ["children working", "underage workers", "labor rate", "child employment percent"],
    "co2": ["carbon emissions", "greenhouse gas", "co2 per capita", "carbon footprint", "metric tons"],
    "gdp": ["gross domestic product", "economy size", "economic output", "real gdp", "gdp deflator"],
    "positions_held": ["held position", "office from", "served from", "took office", "sworn in", "became president"],
    "career_start": ["career start", "started pro career", "debuted in sports", "drafted in", "began career in"],
    "career_end": ["career end", "retired in", "last game", "ended career in", "hung up jersey"],
    "episodes": ["total episodes", "how many episodes", "number of episodes", "episode count"],
    "seasons": ["total seasons", "how many seasons", "number of seasons", "season count"],
    "people_born_here": ["birthplace", "born here", "native athlete", "born in this city", "hometown"],
    "symbols": ["official symbol", "date adopted", "state symbol", "national flag adopted"],
    "energy_use": ["energy consumption", "energy use per capita", "kgoe", "power consumption"],
    "migration": ["net migration", "immigrants", "emigrants", "migrants number"],
    "employment": ["employment percentage", "unemployment rate", "part time employment percent"],
    "surface_elevation": ["water surface elevation", "lake elevation", "reservoir elevation"],
}


def build_schema_documents(chains: list[tuple]) -> list[str]:
    """为知识图谱 108 条属性链构建自然语言描述文本。"""
    docs = []
    for chain in chains:
        parts = []
        for p in chain:
            tokens = re.split(r"[._]", p)
            parts.extend(tokens)
        raw_text = " ".join(parts)
        
        # 命中本体语义扩充
        extra = []
        for key, aliases in PRED_EXPANSIONS.items():
            if any(key in p for p in chain):
                extra.extend(aliases)
        
        doc = f"{raw_text} {' '.join(extra)}"
        docs.append(doc)
    return docs


class AdvancedSparqlFreePredictor:
    """结合 Dense Embedding 与 Lexical Hybrid 的零 SPARQL 属性链预测器。"""

    def __init__(self, chains: list[tuple], model_path: str, alpha: float = 0.6) -> None:
        self.chains = chains
        self.alpha = alpha  # dense 权重，1-alpha 为 tf-idf 权重
        self.docs = build_schema_documents(chains)
        
        # 1. 稀疏检索 TF-IDF
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.docs)
        
        # 2. 稠密检索 Dense MiniLM
        self.dense_model = SentenceTransformer(model_path)
        self.doc_embeddings = self.dense_model.encode(
            self.docs, convert_to_numpy=True, normalize_embeddings=True
        )

    def predict(self, question: str, top_k: int = 5, mode: str = "hybrid") -> list[tuple[tuple, float]]:
        # 提取聚焦 query (增强比较/极值修饰词)
        q_vec_tfidf = self.vectorizer.transform([question])
        tfidf_scores = cosine_similarity(q_vec_tfidf, self.tfidf_matrix)[0]
        
        if mode == "tfidf":
            final_scores = tfidf_scores
        elif mode == "dense":
            q_emb = self.dense_model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
            final_scores = self.doc_embeddings @ q_emb
        elif mode == "hybrid":
            q_emb = self.dense_model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
            dense_scores = self.doc_embeddings @ q_emb
            # 归一化后加权
            final_scores = self.alpha * dense_scores + (1 - self.alpha) * tfidf_scores
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ranked = np.argsort(final_scores)[::-1][:top_k]
        return [(self.chains[i], float(final_scores[i])) for i in ranked]


def main() -> None:
    data = json.load(open("data/resources/CWQ/origin/ComplexWebQuestions_train.json"))
    chains_set = json.load(open("data/resources/CWQ/all_108_attribute_chains.json"))
    all_chains = [tuple(c) for c in chains_set]

    samples_by_kind = defaultdict(list)
    for d in data:
        k = d["compositionality_type"]
        q = d["question"]
        if k in ("comparative", "superlative"):
            try:
                spec = extract_comparison_spec(k, d["sparql"])
                samples_by_kind[k].append((q, spec.attribute_chain))
            except ComparisonParseError:
                pass
        elif k == "conjunction":
            c = numeric_chain(d["sparql"])
            if c:
                samples_by_kind[k].append((q, c))

    model_path = "/home/jsh_wsl_smi/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    predictor = AdvancedSparqlFreePredictor(all_chains, model_path=model_path, alpha=0.65)

    def eval_batch(examples, mode="hybrid"):
        questions = [q for q, _ in examples]
        true_chains = [c for _, c in examples]
        
        # 1. 计算 TF-IDF 相似度
        q_tfidf = predictor.vectorizer.transform(questions)
        tfidf_mat = cosine_similarity(q_tfidf, predictor.tfidf_matrix)  # (N, 108)
        
        # 2. 计算 Dense 相似度
        if mode in ("dense", "hybrid"):
            q_emb = predictor.dense_model.encode(
                questions, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            )
            dense_mat = q_emb @ predictor.doc_embeddings.T  # (N, 108)
        
        if mode == "tfidf":
            sim_mat = tfidf_mat
        elif mode == "dense":
            sim_mat = dense_mat
        elif mode == "hybrid":
            sim_mat = predictor.alpha * dense_mat + (1 - predictor.alpha) * tfidf_mat
        
        t1, t2, t5, total = 0, 0, 0, len(examples)
        for i in range(total):
            ranked_idx = np.argsort(sim_mat[i])[::-1][:5]
            preds = [predictor.chains[idx] for idx in ranked_idx]
            tc = true_chains[i]
            if preds and preds[0] == tc:
                t1 += 1
            if tc in preds[:2]:
                t2 += 1
            if tc in preds[:5]:
                t5 += 1
        return t1/total, t2/total, t5/total

    print("Evaluating Comparative (1,466 samples)...")
    c_tfidf = eval_batch(samples_by_kind["comparative"], mode="tfidf")
    c_dense = eval_batch(samples_by_kind["comparative"], mode="dense")
    c_hyb = eval_batch(samples_by_kind["comparative"], mode="hybrid")

    print("Evaluating Superlative (1,407 samples)...")
    s_tfidf = eval_batch(samples_by_kind["superlative"], mode="tfidf")
    s_dense = eval_batch(samples_by_kind["superlative"], mode="dense")
    s_hyb = eval_batch(samples_by_kind["superlative"], mode="hybrid")

    print("Evaluating Conjunction (1,449 samples)...")
    j_tfidf = eval_batch(samples_by_kind["conjunction"], mode="tfidf")
    j_dense = eval_batch(samples_by_kind["conjunction"], mode="dense")
    j_hyb = eval_batch(samples_by_kind["conjunction"], mode="hybrid")

    print("\n" + "="*80)
    print("RESULTS BREAKDOWN:")
    for kind, tfidf, dense, hyb in [
        ("Comparative", c_tfidf, c_dense, c_hyb),
        ("Superlative", s_tfidf, s_dense, s_hyb),
        ("Conjunction", j_tfidf, j_dense, j_hyb),
    ]:
        print(f"\n--- {kind} ---")
        print(f"  [TF-IDF 全量 Schema]: Top-1={tfidf[0]*100:.2f}%, Top-2={tfidf[1]*100:.2f}%, Top-5={tfidf[2]*100:.2f}%")
        print(f"  [Dense MiniLM-L6]:    Top-1={dense[0]*100:.2f}%, Top-2={dense[1]*100:.2f}%, Top-5={dense[2]*100:.2f}%")
        print(f"  [Hybrid 混合检索]:     Top-1={hyb[0]*100:.2f}%, Top-2={hyb[1]*100:.2f}%, Top-5={hyb[2]*100:.2f}%")
    print("="*80)


if __name__ == "__main__":
    main()
