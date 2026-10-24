"""脱离 SPARQL 的知识图谱数值与比较属性链预测器与算子抽取器。

基于 Freebase 本体 Schema 自然语言语义解构、预训练语义向量以及图拓扑候选剪枝，
实现全流程零 SPARQL 依赖的属性链预测与比较/极值算子抽取。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 知识图谱常见核心谓词自然语言本体别名与语义扩充库
SCHEMA_ONTOLOGY_EXPANSIONS: dict[str, list[str]] = {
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

# 比较与极值词典正则模式（用于零 SPARQL 算子抽取）
ARGMAX_WORDS = {
    "highest", "largest", "tallest", "longest", "most", "latest", "last", "biggest", "best",
    "deepest", "fastest", "oldest", "greatest", "maximum", "newest", "top"
}
ARGMIN_WORDS = {
    "lowest", "smallest", "shortest", "least", "earliest", "first", "youngest", "worst",
    "closest", "shallowest", "slowest", "minimum", "nearest"
}
LT_PATTERNS = [
    r"\bbefore\b", r"\bless than\b", r"\bfewer than\b", r"\bunder\b", r"\bbelow\b",
    r"\bshorter than\b", r"\byounger than\b", r"\bprior to\b", r"\bsmaller than\b",
    r"\blower than\b", r"\bup to\b"
]
GT_PATTERNS = [
    r"\bafter\b", r"\bmore than\b", r"\bgreater than\b", r"\babove\b", r"\bhigher than\b",
    r"\blonger than\b", r"\bolder than\b", r"\bsince\b", r"\bbeginning\b", r"\blarger than\b",
    r"\bexceeding\b", r"\bfrom after\b", r"\bover\b", r"\bpast\b"
]


def extract_operator_without_sparql(question: str, kind: str) -> tuple[str, float]:
    """仅从问句自然语言语法与词法中提取比较/极值算子，零 SPARQL 依赖。"""
    q_low = question.lower()
    if kind == "superlative":
        tokens = set(re.findall(r"\b\w+\b", q_low))
        if "at the earliest" in q_low or "first" in tokens:
            return "argmin", 0.99
        if "at the latest" in q_low or "last" in tokens:
            return "argmax", 0.99
        if tokens & ARGMIN_WORDS:
            return "argmin", 0.98
        if tokens & ARGMAX_WORDS:
            return "argmax", 0.98
        if any(w.endswith("est") for w in tokens):
            return "argmax", 0.90
        return "argmax", 0.85
    if kind == "comparative":
        for pattern in LT_PATTERNS:
            if re.search(pattern, q_low):
                return "lt", 0.98
        for pattern in GT_PATTERNS:
            if re.search(pattern, q_low):
                return "gt", 0.98
        return "gt", 0.85
    return "unknown", 0.50


def build_chain_document(chain: Sequence[str]) -> str:
    """将一条属性链的谓词序列转换为富含自然语言语义的描述文本。"""
    tokens: list[str] = []
    for predicate in chain:
        tokens.extend(re.split(r"[._]", predicate))
    base_text = " ".join(tokens)

    extra_words: list[str] = []
    for key, aliases in SCHEMA_ONTOLOGY_EXPANSIONS.items():
        if any(key in pred for pred in chain):
            extra_words.extend(aliases)

    return f"{base_text} {' '.join(extra_words)}"


def load_default_chains() -> list[tuple[str, ...]]:
    """装载知识图谱默认属性链集合（优先本地 JSON 缓存）。"""
    cached_path = Path("data/resources/CWQ/all_108_attribute_chains.json")
    if cached_path.exists():
        loaded = json.loads(cached_path.read_text(encoding="utf-8"))
        return [tuple(c) for c in loaded]
    # 基础核心后备链
    return [
        ("film.film.runtime", "film.film_cut.runtime"),
        ("people.person.date_of_birth",),
        ("people.deceased_person.date_of_death",),
        ("location.statistical_region.population",),
        ("sports.sports_team.founded",),
        ("location.location.elevation",),
        ("location.statistical_region.area",),
        ("location.country.calling_code",),
        ("location.country.iso_numeric",),
    ]


class SparqlFreeAttributePredictor:
    """零 SPARQL 依赖的知识图谱属性链预测器。

    支持 TF-IDF 词法检索、Dense 密集语义向量检索及双通道 Hybrid 融合模式，
    同时提供基于图谱实体类型的拓扑候选剪枝接口。
    """

    def __init__(
        self,
        chains: Sequence[tuple[str, ...]] | None = None,
        dense_model_path: str | None = None,
        hybrid_alpha: float = 0.65,
    ) -> None:
        self.chains = list(chains) if chains is not None else load_default_chains()
        self.hybrid_alpha = hybrid_alpha
        self.documents = [build_chain_document(c) for c in self.chains]

        # 稀疏 TF-IDF 检索通道
        self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.documents)

        # 稠密 Dense 向量通道 (按需离线加载)
        self.dense_model = None
        self.doc_embeddings = None
        if dense_model_path and Path(dense_model_path).exists():
            from sentence_transformers import SentenceTransformer

            self.dense_model = SentenceTransformer(dense_model_path)
            self.doc_embeddings = self.dense_model.encode(
                self.documents, convert_to_numpy=True, normalize_embeddings=True
            )

    @property
    def labels(self) -> list[tuple[str, ...]]:
        """与历史 ChainIndex 保持同构的属性链类别列表接口。"""
        return self.chains

    def rank(self, question: str, top_k: int = 5) -> list[tuple[tuple[str, ...], float]]:
        """与历史 ChainIndex 保持兼容的检索接口。"""
        return self.predict(question, top_k=top_k)

    def predict(
        self,
        question: str,
        top_k: int = 5,
        allowed_domains: Sequence[str] | None = None,
    ) -> list[tuple[tuple[str, ...], float]]:
        """对自然语言问句预测最匹配的属性链，支持领域拓扑剪枝。"""
        # 计算 TF-IDF 得分
        q_vec = self.tfidf_vectorizer.transform([question])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]

        # 计算综合匹配得分
        if self.dense_model is not None and self.doc_embeddings is not None:
            q_emb = self.dense_model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
            dense_scores = self.doc_embeddings @ q_emb
            combined = self.hybrid_alpha * dense_scores + (1.0 - self.hybrid_alpha) * tfidf_scores
        else:
            combined = tfidf_scores

        # 若提供图谱实体领域约束，进行拓扑候选剪枝
        if allowed_domains:
            domain_set = set(allowed_domains)
            for idx, chain in enumerate(self.chains):
                root_domain = chain[0].split(".")[0]
                if root_domain not in domain_set:
                    combined[idx] -= 1e5

        ranked_indices = np.argsort(combined)[::-1][:top_k]
        return [(self.chains[i], float(combined[i])) for i in ranked_indices]
