"""构建完全不依赖 SPARQL 的无监督/弱监督训练标签集与 Schema 本体字典。"""

import json
import re
from collections import Counter
from pathlib import Path


# 1. 自然语言极值词汇库
ARGMAX_WORDS = {
    "highest", "largest", "tallest", "longest", "most", "latest", "last", "biggest", "best",
    "deepest", "fastest", "oldest", "greatest", "maximum", "newest", "top"
}
ARGMIN_WORDS = {
    "lowest", "smallest", "shortest", "least", "earliest", "first", "youngest", "worst",
    "closest", "shallowest", "slowest", "minimum", "nearest"
}

# 2. 自然语言比较词汇与短语正则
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

# 3. 常见知识图谱数值与比较属性本体关键词字典（Schema Ontology Dictionary）
SCHEMA_ONTOLOGY_KEYWORDS = {
    # 人口
    ("topic_server.population_number",): ["population", "inhabitant", "resident", "people live"],
    ("location.statistical_region.population",): ["population", "inhabitant", "resident"],
    # 日期与时间
    ("film.film.initial_release_date",): ["release date", "released", "premiere", "debut"],
    ("people.person.date_of_birth",): ["born", "birth date", "date of birth", "birthday"],
    ("people.person.date_of_death",): ["died", "death date", "date of death"],
    ("organization.organization.date_founded",): ["founded", "established", "created", "started"],
    ("sports.sports_team.founded",): ["founded", "established", "created in"],
    ("award.award_ceremony.date",): ["ceremony date", "held on", "awarded in"],
    ("government.government_position_held.from",): ["position", "held position", "office", "served from", "term"],
    # 物理量级
    ("location.location.elevation",): ["elevation", "altitude", "height", "high"],
    ("location.statistical_region.area",): ["area", "square miles", "square km", "size"],
    ("film.film.runtime", "film.film_cut.runtime"): ["runtime", "running time", "duration", "how long", "minutes"],
    # 教育与统计
    ("education.university.number_of_undergraduates", "measurement_unit.dated_integer.number"): [
        "undergraduate", "undergraduates", "undergrad", "undergrads"
    ],
    ("education.university.number_of_postgraduates", "measurement_unit.dated_integer.number"): [
        "postgraduate", "postgraduates", "grad student", "graduate students"
    ],
    ("location.statistical_region.size_of_armed_forces", "measurement_unit.dated_integer.number"): [
        "armed forces", "military size", "troops", "soldiers", "army"
    ],
    ("location.statistical_region.co2_emissions_per_capita", "measurement_unit.dated_metric_ton.number"): [
        "co2", "emissions", "carbon footprint", "per capita"
    ],
    # 体育与统计
    ("american_football.player_passing_statistics.touchdowns",): ["touchdown", "touchdowns", "tds"],
    ("american_football.player_passing_statistics.attempts",): ["passing attempts", "pass attempts", "attempts"],
    ("american_football.player_passing_statistics.completions",): ["completions", "completed passes"],
    # 电话与代码
    ("location.country.calling_code",): ["calling code", "phone code", "dialing code", "area code"],
    ("location.country.iso_numeric",): ["iso numeric", "country code", "iso code"],
    ("film.film.netflix_id",): ["netflix", "netflix id"],
}


def extract_operator_without_sparql(question: str, kind: str) -> str:
    """仅从问句自然语言语法与词法中提取比较/极值算子，零 SPARQL 依赖。"""
    q_low = question.lower()
    if kind == "superlative":
        tokens = set(re.findall(r"\b\w+\b", q_low))
        if "at the earliest" in q_low or "first" in tokens:
            return "argmin"
        if "at the latest" in q_low or "last" in tokens:
            return "argmax"
        if tokens & ARGMIN_WORDS:
            return "argmin"
        if tokens & ARGMAX_WORDS:
            return "argmax"
        if any(w.endswith("est") for w in tokens):
            return "argmax"
        return "argmax"
    if kind == "comparative":
        for pattern in LT_PATTERNS:
            if re.search(pattern, q_low):
                return "lt"
        for pattern in GT_PATTERNS:
            if re.search(pattern, q_low):
                return "gt"
        return "gt"
    return "unknown"


def match_schema_attributes_without_sparql(question: str) -> list[tuple]:
    """通过问句关键词与图谱 Schema 别名进行无监督匹配，识别潜在数值属性。"""
    q_low = question.lower()
    matched = []
    for chain, keywords in SCHEMA_ONTOLOGY_KEYWORDS.items():
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", q_low):
                matched.append(chain)
                break
    return matched


def main() -> None:
    input_path = Path("data/resources/CWQ/origin/ComplexWebQuestions_train.json")
    if not input_path.exists():
        raise FileNotFoundError(f"未找到输入数据文件: {input_path}")

    records = json.loads(input_path.read_text(encoding="utf-8"))
    print(f"正在处理 CWQ 训练集，共 {len(records)} 条样本...")

    router_dataset = []
    operator_dataset = []
    attribute_matching_dataset = []

    operator_stats = Counter()
    attribute_match_count = 0

    for item in records:
        q_id = item["ID"]
        question = item["question"]
        kind = item["compositionality_type"]

        # 1. 题型路由标签（零 SPARQL 介入，基于官方问题与类型）
        router_dataset.append({
            "id": q_id,
            "question": question,
            "type": kind,
        })

        # 2. 比较算子标签（零 SPARQL 介入，纯自然语言规则提取）
        if kind in ("comparative", "superlative"):
            op = extract_operator_without_sparql(question, kind)
            operator_dataset.append({
                "id": q_id,
                "question": question,
                "type": kind,
                "operator": op,
            })
            operator_stats[(kind, op)] += 1

        # 3. 属性链匹配标签（零 SPARQL 介入，纯 Schema 语义匹配）
        matched_chains = match_schema_attributes_without_sparql(question)
        if matched_chains:
            attribute_match_count += 1
            attribute_matching_dataset.append({
                "id": q_id,
                "question": question,
                "type": kind,
                "matched_chains": [list(c) for c in matched_chains],
            })

    output_dir = Path("data/resources/CWQ")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "sparql_free_training_labels.json"

    export_bundle = {
        "metadata": {
            "source": "ComplexWebQuestions_train.json",
            "sparql_used": False,
            "total_records": len(records),
            "router_samples": len(router_dataset),
            "operator_samples": len(operator_dataset),
            "attribute_matched_samples": len(attribute_matching_dataset),
        },
        "router_labels": router_dataset,
        "operator_labels": operator_dataset,
        "attribute_matches": attribute_matching_dataset,
    }

    out_file.write_text(json.dumps(export_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"生成完成！已落盘至: {out_file}")
    print(f"路由标签样本数: {len(router_dataset)}")
    print(f"算子标签样本数: {len(operator_dataset)}")
    print("算子分布统计:", dict(operator_stats))
    print(f"Schema 属性匹配样本数: {attribute_match_count}")


if __name__ == "__main__":
    main()
