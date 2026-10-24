"""测试与验证完全脱离 SPARQL 的知识图谱属性链预测器。"""

import json
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SparqlFreeAttributePredictor:
    """完全脱离 SPARQL 的属性链预测器：基于知识图谱 Schema 谓词与自然语言本体字典。"""

    # 常见核心图谱数值与时间属性及其自然语言语义别名库
    SCHEMA_ONTOLOGY_LEXICON = {
        ("location.statistical_region.population",): [
            "population", "inhabitants", "residents", "people live", "citizens", "how many people"
        ],
        ("topic_server.population_number",): [
            "population", "inhabitants", "residents", "people live", "population number"
        ],
        ("film.film.initial_release_date",): [
            "release date", "released", "premiere", "debut", "debuted", "came out", "movie released"
        ],
        ("film.film.release_date_s", "film.film_regional_release_date.release_date"): [
            "release date", "regional release", "film released", "movie release"
        ],
        ("music.album.release_date",): [
            "album release date", "album released", "record release", "music album came out"
        ],
        ("people.person.date_of_birth",): [
            "date of birth", "born", "birthday", "birth date", "age", "oldest", "youngest", "born in"
        ],
        ("people.deceased_person.date_of_death",): [
            "date of death", "died", "death date", "deceased", "killed", "passed away", "died on"
        ],
        ("organization.organization.date_founded",): [
            "date founded", "founded", "established", "created", "started", "began", "institution founded"
        ],
        ("sports.sports_team.founded",): [
            "team founded", "sports team founded", "franchise established", "club established"
        ],
        ("architecture.structure.opened",): [
            "structure opened", "building opened", "opened date", "bridge opened", "tower opened"
        ],
        ("zoos.zoo.opened",): [
            "zoo opened", "park opened", "zoo opened earliest", "opened on"
        ],
        ("architecture.museum.established",): [
            "museum established", "museum opened", "gallery established", "exhibition established"
        ],
        ("architecture.structure.construction_started",): [
            "construction started", "built started", "began construction", "ground broken"
        ],
        ("location.location.elevation",): [
            "elevation", "altitude", "height", "high", "tall", "above sea level", "highest mountain"
        ],
        ("location.statistical_region.area",): [
            "area", "square miles", "square kilometers", "sq mi", "sq km", "land area", "largest country"
        ],
        ("film.film.runtime", "film.film_cut.runtime"): [
            "runtime", "running time", "duration", "how long", "length", "minutes", "longest film"
        ],
        ("tv.tv_program.episode_running_time",): [
            "episode runtime", "running time", "episode length", "duration of episode"
        ],
        ("tv.tv_program.number_of_episodes",): [
            "number of episodes", "total episodes", "how many episodes", "episodes"
        ],
        ("tv.tv_program.number_of_seasons",): [
            "number of seasons", "total seasons", "how many seasons", "seasons"
        ],
        ("tv.tv_series_episode.episode_number",): [
            "episode number", "episode order", "which episode"
        ],
        ("education.university.number_of_undergraduates", "measurement_unit.dated_integer.number"): [
            "number of undergraduates", "undergraduates", "undergrad students", "undergrads", "bachelors"
        ],
        ("education.university.number_of_postgraduates", "measurement_unit.dated_integer.number"): [
            "number of postgraduates", "postgraduates", "graduate students", "postgrads", "masters phd"
        ],
        ("location.statistical_region.size_of_armed_forces", "measurement_unit.dated_integer.number"): [
            "size of armed forces", "armed forces", "military size", "troops", "soldiers", "active army"
        ],
        ("location.statistical_region.child_labor_percent", "measurement_unit.dated_percentage.rate"): [
            "child labor percent", "child labor", "children working", "underage workers", "labor rate"
        ],
        ("location.statistical_region.co2_emissions_per_capita", "measurement_unit.dated_metric_ton.number"): [
            "co2 emissions per capita", "carbon emissions", "greenhouse gas", "co2 per capita"
        ],
        ("location.country.calling_code",): [
            "calling code", "phone code", "dialing code", "telephone prefix", "country code"
        ],
        ("location.country.iso_numeric",): [
            "iso numeric", "iso code", "country number code"
        ],
        ("government.politician.government_positions_held", "government.government_position_held.from"): [
            "held position from", "government position", "office from", "served from", "took office",
            "sworn in", "in office after", "became president in"
        ],
        ("sports.pro_athlete.career_start",): [
            "career start", "started pro athlete career", "debuted in sports", "drafted in"
        ],
        ("sports.pro_athlete.career_end",): [
            "career end", "retired in", "last game", "ended pro career"
        ],
        ("american_football.player_passing_statistics.touchdowns",): [
            "touchdowns", "passing touchdowns", "touchdown passes", "tds"
        ],
        ("film.film.netflix_id",): [
            "netflix id", "on netflix", "stream on netflix"
        ],
    }

    def __init__(self) -> None:
        self.chains = list(self.SCHEMA_ONTOLOGY_LEXICON.keys())
        self.documents = []
        for chain, aliases in self.SCHEMA_ONTOLOGY_LEXICON.items():
            # 融合 Schema 原生谓词拆词 + 人工/本体别名短语
            pred_text = " ".join(" ".join(re.split(r"[._]", p)) for p in chain)
            alias_text = " ".join(aliases)
            combined = f"{pred_text} {alias_text}"
            self.documents.append(combined)

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.documents)

    def predict(self, question: str, top_k: int = 5) -> list[tuple[tuple, float]]:
        """输入任意自然语言问句，返回预测匹配的前 K 条属性链及其置信度得分。"""
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        ranked_indices = scores.argsort()[::-1][:top_k]
        return [(self.chains[i], float(scores[i])) for i in ranked_indices if scores[i] > 0.0]


def main() -> None:
    predictor = SparqlFreeAttributePredictor()
    print("SparqlFreeAttributePredictor 初始化成功！支持核心属性链数:", len(predictor.chains))

    # 典型复杂问句测试
    test_cases = [
        "What zoo that opened earliest is there to see in Dallas, TX?",
        "What countries with a child labor rate under 2% speak Portuguese?",
        "What movie with runtime longer than 150 minutes did Leonardo DiCaprio star in?",
        "Which universities in Ohio have the most number of undergraduates?",
        "What winner of the Puerto Rican governor election held position from after January 2, 2009?",
        "Which country speaks Spanish and has calling code 34?",
    ]

    print("\n--- 真实问句脱离 SPARQL 预测属性链测试 ---")
    for q in test_cases:
        ranked = predictor.predict(q, top_k=2)
        print(f"\n[问题]: {q}")
        for rank, (chain, score) in enumerate(ranked, 1):
            print(f"  Top-{rank} (得分: {score:.3f}): {chain}")


if __name__ == "__main__":
    main()
