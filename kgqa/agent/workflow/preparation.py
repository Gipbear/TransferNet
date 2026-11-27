"""对齐既有 RoG/MID 子图，只导出运行时白名单字段。"""

import json
from collections import defaultdict
from pathlib import Path

from kgqa.agent.workflow.models import RuntimeQuestion
from kgqa.retrieve.api.service import group_tails_from_path
from kgqa.retrieve.cwq_comparison import align_sample_entity_ids
from kgqa.retrieve.datasets.registry import get_adapter


class InputPreparation:
    def __init__(self, rog_dir: str | Path, mid_dir: str | Path, *,
                 cache_path: str | Path | None = None, dataset: str = "cwq",
                 prediction_threshold: float = 0.9) -> None:
        self.rog_dir, self.mid_dir = Path(rog_dir), Path(mid_dir)
        self.names = (self.rog_dir / "entities.txt").read_text().splitlines()
        self.mids = (self.mid_dir / "entities.txt").read_text().splitlines()
        self._group_tail_source = self._load_group_tail_source(
            cache_path, dataset, prediction_threshold
        )

    def prepare(self, retrieval: str | Path, output: str | Path, split: str = "test") -> dict:
        records = {row["sample_index"]: row for row in self._rows(Path(retrieval))}
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        count = unresolved = 0
        with (self.rog_dir / f"{split}_simple.json").open() as left, \
                (self.mid_dir / f"{split}_simple.json").open() as right, target.open("w") as handle:
            for index, pair in enumerate(zip(left, right, strict=True)):
                if index not in records:
                    continue
                rog, identified = [json.loads(line) for line in pair]
                if rog["id"] != identified["id"] or rog["question"] != records[index]["question"]:
                    raise ValueError(f"样本 {index} ID 或问题不一致")
                question = self._question(index, rog, identified, records[index])
                handle.write(json.dumps(question.to_dict(), ensure_ascii=False) + "\n")
                count += 1
                unresolved += sum(not item["mids"] for item in question.candidates)
        if count != len(records):
            raise ValueError("输入样本数量不一致，禁止丢弃未对齐样本")
        return {"n": count, "unresolved_candidate_n": unresolved, "uses_gold": False,
                "group_tail_source": self._group_tail_source is not None}

    @staticmethod
    def _load_group_tail_source(cache_path: str | Path | None, dataset: str,
                                prediction_threshold: float) -> dict | None:
        """加载得分缓存，用于离线导出与 Ch5 服务端口径一致的全图关系组尾实体。"""
        if not cache_path:
            return None
        adapter = get_adapter(dataset)
        bundle = adapter.load_scores(str(cache_path))
        id2ent = {int(ent_id): mid for ent_id, mid in bundle.meta.id2ent.items()}
        id2rel = {int(rel_id): name for rel_id, name in bundle.meta.id2rel.items()}
        ent2id: dict[str, int] = {}
        for ent_id, mid in id2ent.items():
            ent2id.setdefault(str(mid), ent_id)
        rel2id: dict[str, int] = {}
        for rel_id, name in id2rel.items():
            rel2id.setdefault(str(name), rel_id)
        return {
            "adapter": adapter, "samples": bundle.samples,
            "id2ent": id2ent, "id2rel": id2rel,
            "ent2id": ent2id, "rel2id": rel2id,
            "threshold": float(prediction_threshold),
        }

    def _build_group_tails(self, index: int, topics: tuple[str, ...],
                           paths: list[dict]) -> dict[str, list[str]]:
        source = self._group_tail_source
        if source is None or not 0 <= index < len(source["samples"]):
            return {}
        sample = source["samples"][index]
        prediction_ids = {
            int(ent_id)
            for ent_id, value in zip(
                sample.e_score_indices.tolist(), sample.e_score_values.tolist()
            )
            if float(value) >= source["threshold"]
        }
        valid_edges = source["adapter"].kg_edge_source(sample).valid_edges_dict
        group_tails: dict[str, list[str]] = {}
        seen_groups: set[tuple[str, tuple[str, ...]]] = set()
        for topic in topics:
            topic_id = source["ent2id"].get(str(topic))
            if topic_id is None:
                continue
            for item in paths:
                rel_names = [str(step[1]) for step in item.get("path", []) if len(step) >= 2]
                if not 1 <= len(rel_names) <= 2:
                    continue
                group_key = (topic, tuple(rel_names))
                if group_key in seen_groups:
                    continue
                seen_groups.add(group_key)
                rel_ids = [source["rel2id"].get(name) for name in rel_names]
                if any(rel_id is None for rel_id in rel_ids):
                    continue
                entry = group_tails_from_path(
                    [topic_id], rel_ids, valid_edges,
                    source["id2ent"], source["id2rel"], prediction_ids,
                )
                if entry is None:
                    continue
                key, tails = entry
                group_tails.setdefault(key, tails)
        return group_tails

    def _question(self, index: int, rog: dict, identified: dict, retrieved: dict) -> RuntimeQuestion:
        mapping = align_sample_entity_ids(rog["subgraph"]["tuples"], identified["subgraph"]["tuples"], index)
        name_to_mids = defaultdict(set)
        for local_id, mid_ids in mapping.items():
            for mid_id in mid_ids:
                name_to_mids[self.names[local_id]].add(self.mids[mid_id].lstrip(":"))
        topics = tuple(dict.fromkeys(self.mids[int(i)].lstrip(":") for i in identified["entities"]))
        paths, candidates, seen = [], [], set()
        for item in retrieved.get("mmr_reason_paths", []):
            path = {"path": item["path"], "log_score": item.get("log_score", 0.0)}
            if item["path"]:
                tail = item["path"][-1][2]
                mids = sorted(name_to_mids[tail])
                if len(mids) == 1:
                    path["tail_mid"] = mids[0]
                if tail not in seen:
                    candidates.append({"name": tail, "mids": mids,
                                       "resolution": "resolved" if len(mids) == 1 else "ambiguous"})
                    seen.add(tail)
            paths.append(path)
        group_tails = self._build_group_tails(index, topics, paths)
        return RuntimeQuestion(index, rog["id"], rog["question"], topics, tuple(paths),
                               tuple(candidates), group_tails=group_tails)

    @staticmethod
    def _rows(path: Path) -> list[dict]:
        with path.open() as handle:
            return [json.loads(line) for line in handle if line.strip()]
