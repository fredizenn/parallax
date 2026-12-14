"""Entity retriever (D8): ranks chunks by the entities they share with the query.

Query and chunks go through the SAME extractor (A), so "Cosopt" in a query
matches "dorzolamide/timolol" in a chunk (both normalise to the generic), and
"week 12" matches "12 weeks" (both P12W). Lexical BM25 cannot do either.

    score(q, c) = Σ_{e ∈ E(q) ∩ E(c)} w(label(e))

with weights NCT_ID 3 > CONCENTRATION 1.5 > DRUG = TIMEPOINT 1. A shared
trial ID is the strongest evidence that a chunk is about the asked-for trial.

One graph hop: if the query names a trial, chunks of papers reported_in that
trial (link review) also score, even when the paper never repeats the ID.
"""
from __future__ import annotations

from collections import defaultdict

from parallax.processing.entities import Gazetteer, extract_section
from parallax.processing.relations import Graph, papers_for_trial

WEIGHTS = {"NCT_ID": 3.0, "CONCENTRATION": 1.5, "DRUG": 1.0, "TIMEPOINT": 1.0}
HOP_WEIGHT = 2.0


class EntityIndex:
    def __init__(self, gazetteer: Gazetteer, graph: Graph | None = None):
        self.gaz = gazetteer
        self.pattern = gazetteer.pattern() if gazetteer.norm else None
        self.graph = graph
        self.postings: dict[tuple[str, str], set[int]] = defaultdict(set)   # (label, norm) -> chunk ids
        self.doc_chunks: dict[str, list[int]] = defaultdict(list)

    def add(self, chunk_id: int, doc_id: str, entities: list) -> None:
        """entities: the document's Entity objects that lie inside this chunk."""
        for e in entities:
            self.postings[(e.label, e.norm)].add(chunk_id)
        self.doc_chunks[doc_id].append(chunk_id)

    def query_entities(self, query: str) -> set[tuple[str, str]]:
        return {(e.label, e.norm) for e in extract_section(query, 0, self.pattern, self.gaz)}

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        q_ents = self.query_entities(query)
        for key in q_ents:
            for cid in self.postings.get(key, ()):
                scores[cid] += WEIGHTS[key[0]]
        if self.graph is not None:
            for label, norm in q_ents:
                if label == "NCT_ID":
                    for paper in papers_for_trial(self.graph, norm):
                        for cid in self.doc_chunks.get(paper, []):
                            scores[cid] += HOP_WEIGHT
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]