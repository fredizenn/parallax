"""The corpus index: documents in, ranked chunks out. Incremental.

add_document(doc) does, for ONE document, without touching any other:
  1. duplicate check (exact -> skipped; near -> indexed, joins a cluster)
  2. chunking (A)
  3. BM25 postings, dense vectors (FAISS add), entity postings
So the examiner's live upload and the initial build use the same code path,
and the incremental == one-pass test covers both.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from parallax.chunker import Chunk, TokenCounter, chunk_document
from parallax.processing.dedup import DuplicateIndex
from parallax.processing.entities import Gazetteer
from parallax.processing.relations import Graph
from parallax.retrieval.bm25 import BM25, tokenize
from parallax.retrieval.dense import DenseIndex
from parallax.retrieval.entity import EntityIndex
from parallax.retrieval.fusion import (ADAPTIVE_WEIGHTS, collapse_duplicates, linear_fusion, rrf,
                                       rule_query_type)
from parallax.schema import Document

MODES = ("bm25", "dense", "entity", "linear", "rrf", "adaptive")
CANDIDATES = 50   # depth taken from each retriever before fusion


class Store:
    def __init__(self, counter: TokenCounter, encoder, gazetteer: Gazetteer, graph: Graph | None = None,
                 index_kind: str = "flat", window: int = 200):
        self.counter, self.encoder, self.window = counter, encoder, window
        self.docs: dict[str, Document] = {}
        self.chunks: list[Chunk] = []
        self.doc_of: dict[int, str] = {}
        self.cluster_of: dict[str, str] = {}
        self.bm25 = BM25()
        self.dense = DenseIndex(encoder.dim, kind=index_kind)
        self.entity = EntityIndex(gazetteer, graph)
        self.dedup = DuplicateIndex()
        self.query_typer = rule_query_type     # replaced by C's trained intent classifier

    # ---------- building ----------
    def add_document(self, doc: Document) -> dict:
        """Index one document. Returns what happened (for the app's upload message)."""
        dup = self.dedup.add(doc)
        if dup.exact_of:
            return {"doc_id": doc.doc_id, "status": "skipped: exact duplicate", "of": dup.exact_of}
        self.docs[doc.doc_id] = doc
        self.cluster_of[doc.doc_id] = self.cluster_of.get(dup.near[0][0], dup.near[0][0]) if dup.near else doc.doc_id

        new = chunk_document(doc, self.counter, self.window)
        first = len(self.chunks)
        ids = list(range(first, first + len(new)))
        by_section: dict[int, list] = {}
        for e in doc.entities:
            by_section.setdefault(e.section_idx, []).append(e)
        for cid, c in zip(ids, new):
            self.chunks.append(c)
            self.doc_of[cid] = doc.doc_id
            self.bm25.add(cid, tokenize(c.embedding_text()))
            inside = [e for e in by_section.get(c.section_idx, []) if e.start >= c.start and e.end <= c.end]
            self.entity.add(cid, doc.doc_id, inside)
        if new:
            self.dense.add(ids, self.encoder.encode([c.embedding_text() for c in new]))
        return {"doc_id": doc.doc_id, "status": "indexed", "chunks": len(new),
                "near_duplicates": [d for d, _ in dup.near]}

    # ---------- search ----------
    def search(self, query: str, mode: str = "adaptive", k: int = 10, collapse: bool = True,
               query_type: str | None = None) -> dict:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        depth = max(k, CANDIDATES)
        lists = {}
        if mode in ("bm25", "linear", "rrf", "adaptive"):
            lists["bm25"] = self.bm25.search(query, depth)
        if mode in ("dense", "linear", "rrf", "adaptive"):
            lists["dense"] = self.dense.search(self.encoder.encode([query])[0], depth)
        if mode in ("entity", "rrf", "adaptive"):
            lists["entity"] = self.entity.search(query, depth)

        qtype = None
        if mode in ("bm25", "dense", "entity"):
            ranked = lists[mode]
        elif mode == "linear":
            ranked = linear_fusion(lists["bm25"], lists["dense"], alpha=0.5, k=depth)
        elif mode == "rrf":
            ranked = rrf([lists["bm25"], lists["dense"], lists["entity"]], k=depth)
        else:
            qtype = query_type or self.query_typer(query)
            w = ADAPTIVE_WEIGHTS.get(qtype, (1.0, 1.0, 1.0))
            ranked = rrf([lists["bm25"], lists["dense"], lists["entity"]], weights=list(w), k=depth)

        ranked = collapse_duplicates(ranked, self.doc_of, self.cluster_of, k) if collapse else ranked[:k]
        return {"mode": mode, "query_type": qtype,
                "results": [{"chunk_id": cid, "score": s, "doc_id": self.doc_of[cid],
                             "chunk": self.chunks[cid]} for cid, s in ranked]}

    # ---------- persistence ----------
    def save(self, folder: str | Path) -> None:
        import faiss
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.dense.index, str(folder / "dense.faiss"))
        state = {k: v for k, v in self.__dict__.items() if k not in ("counter", "encoder", "dense", "query_typer")}
        state["dense_ids"], state["dense_kind"] = self.dense.ids, self.dense.kind
        with (folder / "store.pkl").open("wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, folder: str | Path, counter: TokenCounter, encoder) -> "Store":
        import faiss
        folder = Path(folder)
        state = pickle.load((folder / "store.pkl").open("rb"))
        s = cls.__new__(cls)
        s.__dict__.update({k: v for k, v in state.items() if k not in ("dense_ids", "dense_kind")})
        s.counter, s.encoder, s.query_typer = counter, encoder, rule_query_type
        s.dense = DenseIndex(encoder.dim, kind=state["dense_kind"])
        s.dense.index, s.dense.ids = faiss.read_index(str(folder / "dense.faiss")), state["dense_ids"]
        return s