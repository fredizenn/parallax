"""Dense retrieval: MiniLM embeddings + FAISS, exact (flat) or approximate (HNSW).

Embeddings are L2-normalised, so the inner product equals cosine similarity:
    cos(u, v) = u·v / (‖u‖‖v‖) = u·v   when ‖u‖ = ‖v‖ = 1.

- Flat: compares the query with every vector (exact, O(N) per query).
- HNSW: a layered proximity graph; search walks from a coarse layer down to
  the nearest neighbours (approximate, ~O(log N)). M = links per node,
  efSearch = candidates kept during the walk (higher = more exact, slower).
Both support add() without a rebuild (incremental uploads).
"""
from __future__ import annotations

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class MiniLMEncoder:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        import torch
        self.model = SentenceTransformer(model_name, device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=len(texts) > 1000).astype("float32")


class DenseIndex:
    def __init__(self, dim: int, kind: str = "flat", m: int = 32, ef_search: int = 64):
        import faiss
        self.kind = kind
        if kind == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = ef_search
        else:
            raise ValueError(f"unknown index kind {kind!r}")
        self.ids: list[int] = []          # FAISS position -> chunk id

    def add(self, chunk_ids: list[int], vectors: np.ndarray) -> None:
        assert len(chunk_ids) == len(vectors)
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))
        self.ids.extend(chunk_ids)

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        if not self.ids:
            return []
        scores, pos = self.index.search(np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32"),
                                        min(k, len(self.ids)))
        return [(self.ids[p], float(s)) for p, s in zip(pos[0], scores[0]) if p >= 0]