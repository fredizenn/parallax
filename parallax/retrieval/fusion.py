"""Combining retrievers.

Baselines
- Linear (the course MiniHackathon design): min-max normalise each score list,
  then s = α · s_bm25 + (1 − α) · s_dense with a fixed α = 0.5.
- RRF, reciprocal rank fusion: score(c) = Σ_r w_r / (k + rank_r(c)), k = 60,
  all w_r = 1. Uses ranks only, so retrievers with incomparable score scales
  (BM25 ~10, cosine ~0.5, entity counts) can be combined without calibration.

Adaptive (brief §4B: "selects or combines according to query characteristics")
- The query type sets the RRF weights. Weights are fixed BEFORE evaluation and
  may only be changed on the dev split.

Near-duplicate collapse: after fusion, a near-duplicate cluster (e.g. 16
generic timolol labels) contributes only its best document, so it cannot fill
the top k with copies.
"""
from __future__ import annotations

import re

RRF_K = 60

# Query-type weights for (bm25, dense, entity). Set before evaluation.
ADAPTIVE_WEIGHTS = {
    "exact":        (1.5, 0.5, 1.5),   # IDs, concentrations, names: lexical + entity
    "semantic":     (0.5, 1.5, 0.5),   # paraphrase: dense
    "temporal":     (1.0, 1.0, 1.5),   # dates/timepoints: entity normalisation (P12W)
    "relationship": (1.0, 1.0, 1.5),   # drug–trial–paper: entity + graph hop
    "multi_hop":    (1.0, 1.0, 1.5),
    "contradiction": (1.0, 1.0, 1.0),
    "unanswerable": (1.0, 1.0, 1.0),
}

_EXACT = re.compile(r"\bNCT\d{8}\b|\d+(?:\.\d+)?\s?%|\b[A-Z]{2,}[-\d]*\b")
_TEMPORAL = re.compile(r"\b(when|start|started|date|year|month|week|day|before|after|since|until|period|timepoint)\b", re.I)
_RELATION = re.compile(r"\b(which trials?|compared?|versus|vs\.?|sponsor|linked|report(?:ed)? in|paper for)\b", re.I)
_CONTRA = re.compile(r"\b(agree|disagree|conflict|contradict|consistent|differ)\b", re.I)


def rule_query_type(query: str) -> str:
    """Keyword baseline for query typing (C replaces it with a trained classifier)."""
    if _CONTRA.search(query):
        return "contradiction"
    if _RELATION.search(query):
        return "relationship"
    if _TEMPORAL.search(query):
        return "temporal"
    if _EXACT.search(query):
        return "exact"
    return "semantic"


def _minmax(results: list[tuple[int, float]]) -> dict[int, float]:
    if not results:
        return {}
    vals = [s for _, s in results]
    lo, hi = min(vals), max(vals)
    return {c: (s - lo) / (hi - lo) if hi > lo else 1.0 for c, s in results}


def linear_fusion(bm25: list, dense: list, alpha: float = 0.5, k: int = 10) -> list[tuple[int, float]]:
    a, d = _minmax(bm25), _minmax(dense)
    combined = {c: alpha * a.get(c, 0.0) + (1 - alpha) * d.get(c, 0.0) for c in set(a) | set(d)}
    return sorted(combined.items(), key=lambda x: (-x[1], x[0]))[:k]


def rrf(ranked_lists: list[list[tuple[int, float]]], weights: list[float] | None = None,
        k: int = 10, rrf_k: int = RRF_K) -> list[tuple[int, float]]:
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[int, float] = {}
    for w, results in zip(weights, ranked_lists):
        for rank, (cid, _) in enumerate(results, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


def collapse_duplicates(results: list[tuple[int, float]], doc_of: dict[int, str],
                        cluster_of: dict[str, str], k: int = 10) -> list[tuple[int, float]]:
    """Keep chunks from at most one document per near-duplicate cluster."""
    chosen_doc: dict[str, str] = {}
    out = []
    for cid, s in results:
        doc = doc_of[cid]
        cluster = cluster_of.get(doc, doc)
        if chosen_doc.setdefault(cluster, doc) != doc:
            continue
        out.append((cid, s))
        if len(out) == k:
            break
    return out