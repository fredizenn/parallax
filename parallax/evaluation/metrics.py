"""Retrieval and answer metrics (D27: document level, each document at its best-ranked chunk)."""
from __future__ import annotations

import math


def norm_id(doc_id: str) -> str:
    """'ctgov:NCT01175902' / 'NCT01175902' -> 'NCT01175902'; 'pmc:PMC4710520' -> 'PMC4710520'."""
    return doc_id.split(":", 1)[-1].upper()


def doc_ranking(results: list) -> list[str]:
    """Chunk hits -> document ids in order of first appearance (best-ranked chunk)."""
    seen, out = set(), []
    for h in results:
        d = norm_id(h["doc_id"])
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def recall_at(ranked: list, gold: set, k: int) -> float:
    return len(set(ranked[:k]) & gold) / len(gold) if gold else float("nan")


def mrr(ranked: list, gold: set) -> float:
    for i, d in enumerate(ranked, 1):
        if d in gold:
            return 1.0 / i
    return 0.0


def ndcg_at(ranked: list, gold: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in gold)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else float("nan")