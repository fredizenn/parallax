"""Okapi BM25, implemented from scratch (brief §4B), incremental.

For a query q and chunk d:

    score(q, d) = Σ_{t ∈ q} IDF(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · (1 − b + b · |d| / avgdl))

    IDF(t) = ln(N − df(t) + 0.5) − ln(df(t) + 0.5)

- tf(t, d): how often t occurs in d; the k1 term saturates it (the 10th
  occurrence adds far less than the 1st).
- |d| / avgdl: length normalisation; b = 0 switches it off, b = 1 is full.
- IDF: rare terms weigh more. When a term occurs in more than half the chunks
  this IDF turns negative; like rank_bm25's BM25Okapi, negative IDFs are
  replaced by ε · (mean IDF over the vocabulary), ε = 0.25.

These are exactly rank_bm25's formulas, so the parity test can demand equal
scores. Incremental: only raw counts are stored (tf per chunk, df, lengths);
IDF and avgdl are computed at query time from the current counts, so adding a
chunk never requires a rebuild and incremental == one-pass by construction.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# Lower-case tokens that keep the things this corpus is queried by:
# "nct01175902", "0.005", "dorzolamide/timolol", "4-week", "16pm".
_TOKEN = re.compile(r"[a-z0-9µμ]+(?:[./\-][a-z0-9µμ]+)*")
STOPWORDS = frozenset("""a an and are as at be by for from has have in is it its of on or that the
this to was were which with what how did does do""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)   # term -> {chunk_id: tf}
        self.lengths: dict[int, int] = {}
        self.total_len = 0
        self._idf_cache: tuple[int, dict[str, float]] | None = None

    # ----- incremental build -----
    def add(self, chunk_id: int, tokens: list[str]) -> None:
        if chunk_id in self.lengths:
            raise ValueError(f"chunk {chunk_id} already indexed")
        for term, tf in Counter(tokens).items():
            self.postings[term][chunk_id] = tf
        self.lengths[chunk_id] = len(tokens)
        self.total_len += len(tokens)
        self._idf_cache = None

    @property
    def n(self) -> int:
        return len(self.lengths)

    def idf(self) -> dict[str, float]:
        """IDF for every term, recomputed only when the corpus has changed."""
        if self._idf_cache and self._idf_cache[0] == self.n:
            return self._idf_cache[1]
        n = self.n
        raw = {t: math.log(n - len(p) + 0.5) - math.log(len(p) + 0.5) for t, p in self.postings.items()}
        floor = self.epsilon * (sum(raw.values()) / len(raw)) if raw else 0.0
        idf = {t: (v if v >= 0 else floor) for t, v in raw.items()}
        self._idf_cache = (n, idf)
        return idf

    # ----- search -----
    def scores(self, query_tokens: list[str]) -> dict[int, float]:
        """Scores for every chunk containing at least one query term."""
        if not self.n:
            return {}
        idf, avgdl = self.idf(), self.total_len / self.n
        out: dict[int, float] = defaultdict(float)
        for term in query_tokens:            # repeated query terms count again, as in rank_bm25
            for cid, tf in self.postings.get(term, {}).items():
                norm = self.k1 * (1 - self.b + self.b * self.lengths[cid] / avgdl)
                out[cid] += idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return dict(out)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(tokenize(query))
        return sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k]