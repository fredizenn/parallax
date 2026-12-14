"""Exact and near-duplicate detection, incremental (one document at a time).

Exact duplicates: same Document.content_hash (SHA-256 of the section texts).

Near duplicates: MinHash + LSH (datasketch), checked against exact Jaccard.
- A document becomes a set of word shingles (k consecutive words).
- Jaccard similarity J(A, B) = |A ∩ B| / |A ∪ B|.
- MinHash: for a random hash function h, P[min h(A) == min h(B)] = J(A, B).
  With n hash functions, the fraction of matching minima estimates J
  (standard error ≈ sqrt(J(1 − J) / n)).
- LSH banding: the n minima are cut into b bands of r rows. Two documents
  become candidates if any band matches completely:
      P(candidate) = 1 − (1 − J^r)^b
  an S-curve that is steep around the threshold (≈ (1/b)^(1/r)).
- Every candidate is then confirmed with the exact Jaccard, so the final
  decision never rests on the estimate alone.
- At J equal to the LSH threshold, P(candidate) is only about 0.5, so pairs
  just above the decision threshold would be missed half the time. LSH is
  therefore run at a LOWER threshold (decision − 0.1): more candidates, each
  confirmed exactly, far fewer misses.

Why a library here (D17): MinHash/LSH is a standard algorithm; datasketch's
output is checked against exact Jaccard on every candidate and on a sample.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from datasketch import MinHash, MinHashLSH

from parallax.schema import Document

_WORD = re.compile(r"\w+")


def shingles(text: str, k: int = 5) -> set[str]:
    """Lower-cased word k-grams. Short texts fall back to single words."""
    words = _WORD.findall(text.lower())
    if len(words) < k:
        return set(words)
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def doc_text(doc: Document) -> str:
    return " ".join(s.text for s in doc.sections)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


@dataclass
class DupResult:
    doc_id: str
    exact_of: str | None = None                                   # earlier doc with identical content
    near: list[tuple[str, float]] = field(default_factory=list)   # (doc_id, exact Jaccard) above threshold


class DuplicateIndex:
    def __init__(self, threshold: float = 0.8, num_perm: int = 128, k: int = 5,
                 lsh_margin: float = 0.1):
        self.threshold, self.num_perm, self.k = threshold, num_perm, k
        # candidate generation below the decision threshold (see module docstring)
        self.lsh = MinHashLSH(threshold=max(0.1, threshold - lsh_margin), num_perm=num_perm)
        self.by_hash: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}
        self.sigs: dict[str, MinHash] = {}

    def signature(self, sh: set[str]) -> MinHash:
        m = MinHash(num_perm=self.num_perm, seed=1)   # fixed seed: same input, same signature
        for s in sh:
            m.update(s.encode("utf-8"))
        return m

    def check(self, doc: Document) -> DupResult:
        """Find duplicates of doc among indexed documents, without adding it."""
        res = DupResult(doc.doc_id)
        res.exact_of = self.by_hash.get(doc.content_hash)
        sh = shingles(doc_text(doc), self.k)
        for other in self.lsh.query(self.signature(sh)):
            j = jaccard(sh, self.sets[other])
            if j >= self.threshold:                       # confirm the estimate exactly
                res.near.append((other, round(j, 4)))
        res.near.sort(key=lambda x: -x[1])
        return res

    def add(self, doc: Document) -> DupResult:
        """Check, then index. Incremental: nothing already indexed is recomputed."""
        res = self.check(doc)
        if doc.doc_id in self.sets:
            return res
        sh = shingles(doc_text(doc), self.k)
        self.sets[doc.doc_id] = sh
        self.sigs[doc.doc_id] = self.signature(sh)
        self.lsh.insert(doc.doc_id, self.sigs[doc.doc_id])
        self.by_hash.setdefault(doc.content_hash, doc.doc_id)
        return res

    def estimate(self, a: str, b: str) -> float:
        return self.sigs[a].jaccard(self.sigs[b])


def clusters(results: list[DupResult]) -> list[set[str]]:
    """Group documents linked by exact or near duplication (union-find)."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in results:
        find(r.doc_id)
        for other in ([r.exact_of] if r.exact_of else []) + [o for o, _ in r.near]:
            parent[find(r.doc_id)] = find(other)
    groups: dict[str, set[str]] = {}
    for x in parent:
        groups.setdefault(find(x), set()).add(x)
    return [g for g in groups.values() if len(g) > 1]