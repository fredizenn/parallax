"""Tests for exact and near-duplicate detection."""
import random
from pathlib import Path

from parallax.parsers.ctgov import load_ctgov
from parallax.parsers.jats import load_jats
from parallax.processing.dedup import DuplicateIndex, clusters, doc_text, jaccard, shingles
from parallax.schema import Document, Section

FIX = Path(__file__).parent / "fixtures"


def make(doc_id: str, text: str) -> Document:
    return Document(doc_id, "pdf", "T", None, [Section("Body", "body", "body", text)])


random.seed(0)
VOCAB = [f"w{i}" for i in range(500)]
BASE = " ".join(random.choice(VOCAB) for _ in range(400))


def test_exact_duplicate_by_hash():
    idx = DuplicateIndex()
    idx.add(make("pdf:a", BASE))
    r = idx.add(make("pdf:b", BASE))
    assert r.exact_of == "pdf:a"


def test_near_duplicate_found_and_confirmed():
    idx = DuplicateIndex(threshold=0.8)
    idx.add(make("pdf:a", BASE))
    words = BASE.split()
    words[200] = "changed"                       # one word differs
    r = idx.add(make("pdf:b", " ".join(words)))
    assert r.exact_of is None
    assert r.near and r.near[0][0] == "pdf:a" and r.near[0][1] >= 0.9


def test_unrelated_documents_not_flagged():
    idx = DuplicateIndex()
    idx.add(make("pdf:a", BASE))
    other = " ".join(random.choice(VOCAB) for _ in range(400))
    assert idx.add(make("pdf:b", other)).near == []


def test_minhash_estimate_close_to_exact_jaccard():
    """The independent check: estimate vs exact on graded overlaps."""
    idx = DuplicateIndex(num_perm=256)
    words = BASE.split()
    idx.add(make("pdf:a", BASE))
    for i, cut in enumerate((50, 150, 250, 350)):
        variant = words[:cut] + [f"x{j}" for j in range(400 - cut)]
        idx.add(make(f"pdf:v{i}", " ".join(variant)))
        exact = jaccard(shingles(BASE), shingles(" ".join(variant)))
        assert abs(idx.estimate("pdf:a", f"pdf:v{i}") - exact) < 0.1


def test_order_does_not_matter():
    docs = [make("pdf:a", BASE), make("pdf:b", BASE), make("pdf:c", "something else entirely here")]
    one, two = DuplicateIndex(), DuplicateIndex()
    r1 = [one.add(d) for d in docs]
    r2 = [two.add(d) for d in reversed(docs)]
    assert clusters(r1) == clusters(r2) == [{"pdf:a", "pdf:b"}]


def test_registry_and_its_paper_are_not_duplicates():
    """Same trial, different documents: related, but not near-duplicates."""
    idx = DuplicateIndex()
    idx.add(load_ctgov(FIX / "NCT01175902.json"))
    r = idx.add(load_jats(FIX / "PMC4710520.xml"))
    assert r.exact_of is None and r.near == []


def test_short_text_shingles():
    assert shingles("Only three words") == {"only", "three", "words"}