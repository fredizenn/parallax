"""Tests for B: own BM25 (parity with rank_bm25, incremental == one-pass), dense, entity, fusion, store."""
import re
from pathlib import Path

import numpy as np
import pytest

from parallax.chunker import TokenCounter
from parallax.parsers.ctgov import load_ctgov
from parallax.parsers.jats import load_jats
from parallax.processing.entities import build_gazetteer, extract_entities
from parallax.processing.relations import build_graph, load_link_review, apply_link_review
from parallax.retrieval.bm25 import BM25, tokenize
from parallax.retrieval.dense import DenseIndex
from parallax.retrieval.fusion import collapse_duplicates, linear_fusion, rrf, rule_query_type
from parallax.retrieval.store import Store

FIX = Path(__file__).parent / "fixtures"
SEEDS = ["latanoprost", "timolol", "dorzolamide", "travoprost", "bimatoprost"]

CORPUS = ["latanoprost lowers intraocular pressure in glaucoma",
          "timolol is a beta blocker eye drop",
          "dorzolamide/timolol fixed combination versus latanoprost",
          "intraocular pressure intraocular pressure at week 12",
          "adverse events were mild eye irritation",
          "latanoprost 0.005% once daily at bedtime"]


# ---------- BM25 ----------

def test_tokenizer_keeps_domain_tokens():
    assert tokenize("NCT01175902: Dorzolamide/Timolol 0.005% at 16pm, 4-week") == \
        ["nct01175902", "dorzolamide/timolol", "0.005", "16pm", "4-week"]


def test_bm25_parity_with_rank_bm25():
    rank_bm25 = pytest.importorskip("rank_bm25")
    docs = [tokenize(t) for t in CORPUS]
    ref = rank_bm25.BM25Okapi(docs)
    own = BM25()
    for i, d in enumerate(docs):
        own.add(i, d)
    for q in ["latanoprost intraocular pressure", "timolol", "week 12 pressure", "eye"]:
        qt = tokenize(q)
        expected = ref.get_scores(qt)
        got = own.scores(qt)
        for i in range(len(docs)):
            assert got.get(i, 0.0) == pytest.approx(expected[i], abs=1e-9), (q, i)


def test_bm25_incremental_equals_one_pass():
    one = BM25()
    for i, t in enumerate(CORPUS):
        one.add(i, tokenize(t))
    inc = BM25()
    for i, t in enumerate(CORPUS[:3]):
        inc.add(i, tokenize(t))
    inc.search("latanoprost")                     # query in between: caches must not go stale
    for i, t in enumerate(CORPUS[3:], start=3):
        inc.add(i, tokenize(t))
    for q in ["latanoprost pressure", "timolol eye", "week 12"]:
        assert inc.scores(tokenize(q)) == pytest.approx(one.scores(tokenize(q)))


def test_bm25_rejects_double_add():
    b = BM25()
    b.add(0, ["a"])
    with pytest.raises(ValueError):
        b.add(0, ["b"])


# ---------- dense ----------

class FakeEncoder:
    """Deterministic bag-of-words hashing encoder (stand-in for MiniLM in tests)."""
    dim = 64

    def encode(self, texts, batch_size=128):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, hash(w) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.mark.parametrize("kind", ["flat", "hnsw"])
def test_dense_index_finds_identical_text(kind):
    enc = FakeEncoder()
    idx = DenseIndex(enc.dim, kind=kind)
    idx.add(list(range(len(CORPUS))), enc.encode(CORPUS))
    top = idx.search(enc.encode(["timolol is a beta blocker eye drop"])[0], k=1)
    assert top[0][0] == 1 and top[0][1] == pytest.approx(1.0, abs=1e-5)


# ---------- fusion ----------

def test_rrf_formula():
    a = [(1, 9.0), (2, 5.0)]
    b = [(2, 0.9), (3, 0.8)]
    fused = dict(rrf([a, b], k=10))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] == pytest.approx(1 / 61)


def test_linear_fusion_minmax():
    fused = dict(linear_fusion([(1, 10.0), (2, 0.0)], [(2, 1.0), (1, 0.0)], alpha=0.5))
    assert fused[1] == pytest.approx(0.5) and fused[2] == pytest.approx(0.5)


def test_collapse_keeps_one_doc_per_cluster():
    doc_of = {1: "a", 2: "b", 3: "c", 4: "a"}
    cluster = {"a": "a", "b": "a", "c": "c"}       # a and b are near-duplicates
    out = collapse_duplicates([(1, .9), (2, .8), (3, .7), (4, .6)], doc_of, cluster)
    assert [c for c, _ in out] == [1, 3, 4]         # b dropped; a's second chunk kept


def test_rule_query_type():
    assert rule_query_type("What were the results of NCT01915940?") == "exact"
    assert rule_query_type("When did NCT01175902 start?") == "temporal"
    assert rule_query_type("Which trials compared Cosopt with latanoprost?") == "relationship"
    assert rule_query_type("Do the registry and paper agree on enrollment?") == "contradiction"
    assert rule_query_type("Which eye drops caused the least redness?") == "semantic"


# ---------- store, on the real fixtures ----------

class _StandIn:
    _tok = re.compile(r"\w+|[^\w\s]")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [m.span() for m in self._tok.finditer(text)]}


@pytest.fixture(scope="module")
def built():
    reg = load_ctgov(FIX / "NCT01175902.json")
    pap = load_jats(FIX / "PMC4710520.xml")
    gaz = build_gazetteer(SEEDS, [reg])
    for d in (reg, pap):
        extract_entities(d, gaz)
    rows = load_link_review(FIX / "link_review_labelled.csv")
    apply_link_review([pap], rows)
    graph = build_graph([reg, pap], rows, gaz)
    store = Store(TokenCounter(_StandIn()), FakeEncoder(), gaz, graph)
    reports = [store.add_document(reg), store.add_document(pap)]
    return store, reports, reg, pap


def test_store_indexes_both(built):
    store, reports, _, _ = built
    assert [r["status"] for r in reports] == ["indexed", "indexed"]
    assert len(store.chunks) == sum(r["chunks"] for r in reports)


def test_exact_duplicate_upload_skipped(built):
    store, _, reg, _ = built
    n = len(store.chunks)
    assert store.add_document(reg)["status"] == "skipped: exact duplicate"
    assert len(store.chunks) == n


def test_entity_retriever_brand_finds_generic(built):
    """'Cosopt' in the query reaches chunks that only say dorzolamide/timolol."""
    store, _, _, _ = built
    res = store.search("Cosopt intraocular pressure", mode="entity", k=5, collapse=False)["results"]
    assert res and all("dorzolamide/timolol" in r["chunk"].text.lower() or "cosopt" in r["chunk"].text.lower()
                       for r in res)


def test_graph_hop_reaches_paper(built):
    """The NCT ID query reaches the paper via reported_in, scored by the hop."""
    store, _, _, _ = built
    docs = {r["doc_id"] for r in store.search("NCT01175902", mode="entity", k=50, collapse=False)["results"]}
    assert "pmc:PMC4710520" in docs and "ctgov:NCT01175902" in docs


@pytest.mark.parametrize("mode", ["bm25", "dense", "entity", "linear", "rrf", "adaptive"])
def test_all_modes_return_results(built, mode):
    store, _, _, _ = built
    out = store.search("dorzolamide timolol intraocular pressure 8am", mode=mode, k=5)
    assert out["results"] and len(out["results"]) <= 5


def test_save_and_load_round_trip(built, tmp_path):
    store, _, _, _ = built
    store.save(tmp_path)
    again = Store.load(tmp_path, store.counter, store.encoder)
    q = "latanoprost diastolic blood pressure"
    assert [r["chunk_id"] for r in again.search(q)["results"]] == [r["chunk_id"] for r in store.search(q)["results"]]