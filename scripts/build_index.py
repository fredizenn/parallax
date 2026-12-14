"""Build the retrieval index from the corpus (B), timed, then a smoke test.

Run after build_corpus:  python -m scripts.build_index [flat|hnsw]
Writes data/index/<kind>/ (store.pkl + dense.faiss), loaded by the app and experiments.
"""
import pickle
import sys
import time
from pathlib import Path

from parallax.chunker import TokenCounter
from parallax.retrieval.dense import MiniLMEncoder
from parallax.retrieval.store import Store

kind = sys.argv[1] if len(sys.argv) > 1 else "flat"
corpus = pickle.load(Path("data/processed/corpus.pkl").open("rb"))

t0 = time.perf_counter()
counter, encoder = TokenCounter.from_pretrained(), MiniLMEncoder()
print(f"models loaded in {time.perf_counter() - t0:.1f}s (device: {encoder.model.device})")

store = Store(counter, encoder, corpus["gazetteer"], corpus["graph"], index_kind=kind)
t0 = time.perf_counter()
skipped = 0
for i, d in enumerate(corpus["docs"], start=1):
    r = store.add_document(d)
    skipped += r["status"] != "indexed"
    if i % 100 == 0:
        print(f"  {i}/{len(corpus['docs'])} documents, {len(store.chunks)} chunks")
build_s = time.perf_counter() - t0
clusters = len({c for c in store.cluster_of.values()})
print(f"indexed {len(store.docs)} documents ({skipped} skipped as exact duplicates) -> {len(store.chunks)} chunks "
      f"in {build_s:.1f}s | {clusters} clusters after near-duplicate grouping")

out = Path("data/index") / kind
store.save(out)
print(f"saved -> {out}")

for q in ["What were the results of NCT01175902?",
          "Which trials compared Cosopt with latanoprost in normal-tension glaucoma?",
          "Which eye drops caused the least redness?"]:
    print(f"\nQ: {q}")
    for mode in ("bm25", "dense", "entity", "adaptive"):
        t0 = time.perf_counter()
        res = store.search(q, mode=mode, k=3)
        ms = (time.perf_counter() - t0) * 1000
        top = " | ".join(f"{r['doc_id']}" for r in res["results"])
        print(f"  {mode:8} {ms:6.1f} ms  {res['query_type'] or '':13} {top}")