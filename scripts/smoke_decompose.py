"""D smoke test on the real index (single runs, not an evaluation).

Run from the repo root:  python -m scripts.smoke_decompose   (add "nli" to load BART-MNLI)
Prints the plan (anchor -> hop -> retrieve -> combine), E's counts, and the D4
evidence-removal table for the HN-10 query.
"""
import sys
import time

from parallax.chunker import TokenCounter
from parallax.reasoning.decompose import evidence_removal, investigate
from parallax.retrieval.dense import MiniLMEncoder
from parallax.retrieval.store import Store

QUERIES = [
    "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?",   # HN-10
    "What was the primary outcome of the trial reported in PMC4710520?",                        # multi_hop
    "Does dorzolamide/timolol lower systolic blood pressure at 12 pm more than latanoprost in normal-tension glaucoma?",  # no id
]


def main():
    nli = None
    if "nli" in sys.argv:
        from parallax.nlu.nli import NLI
        nli = NLI()
    store = Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())
    for q in QUERIES:
        t0 = time.perf_counter()
        plan, rep = investigate(store, q, nli=nli)
        ms = (time.perf_counter() - t0) * 1000
        print("=" * 100)
        print(f"QUERY: {q}\n{plan.summary()}")
        print(f"E: supported {len(rep.supported)}, conflicting {len(rep.conflicting)}, apparent "
              f"{len(rep.apparent)}, inference {len(rep.inference)}, missing {len(rep.missing)} "
              f"({ms:.0f} ms, single run)")
        for p in rep.conflicting[:3]:
            print(f"  CONFLICTING {p.verdict.note[:70]}\n     {p.a.text[:70]!r} ({p.a.doc_id})\n"
                  f"     {p.b.text[:70]!r} ({p.b.doc_id})")
        for m in rep.missing:
            print(f"  MISSING {m}")

    print("=" * 100)
    print("D4 evidence removal, HN-10 query (E without NLI):")
    for row in evidence_removal(store, QUERIES[0]):
        pairs, missing = row["answer"]
        n_conf = sum(1 for p in pairs if p[0] == "CONFLICTING")
        print(f"  removed {row['removed']:<22} changed={str(row['changed']):<5} "
              f"pairs={len(pairs):<3} conflicting={n_conf} missing={len(missing)}")


if __name__ == "__main__":
    main()