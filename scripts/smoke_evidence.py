"""E smoke test on real chunks (single runs, not an evaluation).

Run from the repo root:
    python -m scripts.smoke_evidence            # E over ALL chunks of NCT01175902 + PMC4710520
    python -m scripts.smoke_evidence raw        # also print raw registry Blood Pressure chunks
    python -m scripts.smoke_evidence nli        # also load BART-MNLI (baseline) for text-only pairs

E is given the evidence set directly (both documents), so this tests E, not
retrieval. Which chunks reach E in the app is D's job (one search per source).
"""
import sys
from collections import Counter

from parallax.chunker import TokenCounter
from parallax.reasoning.evidence import attributes_of, cross_check, examine, focus, statements_from_chunk
from parallax.retrieval.dense import MiniLMEncoder
from parallax.retrieval.store import Store

DOCS = ("ctgov:NCT01175902", "pmc:PMC4710520")
QUERIES = [
    "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?",          # HN-10
    "What was systolic blood pressure at 12 pm after 4 weeks of dorzolamide/timolol in NCT01175902?",  # HN-13
    "What was IOP at 8 am on latanoprost in the second treatment period of NCT01175902?",              # HN-12
    "Was NCT01175902 masked?",                                                                         # HN-09 (NLI)
    "What did the investigators expect for the upper CI limit in NCT01175902's non-inferiority analysis?",  # HN-11 (NLI)
    "What was diastolic blood pressure at 8 am at 5 years in NCT01175902?",                            # unanswerable
]


def get_doc(store, doc_id):
    docs = store.docs
    return docs[doc_id] if isinstance(docs, dict) else next(d for d in docs if d.doc_id == doc_id)


def all_chunks(store):
    chunks = store.chunks
    return list(chunks.values()) if isinstance(chunks, dict) else list(chunks)


def show(s):
    a = attributes_of(s)
    return (f"[{s.doc_id}] {s.text[:70]!r}\n      ctx={s.context[:110]!r}\n"
            f"      drugs={sorted(a.drugs)} period={sorted(a.period)} clock={sorted(a.clock)} "
            f"measure={sorted(a.measure)} quantity={sorted(a.quantity)} pop={sorted(a.population)} "
            f"values={[v.raw for v in a.values][:6]}")


def main():
    nli = None
    if "nli" in sys.argv:
        from parallax.nlu.nli import NLI
        nli = NLI()
        print(f"NLI: {nli.name} on {nli.device}")
    store = Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())
    chunks = [c for c in all_chunks(store) if c.doc_id in DOCS]
    print(f"chunks: {Counter(c.doc_id for c in chunks)}")

    if "raw" in sys.argv:
        reg_doc = get_doc(store, DOCS[0])
        bp = [c for c in chunks if c.doc_id == DOCS[0]
              and "blood pressure" in reg_doc.sections[c.section_idx].name.lower()]
        print(f"--- {len(bp)} registry Blood Pressure chunks; first 3 raw ---")
        for c in bp[:3]:
            print(f"section={reg_doc.sections[c.section_idx].name!r}\n{c.text[:700]!r}\n")

    stmts = []
    for c in chunks:
        stmts += statements_from_chunk(get_doc(store, c.doc_id), c)
    print(f"statements: {Counter(s.doc_id for s in stmts)}")
    reg_with_values = [s for s in stmts if s.doc_id == DOCS[0] and attributes_of(s).values]
    print(f"--- registry statements with values: {len(reg_with_values)}; first 5 ---")
    for s in reg_with_values[:5]:
        print("  " + show(s))

    pairs = cross_check(stmts)
    print(f"no focus (all statements): {len(pairs)} pairs {Counter(p.verdict.full_label for p in pairs)}")

    for q in QUERIES:
        kept = focus(stmts, q)
        rep = examine(stmts, q, nli=nli)
        print("=" * 100)
        print(f"QUERY: {q}")
        print(f"focus kept {len(kept)} statements; supported {len(rep.supported)}, conflicting "
              f"{len(rep.conflicting)}, apparent {len(rep.apparent)}, inference {len(rep.inference)}, "
              f"missing {len(rep.missing)}")
        for label, items in (("CONFLICTING", rep.conflicting), ("AGREE", rep.supported)):
            for pr in items[:3]:
                print(f"  {label} [{pr.verdict.basis}] {pr.verdict.note[:80]}\n"
                      f"     {pr.a.text[:70]!r} ({pr.a.doc_id})\n     {pr.b.text[:70]!r} ({pr.b.doc_id})")
        for m in rep.missing:
            print(f"  MISSING {m}")

if __name__ == "__main__":
    main()