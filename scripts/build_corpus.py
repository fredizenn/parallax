"""Component A end to end: parse -> entities -> link review -> relation graph -> save.

Run:  python -m scripts.build_corpus
Writes data/processed/corpus.pkl (documents + graph + gazetteer) for B and the app,
and results/gazetteer_audit.json (registry forms rejected / kept as synonyms, D20 revised).
"""
import json
import pickle
from collections import Counter
from pathlib import Path

from parallax.parsers.ctgov import load_ctgov
from parallax.parsers.jats import load_jats
from parallax.parsers.openfda import load_openfda
from parallax.processing.entities import build_gazetteer, extract_entities
from parallax.processing.relations import apply_link_review, build_graph, load_link_review

RAW = Path("data/raw")
LINK_REVIEW = Path("data/feasibility/link_review_labelled.csv")
OUT = Path("data/processed/corpus.pkl")
AUDIT = Path("results/gazetteer_audit.json")
SEEDS = ["latanoprost", "latanoprostene bunod", "travoprost", "bimatoprost", "tafluprost", "timolol",
         "brimonidine", "dorzolamide", "brinzolamide", "netarsudil", "omidenepag"]


def main():
    registry = [load_ctgov(p) for p in sorted((RAW / "ctgov").glob("*.json"))]
    papers = [load_jats(p) for p in sorted((RAW / "pmc").glob("*.xml"))]
    openfda_dir = RAW / "openfda" if (RAW / "openfda").exists() else None
    labels = [load_openfda(p) for p in sorted(openfda_dir.glob("*.json"))] if openfda_dir else []
    print(f"parsed: {len(registry)} registry records, {len(papers)} papers, {len(labels)} labels")

    gaz = build_gazetteer(SEEDS, registry, openfda_dir)
    print(f"gazetteer: {len(gaz.norm)} surface forms, by source:",
          Counter(s.split(":")[0] for s in gaz.source.values()))
    print(f"registry forms rejected (no known drug, or stop-list): {len(gaz.rejected)}")
    print(f"registry synonyms kept by rule (c) -- AUDIT THESE ({len(gaz.synonyms)}):")
    for form, canonical in sorted(gaz.synonyms.items()):
        print(f"  {form!r:50} -> {canonical}")
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps({"rejected": dict(sorted(gaz.rejected.items())),
                                 "synonyms": dict(sorted(gaz.synonyms.items()))}, indent=1),
                     encoding="utf-8")
    print(f"audit -> {AUDIT}")
    odd = sorted({v for v in gaz.norm.values() if " " in v or "," in v})
    print(f"norms that are not plain generics or codes -- AUDIT THESE ({len(odd)}):", odd)

    docs = registry + papers + labels
    for d in docs:
        extract_entities(d, gaz)
    print("entities:", Counter(e.label for d in docs for e in d.entities))

    rows = load_link_review(LINK_REVIEW)
    report = apply_link_review(papers, rows)
    print(f"link review vs papers' own Trial Registration: {report['agree']}/{report['checked']} agree")
    for d in report["disagree"]:
        print("  DISAGREE:", d)

    roles = Counter(p.paper_role for p in papers)
    print("paper roles:", roles)
    no_body = [p.doc_id for p in papers if not any(s.path.startswith("body") for s in p.sections)]
    print("main reports without body text:", [i for i in no_body if next(p for p in papers if p.doc_id == i).paper_role == "main"])

    graph = build_graph(docs, rows, gaz)
    print("graph edges:", Counter(e.relation for e in graph.edges))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as f:
        pickle.dump({"docs": docs, "graph": graph, "gazetteer": gaz}, f)
    print(f"saved {len(docs)} documents -> {OUT}")


if __name__ == "__main__":
    main()