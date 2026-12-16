"""Write the ids of every document in the corpus, one file per source, so the exact
dataset can be requested again from the public APIs (dataset access instructions).

Run from the repo root after build_corpus:
    python -m scripts.export_ids

Reads  data/processed/corpus.pkl
Writes dataset/registry_nct_ids.txt     one NCT id per line      (ClinicalTrials.gov)
       dataset/pmc_ids.txt              one PMC id per line      (PubMed Central)
       dataset/openfda_label_ids.txt    one label id per line    (openFDA drug labels)
       dataset/manifest.json            counts, date, how to fetch each id
Uploaded documents are never part of the corpus file, so they are not exported.
"""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from datetime import date
from pathlib import Path

CORPUS = Path("data/processed/corpus.pkl")
OUT = Path("dataset")

# doc_id prefix -> (output file, expected count from the report)
SOURCES = {
    "ctgov": ("registry_nct_ids.txt", 362),
    "pmc": ("pmc_ids.txt", 88),
    "openfda": ("openfda_label_ids.txt", 184),
}

FETCH = {
    "ctgov": "https://clinicaltrials.gov/api/v2/studies/{id}",
    "pmc": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={id} (digits after PMC)",
    "openfda": 'https://api.fda.gov/drug/label.json?search=id:"{id}"',
}


def find_documents(corpus):
    """Return the corpus documents, wherever build_corpus stored them."""
    for key in ("documents", "docs"):
        if isinstance(corpus, dict) and key in corpus:
            docs = corpus[key]
            return list(docs.values()) if isinstance(docs, dict) else list(docs)
    # Fallback: the first list or dict whose items carry a doc_id
    values = corpus.values() if isinstance(corpus, dict) else [corpus]
    for v in values:
        items = list(v.values()) if isinstance(v, dict) else v if isinstance(v, list) else []
        if items and hasattr(items[0], "doc_id"):
            return items
    raise SystemExit(f"No documents found in {CORPUS}; keys: "
                     f"{list(corpus) if isinstance(corpus, dict) else type(corpus)}")


def main():
    with open(CORPUS, "rb") as f:
        corpus = pickle.load(f)
    docs = find_documents(corpus)

    ids = defaultdict(set)
    other = defaultdict(int)
    for d in docs:
        prefix, _, local = d.doc_id.partition(":")
        if prefix in SOURCES and "upload-" not in local:
            ids[prefix].add(local)
        else:
            other[prefix] += 1

    OUT.mkdir(exist_ok=True)
    manifest = {"snapshot": "11-14 December 2026", "exported": date.today().isoformat(),
                "documents": sum(len(v) for v in ids.values()), "sources": {}}
    for prefix, (fname, expected) in SOURCES.items():
        found = sorted(ids[prefix])
        (OUT / fname).write_text("\n".join(found) + "\n", encoding="utf-8")
        flag = "" if len(found) == expected else f"   <-- report says {expected}"
        print(f"{prefix:8} {len(found):4} ids -> {OUT / fname}{flag}")
        manifest["sources"][prefix] = {"file": fname, "count": len(found),
                                       "fetch_one": FETCH[prefix]}
    if other:
        print("Not exported (unexpected prefixes):", dict(other))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Total {manifest['documents']} documents; manifest -> {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()