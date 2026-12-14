"""Parse every PMC XML file once; report failures and silent-loss signals."""
import sys
from collections import Counter
from pathlib import Path

from parallax.parsers.jats import load_jats

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/pmc")
files = sorted(folder.glob("*.xml"))
docs, failed = [], 0
for p in files:
    try:
        docs.append(load_jats(p))
    except Exception as e:
        failed += 1
        print(f"{p.name}: {type(e).__name__}: {e}")
print(f"{len(files) - failed}/{len(files)} parsed")

print("article types:", Counter(d.meta["article_type"] for d in docs))
print("section kinds:", Counter(s.kind for d in docs for s in d.sections))
# Silent-loss signals: papers with no body text, or with a registered trial missing.
print("no body sections:", [d.doc_id for d in docs if not any(s.kind == "body" and s.path.startswith("body") for s in d.sections)])
print("no subject trial (no 'Trial registration' section):", len([d for d in docs if not d.subject_nct_ids]))
print("tables:", sum(s.kind == "table" for d in docs for s in d.sections))