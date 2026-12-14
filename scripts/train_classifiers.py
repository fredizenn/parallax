"""Train and evaluate both classifiers; check the paper-role rule against the hand labels.

Run after build_corpus:  python -m scripts.train_classifiers
Writes models/source_type.joblib and models/paper_type.joblib (used for uploads),
and results/classification.json (numbers for the report and slides).
"""
import json
import pickle
from collections import Counter
from pathlib import Path

import joblib

from parallax.processing.classify import classifier_text, evaluate, paper_role_rule, paper_type_label, train

docs = pickle.load(Path("data/processed/corpus.pkl").open("rb"))["docs"]
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
SOURCE = {"ctgov": "registry", "pmc": "paper", "openfda": "label"}
out = {}

# 1. Source type, on all documents
texts = [classifier_text(d) for d in docs]
labels = [SOURCE[d.source_type] for d in docs]
r = evaluate(texts, labels)
print(f"SOURCE TYPE  n={r['n']} {r['counts']}  {r['folds']}-fold CV")
print(f"  accuracy {r['accuracy']:.3f} (baseline {r['baseline_accuracy']:.3f}) | macro-F1 {r['macro_f1']:.3f} (baseline {r['baseline_macro_f1']:.3f})")
print("  confusion", r["classes"], r["confusion"])
joblib.dump(train(texts, labels), "models/source_type.joblib")
out["source_type"] = {k: v for k, v in r.items() if k != "predictions"}

# 2. Paper type, on papers (free labels from article-type)
papers = [d for d in docs if d.source_type == "pmc"]
ptexts = [classifier_text(d) for d in papers]
plabels = [paper_type_label(d) for d in papers]
r = evaluate(ptexts, plabels)
print(f"PAPER TYPE   n={r['n']} {r['counts']}  {r['folds']}-fold CV")
print(f"  accuracy {r['accuracy']:.3f} (baseline {r['baseline_accuracy']:.3f}) | macro-F1 {r['macro_f1']:.3f} (baseline {r['baseline_macro_f1']:.3f})")
print("  confusion", r["classes"], r["confusion"])
hn04 = next((i for i, d in enumerate(papers) if d.doc_id == "pmc:PMC8794062"), None)
if hn04 is not None:
    print(f"  HN-04 review PMC8794062: true {plabels[hn04]}, out-of-fold prediction {r['predictions'][hn04]}")
joblib.dump(train(ptexts, plabels), "models/paper_type.joblib")
out["paper_type"] = {k: v for k, v in r.items() if k != "predictions"}

# 3. Paper-role rule vs the hand labels from the link review
labelled = [d for d in papers if d.paper_role in ("main", "secondary")]
agree = [(d.doc_id, d.paper_role, paper_role_rule(d)) for d in labelled]
hits = sum(a == b for _, a, b in agree)
print(f"PAPER ROLE rule vs hand labels: {hits}/{len(agree)} agree")
for doc_id, hand, rule in agree:
    if hand != rule:
        print(f"  {doc_id}: hand {hand}, rule {rule}")
out["paper_role_rule"] = {"agree": hits, "n": len(agree),
                          "disagreements": [x for x in agree if x[1] != x[2]]}

Path("results/classification.json").write_text(json.dumps(out, indent=2))
print("saved models/*.joblib and results/classification.json")