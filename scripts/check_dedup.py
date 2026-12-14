"""Run duplicate detection over the built corpus and check MinHash against exact Jaccard.

Run after build_corpus:  python -m scripts.check_dedup
"""
import pickle
import random
from pathlib import Path
from statistics import mean

from parallax.processing.dedup import DuplicateIndex, clusters, doc_text, jaccard, shingles

docs = pickle.load(Path("data/processed/corpus.pkl").open("rb"))["docs"]
idx = DuplicateIndex(threshold=0.8, num_perm=128)
results = [idx.add(d) for d in docs]

exact = [(r.doc_id, r.exact_of) for r in results if r.exact_of]
near = [(r.doc_id, o, j) for r in results for o, j in r.near]
print(f"{len(docs)} documents | exact duplicates: {len(exact)} | near-duplicate pairs (J >= 0.8): {len(near)}")
for c in clusters(results):
    print("  cluster:", sorted(c))

# Independent check (D12): MinHash estimate vs exact Jaccard on a random sample of pairs.
random.seed(0)
ids = [d.doc_id for d in docs]
pairs = [tuple(random.sample(ids, 2)) for _ in range(300)] + [(a, b) for a, b, _ in near]
sets = {d.doc_id: shingles(doc_text(d)) for d in docs}
errors = [abs(idx.estimate(a, b) - jaccard(sets[a], sets[b])) for a, b in pairs]
print(f"MinHash vs exact Jaccard on {len(pairs)} pairs: mean abs error {mean(errors):.4f}, max {max(errors):.4f}")

# The twin trials (HN-07): similar, but are they near-duplicates?
twins = ("ctgov:NCT02247804", "ctgov:NCT02250651")
if all(t in sets for t in twins):
    print(f"ARTEMIS 1 vs 2 registry records: exact Jaccard {jaccard(sets[twins[0]], sets[twins[1]]):.3f}")

# D12 for labels: versions of one label share set_id; cross-manufacturer copies do not.
labels = {d.doc_id: d for d in docs if d.source_type == "openfda"}
if labels:
    from collections import defaultdict
    by_set = defaultdict(list)
    for d in labels.values():
        by_set[d.meta["set_id"]].append(d.doc_id)
    same_set_pairs = {frozenset((a, b)) for ids in by_set.values() for i, a in enumerate(ids) for b in ids[i + 1:]}
    near_pairs = {frozenset((a, b)) for a, b, _ in near if a in labels and b in labels}
    print(f"labels: {len(labels)} | set_ids: {len(by_set)} | same-set_id pairs: {len(same_set_pairs)}")
    print(f"  same-set_id pairs found as near-duplicates: {len(same_set_pairs & near_pairs)}/{len(same_set_pairs)}")
    cross = near_pairs - same_set_pairs
    print(f"  near-duplicate pairs ACROSS different set_ids (e.g. generic manufacturers): {len(cross)}")
    for p in list(cross)[:5]:
        a, b = sorted(p)
        print("   ", labels[a].title[:60], "|", labels[b].title[:60])