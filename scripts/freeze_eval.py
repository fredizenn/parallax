"""Build the final eval set and freeze the test split (eval_spec §4, D28).

1. Generated candidates: test/dev candidates marked `reject` are replaced by the next
   accepted reserve of the same type (it takes over the rejected candidate's split).
   Every candidate that ends up in the set must be reviewed (accept or edit).
2. Hard negatives from eval/hard_negatives.json: only entries with "status": "final".
3. Every record passes scripts.check_gold (no ERRORs), else nothing is written.
4. Writes eval/queries.jsonl, eval/gold.jsonl, eval/FROZEN.txt (SHA-256 of test lines).
   Refuses if FROZEN.txt exists, unless --refreeze "<reason>" (logged in FROZEN_LOG.txt).

Run:  python -m scripts.freeze_eval
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from parallax.evaluation.frozen import test_hash
from scripts.check_gold import check_record
from scripts.eval_common import EVAL, read_jsonl, write_jsonl
from scripts.make_eval_candidates import COUNTS

QUERY_KEYS = ("id", "query", "type", "hard_negative", "split")
MIN_TEST = 50


def read_review():
    out = {}
    for line in (EVAL / "review.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) >= 2:
            out[parts[0]] = (parts[1].lower(), parts[2] if len(parts) > 2 else "")
    return out


def main():
    refreeze = None
    if "--refreeze" in sys.argv:
        refreeze = sys.argv[sys.argv.index("--refreeze") + 1]
    if (EVAL / "FROZEN.txt").exists() and not refreeze:
        sys.exit("eval/FROZEN.txt exists. The test split is frozen. "
                 "Use --refreeze \"<reason>\" only for a logged correction.")

    cands = read_jsonl(EVAL / "candidates.jsonl")
    review = read_review()
    problems = []

    final = []
    for t in COUNTS:
        mine = [c for c in cands if c["type"] == t]
        reserves = [c for c in mine if c["split"] == "reserve"
                    and review.get(c["id"], ("",))[0] in ("accept", "edit")]
        slots = [c for c in mine if c["split"] != "reserve"]   # fixed before any swap
        for c in slots:
            verdict = review.get(c["id"], ("",))[0]
            if verdict == "reject":
                if not reserves:
                    problems.append(f"{c['id']} rejected and no accepted {t} reserve left "
                                    f"(review more reserves)")
                    continue
                r = reserves.pop(0)
                r["split"] = c["split"]
                r["replaces"] = c["id"]
                c = r
            elif verdict not in ("accept", "edit"):
                problems.append(f"{c['id']} not reviewed")
                continue
            c["verified"]["fred"] = review[c["id"]][0]
            if review[c["id"]][1]:
                c["review_note"] = review[c["id"]][1]
            final.append(c)

    hn_path = EVAL / "hard_negatives.json"
    hns = json.loads(hn_path.read_text(encoding="utf-8")) if hn_path.exists() else []
    hn_final = [h for h in hns if h.get("status") == "final"]
    for h in hn_final:
        h = {k: v for k, v in h.items() if k not in ("status", "notes")}
        h["source"], h["hard_negative"], h["split"] = "hand", True, "test"
        h["verified"] = {"script": False, "fred": "final"}
        final.append(h)

    for r in final:
        errs, _ = check_record(r)
        if errs:
            problems += [f"{r['id']}: {e}" for e in errs]
        else:
            r["verified"]["script"] = True

    n_test = sum(r["split"] == "test" for r in final)
    n_dev = sum(r["split"] == "dev" for r in final)
    if n_test < MIN_TEST:
        problems.append(f"only {n_test} test queries (< {MIN_TEST}); "
                        f"{len(hn_final)} hard negatives marked final")
    ids = [r["id"] for r in final]
    dups = [i for i, n in Counter(ids).items() if n > 1]
    if dups:
        problems.append(f"duplicate ids: {dups}")

    if problems:
        print("NOT FROZEN:\n  " + "\n  ".join(problems))
        sys.exit(1)

    final.sort(key=lambda r: (r["split"] != "test", r["id"]))
    write_jsonl(EVAL / "queries.jsonl", [{k: r[k] for k in QUERY_KEYS} for r in final])
    write_jsonl(EVAL / "gold.jsonl", [{k: v for k, v in r.items()
                                       if k not in QUERY_KEYS[1:]} for r in final])
    digest, n = test_hash(EVAL)
    stamp = datetime.now().isoformat(timespec="seconds")
    (EVAL / "FROZEN.txt").write_text(
        f"# Test split frozen. Do not edit test lines in queries.jsonl / gold.jsonl.\n"
        f"sha256 {digest}\nn_test {n}\nn_dev {n_dev}\nfrozen_at {stamp}\n", encoding="utf-8")
    if refreeze:
        with (EVAL / "FROZEN_LOG.txt").open("a", encoding="utf-8") as f:
            f.write(f"{stamp}  refreeze  {digest}  reason: {refreeze}\n")

    by_type = defaultdict(lambda: [0, 0])
    for r in final:
        by_type[r["type"]][r["split"] == "dev"] += 1
    print(f"FROZEN: {n} test + {n_dev} dev  sha256 {digest[:16]}…")
    for t, (a, b) in sorted(by_type.items()):
        print(f"  {t:13s} {a:2d} test / {b:2d} dev")
    print(f"  hard negatives: {sum(r.get('hard_negative', False) for r in final)}")


if __name__ == "__main__":
    main()
