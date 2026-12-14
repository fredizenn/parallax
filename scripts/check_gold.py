"""Mechanical gold check (annotation rules §8.3): every evidence span is re-read from the
RAW source and must match; every number in a generated answer must appear in its
evidence. No judgement involved; no `parallax` imports.

Registry evidence: `field` is a path into the raw JSON. For generated records the span
must EQUAL the field value; for hand-written records it may be a substring of it (a
long field such as a comment or a subtree), as annotation rule 3.2 allows.
Paper evidence: the span must occur in the paper's canonical full text.

Run:  python -m scripts.check_gold eval/candidates.jsonl
      python -m scripts.check_gold eval/hard_negatives.json
      python -m scripts.check_gold --show NCT01175902 protocolSection.designModule
Exit code 1 if any ERROR.
"""
import json
import re
import sys
from pathlib import Path

from scripts.eval_common import (
    as_text, canon, get, load_trial, paper_full_text, paper_path, read_jsonl, trial_path,
)

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
ID = re.compile(r"\b(?:NCT\d{8}|PMC\d+)\b")


def load_records(path: Path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return read_jsonl(path)


def check_record(r):
    errors, warns = [], []
    generated = r.get("source") == "generated"
    blob = json.dumps(r, ensure_ascii=False)
    if "TODO" in blob:
        errors.append("contains TODO")
    for d in r.get("gold_docs", []):
        exists = trial_path(d).exists() if d.startswith("NCT") else paper_path(d) is not None
        if not exists:
            errors.append(f"gold doc {d}: no raw file")
    if not r.get("evidence"):
        errors.append("no evidence")
    texts = []
    for e in r.get("evidence", []):
        doc, span = e.get("doc_id", ""), e.get("text", "")
        texts.append(span)
        if doc.startswith("NCT"):
            rec = load_trial(doc)
            if rec is None:
                errors.append(f"{doc}: no raw JSON")
                continue
            val = get(rec, e.get("field", ""))
            if val is None:
                errors.append(f"{doc}: field not found: {e.get('field')}")
                continue
            val_t = as_text(val)
            ok = (val_t == span) if generated else (canon(span) in canon(val_t))
            if not ok:
                errors.append(f"{doc} {e.get('field')}: span not in field "
                              f"(span “{span[:60]}”, field “{val_t[:80]}”)")
        elif doc.startswith("PMC"):
            full = paper_full_text(doc)
            if not full:
                errors.append(f"{doc}: no raw XML")
            elif canon(span) not in full:
                errors.append(f"{doc}: span not in paper text: “{span[:80]}”")
        else:
            errors.append(f"unknown doc id {doc!r}")
    # Every number in the answer must come from the evidence (IDs and dates excluded).
    ans = ID.sub(" ", r.get("answer", ""))
    if r.get("type") == "temporal":
        ans = re.sub(r"\b\d{4}(?:-\d{2}){0,2}\b|\b\d{1,2}(?= [A-Z][a-z]+ \d{4})", " ", ans)
    if r.get("type") == "unanswerable":
        ans = ans.replace("5 years", " ")
    evid = " ".join(texts)
    for n in NUM.findall(ans):
        if n not in evid:
            (errors if generated else warns).append(f"answer number {n} not in evidence")
    return errors, warns


def check_file(path: Path, quiet=False):
    recs = load_records(path)
    n_err = 0
    for r in recs:
        errs, warns = check_record(r)
        if errs or (warns and not quiet):
            print(f"{r.get('id')}:")
            for e in errs:
                print(f"  ERROR {e}")
            for w in warns:
                print(f"  warn  {w}")
        n_err += bool(errs)
    print(f"{path}: {len(recs)} records, {n_err} with errors")
    return n_err


def show(nct, path):
    rec = load_trial(nct)
    if rec is None:
        sys.exit(f"no raw JSON for {nct}")
    val = get(rec, path) if path else rec
    print(json.dumps(val, ensure_ascii=False, indent=2)[:6000])


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--show":
        show(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        bad = sum(check_file(Path(p)) for p in sys.argv[1:] or ["eval/candidates.jsonl"])
        sys.exit(1 if bad else 0)
