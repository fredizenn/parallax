"""C: NLI training pairs from registry result tables (annotation rules §7).

Run from the repo root:  python -m training.make_nli_pairs
Writes data/nli/pairs_train.jsonl, data/nli/pairs_val.jsonl (split by TRIAL, 90/10).

Every result cell of a trial NOT in eval/eval_trials.txt gives up to three pairs.
Premise = the cell as the registry states it (table title, row, group, value).

* entailment:    "In NCT…, the {row} for {group} was {value}."   (same row, group, value)
* contradiction: same row and group, ANOTHER group's value from the same row
                 (differs by rule 6), so same entity, period and scope, different value
* neutral:       the same value, but claimed for a DIFFERENT row (timepoint/measure)
                 or a different table (period/time frame): the evidence neither
                 confirms nor refutes it. This is the departure from generic NLI
                 ("week 12 vs month 3 is neutral") and the reason to fine-tune.

Gold for these pairs comes from the table structure, never from Parallax output.
Leakage guard: eval trials are excluded and the script asserts none slipped in.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from parallax.reasoning.evidence import extract_values, values_equal

SEED = 13
MAX_CELLS_PER_TRIAL = 40
OUT = Path("data/nli")
EVAL_TRIALS = Path("eval/eval_trials.txt")

_META = re.compile(r"^(Type|Time frame|Measure|Dispersion|Unit|Description):\s", re.I)
_LABEL = re.compile(r"\s*([^:;|]+?):\s+")
_N = re.compile(r"\s*\(n\s*=\s*\d+\)", re.I)


def parse_table(text: str) -> tuple[str, list]:
    """Flattened registry result table -> (title, [(row_label, [(group, value_text, first_value)])])."""
    parts = text.split(" | ")
    title, rows = parts[0], []
    for part in parts[1:]:
        if _META.match(part):
            continue
        m = _LABEL.match(part)
        if not m:
            continue
        row_label, cells = m.group(1).strip(), []
        for cell in part[m.end():].split("; "):
            cm = _LABEL.match(cell)
            if not cm:
                continue
            value_text = cell[cm.end():].strip()
            vals = [v for v in extract_values(value_text) if v.kind == "num"]
            if vals:
                cells.append((_N.sub("", cm.group(1)).strip(), value_text, vals[0]))
        if cells:
            rows.append((row_label, cells))
    return title, rows


def pairs_from_table(nct: str, text: str, rng: random.Random, other_tables: list = ()) -> list[dict]:
    """All pairs for one result table. ``other_tables``: titles of the trial's other tables."""
    title, rows = parse_table(text)
    out = []
    for r_i, (row_label, cells) in enumerate(rows):
        for c_i, (group, value_text, value) in enumerate(cells):
            premise = f"{title}. {row_label}: {group}: {value_text}"
            claim = lambda row, grp, val, ttl=title: f"In {nct}, the {row} ({ttl}) for {grp} was {val}."
            base = dict(trial=nct, premise=premise)
            out.append(dict(base, hypothesis=claim(row_label, group, value.raw), label="entailment",
                            kind="same cell"))
            # contradiction: another group's value in the same row, different by rule 6
            others = [v for g, _, v in cells if g != group and not values_equal(v, value)]
            if others:
                out.append(dict(base, hypothesis=claim(row_label, group, rng.choice(others).raw),
                                label="contradiction", kind="other group's value, same row"))
            # neutral: same value claimed for a different row (timepoint/measure) ...
            other_rows = [r for j, (r, _) in enumerate(rows) if j != r_i and r != row_label]
            if other_rows:
                out.append(dict(base, hypothesis=claim(rng.choice(other_rows), group, value.raw),
                                label="neutral", kind="different row (timepoint/measure)"))
            # ... or for a different table of the same trial (period / time frame)
            elif other_tables:
                out.append(dict(base, hypothesis=claim(row_label, group, value.raw,
                                                       ttl=rng.choice(list(other_tables))),
                                label="neutral", kind="different table (period/time frame)"))
    return out


def _result_sections(doc):
    for sec in doc.sections:
        kind = getattr(sec, "kind", "")
        if kind == "outcome_measure" or "outcomeMeasures" in (getattr(sec, "path", "") or ""):
            yield sec


def main():
    from parallax.chunker import TokenCounter
    from parallax.retrieval.dense import MiniLMEncoder
    from parallax.retrieval.store import Store

    excluded = {l.strip().upper() for l in EVAL_TRIALS.read_text().splitlines() if l.strip()}
    print(f"excluded eval trials: {len(excluded)}")
    store = Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())
    docs = store.docs if isinstance(store.docs, dict) else {d.doc_id: d for d in store.docs}

    rng = random.Random(SEED)
    by_trial = {}
    for did in sorted(docs):
        if not did.startswith("ctgov:"):
            continue
        nct = did.split(":", 1)[1].upper()
        if nct in excluded:
            continue
        secs = list(_result_sections(docs[did]))
        titles = [s.text.split(" | ")[0] for s in secs]
        pairs = []
        for sec, title in zip(secs, titles):
            pairs += pairs_from_table(nct, sec.text, rng, [t for t in titles if t != title])
        if pairs:
            # cap per trial (by premise) so a few huge trials do not dominate
            premises = list(dict.fromkeys(p["premise"] for p in pairs))
            rng.shuffle(premises)
            keep = set(premises[:MAX_CELLS_PER_TRIAL])
            by_trial[nct] = [p for p in pairs if p["premise"] in keep]

    trials = sorted(by_trial)
    rng.shuffle(trials)
    n_val = max(1, len(trials) // 10)
    split = {"val": trials[:n_val], "train": trials[n_val:]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ts in split.items():
        rows = [p for t in ts for p in by_trial[t]]
        rng.shuffle(rows)
        assert not ({r["trial"] for r in rows} & excluded), "eval trial leaked into NLI data"
        with open(OUT / f"pairs_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(ts)} trials, {len(rows)} pairs, {dict(Counter(r['label'] for r in rows))}")
    print(f"trials with result tables (non-eval): {len(trials)}; written to {OUT}/")
    ex = by_trial[trials[0]][:3]
    for r in ex:
        print(f"  [{r['label']}] P: {r['premise'][:110]}\n             H: {r['hypothesis'][:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())