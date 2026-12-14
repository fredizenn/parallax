"""C: intent (query-type) classifier = MiniLM sentence embeddings + logistic regression (D7).

Run from the repo root:  python -m training.train_intent
Baseline: B's keyword rules (fusion.rule_query_type). Writes models/intent.joblib and
results/intent.json.

Training queries are generated from paraphrase templates (below) filled with
NON-eval trials, drugs, outcome titles and papers; the eval set (eval/queries.jsonl)
is used only for testing, so no eval query or eval trial is seen in training.
Caveat to state: the eval set's generated queries also come from templates, so
the test favours template learning; the hand-written hard negatives are reported
separately as the fairer check.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

SEED = 13
PER_TEMPLATE = 30
EVAL_TRIALS = Path("eval/eval_trials.txt")
EVAL_QUERIES = Path("eval/queries.jsonl")
MODEL_OUT = Path("models/intent.joblib")
RESULTS = Path("results/intent.json")

TEMPLATES = {
    "exact": [
        "What concentration of {drug} was used in {nct}?", "What did {nct} report for {outcome}?",
        "Give the {outcome} values reported for {nct}.", "What was the mean {outcome} in {nct}?",
        "Which value did {nct} record for {outcome} in the {drug} group?", "Results of {nct} for {outcome}",
        "What dose of {drug} did {nct} test?", "Find {outcome} for {nct}.",
        "Show the {drug} arm results of {nct}.", "{nct} {outcome} result",
    ],
    "temporal": [
        "When was {nct} completed?", "What year did {nct} begin enrolling?", "Which {drug} trials started after {year}?",
        "How long was the follow-up in {nct}?", "When were the results of {nct} first posted?",
        "Which trials of {drug} ran before {year}?", "At which timepoints was {outcome} measured in {nct}?",
        "What was the study period of {nct}?", "When did recruitment for {nct} end?",
        "Over how many weeks was {drug} given in {nct}?",
    ],
    "relationship": [
        "Which papers cite {nct}?", "Which trials tested {drug}?", "Who sponsored {nct}?",
        "Which publication describes {nct}?", "What comparator was used against {drug} in {nct}?",
        "Which trials compared {drug} with {drug2}?", "Is {pmc} linked to {nct}?", "Which drugs did {nct} test?",
        "Which trials are reported in {pmc}?", "What arms did {nct} have?",
    ],
    "semantic": [
        "Which eye drops lowered eye pressure the most?", "Which treatment caused fewer red eyes than {drug}?",
        "Does {drug} sting less than other drops?", "Which glaucoma medicine was easiest to tolerate?",
        "How well does {drug} control the pressure inside the eye?", "Are there drops that keep working overnight?",
        "Which medicine gave the fewest side effects for people using {drug}?",
        "Do patients find {drug} comfortable on the eye?", "What helps most with high eye pressure besides {drug}?",
        "Which drops made eyes the least irritated?",
    ],
    "multi_hop": [
        "What was the primary outcome of the study published in {pmc}?", "Which drug did the trial behind {pmc} compare?",
        "How many patients were in the trial analysed in {pmc}?", "When did the trial described in {pmc} start?",
        "What outcome did the registry list for the trial in {pmc}?", "Who sponsored the trial that {pmc} is about?",
        "What is the registry status of the study in {pmc}?", "Which time frame did the registry give for the trial in {pmc}?",
        "What were the arms of the trial analysed in {pmc}?", "Was the trial behind {pmc} masked according to its registry record?",
    ],
    "contradiction": [
        "Do the registry and the paper agree on enrollment for {nct}?", "Is there a conflict between {pmc} and its registry record?",
        "Does {pmc} report the same primary outcome as the registry for {nct}?",
        "Are the {outcome} values in {nct} consistent with the publication?", "Do sources disagree about masking in {nct}?",
        "Is the {drug} dose the same in {nct} and its paper?", "Which statements about {nct} contradict each other?",
        "Are the results of {nct} reported consistently across documents?",
        "Does the paper confirm the registry's {outcome} for {nct}?", "Do any documents conflict on the start date of {nct}?",
    ],
    "unanswerable": [
        "What was {outcome} at 10 years in {nct}?", "What was the 5-year {outcome} in {nct}?", "How much did {nct} cost?",
        "What was {outcome} after {years} years in {nct}?", "What did patients in {nct} pay for {drug}?",
        "What was {outcome} at month 60 in {nct}?", "What is the price of {drug} in {nct}?",
        "What happened to participants of {nct} after 20 years?", "What was mortality at 15 years in {nct}?",
        "How many patients in {nct} were left-handed?",
    ],
}


def fill(templates: dict, slots: dict, rng: random.Random, per_template: int = PER_TEMPLATE) -> list[tuple[str, str]]:
    """(query, type) pairs; each template filled ``per_template`` times, duplicates removed."""
    out = []
    for label, temps in templates.items():
        for t in temps:
            for _ in range(per_template):
                vals = {k: rng.choice(v) for k, v in slots.items()}
                vals["drug2"] = rng.choice([d for d in slots["drug"] if d != vals["drug"]] or slots["drug"])
                out.append((t.format(**vals), label))
    return list(dict.fromkeys(out))


def slots_from_store(store, excluded: set) -> dict:
    docs = store.docs if isinstance(store.docs, dict) else {d.doc_id: d for d in store.docs}
    ncts, drugs, outcomes, pmcs = [], Counter(), [], []
    for did, d in docs.items():
        if did.startswith("ctgov:"):
            nct = did.split(":", 1)[1]
            if nct.upper() in excluded:
                continue
            ncts.append(nct)
            drugs.update(e.norm for e in d.entities if e.label == "DRUG" and "/" not in e.norm)
            outcomes += [re.sub(r",?\s*Period \d", "", s.name) for s in d.sections
                         if "outcomeMeasures" in (getattr(s, "path", "") or "")][:3]
        elif did.startswith("pmc:"):
            subj = set(getattr(d, "subject_nct_ids", ()) or ())
            if subj and not (subj & excluded):
                pmcs.append(did.split(":", 1)[1])
    return {"nct": ncts, "drug": [d for d, _ in drugs.most_common(25)], "outcome": sorted(set(outcomes)) or ["IOP"],
            "pmc": pmcs or ["PMC0000000"], "year": [str(y) for y in range(2005, 2021)],
            "years": ["3", "5", "7", "10"]}


def main():
    import joblib
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    from parallax.chunker import TokenCounter
    from parallax.retrieval.dense import MiniLMEncoder
    from parallax.retrieval.fusion import rule_query_type
    from parallax.retrieval.store import Store

    excluded = {l.strip().upper() for l in EVAL_TRIALS.read_text().splitlines() if l.strip()}
    store = Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())
    rng = random.Random(SEED)
    slots = slots_from_store(store, excluded)
    train = fill(TEMPLATES, slots, rng)
    assert not any(n in q.upper() for q, _ in train for n in excluded), "eval trial in intent training data"
    print(f"training queries: {len(train)} {dict(Counter(l for _, l in train))}")

    enc = SentenceTransformer("all-MiniLM-L6-v2")
    X = enc.encode([q for q, _ in train], normalize_embeddings=True, batch_size=128)
    clf = LogisticRegression(max_iter=2000, C=4.0).fit(X, [l for _, l in train])

    test = [json.loads(l) for l in open(EVAL_QUERIES, encoding="utf-8")]
    test = [r for r in test if r.get("split") == "test"]
    gold = [r["type"] for r in test]
    pred_lr = list(clf.predict(enc.encode([r["query"] for r in test], normalize_embeddings=True)))
    pred_rule = [rule_query_type(r["query"]) for r in test]
    labels = sorted(set(gold) | set(pred_lr) | set(pred_rule))

    def score(pred, rows=None):
        idx = range(len(test)) if rows is None else rows
        g, p = [gold[i] for i in idx], [pred[i] for i in idx]
        return {"accuracy": round(accuracy_score(g, p), 4), "macro_f1": round(f1_score(g, p, average="macro"), 4),
                "n": len(g)}

    hn = [i for i, r in enumerate(test) if r.get("hard_negative")]
    report = {"train_queries": len(train), "test_queries": len(test),
              "rule_query_type": {"all": score(pred_rule), "hard_negatives": score(pred_rule, hn)},
              "minilm_lr": {"all": score(pred_lr), "hard_negatives": score(pred_lr, hn)},
              "minilm_lr_report": classification_report(gold, pred_lr, labels=labels, zero_division=0,
                                                        output_dict=True),
              "errors_lr": [(test[i]["query"], gold[i], pred_lr[i]) for i in range(len(test)) if gold[i] != pred_lr[i]]}
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_OUT)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, default=str))
    print(f"rule_query_type: {report['rule_query_type']}")
    print(f"MiniLM + LR:     {report['minilm_lr']}")
    print(f"LR errors ({len(report['errors_lr'])}):")
    for q, g, p in report["errors_lr"]:
        print(f"  gold {g:<13} pred {p:<13} {q}")
    print(f"saved {MODEL_OUT}, {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())