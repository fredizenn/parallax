"""F smoke test on the real index (single runs, not the evaluation).

Run from the repo root:
    python -m scripts.smoke_answer            # template answers, no NLI
    python -m scripts.smoke_answer nli        # + NLI: models/nli if it exists, else BART-MNLI
Part 2 is the verifier check: every supported value claim is corrupted three
ways (value, group, timepoint) and must not come back SUPPORTED.
"""
import sys
from collections import Counter
from pathlib import Path

from parallax.chunker import TokenCounter
from parallax.generation.templates import answer
from parallax.generation.verify import SUPPORTED, perturb, verify
from parallax.reasoning.decompose import statements_of
from parallax.retrieval.dense import MiniLMEncoder
from parallax.retrieval.store import Store

QUERIES = [
    "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?",          # HN-10
    "What was systolic blood pressure at 12 pm after 4 weeks of dorzolamide/timolol in NCT01175902?",  # HN-13
    "What was IOP at 8 am on latanoprost in the second treatment period of NCT01175902?",              # HN-12
    "What was diastolic blood pressure at 8 am at 5 years in NCT01175902?",                            # unanswerable
    "Was NCT01175902 masked?",                                                                         # HN-09
    "What was the primary outcome of the trial reported in PMC4710520?",                               # multi_hop
]


def main():
    nli = text_nli = None
    if "nli" in sys.argv:
        from parallax.nlu.nli import NLI
        nli = NLI("models/nli") if Path("models/nli/config.json").exists() else NLI()
        text_nli = NLI()                     # BART-MNLI for free-text pairs in E
        print(f"NLI: claims {nli.name}; free-text pairs {text_nli.name}")
    store = Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())
    caught, total, false_alarm, originals = Counter(), Counter(), 0, 0
    for q in QUERIES:
        ans = answer(store, q, nli=nli, text_nli=text_nli)
        print("=" * 100)
        print(ans.to_markdown())
        if ans.abstained:
            continue
        evidence = statements_of(store, ans.plan)
        for c in ans.claims:
            if c.check.basis != "rule":
                continue
            originals += 1
            false_alarm += verify(c.text, evidence, nli).verdict != SUPPORTED
            for kind, bad in perturb(c.text, evidence):
                total[kind] += 1
                caught[kind] += verify(bad, evidence, nli).verdict != SUPPORTED
    print("=" * 100)
    print("Verifier check on perturbed value claims (single run, smoke only):")
    for kind in total:
        print(f"  {kind:<10} caught {caught[kind]}/{total[kind]}")
    print(f"  originals wrongly rejected: {false_alarm}/{originals}")


if __name__ == "__main__":
    main()