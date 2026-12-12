# Hard-negative candidates

Scratch list of tricky cases found while reading documents. Each entry becomes an
evaluation query **only after** it is verified against the exact source spans.
Evaluation queries stay separate from anything used for training or tuning.

**Categories** (the Parallax taxonomy, plus two extra trap types):

| Code | Meaning |
|---|---|
| PERIOD | Same thing measured at different timepoints or dates |
| ENTITY | Different trial, arm, drug or population that looks like the same one |
| SCOPE | Same trial, different subset, dose regimen, analysis set or endpoint |
| TERM | Same thing under different names (brand vs generic, abbreviations) |
| GENUINE | Real conflict: same entity, same scope, different statement |
| RETRIEVAL | A document matches the query text but does not hold the answer |
| INFERENCE | A claim the evidence suggests but does not support as a fact |

**Status:** `verified` = checked against the source text · `to check` = something still needs looking up

---

## HN-01 · Netarsudil concentration typo (GENUINE, SCOPE)
- **Docs:** NCT02674854 · post hoc corneal paper (PMC: fill in)
- **What's tricky:** Introduction and Methods say netarsudil **0.02%**; the Conclusions say **0.2%**. Same drug, same study, same scope, tenfold different number. Almost certainly a typo, but on the page it is a real conflict.
- **Second trap:** n = 415 is the subset with corneal imaging at baseline and month 3, not the trial's full enrollment.
- **Correct behaviour:** flag the conflict and cite both spans; do not explain it away as scope. For the n, state that 415 is the analysed subset.
- **Draft query:** "What concentration of netarsudil was in the fixed combination studied in NCT02674854?"
- **Status:** typo `verified` (abstract) · registry enrollment `to check`

## HN-02 · Cosopt = dorzolamide/timolol; start date vs recruitment (TERM, PERIOD)
- **Docs:** NCT01175902 · PMC4710520
- **What's tricky:** the registry says "Cosopt"; the paper says "dorzolamide/timolol fixed combination". The registry's study start is 1 March 2011; the paper says recruitment ran April 2011 to October 2014.
- **Correct behaviour:** treat both names as one drug. Do not call the dates a contradiction: "study start" and "recruitment start" are different definitions.
- **Draft queries:** "Which trials compared Cosopt with latanoprost in normal-tension glaucoma?" · "When did NCT01175902 start?"
- **Status:** `verified` (Methods + registry row)

## HN-03 · BAK-free travoprost switch study (TERM, ENTITY, INFERENCE)
- **Docs:** NCT01510145 · paper (PMC: fill in)
- **What's tricky:** one product named three ways: "BAK-free travoprost 0.004%", "Travatan", "preserved with PQ". Latanoprost **0.005%** vs travoprost **0.004%**: different drugs one digit apart. The study is **single-arm**: patients switched from latanoprost, so any gain is a before/after change, not a randomised comparison.
- **Correct behaviour:** resolve the three names to one product. Label "travoprost outperformed latanoprost" as an inference with uncertainty, not a supported fact.
- **Draft query:** "Did BAK-free travoprost lower IOP more than latanoprost in NCT01510145?"
- **Status:** design `verified` (Methods) · outcome numbers `to check`

## HN-04 · Review that only mentions the trial ID (RETRIEVAL)
- **Docs:** NCT01915940 · PMC8794062 (review)
- **What's tricky:** the review contains the exact string "NCT01915940" in a list of six therapies under investigation, but reports no results from it. BM25 will rank it highly for an ID query.
- **Correct behaviour:** do not cite the review as evidence of the trial's results; answer from the registry results, or report the information as missing.
- **Draft query:** "What were the results of NCT01915940?"
- **Status:** `verified` (abstract)

## HN-05 · APOLLO single-administration subset (SCOPE, TERM)
- **Docs:** NCT01157364 (APOLLO, phase 1/2) · PMC9253216
- **What's tricky:** the paper reports n = 21 for patients after a single 10 µg implant; the registry may report a larger enrollment across doses. The registry title says "a new ophthalmic formulation of bimatoprost" and never says "implant".
- **Correct behaviour:** explain the n difference as scope (subset), not a conflict. A query about the bimatoprost implant must still find NCT01157364.
- **Draft queries:** "How many patients were in the APOLLO study?" · "Which trials tested the bimatoprost implant?"
- **Status:** paper n `verified` · registry enrollment `to check`

## HN-06 · Same ARTEMIS trials, different dosing scope (SCOPE)
- **Docs:** NCT02247804 (ARTEMIS 1), NCT02250651 (ARTEMIS 2) · PMC9253216 · PMC9885540
- **What's tricky:** PMC9253216 analyses patients after a **single** implant (IOP reduction 4.9–7.0 mmHg through week 15). PMC9885540 covers implants at **day 1, week 16 and week 32**, with **10 µg and 15 µg** arms. Their IOP figures will differ.
- **Correct behaviour:** present both, each with its regimen and timepoint; classify the difference as scope, not contradiction.
- **Draft query:** "How much did the bimatoprost implant lower IOP in the ARTEMIS trials?"
- **Status:** regimens `verified` · PMC9885540 IOP figures `to check`

## HN-07 · Twin trials ARTEMIS 1 vs 2 (ENTITY)
- **Docs:** NCT02247804 · NCT02250651 (main reports: Medeiros et al.; Bacharach et al.)
- **What's tricky:** identically designed trials with the same drug, comparator and duration. Titles and abstracts are near-identical.
- **Correct behaviour:** never answer an ARTEMIS 2 question with ARTEMIS 1 figures; links checked by NCT ID, not title.
- **Draft query:** "What IOP reduction did ARTEMIS 2 report for the 10 µg implant?"
- **Status:** design `verified` · figures `to check`