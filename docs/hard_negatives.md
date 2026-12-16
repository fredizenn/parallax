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
- **What's tricky:** the registry uses "Cosopt" (`interventions[0].otherNames`) alongside the generic name; the paper says "dorzolamide 2%/timolol maleate 0.5% fixed combination (Cosopt; …)" and abbreviates it DTFC. The registry's study start is **2011-03** (`statusModule.startDateStruct.date`, month precision only, no ACTUAL/ESTIMATED type). Recruitment ran April 2011 to October 2014: the paper says so ("between April 2011 and October 2014", Materials and Methods > Patients), and so does the registry itself (`participantFlowModule.recruitmentDetails`: "From April, 5th, 2011 to October, 16th, 2014").
- **Correct behaviour:** treat Cosopt, dorzolamide/timolol and DTFC as one drug. Do not call the dates a contradiction: "study start" and "recruitment start" are different definitions. Do not report the start more precisely than the registry does (no day).
- **Draft queries:** "Which trials compared Cosopt with latanoprost in normal-tension glaucoma?" · "When did NCT01175902 start?"
- **Status:** `verified` (paper XML + registry JSON, 12–13 Dec). *Corrected 12 Dec: earlier text said "1 March 2011"; the registry gives month only.*
 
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
 
## HN-08 · Crossover: 22 per group vs 44 at risk; group labels differ across sources (SCOPE, ENTITY)
- **Docs:** NCT01175902 · PMC4710520
- **What's tricky:** a crossover trial with 44 patients (`designModule.enrollmentInfo.count` = 44). The participant flow shows **22 per group** (`participantFlowModule`, groups titled "Latanoprost" and "Dorzolamide/Timolol"), but these are *sequence* groups, named after the first treatment (protocol arms "Arm 1: Latanoprost first…", "Arm 2: Dorzolamide/Timolol first…"). The adverse-events module shows **44 at risk per drug** (`eventGroups[*].seriousNumAtRisk` = 44), because every patient received both drugs. Outcome groups are treatment × period ("Latanoprost, Period 1", n = 22). The paper adds a third labelling: "Patients in group A were treated with DTFC, lubricant, and latanoprost" (abstract Methods), so the paper's **group A** (DTFC first) corresponds to the registry's **Arm 2**, not Arm 1.
- **Correct behaviour:** "How many patients received latanoprost?" → 44 (all patients, crossover); 22 per sequence group and per period. Label the 22-vs-44 difference `APPARENT/SCOPE`. Never match "group A" to "Arm 1" by position.
- **Draft queries:** "How many patients received latanoprost in NCT01175902?" · "Which treatment did group A receive first?"
- **Status:** `verified` (registry JSON + paper XML, 13 Dec)
 
## HN-09 · Masking: "NONE" vs single-blinded (GENUINE)
- **Docs:** NCT01175902 · PMC4710520
- **What's tricky:** the structured field `designModule.designInfo.maskingInfo.masking` = "NONE". The registry's own detailed description says "single masked" and "one masked glaucoma specialist who is unaware of the treatment assignments". The paper says "single-blinded crossover study" (Materials and Methods > Patients) and "one blinded glaucoma specialist who was unaware of the treatment assignments" (Procedures). A blinded outcome assessor is single masking, so the structured field conflicts with both texts.
- **Correct behaviour:** flag as `CONFLICTING` with the structured-field span and at least one text span; do not pick one silently.
- **Draft query:** "Was NCT01175902 masked?"
- **Status:** `verified` (registry JSON + paper XML, 13 Dec). Second genuine case after HN-01.
 
## HN-10 · Period-1 diastolic BP: paper repeats the baseline row (GENUINE)
- **Docs:** NCT01175902 · PMC4710520 (Table 3)
- **What's tricky:** in the paper's Table 3, the diastolic values for "After 4 weeks with first medication" are identical to the baseline row (8am: 79.77 ± 10.59 and 77.90 ± 8.70 in both rows; 12pm: 79.45 ± 10.45 and 76.77 ± 9.20 in both). The registry's Period 1 diastolic BP at 8am is 74.77 (11.45) for "Latanoprost, Period 1" and 77.36 (8.59) for "Dorzolamide/Timolol, Period 1" (`outcomeMeasures[2]`). Same trial, arm, timepoint and measure; different values. Probably a copy error in the paper, but on the page it is a conflict.
- **Correct behaviour:** `CONFLICTING`, cite both spans; do not "correct" either source.
- **Draft query:** "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?"
- **Status:** `verified` (registry JSON + paper XML, 13 Dec)
 
## HN-11 · Non-inferiority expectation: "above" vs "below" (GENUINE)
- **Docs:** NCT01175902 · PMC4710520
- **What's tricky:** the registry's analysis comment (`outcomeMeasures[0].analyses[0].nonInferiorityComment`) says the upper limit of the 95% CI "is expected above the maximal acceptable clinically significant difference of 1.5 mmHg"; the paper's Statistics section says it "was expected to be below" that margin. Same trial, same analysis plan, opposite statements. Almost certainly a typo in the registry (only "below" makes sense for non-inferiority), but it is a real textual conflict.
- **Correct behaviour:** `CONFLICTING` with both spans (typo rule, as HN-01). An answer may add that "below" is the logically consistent reading, labelled as inference.
- **Draft query:** "What did the investigators expect for the upper CI limit in NCT01175902's non-inferiority analysis?"
- **Status:** `verified` (registry JSON + paper XML, 13 Dec)
 
## HN-12 · Sequence-group columns change treatment in period 2 (ENTITY)
- **Docs:** NCT01175902 · PMC4710520 (Tables 2–6)
- **What's tricky:** the paper's table columns are sequence groups, "Latanoprost → Dorzolamide/Timolol" and "Dorzolamide/Timolol → Latanoprost". Under "After 12 weeks with second medication", the "Latanoprost → Dorzolamide/Timolol" column is on **DTFC**. Paper Table 2, 12 weeks, 8am: column 1 = 12.36 ± 2.52, column 2 = 13.13 ± 3.02. Registry Period 2, 8am: DTFC 12.36 (2.51), latanoprost 13.13 (3.02). Matching by column title would compare "latanoprost" 12.36 with registry latanoprost 13.13 and report a false conflict.
- **Correct behaviour:** map sequence × period to treatment before comparing; the means then agree (`APPARENT/ENTITY`). Residual: the column-1 SD is 2.52 in the paper vs 2.51 in the registry, both at two decimals, so by rule 6 that small difference is `CONFLICTING`.
- **Draft query:** "What was IOP at 8 am on latanoprost in the second treatment period of NCT01175902?"
- **Status:** `verified` (registry JSON + paper XML, 13 Dec)
 
## HN-13 · Rounding rule 6: equal and not equal in the same table (control case)
- **Docs:** NCT01175902 · PMC4710520 (Table 3, after 4 weeks)
- **What's tricky:** DTFC systolic BP at 8am: paper "122.82 ± 17.9", registry "122.82 (17.90)". Rounded to the less precise (one decimal), 17.90 = 17.9: **not a disagreement**. In the same table, DTFC systolic at 12pm: paper "120.50 ± 17.23", registry "120.55 (17.23)": both two decimals, values differ: **CONFLICTING**. Latanoprost systolic at 8am: SD 16.15 (paper) vs 16.25 (registry): **CONFLICTING**.
- **Correct behaviour:** the verifier must not flag 17.9 vs 17.90 (negative control) and must flag 120.50 vs 120.55.
- **Draft query:** "What was systolic blood pressure at 12 pm after 4 weeks of dorzolamide/timolol in NCT01175902?"
- **Status:** `verified` (registry JSON + paper XML, 13 Dec)
 
## HN-14 · Between-group IOP difference: 0.9 vs −0.19 (SCOPE?)
- **Docs:** NCT01175902 · PMC4710520
- **What's tricky:** the registry's analysis for "Intraocular Pressure (IOP), Period 1" reports "Mean Difference (Final Values) 0.9" (t-test, 2 sided, p = 0.05). The paper reports a between-treatment difference of −0.19 ± 0.18 mmHg (mean ± SE, upper bound of one-sided 95% CI 0.12). Likely different analyses (Period 1 only vs the whole crossover; two-sided vs one-sided), which would make this `APPARENT/SCOPE`, but the registry does not state the analysis set.
- **Correct behaviour:** per annotation rule 5, if the analysis set is not stated, label `INFERENCE` with a note, not `CONFLICTING`.
- **Draft query:** "What was the difference in IOP between dorzolamide/timolol and latanoprost in NCT01175902?"
- **Status:** values `verified` · analysis set `to check` (protocol S1 Text, if obtainable)
 