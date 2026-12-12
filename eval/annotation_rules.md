# Annotation rules

Written **before** the evaluation set, so labels follow rules rather than system output.
Every gold label in `eval/` must be reproducible by someone else reading only this file
and the source documents.

## 1. Units

| Unit | Definition |
|---|---|
| **Query** | A question a user could ask, answerable (or deliberately not) from the corpus |
| **Gold answer** | The correct answer, in one or two sentences, with every number and its unit |
| **Evidence span** | The shortest exact text (or registry field) that supports part of the answer, stored as `doc_id` + section/field + quoted text |
| **Statement** | One factual claim inside an answer, checked separately |

## 2. Query types

| Type | Definition | Example |
|---|---|---|
| `exact` | Needs an exact term, ID, drug name or concentration | "What were the results of NCT01915940?" |
| `semantic` | Paraphrased; the answer uses different words from the query | "Which eye drops caused the least redness?" |
| `temporal` | Depends on a date, period or timepoint | "Which netarsudil trials started after 2015?" |
| `relationship` | Connects entities: drug–trial, trial–paper, trial–sponsor | "Which trials compared a fixed combination with its components?" |
| `multi_hop` | Needs evidence from **two or more documents**; no single document answers it | "Does the paper for NCT01175902 report the same primary outcome the registry lists?" |
| `contradiction` | Asks about agreement or conflict between sources | "Do the registry and paper agree on enrollment for APOLLO?" |
| `unanswerable` | The answer is not in the corpus | "What was the 5-year IOP result of ARTEMIS 1?" |

A query has exactly one type. `hard_negative: true` is a separate flag (section 6).

## 3. Evidence rules

1. Cite **every** document the answer needs. For `multi_hop`, at least two different documents.
2. A span must be **exact text**, copied, not paraphrased. For registry JSON, cite the field path (e.g. `resultsSection.outcomeMeasuresModule...`) and its value.
3. Use the **shortest** span that still supports the claim. A whole section is not a span.
4. A document that only **mentions** the trial (e.g. a review listing its NCT ID) is never evidence for that trial's results.

## 4. Statement labels

Each statement in a gold answer gets one label:

| Label | Use when |
|---|---|
| `SUPPORTED` | An evidence span states it directly |
| `CONFLICTING` | Sources make incompatible statements about the **same** thing (section 5) |
| `APPARENT` | Sources differ, but the difference is explained by one of: `PERIOD`, `ENTITY`, `SCOPE`, `TERM` (record which) |
| `INFERENCE` | Follows from evidence but is not stated (e.g. a before/after change read as "better than") |
| `MISSING` | The corpus does not contain it |

## 5. Deciding apparent vs genuine

When two statements disagree, check in this order. The **first "no"** decides the label.

| # | Question | If no → |
|---|---|---|
| 1 | Same trial, arm, drug and dose? | `APPARENT/ENTITY` |
| 2 | Same timepoint or reporting period? | `APPARENT/PERIOD` |
| 3 | Same population and analysis set (ITT, per-protocol, subset, regimen)? | `APPARENT/SCOPE` |
| 4 | Same measure and definition (mean diurnal vs 8 am IOP; absolute mmHg vs % change; study start vs recruitment start)? | `APPARENT/SCOPE` |
| 5 | Same names after resolving synonyms (brand = generic)? | resolve with `TERM`, then continue |
| 6 | Values equal after rounding to the **less precise** of the two? | if yes: not a disagreement |
| — | All yes, values still differ | `CONFLICTING` |

Record the answers to checks 1–4 as attributes in the gold file, so the label can be recomputed from them (section 8).

Rules that follow from this:
- **Typos count as conflicting.** Flag them with both spans; never silently correct them (HN-01).
- If a needed detail (timepoint, analysis set) is **not stated**, label the pair `INFERENCE` with a note, not `CONFLICTING`.

## 6. Hard negatives

`hard_negative: true` when the query has an obvious but wrong answer: a near-identical number, a twin trial, a synonym, a document that matches the words but not the facts, or a difference that looks like a contradiction but isn't. Target: at least 15 of the 50+ queries.

## 7. NLI pair labels (for model training and testing)

| Label | Definition |
|---|---|
| `entailment` | The evidence makes the claim true |
| `contradiction` | The evidence makes the claim false **for the same entity, period and scope** |
| `neutral` | The evidence neither confirms nor refutes the claim, **including when scope differs** |

A claim about week 12 against evidence about month 3 is `neutral`, not `contradiction`.
This is the deliberate departure from generic NLI data, and the reason for fine-tuning.

## 8. Process

1. Write each query from the documents, then the gold answer, then the spans.
2. Assign the split (`dev` / `test`) at creation, stratified by query type. **Freeze `test` before any tuning.**
3. **Quality checks** (single annotator, so three substitutes for a second person):
   - **Mechanical check:** every gold number taken from a registry record is verified by script to appear in the cited JSON field. No judgement involved.
   - **Attributes, not verdicts:** for each disagreeing pair, record the attributes (entity, timepoint, population/analysis set, measure, names). The section 5 label is then derived from them by rule, so it is reproducible from the spans.
   - **Delayed self-re-annotation:** about 15 queries are relabelled at least a day later without looking at the first labels; report Cohen's kappa as *intra*-annotator consistency. Disagreements are resolved, logged and not overwritten.
   - Limitation stated in the report: no independent human annotator.
4. Any later change to a gold label is logged with date and reason.