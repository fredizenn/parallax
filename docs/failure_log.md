# Parallax: failure log
 
Started 14 Dec 2026, 14:45. **The taxonomy below was fixed before the evaluation set existed** (`lumen`: failure taxonomy before the eval set). Eval failures are classified into these codes. A new code needs a dated note saying why no existing code fits.
 
Source for the report's critical failure analysis (brief §5). At report time it becomes `report/failure_analysis.md`. `project_context.md` Concerns lists open to-dos only and points here by F-ID.
 
## Taxonomy: where the failure originates (one root code per entry)
 
| Code | Stage | Component |
|---|---|---|
| `DATA` | Source or acquisition (API changes, file corruption, licence) | data |
| `PARSE` | Parser or format handling | A |
| `CHUNK` | Chunk boundaries, token limits | A |
| `ENT` | Gazetteer, entity or relation extraction, graph | A |
| `DEDUP` | Exact / near-duplicate detection, clustering | A |
| `CLS` | Document classification | A |
| `RET-LEX` | BM25 | B |
| `RET-DENSE` | Embedding retrieval | B |
| `RET-ENT` | Entity retriever | B |
| `FUSE` | Query typing, fusion, duplicate collapse | B |
| `ANN` | Approximate index loses neighbours | B, G |
| `NLI` | Entailment / contradiction model | C, E |
| `DECOMP` | Query decomposition, intermediate retrieval | D |
| `VERIFY` | Claim verification, retry / abstain | F |
| `GEN` | Answer generation, templates | F |
| `EVAL` | Gold set, annotation or metric artefact | eval |
 
**Status values:** `open` · `fixed` (with regression test where possible) · `accepted limitation` · `negative result` · `closed: not a bug`.
**Report use:** `FA` failure analysis · `LIM` limitation · `DEF` defence story.
**Rules:** an entry needs evidence (a command, output or file), not memory. Cause is marked *confirmed* or *suspected*. Fixed entries stay: "found by a test, fixed, regression test added" is evidence of a working process.
 
## Summary
 
| ID | Date | Code | One line | Status | Use |
|---|---|---|---|---|---|
| F-01 | 11 Dec | DATA | Feasibility found 0 OA papers: PMC OA service retired | fixed | DEF |
| F-02 | 14 Dec | DATA | Excel rewrote link-review dates ("2011-03" → "01/03/2011") | accepted limitation | LIM |
| F-03 | 14 Dec | ENT | Feasibility drug dict: Cosopt → dorzolamide only (second drug lost) | fixed (D20) | DEF |
| F-04 | 12 Dec | CHUNK | Prefix truncation order, mid-word cuts, comma split through arm names | fixed | DEF |
| F-05 | 13 Dec | PARSE | JATS duplicate section names ("Patients" under Methods and Results) | fixed | FA |
| F-06 | 14 Dec | ENT | Every % a concentration; ages as timepoints; "PM." with full stop | fixed | FA |
| F-07 | 14 Dec | DEDUP | LSH threshold = decision threshold → pairs near 0.8 found by chance | fixed (D22) | DEF |
| **F-08** | 14 Dec | **ENT** | **Registry free text in gazetteer: "glaucoma", "drops", "group" as drugs; 22% of chunks** | **fixed** | **FA, DEF** |
| F-09 | 14 Dec | CLS | Paper-type classifier = majority baseline | negative result | FA |
| F-10 | 14 Dec | CLS | 7 source-type errors (6 registry → paper, 1 label → registry) | open (analyse) | FA |
| F-11 | 14 Dec | RET-DENSE | Dense retrieval cannot match NCT IDs | accepted limitation | DEF |
| F-12 | 14 Dec | ANN | HNSW missed flat top-1 on one query; no speed gain at 32k vectors | open (G) | FA |
| F-13 | 14 Dec | RET-ENT | Entity score ties broken by chunk id → early-indexed docs win | accepted limitation | FA, DEF |
| F-14 | 14 Dec | FUSE | Suspected RRF truncation before duplicate collapse | closed: not a bug | — |
| F-15 | 14 Dec | DEDUP | Cluster assignment depends on insertion order when a doc bridges two clusters | accepted limitation | LIM |
| F-16 | 14 Dec | EVAL | Link-review "results" verdicts first proved linkage, not role | fixed (D25) | DEF |
| F-17 | 14 Dec | EVAL | Paper-role 29/32 not independent of the rule's development | accepted limitation | LIM |
| **F-18** | 14 Dec | **ENT** | **One drug under many norms (brand ®/™, salts, dosing, combo spellings, components as separate names)** | **fixed** | **FA, DEF** |
| F-19 | 14 Dec | ENT | openFDA generic names (salts, forms, typos) counted as "known generics" and never reduced | fixed | FA |
| **F-20** | 14 Dec | **NLI** (E) | **E's first real runs: false CONFLICTING across tables, word-overlap gate blocked every true pair, "(n=22)" and list numbers read as values** | **fixed** | **FA, DEF** |
| F-21 | 14 Dec | DECOMP | One top-k search returns 0–1 registry chunks; E needs evidence per source | fixed (D per-source retrieval) | FA |
| F-22 | 15 Dec | NLI (E) | Test: 4/9 apparent hard negatives labelled CONFLICTING (HN-02a, HN-08a, HN-08b, HN-14); HN-11 genuine missed | open → LIM | FA |
| F-23 | 15 Dec | DECOMP | Test: semantic queries (trial named by acronym) gold value recall 0/6: anchoring by acronym | open → LIM | FA |
| F-24 | 15 Dec | VERIFY | Test: 2/5 unanswerable queries answered (G-unanswerable-01, -05); perturbed claims caught value 37/51, group 15/26, timepoint 13/15 (0/89 false rejections) | open → LIM | FA |
| F-25 | 15 Dec | GEN | Qwen 0.5B: prompt v1 escape hatch on every question; v2 kept 34–44% of statements, fewer with more context | negative result | FA, DEF |
| F-26 | 15 Dec | NLI (C) | Fine-tuned NLI lost free-text contradiction (HN-09 found by BART, not by fine-tuned) → routed by measured strength | fixed (routing) | DEF |
 
## Before / after (gazetteer fixes F-08, F-18, F-19), all from `build_corpus` on Fred's machine
 
| | Original | After F-08 | After F-18 | After F-19 (final) |
|---|---|---|---|---|
| Gazetteer forms (registry) | 449 (393) | 298 (242) | 266 (210) | 266 (210) |
| Registry forms rejected | — | 156 | 161 | 161 |
| Rule-(c) synonyms (audited) | — | 70 | 39 | 39 |
| Norms that are not plain generics or codes | — | — | 22 | **13** (12 vehicle/placebo + `latanoprostene bunod`) |
| DRUG entities | 82,370 | 60,098 | 60,219 | 60,219 |
| CONCENTRATION | 29,543 | 29,413 | 29,325 | 29,325 |
| TIMEPOINT / NCT_ID | 19,946 / 542 | unchanged | unchanged | unchanged |
| `tested_in` / `same_as` | 623 / 155 | 472 / 123 | 396 / 206 | **393 / 215** |
| `mentions` / `reported_in` | 54 / 38 | unchanged | unchanged | unchanged |
| Link review vs Trial Registration | 23/23 | 23/23 | 23/23 | 23/23 |
| Chunks / clusters (index) | 32,364 / 509 | unchanged | unchanged | unchanged |
| Tests | 101 | 107 | 113 | **115** |
 
Final DRUG top-25 (fresh REPL, 15:30): timolol 6,474 · latanoprost 2,999 · bimatoprost 2,707 · brimonidine 2,430 · dorzolamide 2,308 · travoprost 1,634 · brinzolamide 639 · netarsudil 623 · dorzolamide/timolol 362 · tafluprost 350 · latanoprost vehicle 304 · ar-13324 286 · latanoprostene bunod 255 · brimonidine/dorzolamide/timolol 248 · brimonidine/brinzolamide 224 · **brimonidine/timolol 222** · de-117 194 · brimonidine/dorzolamide/latanoprost/timolol 165 · dorzolamide/latanoprost/timolol 162 · bimatoprost/timolol 133 · brinzolamide/timolol 124 · pg324 115 · timolol/travoprost 98 · agn-210669 95 · h-1337 94.
Remaining caveat: `ar-13324` (286) and `de-117` (194) are product codes whose records do not list the generic, so they stay separate norms (accepted: the source does not link them).
 
## Entries
 
### F-01 · DATA · fixed · DEF
- **Trigger:** first run of `scripts/count_linked_trials.py` (11 Dec).
- **Observed:** 0 open-access papers. **Expected:** dozens (the decision threshold was set before the run).
- **Cause (confirmed):** the PMC OA web service was retired; its error was treated as "not open access".
- **Fix:** licence check via NCBI EFetch; rerun gave 31 usable trials.
- **Lesson:** a zero is a result to explain, not a number to report.
 
### F-02 · DATA · accepted limitation · LIM
- **Trigger:** link review CSV after editing in Excel.
- **Observed:** `trial_start` "2011-03" rewritten as "01/03/2011" (adds a day that isn't in the source).
- **Resolution:** the column is ignored; dates come only from registry JSON (C11).
 
### F-03 · ENT · fixed · DEF
- **Trigger:** reading the feasibility script's drug dictionary (14 Dec).
- **Observed:** Cosopt → dorzolamide. **Expected:** dorzolamide + timolol.
- **Cause (confirmed):** a one-generic-per-brand dictionary loses the second drug of every combination.
- **Fix:** D20 gazetteer, longest match first, combinations kept as `dorzolamide/timolol`.
 
### F-04 · CHUNK · fixed · DEF
- **Trigger:** 20 property tests on `chunker.py` (12 Dec).
- **Observed:** three AI design flaws: prefix truncated in the wrong order, words cut mid-token, comma splits inside arm names.
- **Fix:** split hierarchy segment → sentence → cell → clause → token (D18); tests kept as regressions.
 
### F-05 · PARSE · fixed · FA
- **Trigger:** JATS test on PMC4710520 (13 Dec).
- **Observed:** two sections named "Patients" (Methods and Results) collided.
- **Fix:** section names carry their full heading trail.
 
### F-06 · ENT · fixed · FA
- **Trigger:** first entity pass, before delivery (14 Dec).
- **Observed:** "80% power" as CONCENTRATION, "45 Years" (age) as TIMEPOINT, "PM." matched with the full stop.
- **Fix:** concentration only directly after a drug or a decimal < 1%; age context excluded; clock pattern bounded (D20).
 
### F-07 · DEDUP · fixed · DEF
- **Trigger:** synthetic near-duplicate test failed on Fred's machine (14 Dec).
- **Observed:** a pair at Jaccard 0.81 passed in one run and failed in another.
- **Cause (confirmed):** with LSH threshold = decision threshold, P(candidate) ≈ 0.5 at the threshold.
- **Fix:** LSH candidate threshold 0.7, exact Jaccard ≥ 0.8 decides (D22); test moved to J = 0.98.
 
### F-08 · ENT · fixed · FA, DEF
- **Trigger:** B smoke query "Which eye drops caused the least redness?" in entity mode returned NCT00000125 ×3 although the query names no drug (14 Dec, 13:11).
- **Diagnosis (REPL on `data/index/flat`):**
  - `query_entities(q)` → `{('DRUG', 'standard post-operative topical drops')}`, carried by **7,220 of 32,364 chunks (22%)**.
  - Forms mapping to that norm: `standard post-operative topical drops`, **`glaucoma`**, `drops`, `standard of care`, `oral`, `corticosteroid`, `polymyxin b`, `trimethoprim`.
  - `group` → `g2-tr intraocular containing travoprost` (1,990 chunks, more than `travoprost` itself at 1,476).
  - Generic intervention names as norms: `control` (768 chunks), `fixed combination` (226, with `bimatoprost-timolol combination` mapped to it).
  - A first guess (NCT00000125's own otherNames) was disproved: `Select-String` found no otherNames in that record.
- **Cause (confirmed):** `build_gazetteer` step 3 added every name and otherName of every DRUG-type registry intervention; only a 6-word `NON_DRUGS` list filtered them. Sponsors' free-text fields are not a controlled vocabulary. Every otherName was treated as a synonym, so real drugs (polymyxin b, trimethoprim) were merged into the wrong norm.
- **Impact:** any query containing "glaucoma" (most of them) received a pseudo-drug match in the entity retriever and adaptive fusion; A's entity and graph counts were inflated (table above).
- **Fix (D20 revised):** a registry form enters the gazetteer only if (a) it contains a known generic as a whole word, (b) it is a product code, or (c) it is a synonym in an intervention that passes (a)/(b) and not on the stop-list. Rejected and rule-(c) forms written to `results/gazetteer_audit.json`.
- **Audit (Fred, 14 Dec):** rule-(c) list of 70 read by hand; six more forms stopped: `glaucoma drops`, `habitual prostaglandin monotherapy`, `prostaglandin analogue`, `rho-kinase inhibitor`, `timol` (mapped to a combination), `gen teal mild` (a lubricant mapped to bimatoprost). Accepted as harmless: `bottle 1: lumigan` → bimatoprost/timolol (wrong, but a label line that does not occur in running text) and comma-joined lists such as `timoptic, betimol, …` (never match text).
- **Verified after fix:** redness query → no entities (entity mode returns nothing; adaptive unaffected); DRUG top-25 = real drugs, codes, combinations and vehicles only; link review 23/23.
- **Regression tests:** `tests/test_gazetteer_rules.py`, built from the real strings above.
- **Timing:** found and fixed before any eval query existed, so not tuning on test data.
 
### F-09 · CLS · negative result · FA
- Paper-type classifier (TF-IDF + LR, 88 papers, classes 79/4/5) performs at the majority baseline. Reported as a negative result; XML `article-type` used where present (D23, C9). Future work: D13 extra fetch.
 
### F-10 · CLS · open · FA
- Source-type classifier: 7 errors of 634 (6 registry → paper, 1 label → registry) (C13). To do: inspect the 7 and assign causes.
 
### F-11 · RET-DENSE · accepted limitation · DEF
- **Trigger:** smoke query "What were the results of NCT01175902?" (14 Dec).
- **Observed:** dense top-3 = NCT04318132, NCT03273907, NCT03697811 (unrelated); BM25 and entity rank NCT01175902 and PMC4710520 first. Unchanged across all five builds.
- **Cause (confirmed by mechanism):** WordPiece splits the ID into digit fragments with no learned meaning.
- **Mitigation:** lexical + entity retrievers; the query typer labels it `exact`, which down-weights dense (0.5).
 
### F-12 · ANN · open (G) · FA
- **Trigger:** smoke query "Which eye drops caused the least redness?" (14 Dec).
- **Observed:** flat dense top-1 = label 4e5af967; HNSW top-3 = NCT00798694, NCT05273385 ×2. Dense latency 11 ms (HNSW) vs 15.5–15.9 ms (flat); build 146.5 s vs 109.0 s.
- **To do:** rebuild HNSW (predates F-08); recall@50 of HNSW against flat over all eval queries; state efSearch and M. Current evidence points to flat as final (D6/G).
 
### F-13 · RET-ENT · accepted limitation · FA, DEF
- `entity.search` sorts by (−score, chunk_id): equal scores go to the earliest-indexed chunks, which then survive the 50-candidate cut (C15).
- **Observed (after F-08 fix):** "Which trials compared Cosopt with latanoprost in normal-tension glaucoma?" → query entities `{dorzolamide/timolol, latanoprost}`; "normal-tension glaucoma" is not an entity, so every trial with both drugs ties, and entity mode returns NCT00572936 ×3 (sorts before NCT01175902). Adaptive fusion still ranks NCT01175902 first: BM25 and dense break the tie.
- **Defence line:** the entity retriever answers "which drugs", not "which population"; that is why it is fused, never used alone.
 
### F-14 · FUSE · closed: not a bug
- Suspected: `rrf()` (default k = 10) truncates before `collapse_duplicates`. Checked `store.search`: `rrf` receives `k = depth = max(k, 50)`, collapse then selects k. Residual risk only if > 40 of 50 fused candidates are duplicates (C16).
 
### F-15 · DEDUP · accepted limitation · LIM
- `Store.add_document` line 51: a new document joins the cluster of its **first** near-duplicate. If it is near to members of two clusters, they never merge, so assignment depends on insertion order. The incremental == one-pass test uses the same order, so it cannot catch this. Fix if needed: union-find (C17).
 
### F-16 · EVAL · fixed · DEF
- Fred's first "results" verdicts in the link review cited registration statements, the NCT in conclusions, a study participant: these prove **linkage**, not **role**. Separated into two judgments (D25); final 23 results / 15 secondary / 2 unrelated.
 
### F-17 · EVAL · accepted limitation · LIM
- Paper-role rule scores 29/32 against hand labels, but three phrases were added after discussing those papers and label revisions used the same criteria (C10). Reported as an upper bound.
 
### F-18 · ENT · fixed · FA, DEF
- **Trigger:** rule-(c) audit and DRUG top-25 after the F-08 fix (14 Dec, 15:01).
- **Observed:** one drug under many norms: `xalatan®` → `latanoprost (xalatan®`; `cosopt®` → `fixed combination of dorzolamide timolol`; `timolol bid`, `brimonidine , timolol`, `fixed combination of brimonidine timolol` each their own "drug"; brand forms kept `®`/`™`, so a plain "Xalatan" query matched nothing.
- **Why it matters:** the entity retriever and annotation-rules check 5 ("same names after resolving synonyms") compare norms. Split norms make the same drug look like two entities → false `APPARENT/ENTITY`, the error Parallax claims to catch.
- **Fix, in three rounds (each verified on Fred's machine):**
  1. `_clean_name` strips `®™©`; every norm reduced to the known generics it contains, sorted and joined with `/`; vehicle/placebo names keep their own norm.
  2. **Own regression found by audit:** "first name containing a generic" mapped `krytantek pf` → `timolol`, because the real PRO-122 record lists `timolol 0.5%`, `brimonidine 0.2%`, `dorzolamide 2%` as separate names. Fixed: norm = **union** of generics over all the intervention's drug names → `brimonidine/dorzolamide/timolol`. (`bristrio` → travoprost was checked and is correct: its record lists travoprost.)
  3. `brimonidine , timolol` (210 chunks, text "Combigan") survived: openFDA writes Combigan's generic with a comma, and known generics were only split on `/`. Fixed: split on `/ , ;`. An AI misdiagnosis (blamed the `extract_section` fallback) was disproved by Fred's REPL output. Verified: `brimonidine/timolol` = 222 chunks in the final top-25.
- **Verified:** combination norms sorted; brand counts merged (latanoprost 2,875 → 2,999; bimatoprost 2,374 → 2,707; dorzolamide/timolol 293 → 362); `same_as` 123 → 215 (final); link review 23/23.
- **Accepted limitation:** `bimatoprost sr` (implant) now shares the norm `bimatoprost` with the drops.
- **REPL lesson:** twice a Python session opened before a rebuild showed the old index; reload after every rebuild.
- **Regression tests:** Xalatan spellings, Cosopt, Simbrinza, Timolol BID, vehicle kept separate, PRO-122 union, Combigan comma.
 
### F-19 · ENT · fixed · FA
- **Trigger:** new audit print "norms that are not plain generics or codes" (22 norms) after F-18 (14 Dec, 15:20).
- **Observed:** not reduced: `timolol forming` (gel forming solution), `timolol hemihydrate`, `travoprost usp`, `travoprost (isomer free`, `tafluprost opthalmic` (source typo), `dorzolamide timolol`, `dorzolamide hcl`, `omidenepag isopropyl`, `ddorzolamide timolol` (source typo).
- **Cause (confirmed):** known generics were built from openFDA generic names, which carry salts, dosage forms and typos, so each counted as a generic of its own and reduced to itself. Labels were split from registry records (a Timoptic-XE label had norm `timolol forming`, not `timolol`).
- **Fix:** known generics = the 11 seed generics only (openFDA was fetched for those only, D19); openFDA fallback only when no seeds are given.
- **Verified (15:30):** non-plain norms 22 → 13, all vehicle/placebo plus `latanoprostene bunod` (a seed); `same_as` 206 → 215, `tested_in` 396 → 393; link review 23/23; 115 tests.
- **Accepted limitation:** the label with source typo `ddorzolamide timolol` reduces to `timolol` (dorzolamide lost). One label; error in the source.
- **Regression tests:** real openFDA spellings: `TIMOLOL MALEATE ophthalmic gel forming solution` → timolol; `Travoprost USP`; `Tafluprost opthalmic`; `DORZOLAMIDE HYDROCHLORIDE TIMOLOL MALEATE` → dorzolamide/timolol.
 
### F-20 · NLI (E: evidence.py) · fixed · FA, DEF
*Code note: no `EVID` code exists; E's rule layer sits with `NLI` ("C, E") in the fixed taxonomy, so it is filed there rather than adding a code.*
- **Trigger:** `python -m scripts.smoke_evidence`, three runs on Fred's machine (14 Dec 21:16, 21:26, 21:32). Unit tests (21–30) all passed before each run; the real chunks exposed what hand-written spans did not.
- **Run 1 (retrieval top-10, HN-10 and HN-13 queries):** 49 and 241 pairs; **all 44 CONFLICTING false**: cells of different tables in the same paper compared (Table 2 IOP 12.36 ± 2.55 vs Table 5 46.71 ± 7.34); citation "[12,13]" read as values (one false AGREE).
- **Run 2 (all 142 chunks of NCT01175902 + PMC4710520, no query focus):** 564 statements, 451 pairs, 242 of them APPARENT/PERIOD (8am vs 12pm: true but useless). Registry result format first seen: `systolic BP at 8am: Latanoprost, Period 1 (n=22): 121.82 (16.25); …`. Found: "(n=22)" read as a value; continuation chunks lost their first data row (caption taken from the chunk, not the section); the "Description" row ("systolic and diastolic BP …") put both measures on every cell; "Standard Deviation" unmatched (case-sensitive pattern).
- **Run 3 (with query focus):** **0 BP table pairs compared.** Cause (confirmed by test): the token-overlap topic gate (Jaccard ≥ 0.3) rejected every registry-vs-paper cell pair, because registry cells carry metadata words (Type, Time frame, Dispersion, Unit) the paper does not. Also: eligibility criteria passed the lenient focus and their list numbers ("1. age", "(1) an age") gave a false CONFLICTING; the same span repeated by overlapping chunks gave the same pair 4×; a baseline-table sequence column was compared with the wrong registry group (544.23 vs 542.73).
- **Fixes:** same-paper cells from different tables never compared; quantity gate (IOP/BP/OPP/DOPP/HR); citations and list numbers masked; table-cell values read after the column label; caption and metadata rows from the section text, Description skipped; `focus(statements, query)` (quantity strict); `examine()` without topic gate; duplicate spans compared once; sequence column "A → B" = group that started on A unless period 2.
- **Run 4 (22:28, with BART-MNLI on cuda):** HN-12 correct (registry "Latanoprost, Period 2 (n=22): 13.13 (3.02)" = paper "Dorzolamide/Timolol → Latanoprost: 13.13 ± 3.02", AGREE via sequence mapping); unanswerable "5 years" → MISSING. But reports flooded: prose numbers compared ("5-minite rest" vs "(Table 4)" → 5 vs 4; formula "1/3 systolic"; P-value rows), and yes/no queries (masked?, CI expectation) ran numeric pairs over all 622 statements (2,151 "conflicts"). **Fix:** numbers compared only if the query asks for a value, and only between result statements (table cells, or prose with "mean ± spread"); P-value rows skipped; NLI step keeps NLI verdicts only.
- **Regression tests:** 43 in `tests/test_evidence.py` (49 with uncertainty and NLI), incl. the real Table 3 chunk and three real registry BP chunks from Fred's index.
- **Run 5 (22:38, final for 14 Dec, BART-MNLI on cuda), all chunks of NCT01175902 + PMC4710520:**
 
| Case | E output | vs gold |
|---|---|---|
| HN-10 diastolic 8am P1 latanoprost | CONFLICTING 74.77 (11.45) vs 79.77 ± 10.59 | ✓ |
| HN-13 systolic 12pm P1 DTFC | CONFLICTING 120.55 vs 120.50 | ✓ |
| HN-12 IOP 8am P2 latanoprost | AGREE 13.13 (3.02) = 13.13 ± 3.02 (sequence column mapped) | ✓ |
| HN-09 masking | CONFLICTING (NLI): "NONE" vs "single masked" and vs "one masked glaucoma specialist" | ✓ |
| Unanswerable "at 5 years" | MISSING: no value at P60M; sources report P12W, P4W, P8W | ✓ |
| HN-11 "above" vs "below" | not found; 19 NLI contradictions between unrelated sentences | ✗ |
 
- **New genuine case found by the system (not on the HN list):** DTFC Period 2 systolic SD: registry 13.999 vs paper 13.99. Rule 6: 13.999 → 14.00 ≠ 13.99 → CONFLICTING. The paper apparently truncated instead of rounding. Candidate HN-15 (dev only; test is frozen).
- **Accepted limitations (LIM):** (1) BART-MNLI calls unrelated sentence pairs contradictions (HN-12 query: 3, HN-11 query: 19) and misses HN-11 → measured motivation for the fine-tuned NLI (C, scope-different = neutral); (2) rule 6 is too lenient on integers: formula "1/3 … 2/3" "equals" 0.50 ± 2.94 after rounding to 0 decimals; (3) the 5-year query lists value pairs beside MISSING: F must abstain when E reports MISSING.
- **Defence line:** the unit tests encoded the cases as I imagined them; the first real run showed 100% false conflicts. The fix was not tuning a threshold but removing a gate (word overlap) whose assumption (similar sources use similar words) the data broke.
 
### F-21 · DECOMP · open (D) · FA
- **Trigger:** smoke run 1 (14 Dec 21:16): adaptive top-10 for the HN-10/HN-13 queries returned 7–10 paper chunks and 0–1 registry chunks, none with registry results.
- **Consequence:** E had no cross-document pair to compare. **Fix belongs in D:** for `contradiction`/`multi_hop` and any query E examines, retrieve per source (registry, paper, label) and pass the union to E.
 