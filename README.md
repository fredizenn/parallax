# Parallax

*Telling apparent contradictions from genuine ones across glaucoma trial evidence.*

Parallax is a multi-document investigation system for the SRH NLP Examination (WS2026). It links each glaucoma trial's ClinicalTrials.gov registry record, the paper that reports it, and the drug labels of the products it tested. When sources disagree, it decides whether the difference is genuine or explained by entity, period, scope or terminology. It shows the check that decided and the evidence behind every claim.

The technical report and the AI usage declaration are submitted alongside this repository.

---

## 1. Requirements

| | Tested with |
| --- | --- |
| OS | Windows 11 (PowerShell) |
| Python | 3.12 |
| GPU | NVIDIA RTX 4080 Laptop, 12 GB (CUDA). A GPU is strongly recommended for indexing, NLI fine-tuning and Qwen. |
| Disk | About 3 GB for raw data, indexes and model downloads |
| Network | Needed once: to fetch the data and download the pretrained models |

---

## 2. Installation

Run everything from the repository root (the folder that contains this README).

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA FIRST (pick the build that matches your driver at pytorch.org).
#    This project used the CUDA 13.2 build:
pip install torch --index-url https://download.pytorch.org/whl/cu132

# 3. Install the remaining dependencies
pip install -r requirements.txt
```

`requirements.txt` lists the direct dependencies; `requirements-lock.txt` pins the exact versions used for the reported results. To reproduce exactly: `pip install -r requirements-lock.txt` after step 2.

Check that the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

`False` usually means the CUDA build of PyTorch does not match the installed NVIDIA driver; update the driver or install the matching build.

### Dependencies

| Package | Used for |
| --- | --- |
| `torch`, `transformers`, `sentence-transformers` | MiniLM encoder, NLI models, Qwen generation |
| `faiss-cpu` | Dense index (flat and HNSW) |
| `rank_bm25` | Correctness check for the own BM25 implementation (tests only) |
| `datasketch` | MinHash / LSH near-duplicate detection |
| `scikit-learn`, `joblib` | Classifiers (source type, paper type, intent) |
| `requests` | Fetching registry, PMC and openFDA data |
| `pymupdf` | PDF upload in the app |
| `streamlit`, `pandas` | User interface |
| `pytest` | Tests |

### Pretrained models

Downloaded automatically from the Hugging Face Hub on first use:

| Model | Role |
| --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | Dense retrieval, intent features |
| `cross-encoder/nli-MiniLM2-L6-H768` | Base model for the fine-tuned NLI |
| `facebook/bart-large-mnli` | NLI baseline; free-text pair judgment |
| `Qwen/Qwen2.5-0.5B-Instruct` | Optional answer generation (experiment) |

---

## 3. Configuration

Settings live as named constants in the module that uses them; there is no central config file.

| Setting | Where | Default |
| --- | --- | --- |
| Contact e-mail for NCBI requests | `EMAIL` in `scripts/count_linked_trials.py` | placeholder: **set before fetching** |
| Raw data paths | constants at the top of each fetch script (`RAW_CTGOV`, `RAW_PMC`) | `data/raw/...` |
| Chunk window (200 tokens + prefix, under MiniLM's 256 limit) | `parallax/chunker.py` | as used in the report |
| Embedding model | `parallax/retrieval/dense.py` | `all-MiniLM-L6-v2` |
| Candidates per retriever before fusion (50), RRF constant (60), linear α (0.5) | `parallax/retrieval/store.py`, `parallax/retrieval/fusion.py` | as used in the report |
| NLI models | `parallax/nlu/nli.py` (baseline name, fine-tuned path `models/nli`), `training/finetune_nli.py` (base model, learning rate, epochs) | as used in the report |
| Generator model and prompt | `parallax/generation/generate.py` (`MODEL`, prompt `v2`, greedy decoding) | `Qwen/Qwen2.5-0.5B-Instruct` |
| Adaptive fusion weights by query type | `parallax/retrieval/fusion.py` | fixed before evaluation; change only on the dev split |
| Verifier thresholds (NLI support 0.7, quote cover 0.8) | `parallax/generation/verify.py` | as used in the report |
| Retrieval per document (30, retry 80) | `parallax/reasoning/decompose.py`, `parallax/generation/templates.py` | as used in the report |

No API keys are needed. NCBI allows 3 requests per second without a key; the fetch script waits between requests.

Generated files are written to `data/`, `models/` and `results/`. `data/` and `models/` are not committed (see `.gitignore`).

---

## 4. Running the pipeline

The steps below rebuild everything from raw sources. Steps 1–4 run once; after that, only step 7 is needed to use the app.

| Step | Command | Output | Time (RTX 4080) |
| --- | --- | --- | --- |
| 1. Fetch registry records and papers | `python -m scripts.count_linked_trials` | `data/raw/ctgov/`, `data/raw/pmc/` | minutes (rate-limited) |
| 1b. Fetch drug labels | `python -m scripts.fetch_openfda` | `data/raw/openfda/` | about a minute |
| 2. Build the corpus | `python -m scripts.build_corpus` | `data/processed/corpus.pkl`, `results/gazetteer_audit.json` | about a minute |
| 2b. Check duplicates | `python -m scripts.check_dedup` | printed report | seconds |
| 2c. Train classifiers | `python -m scripts.train_classifiers` | `models/*.joblib`, `results/classification.json` | seconds |
| 3. Build the flat index | `python -m scripts.build_index` | `data/index/flat/` | about 110 s |
| 3b. Build the HNSW index (comparison only) | `python -m scripts.build_index hnsw` | `data/index/hnsw/` | about 110–150 s |
| 4. Make NLI training pairs | `python -m training.make_nli_pairs` | `data/nli/` | seconds |
| 4b. Fine-tune NLI | `python -m training.finetune_nli` (add `--baseline` to also score BART-MNLI) | `models/nli/`, `results/nli_finetune.json` | a few minutes |
| 4c. Train intent classifier | `python -m training.train_intent` | `models/intent.joblib`, `results/intent.json` | about a minute |
| 5. Run the tests | `pytest` | 202 tests | about a minute |
| 6. Run the evaluation | see below | `results/eval_*.json` | see below |
| 7. Start the app | `python -m streamlit run app/streamlit_app.py` | opens in the browser | |

The link review (`data/feasibility/link_review_labelled.csv`) is hand-labelled and committed; `build_corpus` reads it.

### Evaluation

The evaluation uses the frozen test set in `eval/` (50 test and 14 development queries). Every run first checks the test set's SHA-256 hash against `eval/FROZEN.txt` and refuses to run if it changed.

```powershell
python -m experiments.run_eval retrieval      # 6 retrieval modes: recall@k, MRR, nDCG@10, 95% CIs, latency
python -m experiments.run_eval index          # flat vs HNSW (build both indexes first)
python -m experiments.run_eval answers        # template answers + verifier on perturbed claims
python -m experiments.run_eval answers qwen   # + Qwen 0.5B with 3, 6 and 10 evidence items
```

Results go to `results/eval_<part>.json`, per-query rows to `results/eval_<part>_rows.jsonl`. For latency figures, run plugged in with a fixed power mode; the first (warm-up) call is discarded.

---

## 5. Using the app

`python -m streamlit run app/streamlit_app.py` opens three tabs:

- **Ask.** Type a question, for example *"What was diastolic blood pressure at 8 am in period 1 for latanoprost in NCT01175902?"*. The answer lists each claim with its label (supported, conflicting, apparent, inference, missing), its source and the verifier's verdict, plus dropped claims, the retrieval plan and the full evidence report. The evidence-removal button reruns the question without each source document.
- **Compare retrievers.** One query, six retrieval modes side by side (BM25, dense, entity, linear fusion, RRF, adaptive), with a k slider.
- **Upload.** Add a PDF or `.txt` file. It is parsed, checked for duplicates, indexed and searchable at once, without rebuilding. Scanned PDFs without a text layer are rejected (no OCR).

The sidebar switches between the fine-tuned NLI and the BART-MNLI baseline.

---

## 6. Repository layout

```
parallax/            the package
  parsers/           registry JSON, JATS XML, openFDA JSON, PDF/txt upload
  processing/        entities, relations, deduplication, classification
  retrieval/         BM25 (own), dense, entity, fusion, incremental store
  nlu/               NLI, intent classifier
  reasoning/         decomposition (D), evidence judgment (E), uncertainty
  generation/        templates, verifier, Qwen generation (F)
  evaluation/        metrics, bootstrap, frozen-set check
scripts/             fetch, build and smoke-test scripts
training/            NLI pairs, NLI fine-tuning, intent training
experiments/         run_eval.py
app/                 streamlit_app.py
eval/                queries, gold answers, hash, annotation rules
dataset/             id lists of the 634 corpus documents, manifest
tests/               202 tests with small real fixtures
results/             metrics and per-query outputs
data/, models/       generated, not committed
```

---

## 7. Data sources and licences

| Source | Access |
| --- | --- |
| ClinicalTrials.gov registry records | Public API: https://clinicaltrials.gov/data-api/api |
| PubMed Central open-access papers | NCBI E-utilities (EFetch); each paper's licence is checked before use |
| openFDA drug labels | Public API: https://open.fda.gov/apis/drug/label/ |

Raw data is not redistributed in this repository; the scripts above fetch it. The corpus used in the report is a snapshot from 11–14 December 2026, so a later fetch may return slightly different records. Personal contact data in the sources is never parsed.

The exact document set is listed in `dataset/`: `registry_nct_ids.txt` (362), `pmc_ids.txt` (88) and `openfda_label_ids.txt` (184), with `manifest.json` giving the counts and the API address for fetching each id. The lists are regenerated from the corpus with `python -m scripts.export_ids`.

---

## 8. Troubleshooting

| Problem | Fix |
| --- | --- |
| `streamlit` is not recognized | Run it through Python: `python -m streamlit run app/streamlit_app.py` |
| `torch.cuda.is_available()` is `False` | Update the NVIDIA driver, or install the PyTorch build that matches it |
| A Python session shows old results after a rebuild | The index is loaded once per session: `exit()` and start again |
| `run_eval` refuses to run (hash mismatch) | `eval/queries.jsonl` changed, often through Git line-ending conversion on Windows. Restore it with `git checkout eval/` and keep `eval/*.jsonl -text` in `.gitattributes` |
| PDF upload says there is no text | The PDF is scanned; OCR is not supported |