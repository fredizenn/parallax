"""Shared helpers for the eval-set scripts (make_eval_candidates, check_gold, freeze_eval).

Independence rule (eval_spec §1, D28): nothing here imports the `parallax` package.
Registry records are read with plain `json`, papers with `xml.etree`, the link review
with `csv`. A parser bug in Parallax therefore cannot leak into the gold answers.
"""
import csv
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

CTGOV = Path("data/raw/ctgov")
PMC = Path("data/raw/pmc")
LINK_REVIEW = Path("data/feasibility/link_review_labelled.csv")
EVAL = Path("eval")

# Trials that the hand-written hard negatives use. Generated queries avoid them, so no
# generated query duplicates a hard negative (and the two sources stay distinct).
HN_TRIALS = {
    "NCT02674854", "NCT01175902", "NCT01510145", "NCT01915940",
    "NCT01157364", "NCT02247804", "NCT02250651",
}


def canon(text: str) -> str:
    """Same canonical form as the parsers (D14): NFC + whitespace collapse."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


# --------------------------------------------------------------------------- registry
_PATH_PART = re.compile(r"[^.\[\]]+|\[\d+\]")


def get(record, path: str):
    """Follow a dotted path with [i] indexes, e.g. 'a.b[0].c'. Returns None if absent."""
    cur = record
    for part in _PATH_PART.findall(path):
        if part.startswith("["):
            i = int(part[1:-1])
            if not isinstance(cur, list) or i >= len(cur):
                return None
            cur = cur[i]
        else:
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
    return cur


def as_text(value) -> str:
    """A field value as text: strings as-is, numbers via str, lists/dicts as JSON."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def trial_path(nct: str) -> Path:
    return CTGOV / f"{nct}.json"


@lru_cache(maxsize=None)
def load_trial(nct: str):
    p = trial_path(nct)
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def all_trial_ids():
    return sorted(p.stem for p in CTGOV.glob("NCT*.json"))


# --------------------------------------------------------------------------- papers
def paper_path(pmc: str):
    """Raw paper XML for a PMC id; accepts 'PMC123.xml' or '123.xml'."""
    digits = pmc.upper().removeprefix("PMC")
    for name in (f"PMC{digits}.xml", f"{digits}.xml", f"PMC{digits}.nxml"):
        p = PMC / name
        if p.exists():
            return p
    return None


@lru_cache(maxsize=None)
def load_paper(pmc: str):
    p = paper_path(pmc)
    if p is None:
        return None
    return ET.parse(p).getroot()


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def paper_full_text(pmc: str) -> str:
    root = load_paper(pmc)
    return canon(" ".join(root.itertext())) if root is not None else ""


def paper_title(pmc: str):
    root = load_paper(pmc)
    if root is None:
        return None
    for el in root.iter():
        if _local(el.tag) == "article-title":
            return canon(" ".join(el.itertext()))
    return None


def paper_span_with(pmc: str, needle: str, max_len: int = 300):
    """Shortest element text in the paper that contains `needle`, cut to its sentence
    if longer than max_len. Returns (element tag, span) or None."""
    root = load_paper(pmc)
    if root is None:
        return None
    best = None
    for el in root.iter():
        txt = canon(" ".join(el.itertext()))
        if needle in txt and (best is None or len(txt) < len(best[1])):
            best = (_local(el.tag), txt)
    if best is None:
        return None
    tag, txt = best
    if len(txt) > max_len:
        for sent in re.split(r"(?<=[.;])\s+", txt):
            if needle in sent:
                txt = sent
                break
    return tag, txt


# --------------------------------------------------------------------------- link review
def _find_col(header, *keys):
    hits = [h for h in header if any(k in h.lower() for k in keys)]
    return hits


def load_link_review():
    """Rows of (nct, pmc, verdict). Columns found by name; aborts with the header
    printed if that is ambiguous. trial_start is never read (F-02)."""
    with LINK_REVIEW.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        nct_c = _find_col(header, "nct")
        pmc_c = _find_col(header, "pmc", "pmid_pmc", "paper")
        ver_c = _find_col(header, "verdict")
        if len(nct_c) != 1 or len(pmc_c) < 1 or len(ver_c) != 1:
            sys.exit(f"Cannot identify link-review columns. Header: {header}\n"
                     "Edit _find_col keys in scripts/eval_common.py.")
        pmc_col = next((c for c in pmc_c if "pmc" in c.lower()), pmc_c[0])
        rows = []
        for r in reader:
            nct = (r[nct_c[0]] or "").strip().upper()
            pmc = (r[pmc_col] or "").strip().upper()
            if pmc and not pmc.startswith("PMC"):
                pmc = "PMC" + pmc
            rows.append((nct, pmc, (r[ver_c[0]] or "").strip().lower()))
    return rows


# --------------------------------------------------------------------------- jsonl
def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
