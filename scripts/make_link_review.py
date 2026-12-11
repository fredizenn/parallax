"""
make_link_review.py - build a sheet for checking that each linked paper really reports its trial.

trials.csv only has trial titles; paper titles live in the raw JATS XML (data/raw/pmc/).
This script puts them side by side, one row per (trial, paper) pair, with an empty
'verdict' column for you to fill in by hand.

Run:    python scripts/make_link_review.py
Output: data/feasibility/link_review.csv  (opens cleanly in Excel)
"""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

RAW_PMC = Path("data/raw/pmc")
TRIALS = Path("data/feasibility/trials.csv")
OUT = Path("data/feasibility/link_review.csv")


def paper_meta(pmcid):
    """Title, PMID and publication year from the saved JATS XML."""
    root = ET.parse(RAW_PMC / f"{pmcid}.xml").getroot()
    title_el = root.find(".//article-title")
    title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
    pmid = next((a.text.strip() for a in root.iter("article-id")
                 if a.get("pub-id-type") == "pmid" and a.text), "")
    year_el = root.find(".//pub-date/year")
    return title, pmid, (year_el.text if year_el is not None else "")


rows = []
with open(TRIALS, encoding="utf-8") as f:
    for t in csv.DictReader(f):
        if t["usable"] != "True":
            continue
        result_pmids = set(filter(None, t["result_pmids"].split("; ")))
        for entry in filter(None, t["oa_pmcids"].split("; ")):
            pmcid = entry.split("(")[0]          # entries look like PMC123(licence-url)
            title, pmid, year = paper_meta(pmcid)
            rows.append({
                "nct_id": t["nct_id"],
                "trial_title": t["title"],
                "trial_start": t["start_date"],
                "pmcid": pmcid,
                "link_type": "RESULT" if pmid in result_pmids else "DERIVED",
                "paper_year": year,
                "paper_title": title,
                "verdict": "",                    # fill in: results / secondary / unrelated
                "note": "",
            })

rows.sort(key=lambda r: (r["nct_id"], r["link_type"] != "RESULT"))
# utf-8-sig adds a BOM so Excel on Windows shows special characters correctly
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["nct_id"])
    w.writeheader()
    w.writerows(rows)

print(f"{len(rows)} (trial, paper) pairs across {len({r['nct_id'] for r in rows})} trials "
      f"-> {OUT}")
print(f"RESULT-linked: {sum(r['link_type'] == 'RESULT' for r in rows)}, "
      f"DERIVED: {sum(r['link_type'] == 'DERIVED' for r in rows)}")