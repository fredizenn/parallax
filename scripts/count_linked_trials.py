"""
count_linked_trials.py - feasibility check for the corpus (run once, ~5-10 min).

Question it answers:
  How many glaucoma / ocular-hypertension drug trials have
    (1) results posted on ClinicalTrials.gov,
    (2) a linked publication (PubMed ID in the registry record),
    (3) that publication in the PMC *Open Access* subset (legally reusable full text),
    (4) an intervention that is one of our target drugs?

Side effect (on purpose): every registry record is saved as raw JSON in
data/raw/ctgov/. That is the first slice of the real corpus, with provenance.

Run:   pip install requests
       python scripts/count_linked_trials.py
Output: data/feasibility/trials.csv, data/feasibility/summary.json, summary in terminal
"""
import csv
import json
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

# --- Endpoints -------------------------------------------------------------
CTGOV = "https://clinicaltrials.gov/api/v2/studies"                  # registry API v2
IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"       # PMID -> PMCID
# The old OA Web Service (oa.fcgi) was retired in August 2026. E-utilities EFetch is
# an NCBI-approved route for automated PMC retrieval: it returns the JATS XML, which
# carries the article's licence and (only for reusable articles) the full-text <body>.
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OPENFDA = "https://api.fda.gov/drug/label.json"                      # drug labels

EMAIL = "Frederick.Boafo@stud.srh-university.de"   # NCBI asks callers to identify themselves
TOOL = "parallax-feasibility"
NCBI_DELAY = 0.34                  # NCBI limit without API key: 3 requests/second

XLINK = "{http://www.w3.org/1999/xlink}href"
ALI = "{http://www.niso.org/schemas/ali/1.0/}license_ref"

RAW_CTGOV = Path("data/raw/ctgov")
RAW_PMC = Path("data/raw/pmc")
OUT = Path("data/feasibility")

# Generic name -> brand names that appear in intervention fields.
# Note: "latanoprost" is a substring of "latanoprostene bunod"; acceptable for a count.
DRUGS = {
    "latanoprost": ["xalatan", "xelpros"],
    "latanoprostene bunod": ["vyzulta"],
    "travoprost": ["travatan"],
    "bimatoprost": ["lumigan"],
    "tafluprost": ["zioptan", "saflutan"],
    "timolol": ["timoptic", "istalol"],
    "brimonidine": ["alphagan"],
    "dorzolamide": ["trusopt", "cosopt"],
    "brinzolamide": ["azopt", "simbrinza"],
    "netarsudil": ["rhopressa", "rocklatan"],
    "omidenepag": ["omlonti"],
}


# --- 1. Registry: all interventional glaucoma/OHT trials WITH posted results ---
def fetch_trials():
    params = {
        "query.cond": 'glaucoma OR "ocular hypertension"',
        "aggFilters": "results:with,studyType:int",   # results posted + interventional
        "pageSize": 200,
        "countTotal": "true",
        "format": "json",
    }
    studies, page = [], 0
    while True:
        r = requests.get(CTGOV, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        if page == 0:
            print(f"[ctgov] totalCount reported by API: {data.get('totalCount')}")
        studies.extend(data.get("studies", []))
        token = data.get("nextPageToken")
        page += 1
        if not token:
            break
        params["pageToken"] = token
    print(f"[ctgov] fetched {len(studies)} studies in {page} page(s)")
    return studies


def summarise(study):
    p = study["protocolSection"]
    ident = p["identificationModule"]
    interventions = [i.get("name", "") for i in
                     p.get("armsInterventionsModule", {}).get("interventions", [])]
    refs = p.get("referencesModule", {}).get("references", [])
    # RESULT  = sponsor says "this paper reports the results"
    # DERIVED = PubMed auto-linked the paper because it mentions the NCT ID
    result_pmids = [str(r["pmid"]) for r in refs if r.get("pmid") and r.get("type") == "RESULT"]
    derived_pmids = [str(r["pmid"]) for r in refs if r.get("pmid") and r.get("type") == "DERIVED"]

    text = " ".join(interventions).lower()
    drugs = sorted(g for g, brands in DRUGS.items()
                   if g in text or any(b in text for b in brands))
    return {
        "nct_id": ident["nctId"],
        "title": ident.get("briefTitle", ""),
        "start_date": p.get("statusModule", {}).get("startDateStruct", {}).get("date", ""),
        "sponsor": p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", ""),
        "interventions": "; ".join(interventions),
        "target_drugs": "; ".join(drugs),
        "result_pmids": result_pmids,
        "derived_pmids": derived_pmids,
    }


# --- 2. PubMed ID -> PubMed Central ID (batch of up to 200) ----------------
def pmids_to_pmcids(pmids):
    mapping = {}
    for i in range(0, len(pmids), 200):
        batch = pmids[i:i + 200]
        r = requests.get(IDCONV, params={"ids": ",".join(batch), "format": "json",
                                         "tool": TOOL, "email": EMAIL}, timeout=60)
        r.raise_for_status()
        for rec in r.json().get("records", []):
            if rec.get("pmcid") and rec.get("pmid"):
                mapping[str(rec["pmid"])] = rec["pmcid"]
        time.sleep(NCBI_DELAY)
    return mapping


# --- 3. Being in PMC is NOT the same as being reusable ---------------------
def article_pmcid(article):
    for aid in article.iter("article-id"):
        if aid.get("pub-id-type") in ("pmc", "pmcid") and aid.text:
            t = aid.text.strip()
            return t if t.startswith("PMC") else "PMC" + t
    return None


def licence_of(article):
    """Return (licence_url_or_type, has_full_text_body)."""
    lic = None
    for el in article.iter("license"):
        lic = el.get(XLINK) or el.get("license-type")
        ref = el.find(f".//{ALI}")
        if ref is not None and ref.text:
            lic = ref.text.strip()
        if lic:
            break
    return lic, article.find(".//body") is not None


def fetch_pmc(pmcids, batch_size=20):
    """EFetch JATS XML in batches; save each article raw; return {pmcid: (licence, has_body)}."""
    RAW_PMC.mkdir(parents=True, exist_ok=True)
    info = {}
    for i in range(0, len(pmcids), batch_size):
        batch = [p.replace("PMC", "") for p in pmcids[i:i + batch_size]]
        r = requests.get(EFETCH, params={"db": "pmc", "id": ",".join(batch), "retmode": "xml",
                                         "tool": TOOL, "email": EMAIL}, timeout=120)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for art in root.iter("article"):
            pmcid = article_pmcid(art)
            if not pmcid:
                continue
            info[pmcid] = licence_of(art)
            (RAW_PMC / f"{pmcid}.xml").write_bytes(ET.tostring(art, encoding="utf-8"))
        time.sleep(NCBI_DELAY)
    missing = set(pmcids) - set(info)
    if missing:
        print(f"[pmc] WARNING: {len(missing)} PMCIDs not returned by EFetch, e.g. {sorted(missing)[:3]}")
    return info


def is_reusable(lic, has_body):
    # Reusable = full text actually delivered AND an explicit open licence.
    return has_body and bool(lic) and ("creativecommons" in lic.lower() or lic == "open-access")


# --- 4. openFDA: does a label exist for each drug? -------------------------
def label_counts():
    counts = {}
    for generic in DRUGS:
        r = requests.get(OPENFDA, params={"search": f'openfda.generic_name:"{generic}"',
                                          "limit": 1}, timeout=60)
        # openFDA answers 404 when nothing matches
        counts[generic] = r.json()["meta"]["results"]["total"] if r.status_code == 200 else 0
        time.sleep(0.25)
    return counts


def main():
    RAW_CTGOV.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    studies = fetch_trials()
    rows = []
    for s in studies:
        row = summarise(s)
        (RAW_CTGOV / f"{row['nct_id']}.json").write_text(json.dumps(s, indent=1))
        rows.append(row)

    all_pmids = sorted({p for r in rows for p in r["result_pmids"] + r["derived_pmids"]})
    print(f"[pubmed] {len(all_pmids)} linked PMIDs; converting to PMCIDs ...")
    pmc = pmids_to_pmcids(all_pmids)
    print(f"[pmc] {len(pmc)} PMIDs have a PMCID; fetching JATS XML to check licences ...")
    info = fetch_pmc(sorted(set(pmc.values())))

    for r in rows:
        linked = r["result_pmids"] + r["derived_pmids"]
        pmcids = sorted({pmc[p] for p in linked if p in pmc})
        oa = [f"{c}({info[c][0]})" for c in pmcids if c in info and is_reusable(*info[c])]
        r["pmcids"] = "; ".join(pmcids)
        r["oa_pmcids"] = "; ".join(oa)
        r["usable"] = bool(oa) and bool(r["target_drugs"])

    with open(OUT / "trials.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["nct_id", "title", "start_date", "sponsor", "interventions", "target_drugs",
                "result_pmids", "derived_pmids", "pmcids", "oa_pmcids", "usable"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "result_pmids": "; ".join(r["result_pmids"]),
                        "derived_pmids": "; ".join(r["derived_pmids"])})

    labels = label_counts()
    summary = {
        "trials_with_results": len(rows),
        "with_target_drug": sum(bool(r["target_drugs"]) for r in rows),
        "with_RESULT_pmid": sum(bool(r["result_pmids"]) for r in rows),
        "with_any_pmid": sum(bool(r["result_pmids"] or r["derived_pmids"]) for r in rows),
        "with_pmcid": sum(bool(r["pmcids"]) for r in rows),
        "with_pmcid_and_target_drug": sum(bool(r["pmcids"]) and bool(r["target_drugs"]) for r in rows),
        "pmc_articles_licence_breakdown": {
            "reusable (CC/open-access + full text)": sum(is_reusable(*v) for v in info.values()),
            "full text but no open licence": sum(v[1] and not is_reusable(*v) for v in info.values()),
            "no full text delivered": sum(not v[1] for v in info.values()),
        },
        "with_open_access_paper": sum(bool(r["oa_pmcids"]) for r in rows),
        "USABLE (OA paper + target drug)": sum(r["usable"] for r in rows),
        "openfda_labels_per_drug": labels,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    n = summary["USABLE (OA paper + target drug)"]
    print("\nDecision rule (set before seeing the numbers):")
    print("  >= 40 usable -> proceed as planned")
    print("  20-39        -> proceed; add registry-only trials for registry-vs-label questions")
    print("  < 20         -> stop and rethink scope before building anything")
    print(f"  This run: {n}")


if __name__ == "__main__":
    main()