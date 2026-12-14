"""Download ophthalmic drug labels from openFDA for the target drugs (run once, ~1 min).

Saves each label as raw JSON in data/raw/openfda/<id>.json (one file per label
version; `id` is unique per version, `set_id` is shared across versions).
Combination labels (e.g. dorzolamide + timolol) match several drugs and are
saved once.

Run:  python -m scripts.fetch_openfda
"""
import json
import time
from pathlib import Path

import requests

OPENFDA = "https://api.fda.gov/drug/label.json"
OUT = Path("data/raw/openfda")
PAGE = 100

# Generic names only (from scripts/count_linked_trials.py). Brand names are NOT
# taken from that script's dict: it maps Cosopt -> dorzolamide and Rocklatan ->
# netarsudil, which drops the second drug of each combination. Brands come from
# the labels' own openfda.brand_name / generic_name fields instead.
GENERICS = ["latanoprost", "latanoprostene bunod", "travoprost", "bimatoprost", "tafluprost",
            "timolol", "brimonidine", "dorzolamide", "brinzolamide", "netarsudil", "omidenepag"]


def fetch(generic: str) -> list[dict]:
    search = f'openfda.generic_name:"{generic}" AND openfda.route:"OPHTHALMIC"'
    labels, skip = [], 0
    while True:
        r = requests.get(OPENFDA, params={"search": search, "limit": PAGE, "skip": skip}, timeout=60)
        if r.status_code == 404:          # openFDA answers 404 when nothing matches
            break
        r.raise_for_status()
        batch = r.json().get("results", [])
        labels.extend(batch)
        if len(batch) < PAGE:
            break
        skip += PAGE
        time.sleep(0.25)                  # stay well under the public rate limit
    return labels


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    for generic in GENERICS:
        labels = fetch(generic)
        new = 0
        for label in labels:
            if label["id"] in seen:
                continue
            seen.add(label["id"])
            (OUT / f"{label['id']}.json").write_text(json.dumps(label, indent=1), encoding="utf-8")
            new += 1
        print(f"{generic:22} {len(labels):4} labels ({new} new)")
        time.sleep(0.25)
    print(f"total unique labels saved: {len(seen)} -> {OUT}")


if __name__ == "__main__":
    main()