"""Relations between documents and entities, kept as a small edge list.

Edges (head, relation, tail, source):
- trial  --reported_in-->  paper     verdict "results" or "secondary" in the link review
- paper  --mentions----->  trial     NCT ID in the text but the paper is not about it
- drug   --tested_in---->  trial     registry intervention, normalised by the gazetteer
- brand  --same_as------>  generic   gazetteer entry whose surface form differs from its canonical name

The link review (hand-labelled, one row per trial-paper pair) is the authority
for which trial a paper reports. A paper's own "Trial Registration" section is
used as an independent check, not overwritten.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from parallax.processing.entities import Gazetteer, _clean_name
from parallax.schema import Document

VERDICTS = {"results", "secondary", "unrelated"}


@dataclass(frozen=True)
class Edge:
    head: str
    relation: str
    tail: str
    source: str


@dataclass
class Graph:
    edges: list[Edge] = field(default_factory=list)

    def add(self, head: str, relation: str, tail: str, source: str) -> None:
        e = Edge(head, relation, tail, source)
        if e not in self.edges:
            self.edges.append(e)

    def out(self, head: str, relation: str | None = None) -> list[Edge]:
        return [e for e in self.edges if e.head == head and (relation is None or e.relation == relation)]

    def into(self, tail: str, relation: str | None = None) -> list[Edge]:
        return [e for e in self.edges if e.tail == tail and (relation is None or e.relation == relation)]


# ---------- link review ----------

@dataclass(frozen=True)
class LinkRow:
    nct_id: str
    pmcid: str
    verdict: str
    note: str


def load_link_review(path: str | Path) -> list[LinkRow]:
    """Read the hand-labelled link review.

    Only nct_id, pmcid, verdict and note are used. trial_start is ignored on
    purpose: Excel rewrote "2011-03" as "01/03/2011", inventing a day; dates
    come from the registry JSON only.
    """
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")       # utf-8, with or without Excel's BOM
    except UnicodeDecodeError:
        text = raw.decode("cp1252")          # Excel "CSV" on Windows
    rows = []
    for r in csv.DictReader(text.splitlines()):
        if not r.get("nct_id"):
            continue
        verdict = (r.get("verdict") or "").strip().lower()
        if verdict not in VERDICTS:
            raise ValueError(f"{r['nct_id']} / {r.get('pmcid')}: missing or unknown verdict {verdict!r}")
        rows.append(LinkRow(r["nct_id"].strip(), r["pmcid"].strip(), verdict, (r.get("note") or "").strip()))
    return rows


def apply_link_review(papers: list[Document], rows: list[LinkRow]) -> dict:
    """Set subject_nct_ids and paper_role on papers from the link review.

    Returns an agreement report against each paper's own Trial Registration
    section (where present): an independent check of the hand labels.
    """
    by_paper: dict[str, list[LinkRow]] = defaultdict(list)
    for r in rows:
        by_paper[f"pmc:{r.pmcid}"].append(r)

    report = {"checked": 0, "agree": 0, "disagree": []}
    for p in papers:
        reviewed = by_paper.get(p.doc_id, [])
        if not reviewed:
            continue
        declared = set(p.subject_nct_ids)            # from the paper's Trial Registration section
        linked = {r.nct_id for r in reviewed if r.verdict in ("results", "secondary")}
        if declared:
            for r in reviewed:
                report["checked"] += 1
                said_linked = r.verdict in ("results", "secondary")
                if said_linked == (r.nct_id in declared):
                    report["agree"] += 1
                else:
                    report["disagree"].append((r.nct_id, r.pmcid, r.verdict, sorted(declared)))
        p.subject_nct_ids = sorted(declared | linked)
        verdicts = {r.verdict for r in reviewed}
        p.paper_role = "main" if "results" in verdicts else ("secondary" if "secondary" in verdicts else None)
        p.meta["unrelated_trials"] = sorted(r.nct_id for r in reviewed if r.verdict == "unrelated")
        p.validate()
    return report


# ---------- graph ----------

def build_graph(docs: list[Document], rows: list[LinkRow], gaz: Gazetteer) -> Graph:
    g = Graph()
    for r in rows:
        if r.verdict in ("results", "secondary"):
            g.add(r.nct_id, "reported_in", f"pmc:{r.pmcid}", f"link_review:{r.verdict}")

    for d in docs:
        for nct in set(d.mentioned_nct_ids) - set(d.subject_nct_ids):
            g.add(d.doc_id, "mentions", nct, "text")
        if d.source_type == "ctgov":
            trial = d.subject_nct_ids[0]
            for iv in d.meta.get("interventions", []):
                for name in [iv.get("name", "")] + iv.get("other_names", []):
                    canonical = gaz.norm.get(_clean_name(name))
                    if canonical:
                        g.add(canonical, "tested_in", trial, f"registry:{d.doc_id}")

    for surface, canonical in gaz.norm.items():
        if surface != canonical:
            g.add(surface, "same_as", canonical, gaz.source.get(surface, "gazetteer"))
    return g


def papers_for_trial(g: Graph, nct_id: str, roles=("results", "secondary")) -> list[str]:
    """Multi-hop step used by D: which papers report this trial?"""
    return [e.tail for e in g.out(nct_id, "reported_in") if e.source.split(":")[-1] in roles]