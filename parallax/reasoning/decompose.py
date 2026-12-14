"""D: multi-step retrieval (D3 rule-based decomposition, D4 evidence-removal test).

A question about a trial is answered from several documents (registry record,
results paper, other papers about the trial). One top-k search does not give E
that evidence: for the HN-10 query, adaptive top-10 returned 7-10 paper chunks
and 0-1 registry chunks (failure log F-21). So D plans explicit steps:

1. **Anchor**: which trial(s) the question is about.
   NCT id in the query -> that trial. PMC id -> the paper's subject trials (A's
   Trial Registration + link review, D21). Neither -> a search; the top hit's
   trial(s) (this is the "intermediate evidence" of the brief).
2. **Hop**: the trial's documents via A's links: its registry record and every
   paper whose subject trials include it.
3. **Retrieve per source**: one search per question; hits grouped by document,
   up to ``per_doc`` chunks each. A linked document with no hit in the search
   falls back to all its chunks (recorded in the step, never silent).
4. **Combine**: the union goes to E (``examine``).

``evidence_removal`` (D4) reruns the plan with each document left out and
reports whether the answer changes, to show the answer depends on combined
evidence rather than a single passage.

Uses only what Store already exposes: ``docs``, ``chunks``, ``search(query,
mode, k)`` -> {"query_type", "results": [{"doc_id", "chunk", ...}]}, and
``query_typer``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

NCT = re.compile(r"\bNCT\d{8}\b", re.I)
PMC = re.compile(r"\bPMC\d+\b", re.I)


@dataclass
class Step:
    name: str
    detail: str
    doc_ids: tuple = ()


# Questions answered by a fixed registry field: (question pattern, section path/name pattern).
# The section is added to the evidence directly (a lookup, recorded as a step), because
# a search for "primary outcome" also matches "primary open-angle glaucoma" (smoke 23:25).
FIELD_ROUTES = (
    (re.compile(r"primary outcome", re.I), re.compile(r"primaryOutcomes|primary outcome", re.I)),
    (re.compile(r"secondary outcome", re.I), re.compile(r"secondaryOutcomes|secondary outcome", re.I)),
    (re.compile(r"\bstart|\bbegan\b|\bcomplet", re.I), re.compile(r"statusModule|status and dates", re.I)),
    (re.compile(r"enrol|how many (?:patients|participants|subjects)|took part|sample size", re.I),
     re.compile(r"designModule|\bdesign\b|enrollment", re.I)),
    (re.compile(r"mask|blind", re.I), re.compile(r"designModule|\bdesign\b|masking", re.I)),
    (re.compile(r"(?:drugs?|treatments?|interventions?|arms?) (?:were |was )?(?:compared|tested|used)", re.I),
     re.compile(r"armsInterventionsModule|arms|interventions", re.I)),
)


@dataclass
class Plan:
    query: str
    query_type: str
    anchors: tuple = ()                       # NCT ids
    doc_ids: tuple = ()                       # documents the evidence comes from
    chunks: list = field(default_factory=list)  # (doc_id, Chunk) for E
    steps: list = field(default_factory=list)
    fields: set = field(default_factory=set)     # (doc_id, section_idx) added by a field route

    def summary(self) -> str:
        lines = [f"query type: {self.query_type} · anchors: {', '.join(self.anchors) or 'none'}"]
        lines += [f"  {i}. {s.name}: {s.detail}" for i, s in enumerate(self.steps, 1)]
        return "\n".join(lines)


# --------------------------------------------------------------------------- store access
def _docs(store) -> dict:
    docs = store.docs
    return docs if isinstance(docs, dict) else {d.doc_id: d for d in docs}


def _chunks_of(store, doc_id: str) -> list:
    chunks = store.chunks
    chunks = chunks.values() if isinstance(chunks, dict) else chunks
    return [c for c in chunks if c.doc_id == doc_id]


def _source(doc_id: str) -> str:
    return "registry" if doc_id.startswith("ctgov:") else "paper" if doc_id.startswith("pmc:") else "label"


def _query_type(store, query: str) -> str:
    try:
        return str(store.query_typer(query))
    except Exception:                                  # noqa: BLE001 - typer is optional
        return "unknown"


# --------------------------------------------------------------------------- steps
def find_anchors(store, query: str, exclude: frozenset = frozenset(), mode: str = "adaptive"):
    """Step 1. Returns (anchors, step)."""
    docs = _docs(store)
    ncts = tuple(sorted({m.upper() for m in NCT.findall(query)}))
    if ncts:
        return ncts, Step("anchor", f"trial id in the query: {', '.join(ncts)}")
    pmcs = [f"pmc:{m.upper()}" for m in PMC.findall(query)]
    pmcs += [did for did in docs if ":upload-" in did and did.split(":", 1)[1].lower() in query.lower()]
    for pid in pmcs:
        if pid in docs and pid not in exclude:
            subj = tuple(sorted(getattr(docs[pid], "subject_nct_ids", ()) or ()))
            if subj:
                return subj, Step("anchor", f"{pid} -> its subject trial(s) {', '.join(subj)} "
                                            f"(Trial Registration + link review, D21)", (pid,))
            return (), Step("anchor", f"{pid} has no subject trial: cannot hop", (pid,))
    if pmcs:
        return (), Step("anchor", f"{', '.join(pmcs)} not available (excluded or not in corpus)")
    res = store.search(query, mode, 10)
    for hit in res["results"]:
        if hit["doc_id"] in exclude:
            continue
        doc = docs.get(hit["doc_id"])
        trial = re.findall(r"NCT\d{8}", hit["doc_id"]) or list(getattr(doc, "subject_nct_ids", ()) or ())
        if trial:
            return tuple(sorted(set(trial))), Step(
                "anchor", f"no id in the query; search ({mode}) top hit {hit['doc_id']} -> "
                          f"{', '.join(sorted(set(trial)))}", (hit["doc_id"],))
    return (), Step("anchor", "no id in the query and no trial in the top 10 hits")


def linked_docs(store, anchors: tuple, exclude: frozenset = frozenset()):
    """Step 2. Registry record + papers whose subject trials include an anchor."""
    docs = _docs(store)
    found = []
    for nct in anchors:
        reg = f"ctgov:{nct}"
        if reg in docs and reg not in exclude:
            found.append(reg)
        for did, d in docs.items():
            if not did.startswith("ctgov:") and did not in exclude \
                    and nct in (getattr(d, "subject_nct_ids", ()) or ()):      # papers and uploads
                found.append(did)
    found = tuple(dict.fromkeys(found))
    roles = []
    for did in found:
        role = getattr(docs[did], "paper_role", None) if did.startswith("pmc:") else None
        roles.append(f"{did}" + (f" ({role})" if role else ""))
    return found, Step("hop", f"linked documents: {', '.join(roles) or 'none'}"
                              + (f"; excluded: {', '.join(sorted(exclude))}" if exclude else ""), found)


def retrieve_per_source(store, query: str, doc_ids: tuple, per_doc: int = 30, depth: int = 300,
                        mode: str = "adaptive"):
    """Step 3. One search, hits grouped by linked document; fallback = all chunks of a doc."""
    if not doc_ids:
        return [], Step("retrieve", "nothing to retrieve from")
    res = store.search(query, mode, depth)
    by_doc = {d: [] for d in doc_ids}
    for hit in res["results"]:
        if hit["doc_id"] in by_doc and len(by_doc[hit["doc_id"]]) < per_doc:
            by_doc[hit["doc_id"]].append(hit["chunk"])
    chunks, parts = [], []
    for did, got in by_doc.items():
        if got:
            parts.append(f"{did}: {len(got)} chunks from search")
        else:
            got = _chunks_of(store, did)
            parts.append(f"{did}: 0 in search -> all {len(got)} chunks (fallback)")
        chunks += [(did, c) for c in got]
    return chunks, Step("retrieve", f"{mode} search depth {depth}, ≤ {per_doc} per document: "
                                    + "; ".join(parts), doc_ids)


def decompose(store, query: str, exclude: frozenset = frozenset(), per_doc: int = 30) -> Plan:
    """Steps 1-3. ``exclude`` removes documents (used by the D4 removal test)."""
    plan = Plan(query, _query_type(store, query))
    anchors, s1 = find_anchors(store, query, exclude)
    plan.steps.append(s1)
    plan.anchors = anchors
    doc_ids, s2 = linked_docs(store, anchors, exclude)
    plan.steps.append(s2)
    plan.doc_ids = doc_ids
    # The trial id goes into the sub-query so BM25 and the entity retriever find
    # the registry record even when the question named the paper (multi_hop).
    sub = query if not anchors or all(a in query.upper() for a in anchors) else f"{query} {' '.join(anchors)}"
    chunks, s3 = retrieve_per_source(store, sub, doc_ids, per_doc)
    plan.steps.append(s3)
    plan.chunks = chunks
    add_field_sections(store, plan)
    return plan


def add_field_sections(store, plan: Plan) -> None:
    """Step 3b: registry sections that answer the question type directly."""
    sec_rx = [srx for qrx, srx in FIELD_ROUTES if qrx.search(plan.query)]
    if not sec_rx:
        return
    docs = _docs(store)
    have = {(d, c.section_idx, c.start) for d, c in plan.chunks}
    added = []
    for did in plan.doc_ids:
        if not did.startswith("ctgov:"):
            continue
        for c in _chunks_of(store, did):
            sec = docs[did].sections[c.section_idx]
            label = f"{getattr(sec, 'path', '') or ''} {sec.name}"
            if any(rx.search(label) for rx in sec_rx):
                plan.fields.add((did, c.section_idx))
                if (did, c.section_idx, c.start) not in have:
                    plan.chunks.append((did, c))
                    have.add((did, c.section_idx, c.start))
                    added.append(sec.name)
    names = sorted(set(added)) or ["already retrieved"]
    plan.steps.append(Step("field", f"registry field lookup for this question type: {', '.join(names)}"))


# --------------------------------------------------------------------------- combine with E
def statements_of(store, plan: Plan) -> list:
    from parallax.reasoning.evidence import statements_from_chunk
    docs = _docs(store)
    out = []
    for did, chunk in plan.chunks:
        out += statements_from_chunk(docs[did], chunk)
    return out


def investigate(store, query: str, nli=None, exclude: frozenset = frozenset(), per_doc: int = 30):
    """D then E: returns (plan, EvidenceReport)."""
    from parallax.reasoning.evidence import examine
    plan = decompose(store, query, exclude, per_doc)
    missing = [] if plan.doc_ids else ["No document linked to the question's trial was found."]
    report = examine(statements_of(store, plan), query, nli=nli, missing=missing)
    plan.steps.append(Step("combine", f"{len(plan.chunks)} chunks from {len(plan.doc_ids)} documents -> E"))
    return plan, report


def report_signature(report) -> tuple:
    """What the answer consists of, for the removal test: the labelled pairs and what is missing."""
    pairs = sorted((p.verdict.full_label, p.a.doc_id, p.a.text, p.b.doc_id, p.b.text) for p in report.all_pairs())
    return tuple(pairs), tuple(report.missing)


def evidence_removal(store, query: str, answer: Callable | None = None, nli=None) -> list[dict]:
    """D4: rerun with each document of the full plan left out; does the answer change?

    ``answer(store, query, exclude) -> hashable``; default = E's report signature.
    Returns one row per document plus the full run, for the report and the slides.
    """
    if answer is None:
        answer = lambda st, q, ex: report_signature(investigate(st, q, nli=nli, exclude=ex)[1])
    full_plan = decompose(store, query)
    full = answer(store, query, frozenset())
    rows = [{"removed": "(none)", "changed": False, "answer": full}]
    for did in full_plan.doc_ids:
        a = answer(store, query, frozenset({did}))
        rows.append({"removed": did, "changed": a != full, "answer": a})
    return rows