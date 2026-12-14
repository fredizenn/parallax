"""D: decomposition steps on a small fake Store with the real Store's interface.

Chunk texts are the real registry/paper spans used in test_evidence.py (HN-10).
"""
from types import SimpleNamespace

from parallax.reasoning.decompose import (
    decompose, evidence_removal, find_anchors, investigate, linked_docs, retrieve_per_source,
)

REG_TEXT = ("Blood Pressure (BP), Period 1 | Time frame: 4 weeks | diastolic BP at 8am: "
            "Latanoprost, Period 1 (n=22): 74.77 (11.45); Dorzolamide/Timolol, Period 1 (n=22): 77.36 (8.59)")
PAP_TEXT = ("Table 3: Systolic BP and diastolic BP diurnal profiles of two groups. | "
            "After 4 weeks with first medication 8am: Latanoprost → Dorzolamide/Timolol: "
            "127.82 ± 16.25 / 79.77 ± 10.59")
OTHER_TEXT = "ClinicalTrials.gov NCT02674854"


def _ents(text, section_idx=0):
    out = []
    for name, norm in (("Latanoprost", "latanoprost"), ("Dorzolamide/Timolol", "dorzolamide/timolol")):
        start = 0
        while (i := text.find(name, start)) >= 0:
            out.append(SimpleNamespace(label="DRUG", text=name, norm=norm, section_idx=section_idx,
                                       start=i, end=i + len(name)))
            start = i + len(name)
    return tuple(out)


def _doc(doc_id, name, text, subject=()):
    sec = SimpleNamespace(name=name, path=name, text=text)
    return SimpleNamespace(doc_id=doc_id, sections=(sec,), entities=_ents(text), subject_nct_ids=subject,
                           paper_role="main" if doc_id.startswith("pmc:") else None)


def _chunk(doc):
    t = doc.sections[0].text
    return SimpleNamespace(doc_id=doc.doc_id, section_idx=0, start=0, end=len(t), text=t, prefix="")


class FakeStore:
    """Same interface as Store: docs, chunks, search(query, mode, k), query_typer."""

    def __init__(self, ranking):
        self.docs = {
            "ctgov:NCT01175902": _doc("ctgov:NCT01175902", "Blood Pressure (BP), Period 1", REG_TEXT),
            "pmc:PMC4710520": _doc("pmc:PMC4710520", "Table 3", PAP_TEXT, ("NCT01175902",)),
            "pmc:PMC9999999": _doc("pmc:PMC9999999", "Trial Registration", OTHER_TEXT, ("NCT02674854",)),
        }
        self.chunks = [_chunk(d) for d in self.docs.values()]
        self.ranking = ranking          # doc ids in the order the search returns them
        self.searches = []

    def query_typer(self, q):
        return "temporal"

    def search(self, query, mode, k):
        self.searches.append(query)
        by_id = {c.doc_id: c for c in self.chunks}
        return {"query_type": "temporal",
                "results": [{"doc_id": d, "chunk": by_id[d], "chunk_id": i, "score": 1.0}
                            for i, d in enumerate(self.ranking[:k])]}


Q = "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?"


def test_anchor_from_nct_in_query():
    anchors, step = find_anchors(FakeStore([]), Q)
    assert anchors == ("NCT01175902",) and "trial id in the query" in step.detail


def test_anchor_from_pmc_hops_to_subject_trial():
    anchors, step = find_anchors(FakeStore([]), "What was the primary outcome of the trial reported in PMC4710520?")
    assert anchors == ("NCT01175902",) and "pmc:PMC4710520" in step.detail


def test_anchor_from_search_when_no_id():
    store = FakeStore(["pmc:PMC4710520", "ctgov:NCT01175902"])
    anchors, step = find_anchors(store, "Does Cosopt lower blood pressure in normal-tension glaucoma?")
    assert anchors == ("NCT01175902",) and "top hit pmc:PMC4710520" in step.detail


def test_hop_finds_registry_and_linked_paper_only():
    docs, _ = linked_docs(FakeStore([]), ("NCT01175902",))
    assert docs == ("ctgov:NCT01175902", "pmc:PMC4710520")


def test_retrieve_groups_by_document_and_falls_back():
    store = FakeStore(["pmc:PMC4710520", "pmc:PMC9999999"])      # search misses the registry record
    chunks, step = retrieve_per_source(store, Q, ("ctgov:NCT01175902", "pmc:PMC4710520"))
    assert {d for d, _ in chunks} == {"ctgov:NCT01175902", "pmc:PMC4710520"}
    assert "ctgov:NCT01175902: 0 in search -> all 1 chunks (fallback)" in step.detail


def test_multi_hop_subquery_carries_the_trial_id():
    store = FakeStore(["pmc:PMC4710520", "ctgov:NCT01175902"])
    decompose(store, "What was the primary outcome of the trial reported in PMC4710520?")
    assert store.searches[-1].endswith("NCT01175902")


def test_investigate_finds_the_hn10_conflict_across_sources():
    store = FakeStore(["pmc:PMC4710520"])                          # one search alone: paper only
    plan, report = investigate(store, Q)
    assert plan.doc_ids == ("ctgov:NCT01175902", "pmc:PMC4710520")
    assert len(report.conflicting) == 1
    assert [s.name for s in plan.steps] == ["anchor", "hop", "retrieve", "combine"]


def test_evidence_removal_shows_the_answer_needs_both_documents():
    store = FakeStore(["pmc:PMC4710520", "ctgov:NCT01175902"])
    rows = evidence_removal(store, Q)
    assert rows[0]["removed"] == "(none)"
    assert {r["removed"]: r["changed"] for r in rows[1:]} == {"ctgov:NCT01175902": True, "pmc:PMC4710520": True}


def test_removing_the_paper_breaks_a_pmc_question():
    store = FakeStore(["pmc:PMC4710520", "ctgov:NCT01175902"])
    plan = decompose(store, "What was the primary outcome of the trial reported in PMC4710520?",
                     exclude=frozenset({"pmc:PMC4710520"}))
    assert plan.anchors == () and plan.doc_ids == ()