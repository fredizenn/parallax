"""Tests for entity extraction and relations, on the real registry record, paper and link review."""
from pathlib import Path

import pytest

from parallax.parsers.ctgov import load_ctgov
from parallax.parsers.jats import load_jats
from parallax.processing.entities import Gazetteer, build_gazetteer, extract_entities, extract_section
from parallax.processing.relations import apply_link_review, build_graph, load_link_review, papers_for_trial

FIX = Path(__file__).parent / "fixtures"
SEEDS = ["latanoprost", "latanoprostene bunod", "travoprost", "bimatoprost", "tafluprost", "timolol",
         "brimonidine", "dorzolamide", "brinzolamide", "netarsudil", "omidenepag"]


@pytest.fixture(scope="module")
def reg():
    return load_ctgov(FIX / "NCT01175902.json")


@pytest.fixture(scope="module")
def gaz(reg):
    return build_gazetteer(SEEDS, [reg])


@pytest.fixture(scope="module")
def paper(gaz):
    return extract_entities(load_jats(FIX / "PMC4710520.xml"), gaz)


def ents(text, gaz=None, label=None):
    pat = gaz.pattern() if gaz else None
    return [(e.text, e.norm) for e in extract_section(text, 0, pat, gaz) if label is None or e.label == label]


# ---------- gazetteer ----------

def test_brand_maps_to_full_combination(gaz):
    """Registry otherNames: Cosopt is dorzolamide/timolol, not just dorzolamide."""
    assert gaz.norm["cosopt"] == "dorzolamide/timolol"
    assert gaz.norm["xalatan"] == "latanoprost"


def test_short_and_non_drug_names_excluded():
    g = Gazetteer()
    g.add("PQ", "travoprost", "test")
    assert "pq" not in g.norm


# ---------- entities ----------

def test_entity_spans_are_exact(paper):
    for e in paper.entities:
        assert paper.sections[e.section_idx].text[e.start:e.end] == e.text   # also enforced by validate()


def test_combination_matched_longest_first(gaz):
    assert ents("Cosopt and dorzolamide/timolol twice daily", gaz, "DRUG") == [
        ("Cosopt", "dorzolamide/timolol"), ("dorzolamide/timolol", "dorzolamide/timolol")]


def test_only_real_concentrations(paper):
    concs = {e.text for e in paper.entities if e.label == "CONCENTRATION"}
    assert concs == {"0.005%", "0.5%", "2%"}       # drug strengths, not "13.1%" or "80% power"


def test_timepoints_normalised():
    got = dict(ents("IOP at 8am, 16pm and 8:00 PM. at week 4, 12 weeks, a 4-week washout", label="TIMEPOINT"))
    assert got == {"8am": "08:00", "16pm": "16:00", "8:00 PM": "20:00",
                   "week 4": "P4W", "12 weeks": "P12W", "4-week": "P4W"}


def test_ages_are_not_timepoints():
    assert ents("age ranging from 45 to 75 years; Minimum age: 45 Years", label="TIMEPOINT") == []


def test_nct_ids(paper):
    assert {e.text for e in paper.entities if e.label == "NCT_ID"} == {"NCT01175902"}


# ---------- link review and graph ----------

@pytest.fixture(scope="module")
def rows():
    return load_link_review(FIX / "link_review_labelled.csv")


def test_link_review_structure(rows):
    """Counts change as labels are revised (logged in the note column), so test
    structure and the labels that are settled, not totals."""
    assert len(rows) == 40
    assert len({(r.nct_id, r.pmcid) for r in rows}) == 40           # no duplicate pairs
    verdict = {(r.nct_id, r.pmcid): r.verdict for r in rows}
    assert verdict[("NCT01915940", "PMC8794062")] == "unrelated"   # HN-04: review only mentions the ID
    assert verdict[("NCT03519386", "PMC8794062")] == "unrelated"
    assert verdict[("NCT01175902", "PMC4710520")] == "results"     # HN-02 main report


def test_apply_link_review_sets_subject_and_role(rows, gaz):
    p = load_jats(FIX / "PMC4710520.xml")
    report = apply_link_review([p], rows)
    assert p.subject_nct_ids == ["NCT01175902"] and p.paper_role == "main"
    assert report == {"checked": 1, "agree": 1, "disagree": []}


def test_graph_multi_hop(reg, rows, gaz):
    g = build_graph([reg], rows, gaz)
    assert papers_for_trial(g, "NCT01175902") == ["pmc:PMC4710520"]
    assert {e.head for e in g.into("NCT01175902", "tested_in")} == {"dorzolamide/timolol", "latanoprost"}
    assert any(e.head == "cosopt" and e.tail == "dorzolamide/timolol" for e in g.out("cosopt", "same_as"))


def test_unknown_verdict_rejected(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("nct_id,pmcid,verdict,note\nNCT00000001,PMC1,maybe,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_link_review(f)