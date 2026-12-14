"""Tests for the openFDA label parser (synthetic label in the openFDA shape;
the real-file test runs when tests/fixtures/openfda_label.json exists)."""
from pathlib import Path

import pytest

from parallax.parsers.openfda import load_openfda, parse_openfda
from parallax.processing.dedup import DuplicateIndex

FIX = Path(__file__).parent / "fixtures"

# Long, non-repeating text, so a one-sentence revision keeps Jaccard well above
# the 0.8 threshold (~0.95). A repeated sentence would collapse into few shingles
# and put the pair right at the threshold, where LSH only catches it by chance.
TEXT = " ".join(f"Sentence {i} describes dosing step {i} for timolol maleate ophthalmic solution." for i in range(60))


def label(id_, set_id="s1", version="1", extra=""):
    return {
        "id": id_, "set_id": set_id, "version": version, "effective_time": "20230115",
        "openfda": {"brand_name": ["TIMOPTIC"], "generic_name": ["TIMOLOL MALEATE"],
                    "manufacturer_name": ["Maker Inc."], "route": ["OPHTHALMIC"]},
        "indications_and_usage": [TEXT + " " + extra],
        "adverse_reactions": ["6 ADVERSE REACTIONS The most frequently reported adverse experience "
                              "has been burning and stinging upon instillation."],
        "adverse_reactions_table": ["<table><tr><td>Burning</td></tr></table>"],
        "package_label_principal_display_panel": ["PRINCIPAL DISPLAY PANEL NDC 0000-0000-00"],
    }


def test_identity_and_meta():
    d = parse_openfda(label("abc"))
    assert d.doc_id == "openfda:abc" and d.source_type == "openfda"
    assert d.date == "2023-01-15"
    assert d.meta["set_id"] == "s1" and d.meta["generic_names"] == ["TIMOLOL MALEATE"]
    assert d.title == "TIMOPTIC - TIMOLOL MALEATE - Maker Inc."


def test_sections_one_per_key_tables_and_packaging_skipped():
    d = parse_openfda(label("abc"))
    paths = [s.path for s in d.sections]
    assert paths == ["openfda", "indications_and_usage", "adverse_reactions"]
    assert all("<table>" not in s.text and "NDC" not in s.text for s in d.sections)


def test_versions_are_near_duplicates_not_exact():
    """Two versions of one label: same set_id, slightly different text."""
    idx = DuplicateIndex(threshold=0.8)
    idx.add(parse_openfda(label("v1", version="1")))
    r = idx.add(parse_openfda(label("v2", version="2", extra="Revised 2024.")))
    assert r.exact_of is None and r.near and r.near[0][0] == "openfda:v1"
    assert r.near[0][1] > 0.9


def test_missing_id_fails():
    with pytest.raises(ValueError):
        parse_openfda({"openfda": {}})


@pytest.mark.skipif(not (FIX / "openfda_label.json").exists(), reason="no real label fixture yet")
def test_real_label():
    d = load_openfda(FIX / "openfda_label.json")
    assert d.doc_id.startswith("openfda:") and len(d.sections) > 3
    assert all(s.kind in ("title", "label_field") for s in d.sections)