"""Tests for the registry parser, run against a real record (NCT01175902, HN-02)."""
import copy
import json
from pathlib import Path

import pytest

from parallax.parsers.ctgov import load_ctgov, parse_ctgov

FIXTURE = Path(__file__).parent / "fixtures" / "NCT01175902.json"


@pytest.fixture(scope="module")
def raw():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def doc():
    return load_ctgov(FIXTURE)


def section(doc, path):
    matches = [s for s in doc.sections if s.path == path]
    assert len(matches) == 1, f"expected one section at {path}, found {len(matches)}"
    return matches[0]


def test_identity_and_date(doc):
    assert doc.doc_id == "ctgov:NCT01175902"
    assert doc.subject_nct_ids == ["NCT01175902"]
    assert "NCT01175902" in doc.mentioned_nct_ids   # via the Identification section
    assert doc.date == "2011-03"                     # month precision, as the registry stores it
    assert doc.meta["date_kind"] == "study_start"
    assert doc.meta["start_date_type"] is None       # this record gives no ACTUAL/ESTIMATED


def test_every_result_value_is_in_its_section(doc, raw):
    """The mechanical gold check in miniature: every registry number must be
    findable, as the exact string, in the section that cites its JSON path."""
    rs = raw["resultsSection"]
    blocks = [("outcomeMeasuresModule", "outcomeMeasures"), ("baselineCharacteristicsModule", "measures")]
    checked = 0
    for module, key in blocks:
        for i, m in enumerate(rs[module][key]):
            text = section(doc, f"resultsSection.{module}.{key}[{i}]").text
            for cls in m["classes"]:
                for cat in cls["categories"]:
                    for meas in cat["measurements"]:
                        assert meas["value"] in text
                        if "spread" in meas:
                            assert meas["spread"] in text
                        checked += 1
    assert checked > 100


def test_values_keep_original_precision(doc):
    text = section(doc, "resultsSection.outcomeMeasuresModule.outcomeMeasures[0]").text
    assert "Dorzolamide/Timolol, Period 1 (n=22): 13.50 (3.09)" in text  # not 13.5
    assert "IOP at 8am" in text
    assert "IOP at 16pm" in text                                          # source typo kept


def test_analysis_is_included(doc):
    text = section(doc, "resultsSection.outcomeMeasuresModule.outcomeMeasures[0]").text
    assert "Mean Difference (Final Values) 0.9" in text
    assert "p=0.05" in text


def test_recruitment_dates_are_separate_from_study_start(doc):
    """HN-02: study start (2011-03) and recruitment (April 2011) are different definitions."""
    assert "April, 5th, 2011" in section(doc, "resultsSection.participantFlowModule.recruitmentDetails").text
    assert "Study start: 2011-03" in section(doc, "protocolSection.statusModule").text


def test_brand_name_kept_with_generic(doc):
    text = section(doc, "protocolSection.armsInterventionsModule.interventions[0]").text
    assert "dorzolamide/timolol" in text and "Other names: Cosopt" in text
    assert doc.meta["interventions"][0]["other_names"] == ["Cosopt"]


def test_markdown_escape_kept(doc):
    assert "\\>5 dB" in section(doc, "protocolSection.eligibilityModule.eligibilityCriteria").text


def test_no_personal_contact_data(doc):
    everything = " ".join(s.text for s in doc.sections)
    assert "ckpark@catholic.ac.kr" not in everything
    assert "82222586208" not in everything
    assert "137-070" not in everything


def test_reference_link(doc):
    assert {"pmid": "26756747", "type": "DERIVED"} in doc.meta["references"]


def test_enrollment_int_becomes_text(doc):
    assert "Enrollment: 44 (ACTUAL)" in section(doc, "protocolSection.designModule").text


def test_record_without_results(raw):
    no_results = copy.deepcopy(raw)
    del no_results["resultsSection"]
    no_results["hasResults"] = False
    d = parse_ctgov(no_results)
    assert not any(s.path.startswith("resultsSection") for s in d.sections)
    assert d.meta["has_results"] is False


def test_missing_nct_id_fails(raw):
    broken = copy.deepcopy(raw)
    del broken["protocolSection"]["identificationModule"]["nctId"]
    with pytest.raises(ValueError):
        parse_ctgov(broken)


def test_sections_are_unique_by_path(doc):
    paths = [s.path for s in doc.sections]
    assert len(paths) == len(set(paths))