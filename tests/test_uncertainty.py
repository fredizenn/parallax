"""D5 levels on verified HN cases (same spans as test_evidence.py)."""
from parallax.reasoning.evidence import Statement, compare
from parallax.reasoning.uncertainty import assess, source_kind

TRIAL = frozenset({"NCT01175902"})
LAT = frozenset({"latanoprost"})


def S(text, doc, context, where="", **kw):
    return Statement(text, doc_id=doc, context=context, where=where, trials=TRIAL, **kw)


def test_rule_with_everything_stated_is_low():
    reg = S("74.77 (11.45)", "ctgov:NCT01175902", "Diastolic BP, 8am; Latanoprost, Period 1",
            where="resultsSection.outcomeMeasuresModule.outcomeMeasures[2]", drugs=LAT)
    pap = S("79.77 ± 10.59", "pmc:PMC4710520", "Diastolic BP, 8am; after 4 weeks with first medication",
            where="Table 3", drugs=LAT)
    u = assess(compare(reg, pap))
    assert u.level == "low" and any("structured" in r for r in u.reasons)   # source rule reported only


def test_drug_stated_on_one_side_only_is_medium():
    reg = S("74.77 (11.45)", "ctgov:NCT01175902", "Diastolic BP, 8am; Period 1", drugs=LAT)
    pap = S("79.77 ± 10.59", "pmc:PMC4710520", "Diastolic BP, 8am; first medication")
    u = assess(compare(reg, pap))
    assert u.level == "medium" and any("drug" in r for r in u.reasons)


def test_inference_is_high():
    reg = S("0.9", "ctgov:NCT01175902", "Intraocular Pressure (IOP), Period 1; Mean Difference (Final Values)")
    pap = S("−0.19 ± 0.18 mmHg", "pmc:PMC4710520", "IOP difference, mean ± SE")
    p = compare(reg, pap)
    assert p.verdict.label == "INFERENCE" and assess(p).level == "high"


def test_source_kind():
    assert source_kind("protocolSection.designModule.designInfo.maskingInfo.masking", "ctgov:X") == "structured"
    assert source_kind("protocolSection.descriptionModule.detailedDescription", "ctgov:X") == "free text"
    assert source_kind("Table 3", "pmc:PMC4710520") == "free text"