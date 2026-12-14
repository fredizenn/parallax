"""Tests for E (parallax/reasoning/evidence.py).

Values are the verified spans in hard_negative_candidates.md (NCT01175902 registry
JSON vs PMC4710520 paper XML, checked 13 Dec). Two layers are tested separately:

* decide() on hand-recorded Attributes = how a gold label is recomputed (§8).
* attributes_of()/compare() on raw text = what the system extracts itself.
"""
from decimal import Decimal
from types import SimpleNamespace

from parallax.reasoning.evidence import (
    AGREE, APPARENT, CONFLICTING, INFERENCE, NO_COMPARISON,
    Attributes, EvidenceReport, Statement, Value,
    attributes_of, compare, cross_check, decide, examine, extract_values, find_missing, focus,
    statements_from_chunk, values_equal,
)

TRIAL = frozenset({"NCT01175902"})
DTFC = frozenset({"dorzolamide/timolol"})
LAT = frozenset({"latanoprost"})


def att(values_text, drugs=DTFC, period=(), clock=(), measure=(), population=(), trials=TRIAL):
    """Gold-style attributes: what an annotator records for one span."""
    return Attributes(trials=trials, drugs=drugs, period=frozenset(period), clock=frozenset(clock),
                      measure=frozenset(measure), population=frozenset(population),
                      values=extract_values(values_text))


def num(raw):
    return Value("num", raw, number=Decimal(raw), decimals=len(raw.split(".")[1]) if "." in raw else 0)


# ---------------------------------------------------------------- rule 6
def test_rounding_to_less_precise():
    assert values_equal(num("17.9"), num("17.90"))          # HN-13 negative control
    assert not values_equal(num("120.50"), num("120.55"))   # HN-13
    assert not values_equal(num("16.15"), num("16.25"))     # HN-13 latanoprost SD
    assert not values_equal(num("2.52"), num("2.51"))       # HN-12 residual


def test_dates_compared_at_less_precise():
    (start,) = extract_values("2011-03")                    # registry month precision (HN-02)
    (rec, _) = extract_values("From April, 5th, 2011 to October, 16th, 2014")
    assert start.date == (2011, 3) and rec.date == (2011, 4, 5)
    assert not values_equal(start, rec)
    (same_month,) = extract_values("March 2011")
    assert values_equal(start, same_month)


# ---------------------------------------------------------------- extraction of values
def test_values_skip_clock_times_ci_and_concentrations():
    assert [v.raw for v in extract_values("8am: 79.77 ± 10.59")] == ["79.77", "10.59"]
    vals = extract_values("−0.19 ± 0.18 mmHg (mean ± SE, upper bound of one-sided 95% CI 0.12)")
    assert [v.raw for v in vals] == ["-0.19", "0.18", "0.12"]
    assert extract_values("Masking: NONE") == ()
    assert extract_values("latanoprost 0.005% in NCT01175902, Period 1") == ()


# ---------------------------------------------------------------- decide(): gold path
def test_hn13_equal_after_rounding_is_not_a_disagreement():
    v = decide(att("122.82 ± 17.9", period={"period 1"}, clock={"08:00"}, measure={"systolic"}),
               att("122.82 (17.90)", period={"period 1"}, clock={"08:00"}, measure={"systolic"}))
    assert v.label == AGREE and v.check == 6


def test_hn13_same_precision_different_value_is_conflicting():
    v = decide(att("120.50 ± 17.23", period={"period 1"}, clock={"12:00"}, measure={"systolic"}),
               att("120.55 (17.23)", period={"period 1"}, clock={"12:00"}, measure={"systolic"}))
    assert v.label == CONFLICTING and "120.50 vs 120.55" in v.note


def test_hn10_paper_repeats_baseline_row():
    v = decide(att("79.77 ± 10.59", drugs=LAT, period={"period 1"}, clock={"08:00"}, measure={"diastolic"}),
               att("74.77 (11.45)", drugs=LAT, period={"period 1"}, clock={"08:00"}, measure={"diastolic"}))
    assert v.label == CONFLICTING


def test_hn12_after_mapping_means_agree_but_sd_conflicts():
    v = decide(att("12.36 ± 2.52", period={"period 2"}, clock={"08:00"}),
               att("12.36 (2.51)", period={"period 2"}, clock={"08:00"}))
    assert v.label == CONFLICTING and "2.52 vs 2.51" in v.note and "12.36 vs" not in v.note


def test_hn12_different_drug_is_apparent_entity():
    v = decide(att("12.36 (2.51)", drugs=DTFC, period={"period 2"}, clock={"08:00"}),
               att("13.13 (3.02)", drugs=LAT, period={"period 2"}, clock={"08:00"}))
    assert v.full_label == "APPARENT/ENTITY" and v.check == 1


def test_hn12_wrong_column_mapping_gives_false_conflict():
    """Documents the trap: if the paper's sequence column title is taken as the
    drug, E reports a false conflict. Mapping sequence x period -> treatment
    must happen before E (attributes in, label out)."""
    v = decide(att("12.36 ± 2.52", drugs=LAT, period={"period 2"}, clock={"08:00"}),
               att("13.13 (3.02)", drugs=LAT, period={"period 2"}, clock={"08:00"}))
    assert v.label == CONFLICTING


def test_hn08_22_per_group_vs_44_enrolled_is_scope():
    v = decide(att("44", drugs=frozenset(), population={"all enrolled"}),
               att("22", drugs=frozenset(), population={"per group"}))
    assert v.full_label == "APPARENT/SCOPE" and v.check == 3


def test_hn02_study_start_vs_recruitment_is_scope():
    v = decide(att("2011-03", drugs=frozenset(), measure={"study start"}),
               att("From April, 5th, 2011 to October, 16th, 2014", drugs=frozenset(),
                   measure={"recruitment"}))
    assert v.full_label == "APPARENT/SCOPE" and v.check == 4


def test_hn14_period_stated_on_one_side_only_is_inference():
    v = decide(att("0.9", period={"period 1"}, measure={"final value", "two-sided"}),
               att("−0.19 ± 0.18 mmHg", measure={"SE", "one-sided"}))
    assert v.label == INFERENCE and v.check == 2


def test_hn09_text_only_pair_needs_nli():
    a, b = att("Masking: NONE", drugs=frozenset()), att("single-blinded crossover study", drugs=frozenset())
    assert decide(a, b).label == NO_COMPARISON
    v = decide(a, b, nli_label="contradiction", nli_prob=0.91)
    assert v.label == CONFLICTING and v.basis == "nli" and v.confidence == 0.91


def test_equal_values_with_opposite_words_conflict_via_nli():
    # Synthetic pairing: HN-11 registry wording vs the paper's "below" with the
    # margin written out, so both sides carry 1.5 (equal values, opposite claim).
    a = att("is expected above the maximal acceptable clinically significant difference of 1.5 mmHg",
            drugs=frozenset())
    b = att("was expected to be below the maximal acceptable clinically significant difference of 1.5 mmHg",
            drugs=frozenset())
    assert decide(a, b).label == AGREE
    assert decide(a, b, nli_label="contradiction", nli_prob=0.8).label == CONFLICTING


# ---------------------------------------------------------------- extraction path
REG = dict(doc_id="NCT01175902", trials=TRIAL, drugs=DTFC)
PAP = dict(doc_id="PMC4710520", trials=TRIAL, drugs=DTFC)


def test_attributes_from_registry_context():
    s = Statement("122.82 (17.90)", where="resultsSection.outcomeMeasuresModule.outcomeMeasures[2]",
                  context="Systolic Blood Pressure, 8am; Dorzolamide/Timolol, Period 1", **REG)
    a = attributes_of(s)
    assert a.period == {"period 1"} and a.clock == {"08:00"} and "systolic" in a.measure
    assert [v.raw for v in a.values] == ["122.82", "17.90"]


def test_compare_end_to_end_negative_control():
    reg = Statement("122.82 (17.90)", context="Systolic Blood Pressure, 8am; Dorzolamide/Timolol, Period 1", **REG)
    pap = Statement("122.82 ± 17.9", context="Table 3, systolic, 8am, after 4 weeks with first medication", **PAP)
    assert compare(reg, pap).verdict.label == AGREE


def test_compare_end_to_end_first_medication_is_period_1():
    """HN-13: paper header 'after 4 weeks with first medication' = registry 'Period 1'.
    Without that mapping E would say INFERENCE (period stated on one side only)."""
    reg = Statement("120.55 (17.23)", context="Systolic Blood Pressure, 12pm; Dorzolamide/Timolol, Period 1", **REG)
    pap = Statement("120.50 ± 17.23", context="Table 3, systolic, 12pm, after 4 weeks with first medication", **PAP)
    v = compare(reg, pap).verdict
    assert v.label == CONFLICTING
    pap_unmapped = Statement("120.50 ± 17.23", context="Table 3, systolic, 12pm", **PAP)
    assert compare(reg, pap_unmapped).verdict.label == INFERENCE


def test_nli_not_called_when_values_differ():
    calls = []

    def fake_nli(p, h):
        calls.append((p, h))
        return {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}

    reg = Statement("74.77 (11.45)", context="Diastolic, 8am; Latanoprost, Period 1", **REG)
    pap = Statement("79.77 ± 10.59", context="Diastolic, 8am; Latanoprost, Period 1", **PAP)
    assert compare(reg, pap, nli=fake_nli).verdict.label == CONFLICTING
    assert calls == []


def test_cross_check_skips_unrelated_and_same_field():
    reg = Statement("122.82 (17.90)", where="om[2]", context="Systolic Blood Pressure, 8am; Period 1", **REG)
    pap = Statement("122.82 ± 17.9", where="Table 3", context="Systolic blood pressure, 8am, Period 1", **PAP)
    same_field = Statement("120.55 (17.23)", where="om[2]", context="Systolic Blood Pressure, 8am; Period 1", **REG)
    other = Statement("122.82 (17.90)", doc_id="label-x", context="Systolic blood pressure 8am",
                      trials=frozenset(), drugs=frozenset({"brimonidine"}))
    pairs = cross_check([reg, pap, same_field, other])
    docs = {(p.a.doc_id, p.b.doc_id) for p in pairs}
    assert ("NCT01175902", "PMC4710520") in docs
    assert not any("label-x" in d for d in docs)                       # shares no trial or drug
    assert not any(p.a is reg and p.b is same_field for p in pairs)    # same document and field


def test_statements_from_chunk_attaches_entities_by_offset():
    text = "Recruitment details: From April, 5th, 2011 to October, 16th, 2014. Dorzolamide/Timolol first."
    section = SimpleNamespace(name="participantFlowModule.recruitmentDetails",
                              path="resultsSection.participantFlowModule.recruitmentDetails", text=text)
    i = text.index("Dorzolamide/Timolol")
    ent = SimpleNamespace(label="DRUG", text="Dorzolamide/Timolol", norm="dorzolamide/timolol",
                          section_idx=0, start=i, end=i + len("Dorzolamide/Timolol"))
    doc = SimpleNamespace(doc_id="NCT01175902", sections=(section,), entities=(ent,),
                          subject_nct_ids=("NCT01175902",))
    chunk = SimpleNamespace(doc_id="NCT01175902", section_idx=0, start=0, end=len(text), text=text)
    s1, s2 = statements_from_chunk(doc, chunk)
    assert section.text[s1.start:s1.end].strip() == s1.text            # offsets point into canonical text
    assert s1.drugs == frozenset() and s2.drugs == DTFC
    assert s1.trials == TRIAL
    assert "recruitment" in attributes_of(s1).measure


def test_report_separates_buckets_with_references():
    reg = Statement("74.77 (11.45)", where="om[2]", context="Diastolic, 8am; Latanoprost, Period 1", **REG)
    pap = Statement("79.77 ± 10.59", where="Table 3", context="Diastolic, 8am; Latanoprost, Period 1", **PAP)
    rep = EvidenceReport.from_pairs(cross_check([reg, pap]), missing=["5-year IOP: not in corpus"])
    assert len(rep.conflicting) == 1 and not rep.supported
    md = rep.to_markdown()
    assert "NCT01175902 om[2]" in md and "PMC4710520 Table 3" in md and "5-year IOP" in md


# ---------------------------------------------------------------- real table chunk (Fred's index, 14 Dec)
TABLE3 = ("Table 3: Systolic BP and diastolic BP diurnal profiles of two groups. | At baseline 8am: "
          "Latanoprost \u2192 Dorzolamide/Timolol: 127.64 \u00b1 15.45 / 79.77 \u00b1 10.59; "
          "Dorzolamide/Timolol \u2192 Latanoprost: 127.95 \u00b1 15.89 / 77.90 \u00b1 8.70; "
          "P Value\u00b0: 0.947 / 0.401 | At baseline 12pm: Latanoprost \u2192 Dorzolamide/Timolol: "
          "125.14 \u00b1 12.44 / 79.45 \u00b1 10.45; Dorzolamide/Timolol \u2192 Latanoprost: "
          "120.64 \u00b1 12.78 / 76.77 \u00b1 9.20; P Value\u00b0: 0.243 / 0.692")


def _table_doc(text, extra_rows=""):
    text = text + extra_rows
    ents = []
    for name, norm in (("Latanoprost", "latanoprost"), ("Dorzolamide/Timolol", "dorzolamide/timolol")):
        start = 0
        while (i := text.find(name, start)) >= 0:
            ents.append(SimpleNamespace(label="DRUG", text=name, norm=norm, section_idx=0,
                                        start=i, end=i + len(name)))
            start = i + len(name)
    section = SimpleNamespace(name="Table 3", path="Results > Table 3", text=text)
    doc = SimpleNamespace(doc_id="pmc:PMC4710520", sections=(section,), entities=tuple(ents),
                          subject_nct_ids=("NCT01175902",))
    chunk = SimpleNamespace(doc_id=doc.doc_id, section_idx=0, start=0, end=len(text), text=text)
    return doc, chunk, section


def test_table_chunk_one_statement_per_measure_and_cell():
    doc, chunk, section = _table_doc(TABLE3)
    stmts = statements_from_chunk(doc, chunk)
    assert len(stmts) == 8                         # 2 rows x 2 group columns x 2 measures; P values skipped
    for s in stmts:
        assert section.text[s.start:s.end] == s.text   # offsets point into canonical text
    first = attributes_of(stmts[0])
    assert stmts[0].text == "127.64 \u00b1 15.45"
    assert first.measure == {"systolic"} and first.period == {"baseline"} and first.clock == {"08:00"}
    assert attributes_of(stmts[1]).measure == {"diastolic"}
    assert stmts[0].drugs == LAT                   # baseline: the group that starts on latanoprost


def test_table_sequence_column_maps_to_drug_in_effect():
    """HN-12: under 'second medication' the 'Latanoprost \u2192 Dorzolamide/Timolol' column is on DTFC.
    Values from HN-12 (paper Table 2, 12 weeks, 8am); the row label is written in the
    flattened format seen in Table 3 (exact Table 2 chunk text not yet checked)."""
    row = (" | After 12 weeks with second medication 8am: Latanoprost \u2192 Dorzolamide/Timolol: "
           "12.36 \u00b1 2.52; Dorzolamide/Timolol \u2192 Latanoprost: 13.13 \u00b1 3.02")
    doc, chunk, _ = _table_doc("Table 2: IOP diurnal profiles of two groups.", row)
    s1, s2 = statements_from_chunk(doc, chunk)
    assert s1.drugs == DTFC and s2.drugs == LAT
    reg_lat = Statement("13.13 (3.02)", context="IOP, 8am; Latanoprost, Period 2", doc_id="NCT01175902",
                        trials=TRIAL, drugs=LAT)
    assert compare(s2, reg_lat).verdict.label == AGREE         # the trap is avoided
    reg_dtfc = Statement("12.36 (2.51)", context="IOP, 8am; Dorzolamide/Timolol, Period 2",
                         doc_id="NCT01175902", trials=TRIAL, drugs=DTFC)
    v = compare(s1, reg_dtfc).verdict
    assert v.label == CONFLICTING and "2.52 vs 2.51" in v.note  # only the SD residual


# ---------------------------------------------------------------- gates found by the smoke run (14 Dec 21:16)
def test_citation_brackets_are_not_values():
    text = "OPP and DOPP were calculated using the following formulae [12,13]: After 4 weeks"
    assert extract_values(text) == ()


def test_same_paper_different_tables_are_not_compared():
    # Real cells from the smoke run: Table 2 (IOP) vs Table 5 (another quantity), same paper
    t2 = Statement("Latanoprost → Dorzolamide/Timolol: 12.36 ± 2.55", doc_id="pmc:PMC4710520",
                   where="body > Results > IOP > Table 2", context="Table 2 | Latanoprost → Dorzolamide/Timolol",
                   trials=TRIAL, kind="table")
    t5 = Statement("Latanoprost → Dorzolamide/Timolol: 46.71 ± 7.34", doc_id="pmc:PMC4710520",
                   where="body > Results > BP, HR, and OPP > Table 5",
                   context="Table 5 | Latanoprost → Dorzolamide/Timolol", trials=TRIAL, kind="table")
    assert cross_check([t2, t5]) == []


def test_different_quantities_are_not_compared():
    iop = Statement("13.13 (3.02)", context="Intraocular Pressure (IOP), Period 2; Latanoprost",
                    doc_id="NCT01175902", trials=TRIAL, drugs=LAT)
    bp = Statement("74.77 (11.45)", context="Blood Pressure (BP), Period 2; Latanoprost",
                   doc_id="pmc:PMC4710520", trials=TRIAL, drugs=LAT)
    assert cross_check([iop, bp]) == []
    assert attributes_of(iop).quantity == {"IOP"} and attributes_of(bp).quantity == {"BP"}


# ---------------------------------------------------------------- real registry chunks (Fred's index, 21:26)
REG_C1 = ("Blood Pressure (BP), Period 1 | Type: PRIMARY | Time frame: 4 weeks | Measure: MEAN | "
          "Dispersion: Standard Deviation | Unit: mmHg | Description: systolic and diastolic BP at 4 weeks "
          "after use of eyedrops | systolic BP at 8am: Latanoprost, Period 1 (n=22): 121.82 (16.25); "
          "Dorzolamide/Timolol, Period 1 (n=22): 122.82 (17.90) | systolic BP at 10am: Latanoprost, "
          "Period 1 (n=22): 120.68 (12.76); Dorzolamide/Timolol, Period 1 (n=22): 119.14 (18.01)")
REG_C3 = ("diastolic BP at 8am: Latanoprost, Period 1 (n=22): 74.77 (11.45); Dorzolamide/Timolol, "
          "Period 1 (n=22): 77.36 (8.59) | diastolic BP at 10am: Latanoprost, Period 1 (n=22): 74.50 (11.13); "
          "Dorzolamide/Timolol, Period 1 (n=22): 73.81 (7.32) | diastolic BP at 12pm: Latanoprost, "
          "Period 1 (n=22): 74.22 (9.71); Dorzolamide/Timolol, Period 1 (n=22): 73.18 (7.53)")


def _registry_doc():
    # Section text assumed = chunks joined by " | " (only the offsets of the chunks below are used)
    text = REG_C1 + " | " + REG_C3
    ents, start = [], 0
    for name, norm in (("Latanoprost", "latanoprost"), ("Dorzolamide/Timolol", "dorzolamide/timolol")):
        start = 0
        while (i := text.find(name, start)) >= 0:
            ents.append(SimpleNamespace(label="DRUG", text=name, norm=norm, section_idx=0,
                                        start=i, end=i + len(name)))
            start = i + len(name)
    section = SimpleNamespace(name="Blood Pressure (BP), Period 1",
                              path="resultsSection.outcomeMeasuresModule.outcomeMeasures[2]", text=text)
    doc = SimpleNamespace(doc_id="ctgov:NCT01175902", sections=(section,), entities=tuple(ents),
                          subject_nct_ids=("NCT01175902",))
    c1 = SimpleNamespace(doc_id=doc.doc_id, section_idx=0, start=0, end=len(REG_C1), text=REG_C1)
    c3_start = len(REG_C1) + 3
    c3 = SimpleNamespace(doc_id=doc.doc_id, section_idx=0, start=c3_start, end=len(text), text=REG_C3)
    return doc, c1, c3, section


def test_registry_continuation_chunk_keeps_first_row_and_skips_n():
    doc, _, c3, section = _registry_doc()
    stmts = statements_from_chunk(doc, c3)
    assert len(stmts) == 6                                   # 3 rows x 2 groups; first row not lost
    s = stmts[0]
    assert section.text[s.start:s.end] == s.text == "Latanoprost, Period 1 (n=22): 74.77 (11.45)"
    a = attributes_of(s)
    assert [v.raw for v in a.values] == ["74.77", "11.45"]  # n=22 is part of the label
    assert a.period == {"period 1"} and a.clock == {"08:00"} and a.measure >= {"diastolic"}
    assert a.quantity == {"BP"} and a.drugs == LAT


def test_registry_metadata_rows_are_context_not_statements():
    doc, c1, _, _ = _registry_doc()
    stmts = statements_from_chunk(doc, c1)
    assert [s.text for s in stmts][:1] == ["Latanoprost, Period 1 (n=22): 121.82 (16.25)"]
    assert len(stmts) == 4
    assert "SD" in attributes_of(stmts[0]).measure           # from "Dispersion: Standard Deviation"


def test_hn13_end_to_end_registry_chunk_vs_paper_cell():
    doc, c1, _, _ = _registry_doc()
    reg = statements_from_chunk(doc, c1)[1]                  # DTFC, Period 1, systolic 8am: 122.82 (17.90)
    pap = Statement("122.82 ± 17.9", doc_id="pmc:PMC4710520", kind="table", trials=TRIAL, drugs=DTFC,
                    context="Table 3: Systolic BP and diastolic BP | After 4 weeks with first medication 8am",
                    measure=frozenset({"systolic"}))
    assert compare(reg, pap).verdict.label == AGREE


def test_focus_keeps_statements_consistent_with_query():
    doc, c1, c3, _ = _registry_doc()
    stmts = statements_from_chunk(doc, c1) + statements_from_chunk(doc, c3)
    q = "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?"
    kept = focus(stmts, q)
    assert [s.text for s in kept] == ["Latanoprost, Period 1 (n=22): 74.77 (11.45)"]


# ---------------------------------------------------------------- smoke run 21:32 findings
ELIG_REG = ("Inclusion criteria: 1. age ranging from 45 to 75 years 2. best-corrected visual acuity no worse "
            "than 20/30 Snellen equivalent")
ELIG_PAP = ("The inclusion criteria were (1) an age of 45 to 75 years, (2) best-corrected visual acuity no "
            "worse than 20/30 Snellen equivalent")


def test_list_numbers_are_not_values():
    # "75 years" is masked as a duration; what matters: no 1, 2 from the list numbering
    assert [v.raw for v in extract_values(ELIG_REG)] == [v.raw for v in extract_values(ELIG_PAP)]
    assert "1" not in [v.raw for v in extract_values(ELIG_REG)]


def test_focus_requires_the_query_quantity():
    elig = Statement(ELIG_REG, doc_id="ctgov:NCT01175902", trials=TRIAL)
    doc, c1, c3, _ = _registry_doc()
    stmts = [elig] + statements_from_chunk(doc, c3)
    kept = focus(stmts, "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?")
    assert elig not in kept and len(kept) == 1


def test_duplicate_spans_are_compared_once():
    reg = Statement("74.77 (11.45)", where="om[2]", context="Diastolic BP, 8am; Latanoprost, Period 1",
                    section_idx=3, start=10, end=23, **REG)
    pap = Statement("79.77 ± 10.59", where="Table 3", context="Diastolic BP, 8am; Latanoprost, Period 1",
                    section_idx=20, start=5, end=18, **PAP)
    assert len(cross_check([reg, reg, pap, pap])) == 1


def test_baseline_table_sequence_column_is_group_named_by_first_drug():
    # Registry baseline groups are sequence groups named after the first treatment (HN-08)
    text = "Table 1: Baseline characteristics. | CCT: Latanoprost → Dorzolamide/Timolol: 542.73 ± 11.43"
    doc, chunk, _ = _table_doc(text)
    (s,) = statements_from_chunk(doc, chunk)
    assert s.drugs == LAT


def test_examine_finds_registry_vs_paper_cell_despite_low_word_overlap():
    doc, c1, c3, _ = _registry_doc()
    stmts = statements_from_chunk(doc, c1) + statements_from_chunk(doc, c3)
    # Paper cell as the table splitter builds it (HN-10 values; row label assumed)
    pap = Statement("79.77 ± 10.59", doc_id="pmc:PMC4710520", kind="table", trials=TRIAL, drugs=LAT,
                    where="body > Results > BP, HR, and OPP > Table 3",
                    context="Table 3 | Table 3: Systolic BP and diastolic BP diurnal profiles of two groups. | "
                            "After 4 weeks with first medication 8am | Latanoprost → Dorzolamide/Timolol",
                    measure=frozenset({"diastolic"}))
    q = "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?"
    rep = examine(stmts + [pap], q)
    assert len(rep.conflicting) == 1
    v = rep.conflicting[0].verdict
    assert "74.77 vs 79.77" in v.note or "79.77 vs 74.77" in v.note


# ---------------------------------------------------------------- missing + NLI candidates (22:00)
def test_missing_when_no_value_at_the_asked_timepoint():
    doc, c1, c3, _ = _registry_doc()                         # registry time frame: 4 weeks
    stmts = statements_from_chunk(doc, c1) + statements_from_chunk(doc, c3)
    q = "What was diastolic blood pressure at 8 am at 5 years in NCT01175902?"
    rep = examine(stmts, q)
    assert rep.missing and "P60M" in rep.missing[0] and "P4W" in rep.missing[0]


def test_not_missing_when_the_timepoint_is_reported():
    doc, c1, c3, _ = _registry_doc()
    stmts = statements_from_chunk(doc, c1) + statements_from_chunk(doc, c3)
    q = "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?"
    assert find_missing(focus(stmts, q), q) == []


def test_missing_when_no_statement_gives_the_asked_quantity():
    elig = Statement(ELIG_REG, doc_id="ctgov:NCT01175902", trials=TRIAL)
    rep = examine([elig], "What was the mean IOP in NCT01175902?")
    assert rep.missing and "IOP" in rep.missing[0]


def test_ages_are_not_timepoints():
    assert attributes_of(Statement(ELIG_REG, doc_id="x")).durations == frozenset()


def test_hn09_examine_with_nli_flags_structured_vs_text():
    structured = Statement("Masking: NONE", doc_id="ctgov:NCT01175902", trials=TRIAL,
                           where="protocolSection.designModule.designInfo.maskingInfo.masking")
    described = Statement("This study is a single masked, randomized crossover study", doc_id="ctgov:NCT01175902",
                          trials=TRIAL, where="protocolSection.descriptionModule.detailedDescription")
    unrelated = Statement("The Catholic University of Korea", doc_id="ctgov:NCT01175902", trials=TRIAL,
                          where="protocolSection.identificationModule.organization")
    calls = []

    def fake_nli(p, h):
        calls.append((p, h))
        return {"entailment": 0.02, "neutral": 0.03, "contradiction": 0.95}

    rep = examine([structured, described, unrelated], "Was NCT01175902 masked?", nli=fake_nli)
    assert len(rep.conflicting) == 1 and len(calls) == 1      # unrelated has no query word: never sent to NLI
    md = rep.to_markdown()
    assert "uncertainty **medium**" in md and "structured registry field vs free text" in md
    assert rep.missing == []                                  # a yes/no question, no value asked


# ---------------------------------------------------------------- smoke run 22:28
def test_prose_numbers_are_not_compared():
    a = Statement("After the IOP measurements, after a 5-minite rest, pulse rate and BP (systolic and diastolic) "
                  "of radial artery were measured", doc_id="ctgov:NCT01175902", trials=TRIAL,
                  where="protocolSection.descriptionModule.detailedDescription")
    b = Statement("The HR showed no statistically significant difference between the groups (Table 4).",
                  doc_id="pmc:PMC4710520", trials=TRIAL, where="body > Results > BP, HR, and OPP")
    rep = examine([a, b], "What was systolic blood pressure at 12 pm in NCT01175902?")
    assert rep.all_pairs() == []


def test_yes_no_query_runs_no_numeric_pairs():
    doc, c1, c3, _ = _registry_doc()
    stmts = statements_from_chunk(doc, c1) + statements_from_chunk(doc, c3)
    pap = Statement("79.77 \u00b1 10.59", doc_id="pmc:PMC4710520", kind="table", trials=TRIAL, drugs=LAT,
                    context="Table 3 | After 4 weeks with first medication 8am | diastolic BP")
    assert examine(stmts + [pap], "Was NCT01175902 masked?").all_pairs() == []


def test_p_value_rows_are_skipped():
    text = "Table 3: Systolic BP and diastolic BP. | P Value\u00b0: 0.556 / 0.949"
    doc, chunk, _ = _table_doc(text)
    assert statements_from_chunk(doc, chunk) == []


def test_table_and_figure_numbers_are_not_values():
    assert extract_values("In NCT01175902 (PMC4710520, Table 3), diastolic: 79.77 \u00b1 10.59.")[0].raw == "79.77"
    assert extract_values("no difference at all time points (Tables 5 and 6; Fig 4)") == ()