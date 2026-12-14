"""Tests for the JATS parser, run against a real article (PMC4710520, HN-02's paper)."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from parallax.chunker import MODEL_MAX_TOKENS, SPECIAL_TOKENS, TokenCounter, chunk_document
from parallax.parsers.jats import _text, flatten_table, load_jats, parse_jats

FIXTURES = Path(__file__).parent / "fixtures"
PAPER = FIXTURES / "PMC4710520.xml"
REGISTRY = FIXTURES / "NCT01175902.json"


@pytest.fixture(scope="module")
def doc():
    return load_jats(PAPER)


def by_name(doc, name):
    matches = [s for s in doc.sections if s.name == name]
    assert len(matches) == 1, f"expected one section named {name!r}, found {len(matches)}"
    return matches[0].text


def everything(doc):
    return " ".join(s.text for s in doc.sections)


# ---------- metadata ----------

def test_identity_and_metadata(doc):
    assert doc.doc_id == "pmc:PMC4710520"
    assert doc.date == "2016-01-12"                       # epub date, day precision
    assert doc.meta["article_type"] == "research-article"  # D11 training label
    assert doc.license == "http://creativecommons.org/licenses/by/4.0/"
    assert doc.meta["license_ref"] == "CC BY"


def test_subject_trial_from_trial_registration_section(doc):
    assert doc.subject_nct_ids == ["NCT01175902"]
    assert doc.mentioned_nct_ids == ["NCT01175902"]
    assert doc.meta["clinical_trial_links"] == ["NCT01175902"]


def test_pmid_matches_registry_reference(doc):
    """Independent trial–paper link: the registry cites this paper's PMID."""
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    pmids = {r["pmid"] for r in registry["protocolSection"]["referencesModule"]["references"]}
    assert doc.meta["pmid"] in pmids


# ---------- text fidelity (HN-02 spans) ----------

def test_hn02_spans_survive(doc):
    assert "between April 2011 and October 2014" in by_name(doc, "Materials and Methods > Patients")  # Methods > Patients
    assert "dorzolamide 2%/timolol maleate 0.5% fixed combination (Cosopt; Merck & Co." in by_name(doc, "Introduction")


def test_hn09_masking_span(doc):
    assert "single-blinded crossover study" in by_name(doc, "Materials and Methods > Patients")
    assert "one blinded glaucoma specialist" in by_name(doc, "Materials and Methods > Procedures")


def test_xref_tail_kept(doc):
    """The text after a citation (the xref's .tail) must not be lost."""
    assert "irreversible deterioration in vision worldwide [1]. Normal-tension" in by_name(doc, "Introduction")


def test_formula_skipped_but_following_text_kept(doc):
    text = by_name(doc, "Materials and Methods > Procedures")
    assert "using the following formulae [12,13]: After 4 weeks of treatment" in text
    assert "systolicBP" not in everything(doc)


def test_source_typo_kept(doc):
    assert any(s.path == "abstract > Backgroud" for s in doc.sections)


# ---------- exclusions ----------

def test_no_personal_or_irrelevant_text(doc):
    text = everything(doc)
    for absent in ("ckpark@catholic.ac.kr", "ny55@catholic.ac.kr",   # emails (D16)
                   "Coleman", "Click here for additional data file"):  # references, supplements
        assert absent not in text


# ---------- tables ----------

def test_seven_tables(doc):
    assert sum(s.kind == "table" for s in doc.sections) == 7


def test_group_rows_label_their_data_rows(doc):
    t2 = by_name(doc, "Table 2")
    assert ("After 4 weeks with first medication 8am: Latanoprost → Dorzolamide/Timolol: 13.72 ± 2.93; "
            "Dorzolamide/Timolol → Latanoprost: 13.50 ± 3.09; P Value°: 0.804") in t2


def test_subheader_redefines_columns(doc):
    """Below 'Differences of', column 1 is a difference, not a latanoprost value."""
    t2 = by_name(doc, "Table 2")
    assert ("Differences of DTFC and latanoprost 8am: 0.50 ± 2.94; Upper one-sided 95% CI: 1.25; "
            "Non-Inferiority (margin = 1.5): proved") in t2
    assert "Latanoprost → Dorzolamide/Timolol: 0.50" not in t2


def test_bold_first_cell_groups_indented_rows(doc):
    t7 = by_name(doc, "Table 7")
    assert "Eye irritation Mild: Latanoprost: 6 (27.3%); Dorzolamide/Timolol: 8 (36.4%)" in t7
    assert "Notes: °Fisher’s exact test." in t7


def test_every_table_cell_value_appears(doc):
    """Every non-empty data cell of every table survives as exact text."""
    root = ET.parse(PAPER).getroot()
    for tw in root.iter("table-wrap"):
        flat = flatten_table(tw)
        for td in tw.iter("td"):
            value = re.sub(r"\s+", " ", _text(td)).strip()
            if value:
                assert value in flat, value


def test_section_paths_unique(doc):
    paths = [s.path for s in doc.sections]
    assert len(paths) == len(set(paths))


# ---------- robustness ----------

def test_missing_pmcid_fails():
    root = ET.fromstring("<article><front><article-meta/></front></article>")
    with pytest.raises(ValueError):
        parse_jats(root)


def test_articleset_wrapper_and_plain_abstract():
    xml = ("<pmc-articleset><article article-type='review-article'><front><article-meta>"
           "<article-id pub-id-type='pmcid'>PMC1</article-id>"
           "<title-group><article-title>T</article-title></title-group>"
           "<pub-date pub-type='ppub'><year>2020</year><month>3</month></pub-date>"
           "<abstract><p>Only a plain abstract mentioning NCT00000001.</p></abstract>"
           "</article-meta></front><body><p>Loose paragraph.</p></body></article></pmc-articleset>")
    d = parse_jats(ET.fromstring(xml))
    assert d.doc_id == "pmc:PMC1" and d.date == "2020-03"
    assert d.meta["article_type"] == "review-article"
    assert d.subject_nct_ids == []                      # a mention is not a registration
    assert d.mentioned_nct_ids == ["NCT00000001"]
    assert any(s.text == "Loose paragraph." for s in d.sections)


# ---------- chunking the paper ----------

class _StandIn:
    _tok = re.compile(r"\w+|[^\w\s]")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [m.span() for m in self._tok.finditer(text)]}


def test_paper_chunks_round_trip_and_fit(doc):
    counter = TokenCounter(_StandIn())
    for c in chunk_document(doc, counter):
        assert doc.sections[c.section_idx].text[c.start:c.end] == c.text
        assert counter.count(c.embedding_text()) + SPECIAL_TOKENS <= MODEL_MAX_TOKENS


def test_section_names_carry_their_trail(doc):
    names = {s.name for s in doc.sections}
    assert {"Materials and Methods > Patients", "Results > Patients", "Abstract: Methods"} <= names