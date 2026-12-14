"""A: upload parser (text path always; PDF path if PyMuPDF is installed)."""
import pytest

from parallax.parsers.pdf import build_document, canonical, parse_upload

TEXT = ("Comparison of Dorzolamide/Timolol versus Latanoprost.  This clinical trial was registered at "
        "ClinicalTrials.gov (NCT01175902). A related study, NCT02674854, is cited for background.")


def test_canonical_text():
    assert canonical("á  b\n\tc") == "á b c"


def test_txt_upload_links_subject_and_mentioned_trials():
    doc = parse_upload("my notes.txt", TEXT.encode())
    assert doc.doc_id.startswith(f"{getattr(doc.source_type, 'value', doc.source_type)}:upload-my_notes-")
    assert doc.subject_nct_ids == ["NCT01175902"]
    assert doc.mentioned_nct_ids == ["NCT01175902", "NCT02674854"]
    assert doc.sections[0].text == canonical(TEXT)


def test_same_content_same_id():
    assert parse_upload("a.txt", TEXT.encode()).doc_id.split("-")[-1] == \
        parse_upload("a.txt", TEXT.encode()).doc_id.split("-")[-1]


def test_pdf_pages_become_sections():
    fitz = pytest.importorskip("fitz")
    pdf = fitz.open()
    for t in ("Page one text about latanoprost.", "Registered as NCT01175902 at ClinicalTrials.gov."):
        pdf.new_page().insert_text((72, 72), t)
    doc = parse_upload("paper.pdf", pdf.tobytes())
    assert [s.name for s in doc.sections] == ["Page 1", "Page 2"]
    assert doc.subject_nct_ids == ["NCT01175902"]


def test_unsupported_type():
    with pytest.raises(ValueError):
        parse_upload("x.docx", b"")