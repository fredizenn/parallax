"""A: uploaded PDF / plain-text documents -> Document (brief §6: live upload).

PDF: PyMuPDF text layer, one section per page (name "Page n", path "page[n]",
kind "body"). Text: one section. Canonical text as D14: NFC + whitespace collapse,
done once here. Scanned PDFs without a text layer give no text: stated limitation
(no OCR). Tables in PDFs are not reconstructed (only registry/JATS tables are).

Trial links: every NCT id in the text is "mentioned"; ids in a sentence about
registration ("registered", "registration", "ClinicalTrials.gov") are the
document's subject trials (the D21 idea for papers), so D can hop from an
uploaded paper to its registry record.
"""
from __future__ import annotations

import enum
import hashlib
import re
import typing
import unicodedata
from pathlib import Path

from parallax import schema

NCT = re.compile(r"\bNCT\d{8}\b")
REG_SENTENCE = re.compile(r"[^.]*(?:regist|ClinicalTrials\.gov)[^.]*\.?", re.I)


def canonical(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _choose(type_name: str, *preferred: str):
    """Pick a value of a schema type (Literal or Enum), first preference that exists."""
    tp = getattr(schema, type_name)
    args = typing.get_args(tp)
    if args:
        for p in preferred:
            if p in args:
                return p
        raise ValueError(f"none of {preferred} in {type_name} {args}")
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        for p in preferred:
            for m in tp:
                if p in (m.value, m.name, m.name.lower()):
                    return m
        raise ValueError(f"none of {preferred} in {type_name}")
    return preferred[0]


# An upload is a paper: schema requires doc_id to start with "<source_type>:", so the
# id is "<paper source type>:upload-<name>-<hash>" (e.g. "pmc:upload-paper-24574c99").
PAPER_TYPES = ("pdf", "upload", "pmc", "jats", "paper")


def _validate(doc) -> None:
    fn = getattr(doc, "validate", None) or getattr(schema, "validate", None)
    if fn is None:
        return
    fn() if getattr(doc, "validate", None) else fn(doc)


def build_document(name: str, pages: list[str], fmt: str) -> "schema.Document":
    pages = [canonical(p) for p in pages]
    full = " ".join(pages)
    digest = hashlib.sha256(full.encode("utf-8")).hexdigest()[:8]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:40]
    body = _choose("SectionKind", "body", "text", "abstract")
    source = _choose("SourceType", *PAPER_TYPES)
    prefix = getattr(source, "value", source)
    if fmt == "pdf":
        sections = tuple(schema.Section(name=f"Page {i}", path=f"page[{i}]", kind=body, text=t)
                         for i, t in enumerate(pages, 1) if t)
    else:
        sections = (schema.Section(name="Text", path="text", kind=body, text=full),) if full else ()
    mentioned = sorted(set(NCT.findall(full)))
    subject = sorted({n for sent in REG_SENTENCE.findall(full) for n in NCT.findall(sent)})
    doc = schema.Document(
        doc_id=f"{prefix}:upload-{stem}-{digest}", source_type=source,
        title=pages[0][:120] if pages and pages[0] else stem, date=None, sections=sections,
        subject_nct_ids=subject, mentioned_nct_ids=mentioned, license="uploaded by the user",
        url="", meta={"format": fmt, "file": name, "pages": len(pages)},
    )
    _validate(doc)
    return doc


def parse_upload(name: str, data: bytes) -> "schema.Document":
    """Entry point for the app: bytes of a .pdf or .txt file -> Document."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        import fitz  # PyMuPDF
        with fitz.open(stream=data, filetype="pdf") as pdf:
            pages = [page.get_text("text") for page in pdf]
        if not any(p.strip() for p in pages):
            raise ValueError("this PDF has no text layer (scanned?): OCR is not supported")
        return build_document(name, pages, "pdf")
    if suffix in (".txt", ".md"):
        return build_document(name, [data.decode("utf-8", errors="replace")], "txt")
    raise ValueError(f"unsupported file type {suffix!r}: upload .pdf or .txt")