"""Shared data model for every Parallax parser.

Each parser (ctgov, pmc, openfda, pdf) turns its raw source into Document objects
with this shape, so chunking, entity extraction, dedup and indexing never need to
know which format a document came from.

Core rule: Section.text is canonical. It is normalised once, inside the parser,
and never changed afterwards. Every offset in the system (entities, chunks,
evidence spans) points into it.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal, get_args

# Allowed values. Literal documents them for readers and type checkers;
# validate() enforces them at runtime, because Python does not.
SourceType = Literal["ctgov", "pmc", "openfda", "pdf"]
SectionKind = Literal[
    "title", "abstract", "body", "table",
    "outcome_measure", "baseline_measure", "registry_field", "label_field",
]
EntityLabel = Literal["DRUG", "CONCENTRATION", "NCT_ID", "TIMEPOINT"]
DocType = Literal["research", "review", "other"]
PaperRole = Literal["main", "secondary"]

NCT_RE = re.compile(r"^NCT\d{8}$")
ISO_DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")  # YYYY, YYYY-MM or YYYY-MM-DD
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """The one definition of canonical text, shared by all parsers.

    NFC only joins characters with their accents into one code point; it never
    changes what a character means. NFKC is avoided on purpose: it would turn
    the micro sign into Greek mu and superscripts into plain digits, which
    changes doses and breaks exact evidence spans.
    """
    text = unicodedata.normalize("NFC", text)
    return _WS_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class Section:
    """One addressable piece of a document.

    frozen=True: the text cannot be reassigned after creation, so offsets
    into it cannot silently go stale.
    """
    name: str          # readable title, e.g. "Primary outcome"
    path: str          # exact location in the source: JSON path or JATS section path
    kind: SectionKind  # lets the chunker treat outcome measures and tables differently
    text: str          # canonical text (see normalize_text)


@dataclass(frozen=True)
class Entity:
    """An entity mention as an exact span inside one section."""
    label: EntityLabel
    text: str          # surface form exactly as written, e.g. "Cosopt"
    norm: str          # normalised form, e.g. "dorzolamide/timolol"
    section_idx: int   # index into Document.sections
    start: int         # character offsets into that section's text
    end: int           # (end is exclusive, like Python slicing)


@dataclass
class Document:
    # Set by the parser (given facts about the source)
    doc_id: str                 # "<source_type>:<native id>", e.g. "ctgov:NCT01175902"
    source_type: SourceType
    title: str
    date: str | None            # ISO; which date it is goes in meta["date_kind"]
    sections: tuple[Section, ...]  # parsers may pass a list; __post_init__ converts it
    subject_nct_ids: list[str] = field(default_factory=list)    # trials the document is about
    mentioned_nct_ids: list[str] = field(default_factory=list)  # every NCT ID found in the text
    license: str = ""
    url: str = ""
    meta: dict = field(default_factory=dict)  # source-specific extras only; nothing the pipeline branches on

    # Filled in later by other components (predicted or derived, never given)
    entities: list[Entity] = field(default_factory=list)  # entity extractor
    doc_type: DocType | None = None                       # document-type classifier (D11)
    paper_role: PaperRole | None = None                   # link-review rules (D11)

    def __post_init__(self) -> None:
        # A tuple cannot be appended to or have items replaced, so once built,
        # the sections (and every offset into them) stay fixed.
        self.sections = tuple(self.sections)
        self.validate()

    @property
    def content_hash(self) -> str:
        """SHA-256 of the section texts, for exact-duplicate detection.

        Computed on demand rather than stored, so it can never go stale if the
        sections list changes. Hashing one document takes microseconds.
        """
        h = hashlib.sha256()
        for s in self.sections:
            h.update(s.text.encode("utf-8"))
            h.update(b"\x00")  # separator: ["ab", "c"] and ["a", "bc"] must hash differently
        return h.hexdigest()

    def validate(self) -> None:
        """Check every invariant. Runs at construction; call again after entities are added."""
        if self.source_type not in get_args(SourceType):
            raise ValueError(f"unknown source_type {self.source_type!r}")
        if not self.doc_id.startswith(f"{self.source_type}:"):
            raise ValueError(f"doc_id {self.doc_id!r} must start with '{self.source_type}:'")
        if self.date is not None and not ISO_DATE_RE.match(self.date):
            raise ValueError(f"date {self.date!r} is not ISO (YYYY, YYYY-MM or YYYY-MM-DD)")
        for nct in self.subject_nct_ids + self.mentioned_nct_ids:
            if not NCT_RE.match(nct):
                raise ValueError(f"malformed NCT ID {nct!r}")
        if self.doc_type is not None and self.doc_type not in get_args(DocType):
            raise ValueError(f"unknown doc_type {self.doc_type!r}")
        if self.paper_role is not None and self.paper_role not in get_args(PaperRole):
            raise ValueError(f"unknown paper_role {self.paper_role!r}")

        for i, s in enumerate(self.sections):
            if s.kind not in get_args(SectionKind):
                raise ValueError(f"section {i}: unknown kind {s.kind!r}")
            if s.text != normalize_text(s.text):
                raise ValueError(f"section {i} ({s.path}): text not normalised; call normalize_text in the parser")

        for e in self.entities:
            if e.label not in get_args(EntityLabel):
                raise ValueError(f"unknown entity label {e.label!r}")
            if not 0 <= e.section_idx < len(self.sections):
                raise ValueError(f"entity {e.text!r}: section_idx {e.section_idx} out of range")
            src = self.sections[e.section_idx].text
            if not 0 <= e.start < e.end <= len(src):
                raise ValueError(f"entity {e.text!r}: offsets {e.start}:{e.end} out of range")
            if src[e.start:e.end] != e.text:
                raise ValueError(f"entity {e.text!r} does not match section text at {e.start}:{e.end}")