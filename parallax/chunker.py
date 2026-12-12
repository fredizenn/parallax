"""Split document sections into chunks for embedding and retrieval.

A chunk is a span of ONE section's text: section.text[start:end] == chunk.text.
Chunks are derived data (sections + settings), so the chunk-size sweep in
Component G never re-parses anything.

Method
1. Cut the section into natural units:
   - prose (title, abstract, body): sentences
   - structured text (registry fields, outcome/baseline measures, labels,
     tables): the " | " segments the parsers write
2. A unit that is too long is split again at finer boundaries: sentences,
   then table cells ("; "), then comma clauses.
3. Pack consecutive units greedily while they fit the token budget.
4. A unit that is still too long falls back to fixed token windows.

Context that the embedding needs but the evidence must not contain (document
title, section name, a split table's header) goes in chunk.prefix, never in
chunk.text, so evidence spans stay exact.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from parallax.schema import Document, Section

# SentenceTransformer("all-MiniLM-L6-v2").max_seq_length == 256: anything longer
# is silently truncated when embedding. The model adds [CLS] and [SEP].
MODEL_MAX_TOKENS = 256
SPECIAL_TOKENS = 2

DEFAULT_WINDOW = 200      # content tokens per chunk (G sweeps 128 / 200 / max)
PREFIX_MAX_TOKENS = 64    # context prefix is capped; it is not evidence
FALLBACK_OVERLAP = 32     # token overlap when one unit must be cut into windows
SAFETY = 2                # spare tokens (see chunk_section)

PROSE_KINDS = {"title", "abstract", "body"}
MEASURE_KINDS = {"outcome_measure", "baseline_measure"}
SEPARATOR = " | "
# Segments that describe a whole structured section; repeated in the prefix of
# every later chunk of that section ("Unit: mmHg" must travel with "13.50").
HEADER_LABELS = ("Type:", "Time frame:", "Measure:", "Dispersion:", "Unit:",
                 "Description:", "Population:", "Denominator units:")

# A sentence ends at . ! or ? followed by whitespace and an uppercase letter,
# digit, quote or bracket. Decimals ("0.005%") never match: no whitespace.
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
# Words that end with a period but do not end a sentence.
_ABBREV = {"e.g", "i.e", "vs", "fig", "figs", "al", "approx", "ca", "dr", "no",
           "nos", "inc", "ltd", "co", "st", "ref", "refs", "resp", "mg", "ml", "min"}
_LAST_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)\.$")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    section_idx: int
    start: int        # character offsets into doc.sections[section_idx].text
    end: int          # (exclusive)
    text: str         # exact source text: evidence comes only from here
    prefix: str       # context for the embedding only

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.section_idx}:{self.start}-{self.end}"

    def embedding_text(self) -> str:
        return f"{self.prefix}\n{self.text}" if self.prefix else self.text


class TokenCounter:
    """Wraps a Hugging Face *fast* tokenizer.

    spans() returns each token's (start, end) character offsets in the input,
    without special tokens. Offsets are what let a token-based cut map back
    to exact character positions.
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer

    @classmethod
    def from_pretrained(cls, name: str = "sentence-transformers/all-MiniLM-L6-v2") -> "TokenCounter":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        tok.model_max_length = 10**9  # we only count; silence the "too long" warning
        return cls(tok)

    def spans(self, text: str) -> list[tuple[int, int]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(o) for o in enc["offset_mapping"]]

    def count(self, text: str) -> int:
        return len(self.spans(text))


# ---------- step 1: units ----------

def sentence_units(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences; the whitespace between them is excluded."""
    units, start = [], 0
    for m in _SENT_END.finditer(text):
        word = _LAST_WORD.search(text[max(0, m.start() - 20):m.start()])
        if word and word.group(1).lower() in _ABBREV:
            continue  # "vs. latanoprost" is not a sentence end
        units.append((start, m.start()))
        start = m.end()
    units.append((start, len(text)))
    return [(s, e) for s, e in units if e > s]


def segment_units(text: str, sep: str = SEPARATOR) -> list[tuple[int, int]]:
    """Character spans of `sep`-separated pieces; separators excluded."""
    units, start = [], 0
    while True:
        i = text.find(sep, start)
        if i == -1:
            units.append((start, len(text)))
            break
        units.append((start, i))
        start = i + len(sep)
    return [(s, e) for s, e in units if e > s]


def cell_units(text: str) -> list[tuple[int, int]]:
    """Cells of a flattened table row ('arm (n=22): 13.72 (2.93); arm ...')."""
    return segment_units(text, "; ")


def clause_units(text: str) -> list[tuple[int, int]]:
    """Comma-separated clauses. ', ' needs the space, so '1,000' is never split."""
    return segment_units(text, ", ")


def header_units(section: Section, units: list[tuple[int, int]]) -> int:
    """How many leading segments form the section's header (0 if none)."""
    n = 0
    for k, (s, e) in enumerate(units):
        seg = section.text[s:e]
        if (k == 0 and section.kind in MEASURE_KINDS) or seg.startswith(HEADER_LABELS):
            n += 1
        else:
            break
    return n


# ---------- step 2 + 3: packing ----------

def pack_units(units: list[tuple[int, int]], token_spans: list[tuple[int, int]],
               budget: int, overlap_units: int) -> list[tuple[int, int]]:
    """Greedily group consecutive units into spans of at most `budget` tokens.

    Token counting uses the section's token offsets (tokenised once):
    the tokens inside [a, b) are those starting at or after a and ending at or
    before b. Both lists are sorted, so bisect finds them in O(log n).
    """
    starts = [s for s, _ in token_spans]
    ends = [e for _, e in token_spans]

    def first_token(a: int) -> int:          # index of first token starting at/after a
        return bisect.bisect_left(starts, a)

    def end_token(b: int) -> int:            # one past the last token ending at/before b
        return bisect.bisect_right(ends, b)

    def n_tokens(a: int, b: int) -> int:
        return max(0, end_token(b) - first_token(a))

    spans, i = [], 0
    while i < len(units):
        j = i
        while j < len(units) and n_tokens(units[i][0], units[j][1]) <= budget:
            j += 1
        if j == i:
            # One unit alone exceeds the budget: cut it into token windows.
            a, b = units[i]
            t0, t1 = first_token(a), end_token(b)
            stride = max(1, budget - FALLBACK_OVERLAP)
            for t in range(t0, t1, stride):
                last = min(t + budget, t1) - 1
                spans.append((token_spans[t][0], token_spans[last][1]))
                if t + budget >= t1:
                    break
            i += 1
            continue
        spans.append((units[i][0], units[j - 1][1]))
        if j == len(units):
            break
        i = max(j - overlap_units, i + 1)  # overlap, but always move forward
    return spans


def _refine(units: list[tuple[int, int]], text: str, token_spans: list[tuple[int, int]],
            budget: int, splitters: list) -> list[tuple[int, int]]:
    """Split any unit that is over budget with the next, finer splitter.

    Preference when something is too long: segment, then sentence, then comma
    clause, and only then (in pack_units) a token window as the last resort.
    """
    if not splitters:
        return units
    starts = [s for s, _ in token_spans]
    ends = [e for _, e in token_spans]
    out = []
    for s, e in units:
        n = bisect.bisect_right(ends, e) - bisect.bisect_left(starts, s)
        if n > budget:
            finer = [(s + a, s + b) for a, b in splitters[0](text[s:e])]
            out.extend(_refine(finer, text, token_spans, budget, splitters[1:]))
        else:
            out.append((s, e))
    return out


def _header_prefix(doc: Document, section: Section, header_segments: list[str]) -> str:
    """Prefix for chunks that lost their section header, ordered by importance.

    The prefix is truncated from the end when too long, so what a bare number
    needs to mean anything comes first (measure name, time frame, unit), the
    trial's title next, and long free text (description) last.
    """
    if not header_segments:
        return ""
    segs = [s for s in header_segments if s != section.name]  # title not repeated
    first = ("Time frame:", "Unit:", "Measure:", "Dispersion:", "Type:")
    essential = [s for label in first for s in segs if s.startswith(label)]
    rest = [s for s in segs if s not in essential]
    return SEPARATOR.join([section.name, *essential, doc.title, *rest])


def _truncate(text: str, counter: TokenCounter, max_tokens: int) -> str:
    spans = counter.spans(text)
    return text if len(spans) <= max_tokens else text[:spans[max_tokens - 1][1]]


def chunk_section(doc: Document, idx: int, counter: TokenCounter,
                  window: int = DEFAULT_WINDOW) -> list[Chunk]:
    section = doc.sections[idx]
    text = section.text
    prose = section.kind in PROSE_KINDS
    units = sentence_units(text) if prose else segment_units(text)

    base_prefix = f"{doc.title} > {section.name}" if doc.title else section.name
    n_head = 0 if prose else header_units(section, units)
    head_end = units[n_head - 1][1] if n_head else 0
    header_prefix = _header_prefix(doc, section, [text[s:e] for s, e in units[:n_head]])

    # Budget is computed with the longest possible prefix, so every chunk fits.
    # SAFETY covers the rare case where a window cut inside a word tokenises
    # one token longer on its own than inside the full section.
    longest_prefix = _truncate(header_prefix or base_prefix, counter, PREFIX_MAX_TOKENS)
    limit = MODEL_MAX_TOKENS - SPECIAL_TOKENS - counter.count(longest_prefix) - SAFETY
    budget = min(window, limit)

    token_spans = counter.spans(text)
    # Below ~64 tokens a table row can be split into cells, separating a value
    # from its row label ("IOP at 8am"). G therefore sweeps windows >= 128.
    splitters = [clause_units] if prose else [sentence_units, cell_units, clause_units]
    units = _refine(units, text, token_spans, budget, splitters)
    spans = pack_units(units, token_spans, budget, overlap_units=1 if prose else 0)

    chunks = []
    for s, e in spans:
        # Chunks that do not contain the header get it in their prefix.
        prefix = longest_prefix if header_prefix and s >= head_end else _truncate(base_prefix, counter, PREFIX_MAX_TOKENS)
        chunks.append(Chunk(doc.doc_id, idx, s, e, text[s:e], prefix))
    return chunks


def chunk_document(doc: Document, counter: TokenCounter, window: int = DEFAULT_WINDOW) -> list[Chunk]:
    return [c for i in range(len(doc.sections)) for c in chunk_section(doc, i, counter, window)]