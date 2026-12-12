"""Property tests for the chunker.

Most tests use a stand-in tokenizer (words and punctuation, like BERT's first
step, without WordPiece splitting), so they run anywhere. The real MiniLM
token-limit test runs wherever the model is available and is skipped otherwise.
"""
import re
from pathlib import Path

import pytest

from parallax.chunker import (MODEL_MAX_TOKENS, SPECIAL_TOKENS, TokenCounter, chunk_document,
                              chunk_section, sentence_units)
from parallax.parsers.ctgov import load_ctgov
from parallax.schema import Document, Section

FIXTURE = Path(__file__).parent / "fixtures" / "NCT01175902.json"


class StandInTokenizer:
    """Mimics a fast tokenizer's interface: words and punctuation with offsets."""
    _tok = re.compile(r"\w+|[^\w\s]")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [m.span() for m in self._tok.finditer(text)]}


@pytest.fixture(scope="module")
def counter():
    return TokenCounter(StandInTokenizer())


@pytest.fixture(scope="module")
def doc():
    return load_ctgov(FIXTURE)


def _all_chunks(doc, counter, window=200):
    return chunk_document(doc, counter, window)


# ---------- invariants on a real record ----------

@pytest.mark.parametrize("window", [32, 64, 200])
def test_offsets_round_trip(doc, counter, window):
    for c in _all_chunks(doc, counter, window):
        assert doc.sections[c.section_idx].text[c.start:c.end] == c.text


@pytest.mark.parametrize("window", [32, 64, 200])
def test_no_gaps(doc, counter, window):
    """Characters outside every chunk may only be separators (' | ', ', ') or spaces."""
    chunks = _all_chunks(doc, counter, window)
    for i, s in enumerate(doc.sections):
        covered = [False] * len(s.text)
        for c in chunks:
            if c.section_idx == i:
                for k in range(c.start, c.end):
                    covered[k] = True
        uncovered = {s.text[k] for k, cov in enumerate(covered) if not cov}
        assert uncovered <= {" ", "|", ",", ";"}, (s.path, uncovered)


@pytest.mark.parametrize("window", [32, 64, 200, 10_000])
def test_token_limit(doc, counter, window):
    for c in _all_chunks(doc, counter, window):
        assert counter.count(c.embedding_text()) + SPECIAL_TOKENS <= MODEL_MAX_TOKENS


def test_deterministic(doc, counter):
    assert _all_chunks(doc, counter) == _all_chunks(doc, counter)


def test_smaller_window_more_chunks(doc, counter):
    assert len(_all_chunks(doc, counter, 32)) > len(_all_chunks(doc, counter, 200))


@pytest.mark.parametrize("window", [32, 200])
def test_every_result_cell_whole_in_one_chunk(doc, counter, window):
    """The gold check at chunk level: 'arm (n=22): 13.50 (3.09)' is never split."""
    chunks = _all_chunks(doc, counter, window)
    cell = re.compile(r"[^;|:]+\(n=\d+\): -?[\d.]+(?: \([\d.]+\))?")
    for i, s in enumerate(doc.sections):
        if s.kind != "outcome_measure":
            continue
        texts = [c.text for c in chunks if c.section_idx == i]
        cells = [m.group().strip() for m in cell.finditer(s.text)]
        assert cells
        for value in cells:
            assert any(value in t for t in texts), (s.path, value)


def test_header_travels_in_prefix(doc, counter):
    """A later chunk of a split outcome measure knows its unit and time frame,
    but the header is in the prefix, not in the evidence text."""
    idx = next(i for i, s in enumerate(doc.sections)
               if s.path == "resultsSection.outcomeMeasuresModule.outcomeMeasures[0]")
    chunks = chunk_section(doc, idx, counter, window=32)
    assert len(chunks) > 2
    later = chunks[-1]
    assert "Unit: mmHg" in later.prefix and "Time frame: 4 weeks" in later.prefix
    assert "Unit: mmHg" not in later.text


# ---------- units and fallback ----------

def test_sentence_split_respects_abbreviations_and_decimals():
    text = "Cosopt vs. Xalatan was compared with latanoprost 0.005%. Results were similar. See Fig. 2 for IOP."
    sents = [text[s:e] for s, e in sentence_units(text)]
    assert sents == ["Cosopt vs. Xalatan was compared with latanoprost 0.005%.",
                     "Results were similar.",
                     "See Fig. 2 for IOP."]


def test_long_segment_splits_at_sentences_before_tokens(doc, counter):
    """The analysis segment is too long at window 64: it must break at its
    sentence boundaries, not mid-word."""
    idx = next(i for i, s in enumerate(doc.sections)
               if s.path == "resultsSection.outcomeMeasuresModule.outcomeMeasures[0]")
    texts = [c.text for c in chunk_section(doc, idx, counter, window=64)]
    assert any(t.startswith("A sample size of n=21") for t in texts)
    assert not any(t.startswith("=0.05") for t in texts)


def test_single_long_unit_falls_back_to_windows(counter):
    long = " ".join(f"word{i}" for i in range(1000))  # one 'sentence', no boundary
    d = Document("pmc:TEST", "pmc", "T", None, [Section("Body", "body", "body", long)])
    chunks = chunk_section(d, 0, counter, window=100)
    assert len(chunks) > 5
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end            # consecutive windows overlap
    assert chunks[0].start == 0 and chunks[-1].end == len(long)
    for c in chunks:
        assert counter.count(c.text) <= 100


def test_prose_overlap_is_one_sentence(counter):
    text = " ".join(f"Sentence number {i} has a few words." for i in range(60))
    d = Document("pmc:TEST", "pmc", "T", None, [Section("Body", "body", "body", text)])
    chunks = chunk_section(d, 0, counter, window=40)
    for a, b in zip(chunks, chunks[1:]):
        shared = text[b.start:a.end]
        assert shared and shared.endswith(".")  # the shared part is whole sentence(s)


# ---------- real tokenizer (runs on Fred's machine) ----------

def test_token_limit_with_real_minilm_tokenizer(doc):
    try:
        real = TokenCounter.from_pretrained()
    except Exception as e:  # no network / model not cached
        pytest.skip(f"MiniLM tokenizer unavailable: {e.__class__.__name__}")
    for window in (128, 200, 10_000):
        for c in chunk_document(doc, real, window):
            assert real.count(c.embedding_text()) + SPECIAL_TOKENS <= MODEL_MAX_TOKENS
            assert doc.sections[c.section_idx].text[c.start:c.end] == c.text