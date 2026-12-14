"""F: claim verification, independent of how the claim was produced (template or Qwen).

A claim is one sentence. It is checked against the evidence statements (D's
retrieval, A's spans), never by asking a model whether its own answer is right:

* claim states values  -> the E rule. The claim is read as a query (``focus``
  keeps evidence with the same quantity, measure, clock, period, drug); then
  ``decide`` per kept statement: AGREE -> SUPPORTED, CONFLICTING -> CONTRADICTED.
* claim states no value -> NLI (fine-tuned or BART-MNLI) against the top
  statements by shared words: entailment p >= SUPPORT_P -> SUPPORTED,
  contradiction -> CONTRADICTED.
* claim states no value but quotes a span word for word (template) -> SUPPORTED
  by quote; generated text (Qwen) rarely quotes, so it still goes to NLI.
* otherwise UNSUPPORTED (nothing in the evidence decides it).

``perturb`` makes corrupted copies of supported claims (another value, another
group, another timepoint): the verifier's independent evaluation measures how
many it catches and how many correct claims it wrongly rejects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from parallax.reasoning.evidence import (
    AGREE, CONFLICTING, Statement, attributes_of, decide, focus, query_overlap,
)

SUPPORTED, CONTRADICTED, UNSUPPORTED = "SUPPORTED", "CONTRADICTED", "UNSUPPORTED"
_N = re.compile(r"\s*\(n\s*=\s*\d+\)", re.I)
_META = re.compile(r"^(Type|Time frame|Measure|Dispersion|Unit|Description):", re.I)
SUPPORT_P = 0.7          # course baseline retry threshold (MiniHackathon); revisit on dev
NLI_TOP = 5


@dataclass
class Check:
    verdict: str
    basis: str                       # "rule" or "nli" or "none"
    evidence: list = field(default_factory=list)   # Statements that decided it
    note: str = ""
    p: float = 1.0


def claim_text(s) -> str:
    """One readable sentence that still carries every attribute E and the verifier read."""
    trial = sorted(s.trials)[0] if s.trials else ""
    doc = s.doc_id.split(":", 1)[-1]
    where = doc if doc == trial else f"{doc}"
    parts = [p.strip() for p in s.context.split(" | ") if p.strip() and not _META.match(p.strip())]
    text = _N.sub("", s.text).strip().rstrip(".")
    if s.kind == "table" and len(parts) >= 2:
        section, row, col = parts[0], parts[-2] if len(parts) >= 3 else "", parts[-1]
        label = ", ".join(x for x in (row, col if col not in s.text else "",
                                      ", ".join(sorted(s.measure)) if s.measure else "") if x)
        return f"In {trial} ({where}, {section}), {_N.sub('', label)}: {text}."
    return f"{where}: {text}."


def claim_statement(text: str, evidence: list) -> Statement:
    """Read a claim like a query: trial ids by pattern, drugs = evidence norms named in it."""
    known = {d for s in evidence for d in s.drugs}
    low = text.lower()
    drugs = frozenset(d for d in known if d in low)
    trials = frozenset(t.upper() for t in re.findall(r"NCT\d{8}", text, re.I))
    return Statement(text, doc_id="claim", trials=trials, drugs=drugs)


MIN_WORDS = 3
QUOTE_COVER = 0.8


def verify(text: str, evidence: list, nli=None) -> Check:
    """Holes found on DEV with Qwen 0.5B (15 Dec 00:14) and closed:
    an empty "[4]" and the fragment "Retinal ischemia" were SUPPORTED by NLI; bare
    numbers "20.6", "27" were SUPPORTED by rule (they match any equal value); a claim
    quoting a paper title plus an invented conclusion was SUPPORTED by quote."""
    if len(re.findall(r"[A-Za-z]+", text)) < MIN_WORDS:
        return Check(UNSUPPORTED, "none", [], f"not a statement (fewer than {MIN_WORDS} words)")
    claim = claim_statement(text, evidence)
    ca = attributes_of(claim)
    if ca.values and not (ca.quantity or ca.measure or ca.drugs or ca.clock or ca.period
                          or ca.durations or ca.trials or ca.population):
        return Check(UNSUPPORTED, "rule", [], "value without what it measures (no quantity, measure, "
                                              "group, timepoint, period or trial)")
    if ca.values:
        kept = [s for s in focus(evidence, text) if attributes_of(s).values]
        agree, conflict = [], []
        for s in kept:
            v = decide(ca, attributes_of(s))
            if v.label == AGREE:
                agree.append(s)
            elif v.label == CONFLICTING:
                conflict.append((s, v.note))
        if agree:
            return Check(SUPPORTED, "rule", agree, f"{len(agree)} span(s) state the same value(s)")
        if conflict:
            return Check(CONTRADICTED, "rule", [s for s, _ in conflict], conflict[0][1])
        return Check(UNSUPPORTED, "rule", [], f"no evidence span with the same scope ({len(kept)} kept)")
    def covers(s) -> bool:
        span = _N.sub("", s.text).strip().rstrip(".")
        return len(span) >= 8 and span in text and len(span) >= QUOTE_COVER * len(text.rstrip("."))
    quoted = [s for s in evidence if claim_text(s) == text or covers(s)]
    if quoted:          # an extractive claim (template) quotes its span word for word
        return Check(SUPPORTED, "quote", quoted[:1], "claim quotes the evidence span")
    if nli is None:
        return Check(UNSUPPORTED, "none", [], "claim states no value and no NLI model is loaded")
    ranked = sorted(evidence, key=lambda s: -query_overlap(text, f"{s.context} {s.text}"))[:NLI_TOP]
    best = None
    for s in ranked:
        probs = nli(s.text, text)
        if probs["entailment"] >= SUPPORT_P:
            return Check(SUPPORTED, "nli", [s], "entailment", probs["entailment"])
        if probs["contradiction"] >= SUPPORT_P and best is None:
            best = Check(CONTRADICTED, "nli", [s], "contradiction", probs["contradiction"])
    return best or Check(UNSUPPORTED, "nli", [], f"no entailment ≥ {SUPPORT_P} among top {NLI_TOP}")


# --------------------------------------------------------------------------- independent evaluation
_NUM = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")
_CLOCKS = ("8am", "10am", "12pm", "16pm", "20pm", "4pm", "8pm")


def perturb(text: str, evidence: list) -> list[tuple[str, str]]:
    """Corrupted copies of a claim: (kind, text). Each must NOT be SUPPORTED.

    value:     first decimal number +10% (same decimals, so rule 6 sees a difference)
    group:     a drug norm named in the claim replaced by another drug in the evidence
    timepoint: a clock time replaced by another one
    """
    out = []
    m = _NUM.search(text)
    if m:
        raw = m.group(0)
        d = len(raw.split(".")[1])
        new = (Decimal(raw) * Decimal("1.1")).quantize(Decimal(1).scaleb(-d))
        if new == Decimal(raw):
            new += Decimal(1).scaleb(-d)
        out.append(("value", text[:m.start()] + str(new) + text[m.end():]))
    low = text.lower()
    known = sorted({d for s in evidence for d in s.drugs})
    named = [d for d in known if d in low]
    others = [d for d in known if d not in named]
    if named and others:
        src = max(named, key=len)
        i = low.find(src)
        out.append(("group", text[:i] + others[0] + text[i + len(src):]))
    for c in _CLOCKS:
        j = low.find(c)
        if j >= 0:
            other = next(x for x in _CLOCKS if x != c)
            out.append(("timepoint", text[:j] + other + text[j + len(c):]))
            break
    return out