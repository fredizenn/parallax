"""D5: uncertainty for E's verdicts = how the verdict was reached + source rule.

Not a probability for rule decisions: the §5 rule is deterministic given the
attributes, so what can be wrong is the attribute extraction. The level says
how much of the decision rests on things that could be wrong:

* low:    decided by rule (values), and trial, drug and measure are stated on
          both sides (nothing passed only because one side was silent).
* medium: decided by rule, but a check passed because one side did not state
          the detail, or the two sides gave different numbers of values (only
          the aligned ones were compared); or decided by NLI with p >= 0.9.
* high:   INFERENCE (a needed detail is missing by definition), or NLI p < 0.9.

NLI probabilities are not calibrated yet: the reliability plot on the dev split
(experiments) decides whether 0.9 is a sensible boundary. Source rule: when a
structured registry field meets free text, that is reported, never used to
pick a winner (HN-09: flag both spans, do not choose silently).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from parallax.reasoning.evidence import AGREE, APPARENT, CONFLICTING, INFERENCE, PairResult, attributes_of

NLI_SURE = 0.9
_FREE_TEXT_FIELDS = ("descriptionModule", "eligibilityModule", "recruitmentDetails", "briefSummary")


@dataclass(frozen=True)
class Uncertainty:
    level: str                       # "low", "medium", "high"
    reasons: tuple = field(default_factory=tuple)


def source_kind(where: str, doc_id: str) -> str:
    """'structured' for registry result/design fields, 'free text' otherwise."""
    if doc_id.startswith("ctgov:") and where and not any(f in where for f in _FREE_TEXT_FIELDS):
        return "structured"
    return "free text"


def assess(p: PairResult) -> Uncertainty:
    v = p.verdict
    a, b = attributes_of(p.a), attributes_of(p.b)
    reasons = []

    ka, kb = source_kind(p.a.where, p.a.doc_id), source_kind(p.b.where, p.b.doc_id)
    if ka != kb:
        reasons.append(f"source rule: structured registry field vs free text ({p.a.doc_id} {ka}, "
                       f"{p.b.doc_id} {kb}); neither is preferred")

    if v.label == INFERENCE:
        return Uncertainty("high", (f"needed detail not stated: {v.reason}", *reasons))

    if v.basis == "nli":
        level = "medium" if v.confidence >= NLI_SURE else "high"
        return Uncertainty(level, (f"decided by NLI, p = {v.confidence:.2f} (not yet calibrated)", *reasons))

    silent = [name for name, sa, sb in (("trial", a.trials, b.trials), ("drug", a.drugs, b.drugs),
                                        ("measure", a.measure, b.measure))
              if bool(sa) != bool(sb)]
    if silent:
        reasons.append(f"stated on one side only: {', '.join(silent)}")
    for kind in ("num", "date"):
        na = sum(x.kind == kind for x in a.values)
        nb = sum(x.kind == kind for x in b.values)
        if na and nb and na != nb:
            reasons.append(f"{na} vs {nb} {kind} values: only the first {min(na, nb)} compared")
    level = "medium" if any(not r.startswith("source rule") for r in reasons) else "low"
    if v.label not in (AGREE, CONFLICTING, APPARENT):
        level = "high"
    return Uncertainty(level, tuple(reasons))