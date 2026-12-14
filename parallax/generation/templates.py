"""F: extractive template answers (D2: the primary path) + verification, retry, abstain.

answer(store, query) runs D (plan) and E (report), turns E's results into short
claims that quote their evidence, verifies every claim (verify.py), and then:

* E reported MISSING                -> abstain, saying what is missing
* a claim is UNSUPPORTED/CONTRADICTED -> one retry with deeper retrieval
  (per_doc 30 -> 80), then the claim is dropped (and listed as dropped)
* no claim survives                 -> abstain

Template claims are faithful by construction (they quote spans), so the
verifier is evaluated on corrupted copies (verify.perturb) and on Qwen output
(D1), not on these claims alone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from parallax.generation.verify import SUPPORTED, claim_text, verify
from parallax.reasoning.decompose import investigate, statements_of
from parallax.reasoning.evidence import attributes_of, focus, query_overlap

RETRY_PER_DOC = 80


@dataclass
class Claim:
    text: str
    label: str                      # SUPPORTED / CONFLICTING / APPARENT/... / INFERENCE
    refs: list = field(default_factory=list)
    note: str = ""
    check: object = None


@dataclass
class Answer:
    query: str
    claims: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    retried: bool = False
    plan: object = None
    report: object = None

    def to_markdown(self) -> str:
        out = [f"**Q:** {self.query}"]
        if self.abstained:
            out.append(f"**No answer (abstained):** {self.reason}")
        for c in self.claims:
            refs = "; ".join(s.ref() for s in c.refs)
            chk = f"{c.check.verdict} by {c.check.basis}" if c.check else "unchecked"
            out.append(f"- [{c.label}] {c.text}{(' — ' + c.note) if c.note else ''}  \n  sources: {refs} · "
                       f"verifier: {chk}")
        for c in self.dropped:
            out.append(f"- ~~{c.text}~~ dropped: {c.check.verdict} ({c.check.note})")
        return "\n".join(out)


def _claims_from_report(report, query: str, evidence: list, max_claims: int,
                        fields: set = frozenset()) -> list[Claim]:
    claims = []
    for p in report.conflicting:
        for s in (p.a, p.b):
            claims.append(Claim(claim_text(s), "CONFLICTING", [s], p.verdict.note))
    for p in report.supported:
        claims.append(Claim(claim_text(p.a), "SUPPORTED", [p.a, p.b], "both sources agree"))
    for p in report.apparent:
        claims.append(Claim(claim_text(p.a), p.verdict.full_label, [p.a, p.b], p.verdict.note))
    for p in report.inference:
        claims.append(Claim(claim_text(p.a), "INFERENCE", [p.a, p.b], p.verdict.note))
    if not claims:      # nothing compared: the best single-source spans
        q = attributes_of(type(evidence[0])(query, doc_id="query")) if evidence else None
        kept = focus(evidence, query)
        if q is not None and (q.quantity or q.measure):
            kept = [s for s in kept if attributes_of(s).values]
        kept.sort(key=lambda s: ((s.doc_id, s.section_idx) not in fields, not s.doc_id.startswith("ctgov:"),
                                 -query_overlap(query, f"{s.context} {s.text}")))
        claims = [Claim(claim_text(s), "SUPPORTED", [s], "single source") for s in kept[:3]]
    seen, out = set(), []
    for c in claims:
        if c.text not in seen:
            seen.add(c.text)
            out.append(c)
    return out[:max_claims]


def answer(store, query: str, nli=None, max_claims: int = 6, text_nli=None) -> Answer:
    """``nli`` verifies claims (fine-tuned model: trained on value/scope claims).
    ``text_nli`` judges free-text pairs in E (BART-MNLI: the fine-tuned model lost
    free-text contradiction, HN-09 smoke 23:25). Defaults to ``nli``."""
    plan, report = investigate(store, query, nli=text_nli or nli)
    ans = Answer(query, plan=plan, report=report)
    if report.missing:
        ans.abstained, ans.reason = True, " ".join(report.missing)
        return ans
    evidence = statements_of(store, plan)
    claims = _claims_from_report(report, query, evidence, max_claims, plan.fields)
    for c in claims:
        c.check = verify(c.text, evidence, nli)
    failing = [c for c in claims if c.check.verdict != SUPPORTED]
    if failing:                                   # retry once with deeper retrieval
        ans.retried = True
        plan2, _ = investigate(store, query, nli=text_nli or nli, per_doc=RETRY_PER_DOC)
        evidence2 = statements_of(store, plan2)
        for c in failing:
            c.check = verify(c.text, evidence2, nli)
    ans.claims = [c for c in claims if c.check.verdict == SUPPORTED]
    ans.dropped = [c for c in claims if c.check.verdict != SUPPORTED]
    if not ans.claims:
        ans.abstained = True
        ans.reason = "no claim could be verified against the evidence" if claims else "no evidence found"
    return ans