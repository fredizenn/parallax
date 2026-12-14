"""F: template answers, verifier and perturbations, on the fake Store from test_decompose (real spans)."""
from parallax.generation.templates import answer, claim_text
from parallax.generation.verify import CONTRADICTED, SUPPORTED, UNSUPPORTED, perturb, verify
from parallax.reasoning.decompose import decompose, statements_of
from tests.test_decompose import Q, FakeStore


def _evidence():
    store = FakeStore(["pmc:PMC4710520", "ctgov:NCT01175902"])
    return store, statements_of(store, decompose(store, Q))


def test_claim_text_keeps_the_attributes():
    _, ev = _evidence()
    reg = next(s for s in ev if s.doc_id.startswith("ctgov:") and "74.77" in s.text)
    t = claim_text(reg)
    assert t == ("In NCT01175902 (NCT01175902, Blood Pressure (BP), Period 1), diastolic BP at 8am: "
                 "Latanoprost, Period 1: 74.77 (11.45).")


def test_verifier_supports_the_true_claim_and_catches_each_perturbation():
    _, ev = _evidence()
    reg = next(s for s in ev if s.doc_id.startswith("ctgov:") and "74.77" in s.text)
    t = claim_text(reg)
    assert verify(t, ev).verdict == SUPPORTED
    kinds = dict(perturb(t, ev))
    assert set(kinds) == {"value", "group", "timepoint"}
    assert "82.25" in kinds["value"]                                   # 74.77 * 1.1, 2 decimals
    for kind, bad in kinds.items():
        assert verify(bad, ev).verdict in (CONTRADICTED, UNSUPPORTED), kind
    assert verify(kinds["group"], ev).verdict == CONTRADICTED          # DTFC Period 1 is 77.36


def test_text_claim_without_nli_is_unsupported():
    _, ev = _evidence()
    assert verify("The study was single masked.", ev).verdict == UNSUPPORTED


def test_answer_presents_the_conflict_with_both_sources():
    store, _ = _evidence()
    ans = answer(store, Q)
    assert not ans.abstained
    labels = [c.label for c in ans.claims]
    assert labels.count("CONFLICTING") == 2
    assert all(c.check.verdict == SUPPORTED for c in ans.claims)
    md = ans.to_markdown()
    assert "74.77" in md and "79.77" in md


def test_answer_abstains_when_e_reports_missing():
    store, _ = _evidence()
    ans = answer(store, "What was diastolic blood pressure at 8 am at 5 years in NCT01175902?")
    assert ans.abstained and "P60M" in ans.reason and ans.claims == []


def test_field_route_adds_the_registry_section_and_ranks_it_first():
    from types import SimpleNamespace
    from tests.test_decompose import _doc, _chunk
    store = FakeStore(["pmc:PMC4710520"])
    reg = store.docs["ctgov:NCT01175902"]
    po_text = "Primary outcome | Intraocular Pressure (IOP), Period 1: Time frame: 4 weeks"
    reg.sections = reg.sections + (SimpleNamespace(name="Registered primary outcome",
                                                   path="protocolSection.outcomesModule.primaryOutcomes[0]",
                                                   text=po_text),)
    store.chunks.append(SimpleNamespace(doc_id="ctgov:NCT01175902", section_idx=1, start=0, end=len(po_text),
                                        text=po_text, prefix=""))
    plan = decompose(store, "What was the primary outcome of the trial reported in PMC4710520?")
    assert ("ctgov:NCT01175902", 1) in plan.fields and plan.steps[-1].name == "field"
    ans = answer(store, "What was the primary outcome of the trial reported in PMC4710520?")
    assert ans.claims and "primary outcome" in ans.claims[0].text.lower()


def test_short_extractive_claim_is_supported_by_quote():
    from parallax.generation.verify import claim_text
    from parallax.reasoning.evidence import Statement
    s = Statement("NONE", doc_id="ctgov:NCT01175902", kind="table", trials=frozenset({"NCT01175902"}),
                  context="Design | Design | Study type: INTERVENTIONAL | Masking")
    assert verify(claim_text(s), [s]).verdict == SUPPORTED


def test_value_question_sends_no_text_pairs_to_nli():
    from parallax.reasoning.evidence import examine
    store, ev = _evidence()
    calls = []
    fake = lambda p, h: calls.append(1) or {"entailment": 0.1, "neutral": 0.1, "contradiction": 0.8}
    examine(ev, Q, nli=fake)
    assert calls == []


# ---------------------------------------------------------------- holes found with Qwen 0.5B on dev (00:14)
def test_empty_and_fragment_statements_are_not_claims():
    _, ev = _evidence()
    assert verify("", ev).verdict == UNSUPPORTED
    assert verify("Retinal ischemia", ev).verdict == UNSUPPORTED


def test_bare_number_is_unsupported():
    _, ev = _evidence()
    assert verify("74.77", ev).verdict == UNSUPPORTED                    # not a statement
    chk = verify("The value was 74.77", ev)                               # words, but no scope
    assert chk.verdict == UNSUPPORTED and "without what it measures" in chk.note


def test_quote_must_cover_most_of_the_claim():
    from parallax.reasoning.evidence import Statement
    title = Statement("Bimatoprost 0.03%/timolol 0.5% preservative-free versus Ganfort for glaucoma",
                      doc_id="pmc:PMC1", trials=frozenset({"NCT01175902"}))
    padded = ('The primary outcome of the trial reported in "Bimatoprost 0.03%/timolol 0.5% preservative-free '
              'versus Ganfort for glaucoma" was that it showed no significant difference in efficacy and safety')
    assert verify(padded, [title]).verdict == UNSUPPORTED
    assert verify("PMC1: Bimatoprost 0.03%/timolol 0.5% preservative-free versus Ganfort for glaucoma",
                  [title]).verdict == SUPPORTED