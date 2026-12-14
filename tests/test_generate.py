"""F: prompt and output parsing for generation (no model needed)."""
from parallax.generation.generate import NOT_IN_EVIDENCE, build_messages, parse_statements


def test_prompt_numbers_the_evidence():
    msgs = build_messages("Q?", ["first span", "second span"])
    assert msgs[0]["role"] == "system" and "[1] first span\n[2] second span" in msgs[1]["content"]


def test_parse_statements_strips_bullets_and_citations():
    text = ("1. The registry reports 74.77 (11.45) for latanoprost in Period 1 [1].\n"
            "- The paper reports 79.77 ± 10.59 [2, 3]\n\n")
    assert parse_statements(text) == [
        ("The registry reports 74.77 (11.45) for latanoprost in Period 1", [1]),
        ("The paper reports 79.77 ± 10.59", [2, 3]),
    ]


def test_not_in_evidence_gives_no_statements():
    assert parse_statements(NOT_IN_EVIDENCE) == []


def test_v2_prompt_has_no_escape_hatch():
    from parallax.generation.generate import SYSTEMS
    assert NOT_IN_EVIDENCE in SYSTEMS["v1"] and NOT_IN_EVIDENCE not in SYSTEMS["v2"]