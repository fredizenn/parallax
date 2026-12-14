"""C: intent training data generation (no model needed)."""
import random

from training.train_intent import TEMPLATES, fill

SLOTS = {"nct": ["NCT00000001"], "drug": ["latanoprost", "timolol"], "outcome": ["Intraocular Pressure (IOP)"],
         "pmc": ["PMC1"], "year": ["2010"], "years": ["5"]}


def test_every_type_has_templates_and_fills_all_slots():
    rows = fill(TEMPLATES, SLOTS, random.Random(0), per_template=3)
    assert {l for _, l in rows} == set(TEMPLATES)
    assert not any("{" in q for q, _ in rows)


def test_drug2_differs_from_drug():
    rows = fill({"relationship": ["Which trials compared {drug} with {drug2}?"]}, SLOTS, random.Random(0), 20)
    assert all(q.split(" compared ")[1].split(" with ")[0] != q.split(" with ")[1].rstrip("?") for q, _ in rows)