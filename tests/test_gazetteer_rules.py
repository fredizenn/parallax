"""Registry forms must name a known drug (D20 revised, F-08); one drug has one norm (F-18).

The intervention names and otherNames below are the REAL strings found in the
corpus on 14 Dec (REPL audit of data/index/flat). Only the trial IDs are stand-ins,
and each record is cut down to the one intervention that matters.
"""
import json
from types import SimpleNamespace

from parallax.processing.entities import build_gazetteer, extract_section

SEEDS = ["latanoprost", "latanoprostene bunod", "travoprost", "bimatoprost", "tafluprost", "timolol",
         "brimonidine", "dorzolamide", "brinzolamide", "netarsudil", "omidenepag"]


def _trial(doc_id, name, others, kind="DRUG"):
    return SimpleNamespace(doc_id=doc_id,
                           meta={"interventions": [{"type": kind, "name": name, "other_names": others}]})


TOPICAL_DROPS = _trial("T1", "Standard post-operative topical drops",
                       ["Glaucoma", "Drops", "Standard of care", "Oral", "Corticosteroid",
                        "Polymyxin B", "Trimethoprim"])
G2TR = _trial("T2", "G2-TR intraocular implant containing travoprost", ["Group"])
FIXED = _trial("T3", "Fixed combination", ["Bimatoprost-timolol combination"])
AR = _trial("T4", "AR-13324 Ophthalmic Solution", ["Netarsudil"])
XALATAN = _trial("T5", "Latanoprost", ["Xalatan"])


def _gaz():
    return build_gazetteer(SEEDS, [TOPICAL_DROPS, G2TR, FIXED, AR, XALATAN])


def test_intervention_without_known_drug_is_rejected_entirely():
    g = _gaz()
    forms = ["standard post-operative topical drops", "glaucoma", "drops", "standard of care",
             "oral", "corticosteroid", "polymyxin b", "trimethoprim"]
    assert not [f for f in forms if f in g.norm]
    assert all(f in g.rejected for f in forms)


def test_generic_synonym_of_real_drug_is_stopped():
    g = _gaz()
    assert "group" not in g.norm and "group" in g.rejected
    assert g.norm["g2-tr intraocular containing travoprost"] == "travoprost"


def test_generic_intervention_name_does_not_become_canonical():
    g = _gaz()
    assert "fixed combination" not in g.norm
    assert g.norm["bimatoprost-timolol combination"] == "bimatoprost/timolol"


def test_product_code_is_kept_and_joins_its_generic():
    g = _gaz()
    assert g.norm["ar-13324"] == "netarsudil"       # the record lists Netarsudil as its other name
    assert g.norm["netarsudil"] == "netarsudil"


def test_brand_synonym_normalises_to_generic():
    g = _gaz()
    assert g.norm["xalatan"] == "latanoprost"
    assert g.synonyms == {"xalatan": "latanoprost"}   # the only rule-(c) form here


def test_generic_question_has_no_drug_entities():
    g = _gaz()
    pat = g.pattern()
    q = "Which eye drops caused the least redness in glaucoma?"
    assert [e for e in extract_section(q, 0, pat, g) if e.label == "DRUG"] == []
    drugs = [e.norm for e in extract_section("Latanoprost versus Xalatan in a control group", 0, pat, g)
             if e.label == "DRUG"]
    assert drugs == ["latanoprost", "latanoprost"]


# ---------- F-18: one drug, one norm (real strings from the 14 Dec rule-(c) audit) ----------

def test_trademark_signs_and_brand_spellings_share_the_generic_norm():
    g = build_gazetteer(SEEDS, [_trial("T6", "Latanoprost (Xalatan®)", ["Xalatan®", "Xalatan™"])])
    assert g.norm["xalatan"] == "latanoprost"
    assert g.norm["latanoprost (xalatan"] == "latanoprost"
    text = "Xalatan® once daily; Xalatan and latanoprost"
    assert {e.norm for e in extract_section(text, 0, g.pattern(), g) if e.label == "DRUG"} == {"latanoprost"}


def test_combination_norm_is_sorted_and_spelling_independent():
    g = build_gazetteer(SEEDS, [
        _trial("T7", "Fixed combination of dorzolamide timolol", ["Cosopt®"]),
        _trial("T8", "Brinzolamide/Brimonidine", ["Simbrinza®"]),
        _trial("T9", "Timolol BID", [])])
    assert g.norm["cosopt"] == "dorzolamide/timolol"
    assert g.norm["fixed combination of dorzolamide timolol"] == "dorzolamide/timolol"
    assert g.norm["simbrinza"] == "brimonidine/brinzolamide"
    assert g.norm["timolol bid"] == "timolol"


def test_vehicle_keeps_its_own_norm():
    g = build_gazetteer(SEEDS, [_trial("T10", "Latanoprost vehicle", [])])
    assert g.norm["latanoprost vehicle"] == "latanoprost vehicle"
    ents = [e.norm for e in extract_section("Latanoprost vehicle was given", 0, g.pattern(), g)]
    assert ents == ["latanoprost vehicle"]


def test_audited_generic_synonyms_are_stopped():
    g = build_gazetteer(SEEDS, [
        _trial("T11", "Timolol-dorzolamide (glaucoma drops)", ["Glaucoma drops", "Timol"]),
        _trial("T12", "Travatan® PQ (travoprost with PQ)", ["Prostaglandin analogue"]),
        _trial("T13", "AR-12286", ["Rho-kinase inhibitor"]),
        _trial("T14", "Bimatoprost ; Hypromellose", ["Gen Teal® Mild"]),
        _trial("T15", "Latanoprost", ["Habitual prostaglandin monotherapy"])])
    for f in ["glaucoma drops", "timol", "prostaglandin analogue", "rho-kinase inhibitor",
              "gen teal mild", "habitual prostaglandin monotherapy"]:
        assert f not in g.norm and f in g.rejected
    assert g.norm["timolol-dorzolamide (glaucoma drops"] == "dorzolamide/timolol"


def test_components_listed_as_separate_names_are_united():
    """Real record (PRO-122): the first-name rule mapped Krytantek PF to timolol alone."""
    pro122 = _trial("T16", "PRO-122", ["timolol 0.5%", "brimonidine 0.2%", "dorzolamide 2%",
                                       "Krytantek PF", "Krytantek Ofteno® Preservative Free"])
    pro179 = _trial("T17", "PRO 179", ["PRO-179", "Bristrio®", "Travoprost 0.004% ophthalmic solution"])
    g = build_gazetteer(SEEDS, [pro122, pro179])
    assert g.norm["krytantek pf"] == "brimonidine/dorzolamide/timolol"
    assert g.norm["pro-122"] == "brimonidine/dorzolamide/timolol"
    assert g.norm["bristrio"] == "travoprost"          # the record itself lists travoprost


def test_openfda_comma_combination_is_split(tmp_path):
    """openFDA writes Combigan's generic with a comma; the comma survived as one 'generic'
    ('brimonidine , timolol') until known generics were split on commas too."""
    label = {"openfda": {"generic_name": ["BRIMONIDINE TARTRATE, TIMOLOL MALEATE"],
                         "brand_name": ["Combigan"]}}
    (tmp_path / "combigan.json").write_text(json.dumps(label), encoding="utf-8")
    g = build_gazetteer(SEEDS, [], tmp_path)
    assert g.norm["combigan"] == "brimonidine/timolol"
    assert not [v for v in g.norm.values() if "," in v]


def _label(tmp_path, name, generic, brands):
    (tmp_path / f"{name}.json").write_text(
        json.dumps({"openfda": {"generic_name": [generic], "brand_name": brands}}), encoding="utf-8")


def test_openfda_salt_and_form_words_reduce_to_the_seed_generic(tmp_path):
    """F-19: openFDA generic names were themselves 'known generics', so these never reduced."""
    _label(tmp_path, "xe", "TIMOLOL MALEATE ophthalmic gel forming solution", ["Timoptic-XE"])
    _label(tmp_path, "usp", "Travoprost USP", ["Travoprost"])
    _label(tmp_path, "typo", "Tafluprost opthalmic", ["Zioptan"])
    g = build_gazetteer(SEEDS, [], tmp_path)
    assert g.norm["timolol forming"] == "timolol"
    assert g.norm["timoptic-xe"] == "timolol"
    assert g.norm["travoprost usp"] == "travoprost"
    assert g.norm["zioptan"] == "tafluprost"


def test_openfda_combination_without_separator_is_split(tmp_path):
    _label(tmp_path, "cosopt", "DORZOLAMIDE HYDROCHLORIDE TIMOLOL MALEATE", ["Cosopt"])
    g = build_gazetteer(SEEDS, [], tmp_path)
    assert g.norm["cosopt"] == "dorzolamide/timolol"
    assert g.norm["dorzolamide timolol"] == "dorzolamide/timolol"