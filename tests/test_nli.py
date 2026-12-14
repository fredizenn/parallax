"""NLI label mapping (the model itself is checked in the smoke run, not here)."""
import pytest

from parallax.nlu.nli import label_map


def test_bart_mnli_labels_map_by_name_not_position():
    assert label_map({0: "contradiction", 1: "neutral", 2: "entailment"}) == \
        {0: "contradiction", 1: "neutral", 2: "entailment"}
    assert label_map({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})[0] == "entailment"


def test_unnamed_labels_fail_loudly():
    with pytest.raises(ValueError):
        label_map({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})