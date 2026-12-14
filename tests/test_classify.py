"""Tests for document classification and the paper-role rule."""
from pathlib import Path

from parallax.parsers.jats import load_jats
from parallax.processing.classify import evaluate, paper_role_rule, paper_type_label, train
from parallax.schema import Document, Section

FIX = Path(__file__).parent / "fixtures"


def paper(title, abstract, article_type="research-article"):
    return Document("pmc:PMC1", "pmc", title, None,
                    [Section("Title", "t", "title", title), Section("Abstract", "a", "abstract", abstract)],
                    meta={"article_type": article_type})


def test_paper_role_rule():
    assert paper_role_rule(paper("Post-Hoc Analysis of MERCURY-2", "x")) == "secondary"
    assert paper_role_rule(paper("Pooled Efficacy/Safety Analysis", "x")) == "secondary"
    assert paper_role_rule(paper("Design and Baseline Characteristics", "x")) == "secondary"
    assert paper_role_rule(load_jats(FIX / "PMC4710520.xml")) == "main"


def test_paper_type_labels():
    assert paper_type_label(paper("t", "a", "systematic-review")) == "review"
    assert paper_type_label(paper("t", "a", "case-report")) == "other"
    assert paper_type_label(paper("t", "a", None)) == "other"


def test_evaluate_beats_baseline_on_separable_data():
    texts = [f"randomized trial intraocular pressure patients {i}" for i in range(20)] + \
            [f"label dosage administration warnings {i}" for i in range(20)]
    labels = ["paper"] * 20 + ["label"] * 20
    r = evaluate(texts, labels)
    assert r["accuracy"] == 1.0 and r["baseline_accuracy"] == 0.5
    assert len(r["predictions"]) == 40


def test_trained_model_predicts():
    texts = ["registry outcome measure time frame"] * 5 + ["indications and usage dosage"] * 5
    m = train(texts, ["registry"] * 5 + ["label"] * 5)
    assert m.predict(["dosage and indications for use"])[0] == "label"