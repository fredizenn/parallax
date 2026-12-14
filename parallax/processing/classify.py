"""Automatic document classification (brief §4A), in two levels.

1. Source type (registry / paper / label): what kind of document an uploaded
   file is. TF-IDF + logistic regression on the first part of the text.
2. Paper type (research / review / other): free labels from the JATS
   article-type attribute (D11). Same model; small and imbalanced, so it is
   reported against a majority baseline with cross-validation, honestly.

Paper role (main / secondary) is NOT learned: 40 hand labels are too few.
It is a rule from the link review's own criteria, evaluated against the
hand labels (an independent check of the rule).

TF-IDF: weight(t, d) = tf(t, d) · idf(t), idf(t) = ln((1 + N) / (1 + df(t))) + 1
(scikit-learn's smoothed idf; sublinear tf = 1 + ln tf). Logistic regression
then learns one weight per term and class; class_weight="balanced" rescales
the loss so rare classes are not ignored.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from parallax.schema import Document

MAX_CHARS = 4000   # roughly what the first pages of an uploaded PDF give us

PAPER_TYPE = {"research-article": "research", "review-article": "review",
              "systematic-review": "review", "case-report": "other"}


def classifier_text(doc: Document) -> str:
    return " ".join(s.text for s in doc.sections)[:MAX_CHARS]


def paper_type_label(doc: Document) -> str:
    return PAPER_TYPE.get(doc.meta.get("article_type") or "", "other")


def make_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=50_000)),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def evaluate(texts: list[str], labels: list[str], seed: int = 0) -> dict:
    """Out-of-fold predictions (every document predicted by a model that never
    saw it), compared with a majority-class baseline."""
    counts = {c: labels.count(c) for c in set(labels)}
    folds = max(2, min(5, min(counts.values())))   # stratified folds need >= folds docs per class
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    y = np.array(labels)
    pred = cross_val_predict(make_model(), texts, y, cv=cv)
    base = cross_val_predict(DummyClassifier(strategy="most_frequent"), texts, y, cv=cv)
    classes = sorted(counts)
    return {
        "n": len(labels), "counts": counts, "folds": folds,
        "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
        "baseline_accuracy": accuracy_score(y, base),
        "baseline_macro_f1": f1_score(y, base, average="macro", zero_division=0),
        "classes": classes, "confusion": confusion_matrix(y, pred, labels=classes).tolist(),
        "predictions": pred.tolist(),
    }


def train(texts: list[str], labels: list[str]) -> Pipeline:
    return make_model().fit(texts, labels)


# ---------- paper role: rule, checked against the hand labels ----------

SECONDARY_CUES = re.compile(
    r"post[- ]hoc|pooled|subgroup|sub-?analysis|secondary analysis|reported previously|"
    r"previously reported|design and baseline|case report|we report a (?:research )?subject", re.I)


def paper_role_rule(doc: Document) -> str:
    """'secondary' if the title or abstract says the paper re-analyses or only
    partly reports a trial; otherwise 'main'."""
    head = " ".join(s.text for s in doc.sections if s.kind in ("title", "abstract"))
    return "secondary" if SECONDARY_CUES.search(head) else "main"