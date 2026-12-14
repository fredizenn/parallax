"""C: trained query-type classifier, a drop-in for Store.query_typer (D7).

    from parallax.nlu.intent import IntentClassifier
    store.query_typer = IntentClassifier()          # replaces fusion.rule_query_type

Encodes the query with all-MiniLM-L6-v2 (the same model as dense retrieval) and
applies the logistic regression from training/train_intent.py.
"""
from __future__ import annotations

from pathlib import Path

MODEL = Path("models/intent.joblib")


class IntentClassifier:
    def __init__(self, model_path: Path = MODEL, encoder=None):
        import joblib
        self.clf = joblib.load(model_path)
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.encoder = encoder

    def __call__(self, query: str) -> str:
        x = self.encoder.encode([query], normalize_embeddings=True)
        return str(self.clf.predict(x)[0])