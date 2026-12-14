"""C: NLI models behind one interface, used by E as ``nli(premise, hypothesis)``.

* Baseline: facebook/bart-large-mnli (the course MiniHackathon model, D7).
* Fine-tuned: the checkpoint from training/finetune_nli.py (same interface).

Returns {"entailment": p, "neutral": p, "contradiction": p}. Results are cached:
E asks about the same pair more than once.
"""
from __future__ import annotations

from functools import lru_cache

BASELINE = "facebook/bart-large-mnli"
LABELS = ("entailment", "neutral", "contradiction")


def label_map(id2label: dict) -> dict:
    """Model output index -> our label, from the model's own config (never by position).

    BART-MNLI: {0: 'contradiction', 1: 'neutral', 2: 'entailment'}; other
    checkpoints use 'ENTAILMENT', 'LABEL_0' etc., so a mismatch fails loudly.
    """
    out = {}
    for i, name in id2label.items():
        n = str(name).lower()
        match = [lab for lab in LABELS if n.startswith(lab[:7])]
        if len(match) != 1:
            raise ValueError(f"cannot map NLI label {name!r} (index {i}); expected one of {LABELS}")
        out[int(i)] = match[0]
    if sorted(out.values()) != sorted(LABELS):
        raise ValueError(f"NLI model labels {id2label} do not cover {LABELS}")
    return out


class NLI:
    """``NLI()`` loads the baseline; ``NLI("models/nli")`` loads the fine-tuned checkpoint."""

    def __init__(self, model: str = BASELINE, device: str | None = None, max_length: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        self.labels = label_map(self.model.config.id2label)
        self.max_length = max_length
        self.name = model
        self._cached = lru_cache(maxsize=50_000)(self._predict)

    def _predict(self, premise: str, hypothesis: str) -> tuple:
        enc = self.tokenizer(premise, hypothesis, truncation=True, max_length=self.max_length,
                             return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0].tolist()
        return tuple(sorted((self.labels[i], p) for i, p in enumerate(probs)))

    def __call__(self, premise: str, hypothesis: str) -> dict:
        return dict(self._cached(premise, hypothesis))