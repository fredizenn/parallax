"""C: full fine-tune of a small NLI cross-encoder on the scope-aware pairs (D7).

Run from the repo root (after training.make_nli_pairs):
    python -m training.finetune_nli                 # train, evaluate before/after, save models/nli
    python -m training.finetune_nli --baseline      # also score BART-MNLI on the val pairs

Model: cross-encoder/nli-MiniLM2-L6-H768 (6 layers, MNLI/SNLI-trained), so the
comparison is (a) BART-MNLI baseline, (b) the same small model zero-shot,
(c) after fine-tuning. (b) vs (c) isolates what fine-tuning adds.
Plain PyTorch loop (D17): AdamW, linear warm-up/decay, fp16 autocast on CUDA.
Val = trials never seen in training (split by trial). Eval trials were excluded
when the pairs were made. Results -> results/nli_finetune.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

BASE = "cross-encoder/nli-MiniLM2-L6-H768"
# Documented label order of the sentence-transformers NLI cross-encoders, used
# only if the checkpoint's config has unnamed labels (LABEL_0 ...).
DOCUMENTED = {0: "contradiction", 1: "entailment", 2: "neutral"}
LABELS = ("entailment", "neutral", "contradiction")
DATA = Path("data/nli")
OUT = Path("models/nli")
RESULTS = Path("results/nli_finetune.json")


def load(name):
    return [json.loads(l) for l in open(DATA / f"pairs_{name}.jsonl", encoding="utf-8")]


def label_index(config) -> dict:
    """our label -> model output index."""
    from parallax.nlu.nli import label_map
    try:
        idx = label_map(config.id2label)
    except ValueError:
        idx = DOCUMENTED
        config.id2label = dict(DOCUMENTED)
        config.label2id = {v: k for k, v in DOCUMENTED.items()}
    return {lab: i for i, lab in idx.items()}


def metrics(gold, pred) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {"accuracy": round(accuracy_score(gold, pred), 4),
            "macro_f1": round(f1_score(gold, pred, labels=list(LABELS), average="macro"), 4),
            "per_class_f1": dict(zip(LABELS, [round(x, 4) for x in
                                              f1_score(gold, pred, labels=list(LABELS), average=None)])),
            "confusion (rows gold E/N/C, cols pred)": confusion_matrix(gold, pred, labels=list(LABELS)).tolist(),
            "n": len(gold)}


def predict(model, tok, rows, idx, device, batch=64):
    import torch
    inv = {i: lab for lab, i in idx.items()}
    preds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            b = rows[i:i + batch]
            enc = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], truncation=True,
                      max_length=256, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logits = model(**enc).logits
            preds += [inv[int(k)] for k in logits.argmax(-1).tolist()]
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--baseline", action="store_true", help="also score BART-MNLI on val")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = load("train"), load("val")
    print(f"train {len(train)} pairs, val {len(val)} pairs, device {device}")
    gold = [r["label"] for r in val]
    report = {"base_model": BASE, "train_pairs": len(train), "val_pairs": len(val), "args": vars(args)}

    if args.baseline:
        from parallax.nlu.nli import NLI
        bart = NLI()
        t0 = time.perf_counter()
        pred = []
        for r in val:
            probs = bart(r["premise"], r["hypothesis"])
            pred.append(max(probs, key=probs.get))
        report["bart_mnli"] = metrics(gold, pred) | {"seconds": round(time.perf_counter() - t0, 1)}
        print(f"BART-MNLI (baseline): {report['bart_mnli']}")
        del bart
        torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE).to(device)
    idx = label_index(model.config)
    print(f"label index: {idx}")

    report["zero_shot"] = metrics(gold, predict(model, tok, val, idx, device))
    print(f"{BASE} zero-shot: {report['zero_shot']}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, report["epochs"] = -1.0, []
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        total = 0.0
        for i in range(0, len(train), args.batch):
            b = train[i:i + args.batch]
            enc = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], truncation=True,
                      max_length=256, padding=True, return_tensors="pt").to(device)
            y = torch.tensor([idx[r["label"]] for r in b], device=device)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(b)
        m = metrics(gold, predict(model, tok, val, idx, device))
        m |= {"epoch": ep, "train_loss": round(total / len(train), 4)}
        report["epochs"].append(m)
        print(f"epoch {ep}: {m}")
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            OUT.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
            print(f"  saved -> {OUT}/ (best macro-F1 {best})")
    report["train_seconds"] = round(time.perf_counter() - t_train, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2))
    print(f"results -> {RESULTS}")


if __name__ == "__main__":
    main()