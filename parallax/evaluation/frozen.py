"""Test-split freeze (eval_spec §4, D28).

The hash covers the exact bytes of every `test` line in eval/queries.jsonl and
eval/gold.jsonl, in file order. `assert_frozen()` is called by experiments/run_eval.py
before anything runs: if a test line changed after the freeze, evaluation refuses.
"""
import hashlib
import json
from pathlib import Path


def test_hash(eval_dir: Path = Path("eval")) -> tuple[str, int]:
    h = hashlib.sha256()
    test_ids = set()
    with (eval_dir / "queries.jsonl").open("rb") as f:
        for line in f:
            if line.strip() and json.loads(line)["split"] == "test":
                h.update(line)
                test_ids.add(json.loads(line)["id"])
    with (eval_dir / "gold.jsonl").open("rb") as f:
        for line in f:
            if line.strip() and json.loads(line)["id"] in test_ids:
                h.update(line)
    return h.hexdigest(), len(test_ids)


def read_frozen(eval_dir: Path = Path("eval")) -> dict:
    out = {}
    for line in (eval_dir / "FROZEN.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            k, v = line.split(None, 1)
            out[k] = v.strip()
    return out


def assert_frozen(eval_dir: Path = Path("eval")) -> str:
    frozen = read_frozen(eval_dir)
    digest, n = test_hash(eval_dir)
    if digest != frozen["sha256"] or n != int(frozen["n_test"]):
        raise RuntimeError(
            f"Test split changed since freeze: sha256 {digest[:12]}… (n={n}) vs "
            f"FROZEN.txt {frozen['sha256'][:12]}… (n={frozen['n_test']}). Refusing to evaluate.")
    return digest
