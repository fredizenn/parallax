"""Qwen 0.5B smoke run on the DEV queries (single runs, not the evaluation; test stays untouched).

Run from the repo root:  python -m scripts.smoke_generate      (add "nli" for both NLI models)
Optional model path:      python -m scripts.smoke_generate nli --model C:\\path\\to\\Qwen2.5-0.5B-Instruct
"""
import json
import sys
from pathlib import Path

from parallax.chunker import TokenCounter
from parallax.generation.generate import MODEL, Generator, generated_answer
from parallax.retrieval.dense import MiniLMEncoder
from parallax.retrieval.store import Store

QUERIES = [json.loads(l)["query"] for l in open("eval/queries.jsonl", encoding="utf-8")
           if json.loads(l).get("split") == "dev"]


def main():
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else MODEL
    nli = text_nli = None
    if "nli" in sys.argv:
        from parallax.nlu.nli import NLI
        nli = NLI("models/nli") if Path("models/nli/config.json").exists() else NLI()
        text_nli = NLI()
    store = Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())
    prompt = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else "v2"
    gen = Generator(model, prompt=prompt)
    print(f"generator: {gen.name} on {gen.device}, prompt {prompt}, {len(QUERIES)} dev queries")
    gen("warm-up", ["warm-up"])                                  # CUDA warm-up, discarded (G protocol)
    kept = dropped = abst = 0
    for q in QUERIES:
        g = generated_answer(store, q, gen, nli=nli, text_nli=text_nli)
        print("=" * 100)
        print(f"Q: {q}")
        if g.abstained and not g.raw:
            print(f"  abstained before generation: {g.reason}")
            continue
        print(f"  raw output ({g.new_tokens} tokens, prompt {g.prompt_tokens}, {g.latency_ms:.0f} ms):\n"
              + "\n".join("    | " + l for l in g.raw.splitlines()))
        for s, c, chk in g.kept:
            print(f"  KEPT    {s}  {c} · {chk.verdict} by {chk.basis}")
        for s, c, chk in g.dropped:
            print(f"  DROPPED {s}  {c} · {chk.verdict} by {chk.basis}: {chk.note[:80]}")
        if g.abstained:
            abst += 1
            print(f"  abstained: {g.reason}")
        kept, dropped = kept + len(g.kept), dropped + len(g.dropped)
    print("=" * 100)
    print(f"generated statements kept {kept}, dropped by the verifier {dropped}; "
          f"abstained after generation on {abst} of {len(QUERIES)} queries")


if __name__ == "__main__":
    main()