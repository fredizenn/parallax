"""F / G: Qwen2.5-0.5B-Instruct phrasing over verified evidence (D1 revised: 1.5B cut 23:45).

The template answer (D2) stays the primary path. Generation is the ablation and the
verifier's real test: every generated statement goes through verify() exactly like a
template claim; supported statements are kept, the rest dropped and counted.

Fixed prompt, greedy decoding (no sampling), so runs are reproducible.
Evidence in = the template claims (quoted spans with their attributes), numbered.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from parallax.generation.templates import answer as template_answer
from parallax.generation.verify import SUPPORTED, verify
from parallax.reasoning.decompose import statements_of

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NOT_IN_EVIDENCE = "NOT IN EVIDENCE"
# v1 (14-15 Dec 00:09): the 0.5B model answered NOT IN EVIDENCE on all 4 answerable
# questions (took the escape hatch). Kept for the record.
SYSTEM_V1 = ("You answer questions about clinical trials using ONLY the numbered evidence. "
          "Write at most 4 short statements, one per line. End each statement with the numbers "
          "of the evidence it uses in brackets, like [1] or [1, 2]. Copy every number exactly as "
          "written in the evidence, with its group, timepoint and period. If two evidence items "
          "disagree, say so and give both values. If the evidence does not answer the question, "
          f"write only: {NOT_IN_EVIDENCE}")
# v2: no escape hatch. Unanswerable questions never reach the generator (E's MISSING
# makes the system abstain first), so the model only rephrases verified evidence.
# Revised on design grounds; checked on DEV queries only (test stays untouched).
SYSTEM_V2 = ("Rewrite the numbered evidence as a short answer to the question, in at most 4 "
             "sentences, one per line. Use only the evidence. Copy every number exactly, with its "
             "group, timepoint and period. End each sentence with the evidence numbers in brackets, "
             "like [1]. If evidence items give different values, give both.")
SYSTEMS = {"v1": SYSTEM_V1, "v2": SYSTEM_V2}
SYSTEM = SYSTEM_V2
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def build_messages(query: str, evidence: list[str], system: str = SYSTEM) -> list[dict]:
    numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(evidence, 1))
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Question: {query}\n\nEvidence:\n{numbered}"}]


def parse_statements(text: str) -> list[tuple[str, list[int]]]:
    """Generated text -> [(statement without citations, cited evidence numbers)]."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line or NOT_IN_EVIDENCE in line.upper():
            continue
        cites = [int(n) for m in _CITE.findall(line) for n in m.split(",")]
        out.append((_CITE.sub("", line).strip().rstrip(" ."), cites))
    return out


@dataclass
class Generated:
    query: str
    raw: str = ""
    kept: list = field(default_factory=list)        # (statement, cites, Check)
    dropped: list = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    new_tokens: int = 0


class Generator:
    def __init__(self, model: str = MODEL, device: str | None = None, max_new_tokens: int = 160,
                 prompt: str = "v2"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device).eval()
        self.name, self.max_new_tokens, self.prompt = model, max_new_tokens, prompt

    def __call__(self, query: str, evidence: list[str]) -> tuple[str, int, int, float]:
        """-> (text, prompt tokens, new tokens, milliseconds)"""
        prompt = self.tok.apply_chat_template(build_messages(query, evidence, SYSTEMS[self.prompt]), tokenize=False,
                                              add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        new = out[0][enc["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), enc["input_ids"].shape[1], len(new), ms


def generated_answer(store, query: str, gen: Generator, nli=None, text_nli=None, k: int = 6) -> Generated:
    """Template evidence (D + E + verified claims) -> Qwen statements -> verifier."""
    base = template_answer(store, query, nli=nli, max_claims=k, text_nli=text_nli)
    g = Generated(query)
    if base.abstained:
        g.abstained, g.reason = True, base.reason
        return g
    evidence_texts = [c.text for c in base.claims][:k]
    g.raw, g.prompt_tokens, g.new_tokens, g.latency_ms = gen(query, evidence_texts)
    evidence = statements_of(store, base.plan)
    for stmt, cites in parse_statements(g.raw):
        check = verify(stmt, evidence, nli)
        (g.kept if check.verdict == SUPPORTED else g.dropped).append((stmt, cites, check))
    if not g.kept:
        g.abstained = True
        g.reason = ("the model said the evidence does not answer it" if NOT_IN_EVIDENCE in g.raw.upper()
                    else "no generated statement could be verified")
    return g