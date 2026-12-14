"""Evaluation on the FROZEN test split (brief §5, §4G). Refuses to run if the test hash changed.

Run from the repo root (laptop plugged in, best-performance power mode, G protocol):
    python -m experiments.run_eval retrieval          # 6 modes: recall@3/5/10, MRR, nDCG@10, CIs, latency
    python -m experiments.run_eval index              # flat vs HNSW (rebuild HNSW first: build_index hnsw)
    python -m experiments.run_eval answers            # template answers + verifier on perturbed claims
    python -m experiments.run_eval answers qwen       # + Qwen 0.5B at context k = 3, 6, 10
Results -> results/eval_<part>.json and per-query rows -> results/eval_<part>_rows.jsonl.
Latency: a warm-up call is discarded; medians over the queries (single pass each).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from parallax.evaluation.bootstrap import mean_ci, paired_diff_ci
from parallax.evaluation.metrics import doc_ranking, mrr, ndcg_at, norm_id, recall_at

MODES = ["bm25", "dense", "entity", "linear", "rrf", "adaptive"]
RESULTS = Path("results")


def load_test():
    from parallax.evaluation.frozen import assert_frozen
    assert_frozen()
    q = {r["id"]: r for r in map(json.loads, open("eval/queries.jsonl", encoding="utf-8"))}
    g = {r["id"]: r for r in map(json.loads, open("eval/gold.jsonl", encoding="utf-8"))}
    test = [dict(q[i], gold=g[i]) for i in q if q[i].get("split") == "test"]
    print(f"test queries: {len(test)} {dict(Counter(r['type'] for r in test))}")
    return test


def load_store(path="data/index/flat"):
    from parallax.chunker import TokenCounter
    from parallax.retrieval.dense import MiniLMEncoder
    from parallax.retrieval.store import Store
    return Store.load(path, counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())


def gold_docs(r) -> set:
    g = r["gold"]
    docs = g.get("gold_docs") or [e["doc_id"] for e in g.get("evidence", [])]
    return {norm_id(d) for d in docs}


def fmt(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def save(name, summary, rows):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"eval_{name}.json").write_text(json.dumps(summary, indent=2, default=str))
    with open(RESULTS / f"eval_{name}_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
    print(f"-> results/eval_{name}.json, results/eval_{name}_rows.jsonl")


# --------------------------------------------------------------------------- retrieval
def part_retrieval(test):
    store = load_store()
    qs = [r for r in test if gold_docs(r)]
    print(f"retrieval: {len(qs)} test queries with gold documents (unanswerable ones without gold docs skipped)")
    for m in MODES:
        store.search("warm-up query latanoprost NCT01175902", m, 10)          # discarded
    rows, per = [], defaultdict(lambda: defaultdict(list))
    for r in qs:
        gold = gold_docs(r)
        for m in MODES:
            t0 = time.perf_counter()
            res = store.search(r["query"], m, 10)
            ms = (time.perf_counter() - t0) * 1000
            ranked = doc_ranking(res["results"])
            row = {"id": r["id"], "type": r["type"], "hn": r.get("hard_negative", False), "mode": m, "ms": ms,
                   "r@3": recall_at(ranked, gold, 3), "r@5": recall_at(ranked, gold, 5),
                   "r@10": recall_at(ranked, gold, 10), "mrr": mrr(ranked, gold), "ndcg@10": ndcg_at(ranked, gold, 10),
                   "top3": ranked[:3], "gold": sorted(gold)}
            rows.append(row)
            for k in ("r@3", "r@5", "r@10", "mrr", "ndcg@10", "ms"):
                per[m][k].append(row[k])
    summary = {"n": len(qs), "modes": {}}
    print(f"\n| mode | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | median ms |\n|---|---|---|---|---|---|---|")
    for m in MODES:
        s = {k: mean_ci(per[m][k]) for k in ("r@3", "r@5", "r@10", "mrr", "ndcg@10")}
        s["median_ms"] = statistics.median(per[m]["ms"])
        summary["modes"][m] = s
        print(f"| {m} | " + " | ".join(fmt(*s[k]) for k in ("r@3", "r@5", "r@10", "mrr", "ndcg@10"))
              + f" | {s['median_ms']:.0f} |")
    for metric in ("mrr", "r@10"):
        d = paired_diff_ci(per["adaptive"][metric], per["linear"][metric])
        summary[f"adaptive_minus_linear_{metric}"] = d
        print(f"adaptive − linear (course baseline) {metric}: {fmt(*d)}  (CI excluding 0 = a real difference)")
    by_type = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_type[row["type"]][row["mode"]].append(row["r@10"])
    summary["recall@10_by_type"] = {t: {m: sum(v) / len(v) for m, v in d.items()} for t, d in by_type.items()}
    print("\nrecall@10 by query type (linear → adaptive):")
    for t, d in sorted(by_type.items()):
        print(f"  {t:<13} n={len(d['linear'])}: {sum(d['linear'])/len(d['linear']):.2f} → "
              f"{sum(d['adaptive'])/len(d['adaptive']):.2f}")
    save("retrieval", summary, rows)


# --------------------------------------------------------------------------- flat vs HNSW
def part_index(test):
    flat, hnsw = load_store("data/index/flat"), load_store("data/index/hnsw")
    for s in (flat, hnsw):
        s.search("warm-up", "dense", 50)
    rows, overlap, ms_f, ms_h = [], [], [], []
    for r in test:
        t0 = time.perf_counter(); a = flat.search(r["query"], "dense", 50); ms_f.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); b = hnsw.search(r["query"], "dense", 50); ms_h.append((time.perf_counter() - t0) * 1000)
        fa = {h["chunk_id"] for h in a["results"]}
        fb = {h["chunk_id"] for h in b["results"]}
        ov = len(fa & fb) / len(fa) if fa else float("nan")
        overlap.append(ov)
        rows.append({"id": r["id"], "recall@50_vs_flat": ov, "flat_ms": ms_f[-1], "hnsw_ms": ms_h[-1]})
    summary = {"hnsw_recall@50_vs_flat": mean_ci(overlap), "flat_median_ms": statistics.median(ms_f),
               "hnsw_median_ms": statistics.median(ms_h), "n": len(test)}
    print(f"HNSW recall@50 against exact flat search: {fmt(*summary['hnsw_recall@50_vs_flat'])}; "
          f"dense search median {summary['flat_median_ms']:.1f} ms (flat) vs {summary['hnsw_median_ms']:.1f} ms (HNSW)")
    save("index", summary, rows)


# --------------------------------------------------------------------------- answers, verifier, Qwen
def _gold_values(r):
    from parallax.reasoning.evidence import extract_values
    g = r["gold"]
    text = " ".join([g.get("answer", "")] + [s.get("text", "") for s in g.get("statements", [])])
    return list(extract_values(text))


def _value_recall(gold_vals, texts):
    from parallax.reasoning.evidence import extract_values, values_equal
    if not gold_vals:
        return float("nan")
    got = [v for t in texts for v in extract_values(t)]
    return sum(any(values_equal(g, v) for v in got) for g in gold_vals) / len(gold_vals)


def _should_abstain(r):
    labels = {s.get("label", "") for s in r["gold"].get("statements", [])}
    return bool(r["type"] == "unanswerable" or (labels and labels <= {"MISSING"}))


def part_answers(test, qwen=False, ks=(3, 6, 10)):
    from parallax.generation.templates import answer
    from parallax.generation.verify import SUPPORTED, perturb, verify
    from parallax.nlu.nli import NLI
    from parallax.reasoning.decompose import statements_of
    store = load_store()
    nli = NLI("models/nli") if Path("models/nli/config.json").exists() else NLI()
    text_nli = NLI()
    gen = None
    if qwen:
        from parallax.generation.generate import Generator, parse_statements
        gen = Generator()
        gen("warm-up", ["warm-up"])
    answer(store, "warm-up NCT01175902", nli=nli, text_nli=text_nli)
    rows, caught, total, false_rej, originals = [], Counter(), Counter(), 0, 0
    qrows = []
    for r in test:
        t0 = time.perf_counter()
        ans = answer(store, r["query"], nli=nli, text_nli=text_nli, max_claims=10)
        ms = (time.perf_counter() - t0) * 1000
        gold_vals = _gold_values(r)
        texts = [c.text for c in ans.claims]
        cited = {norm_id(s.doc_id) for c in ans.claims for s in c.refs}
        row = {"id": r["id"], "type": r["type"], "hn": r.get("hard_negative", False), "ms": ms,
               "abstained": ans.abstained, "should_abstain": _should_abstain(r),
               "value_recall": _value_recall(gold_vals, texts[:6]),
               "gold_doc_cited": bool(cited & gold_docs(r)) if gold_docs(r) else None,
               "labels": [c.label for c in ans.claims],
               "gold_labels": [s.get("label") for s in r["gold"].get("statements", [])],
               "dropped": len(ans.dropped), "retried": ans.retried}
        rows.append(row)
        if not ans.abstained:                         # verifier: perturb rule-checked claims
            ev = statements_of(store, ans.plan)
            for c in ans.claims[:6]:
                if c.check.basis != "rule":
                    continue
                originals += 1
                false_rej += verify(c.text, ev, nli).verdict != SUPPORTED
                for kind, bad in perturb(c.text, ev):
                    total[kind] += 1
                    caught[kind] += verify(bad, ev, nli).verdict != SUPPORTED
        if gen is not None and not ans.abstained:
            ev = statements_of(store, ans.plan)
            for k in ks:
                raw, p_tok, n_tok, g_ms = gen(r["query"], texts[:k])
                kept, dropped = [], []
                for stmt, _ in parse_statements(raw):
                    (kept if verify(stmt, ev, nli).verdict == SUPPORTED else dropped).append(stmt)
                qrows.append({"id": r["id"], "type": r["type"], "k": k, "prompt_tokens": p_tok, "new_tokens": n_tok,
                              "ms": g_ms, "kept": len(kept), "dropped": len(dropped),
                              "value_recall_kept": _value_recall(gold_vals, kept), "raw": raw})
        print(f"  {r['id']:<10} {r['type']:<13} abstained={ans.abstained!s:<5} claims={len(ans.claims)} "
              f"value_recall={row['value_recall']}")

    def rate(pred):
        v = [pred(x) for x in rows]
        v = [x for x in v if x is not None]
        return mean_ci([float(x) for x in v]) if v else (float("nan"),) * 3

    ans_rows = [x for x in rows if not x["should_abstain"]]
    summary = {
        "n": len(rows),
        "abstention_correct_on_unanswerable": rate(lambda x: x["abstained"] if x["should_abstain"] else None),
        "answered_when_answerable": rate(lambda x: (not x["abstained"]) if not x["should_abstain"] else None),
        "gold_value_recall": mean_ci([x["value_recall"] for x in ans_rows]),
        "gold_doc_cited": rate(lambda x: x["gold_doc_cited"] if x["gold_doc_cited"] is not None
                               and not x["should_abstain"] else None),
        "median_ms": statistics.median(x["ms"] for x in rows),
        "verifier_perturbed_caught": {k: f"{caught[k]}/{total[k]}" for k in total},
        "verifier_originals_wrongly_rejected": f"{false_rej}/{originals}",
        "hard_negatives": [{k: x[k] for k in ("id", "labels", "gold_labels", "abstained")} for x in rows if x["hn"]],
    }
    print("\nTEMPLATE ANSWERS (test):")
    for k in ("abstention_correct_on_unanswerable", "answered_when_answerable", "gold_value_recall", "gold_doc_cited"):
        print(f"  {k}: {fmt(*summary[k])}")
    print(f"  median latency {summary['median_ms']:.0f} ms (D + E + F, single pass)")
    print(f"VERIFIER on perturbed template claims: {summary['verifier_perturbed_caught']}; "
          f"originals wrongly rejected {summary['verifier_originals_wrongly_rejected']}")
    print("HARD NEGATIVES (answer labels vs gold labels):")
    for h in summary["hard_negatives"]:
        print(f"  {h['id']:<10} answer {sorted(set(h['labels'])) or ['(abstained)' if h['abstained'] else '-']} "
              f"· gold {sorted(set(h['gold_labels']))}")
    if qrows:
        summary["qwen"] = {}
        print("\nQWEN 0.5B (prompt v2) by context size k:")
        print("| k | statements | kept by verifier | kept share | gold value recall (kept) | median ms | tokens/s |")
        print("|---|---|---|---|---|---|---|")
        for k in ks:
            q = [x for x in qrows if x["k"] == k]
            st, kp = sum(x["kept"] + x["dropped"] for x in q), sum(x["kept"] for x in q)
            tps = [x["new_tokens"] / (x["ms"] / 1000) for x in q if x["ms"] > 0 and x["new_tokens"]]
            s = {"statements": st, "kept": kp, "kept_share": kp / st if st else float("nan"),
                 "value_recall": mean_ci([x["value_recall_kept"] for x in q]),
                 "median_ms": statistics.median(x["ms"] for x in q),
                 "median_prompt_tokens": statistics.median(x["prompt_tokens"] for x in q),
                 "median_tokens_per_s": statistics.median(tps) if tps else float("nan")}
            summary["qwen"][k] = s
            print(f"| {k} | {st} | {kp} | {s['kept_share']:.2f} | {fmt(*s['value_recall'])} | "
                  f"{s['median_ms']:.0f} | {s['median_tokens_per_s']:.1f} |")
        save("qwen", summary["qwen"], qrows)
    save("answers", summary, rows)


def main():
    test = load_test()
    parts = sys.argv[1:] or ["retrieval"]
    if "retrieval" in parts:
        part_retrieval(test)
    if "index" in parts:
        part_index(test)
    if "answers" in parts:
        part_answers(test, qwen="qwen" in parts)


if __name__ == "__main__":
    main()