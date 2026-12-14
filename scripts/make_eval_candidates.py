"""Generate evaluation-set candidates from RAW source files (eval_spec §2, D28).

Reads registry JSON with plain `json`, paper XML with `xml.etree`, the link review with
`csv`. Imports nothing from `parallax`. Fixed seed, so a rerun gives the same file.

Each type gets a shuffled pool: the first n_test candidates are `test`, the next n_dev
are `dev`, the rest are `reserve` (they replace rejected candidates at freeze time,
keeping the split of the candidate they replace).

Run:  python -m scripts.make_eval_candidates
Out:  eval/candidates.jsonl        one record per candidate (query + gold + split)
      eval/candidates_review.md    the same, readable, for review
      eval/review.txt              review sheet: one line per candidate, fill in
      eval/eval_trials.txt         every trial used by any candidate or hard negative
                                   (NLI training must exclude these)
"""
import random
import re
from collections import defaultdict
from datetime import date

from scripts.eval_common import (
    EVAL, HN_TRIALS, all_trial_ids, canon, get, load_link_review, load_trial,
    paper_path, paper_span_with, paper_title, write_jsonl,
)

SEED = 20261214
COUNTS = {  # type: (test, dev)
    "exact": (9, 3), "temporal": (6, 2), "relationship": (6, 2),
    "semantic": (6, 2), "multi_hop": (5, 3), "unanswerable": (5, 2),
}
RESERVE = 6          # extra candidates per type, to replace rejects
MAX_QUERY_LEN = 220
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
OM = "resultsSection.outcomeMeasuresModule.outcomeMeasures"
PO = "protocolSection.outcomesModule.primaryOutcomes"


def record(qtype, query, answer, statements, evidence, gold_docs, trials):
    return {
        "id": None, "query": query, "type": qtype, "hard_negative": False, "split": None,
        "answer": answer, "statements": statements, "evidence": evidence,
        "gold_docs": gold_docs, "source": "generated",
        "verified": {"script": False, "fred": None}, "_trials": sorted(trials),
    }


def ev(doc_id, field, text, kind="field"):
    return {"doc_id": doc_id, kind: field, "text": text}


# --------------------------------------------------------------------------- outcome values
def single_cell_outcomes(rec):
    """Outcome measures with one class and one category (unambiguous), unique title."""
    oms = get(rec, OM) or []
    titles = [canon(o.get("title", "")) for o in oms]
    for i, om in enumerate(oms):
        classes = om.get("classes") or []
        if len(classes) != 1 or len(classes[0].get("categories") or []) != 1:
            continue
        if not om.get("title") or titles.count(canon(om["title"])) > 1:
            continue
        yield i, om


def value_answer(nct, i, om, rng):
    """Pick one group's measurement; return (group_title, answer, evidence) or None."""
    groups = {g["id"]: canon(g.get("title", "")) for g in om.get("groups") or []}
    if len(set(groups.values())) != len(groups):
        return None                                   # duplicate group titles: ambiguous
    meas = om["classes"][0]["categories"][0].get("measurements") or []
    usable = [(j, m) for j, m in enumerate(meas)
              if m.get("groupId") in groups
              and re.fullmatch(r"-?\d+(\.\d+)?", str(m.get("value", "")).strip())]
    if not usable:
        return None
    j, m = rng.choice(usable)
    base = f"{OM}[{i}].classes[0].categories[0].measurements[{j}]"
    unit = om.get("unitOfMeasure", "")
    param = om.get("paramType", "").replace("_", " ").lower()
    disp = om.get("dispersionType", "").replace("_", " ").lower()
    evidence = [ev(nct, f"{base}.value", m["value"])]
    extra = ""
    if m.get("spread"):
        extra = f" ({disp} {m['spread']})" if disp else f" ({m['spread']})"
        evidence.append(ev(nct, f"{base}.spread", m["spread"]))
    elif m.get("lowerLimit") and m.get("upperLimit"):
        extra = f" ({disp} {m['lowerLimit']} to {m['upperLimit']})"
        evidence.append(ev(nct, f"{base}.lowerLimit", m["lowerLimit"]))
        evidence.append(ev(nct, f"{base}.upperLimit", m["upperLimit"]))
    evidence.append(ev(nct, f"{OM}[{i}].title", om["title"]))
    k = next(k for k, g in enumerate(om["groups"]) if g["id"] == m["groupId"])
    evidence.append(ev(nct, f"{OM}[{i}].groups[{k}].title", om["groups"][k]["title"]))
    if unit:
        evidence.append(ev(nct, f"{OM}[{i}].unitOfMeasure", unit))
    group = groups[m["groupId"]]
    answer = f"{canon(om['title'])}, {group}: {param} {m['value']} {unit}{extra}".strip()
    return group, answer, evidence


# --------------------------------------------------------------------------- generators
def gen_exact(nct, rec, rng):
    cands = list(single_cell_outcomes(rec))
    rng.shuffle(cands)
    for i, om in cands:
        got = value_answer(nct, i, om, rng)
        if not got:
            continue
        group, answer, evidence = got
        q = f"What was the {canon(om['title'])} for {group} in {nct}?"
        if len(q) <= MAX_QUERY_LEN:
            return record("exact", q, answer, [{"text": answer, "label": "SUPPORTED"}],
                          evidence, [nct], {nct})
    return None


def human_date(d):
    m = re.fullmatch(r"(\d{4})-(\d{2})(?:-(\d{2}))?", d)
    if not m:
        return d
    y, mo, day = m.groups()
    s = f"{MONTHS[int(mo) - 1]} {y}"
    return f"{int(day)} {s}" if day else s


def gen_temporal(nct, rec, rng, variant):
    if variant == 0:
        d = get(rec, "protocolSection.statusModule.startDateStruct.date")
        if not d:
            return None
        ans = f"{human_date(d)} ({d}; registry precision, no finer date given)" \
            if len(d) == 7 else f"{human_date(d)} ({d})"
        return record("temporal", f"When did {nct} start?", ans,
                      [{"text": f"{nct} started in {human_date(d)}.", "label": "SUPPORTED"}],
                      [ev(nct, "protocolSection.statusModule.startDateStruct.date", d)],
                      [nct], {nct})
    pos = get(rec, PO) or []
    if len(pos) != 1 or not pos[0].get("timeFrame"):
        return None
    tf = pos[0]["timeFrame"]
    return record("temporal",
                  f"Over what time frame was the primary outcome of {nct} measured?", tf,
                  [{"text": f"The primary outcome was measured over: {tf}", "label": "SUPPORTED"}],
                  [ev(nct, f"{PO}[0].timeFrame", tf), ev(nct, f"{PO}[0].measure", pos[0]["measure"])],
                  [nct], {nct})


def gen_rel_paper(nct, papers):
    spans = []
    for pmc in papers:
        s = paper_span_with(pmc, nct)
        if s is None:
            return None                       # registration span not found: skip trial
        spans.append(ev(pmc, s[0], s[1], kind="section"))
    ans = ", ".join(papers)
    return record("relationship", f"Which paper reports the results of {nct}?", ans,
                  [{"text": f"{p} reports the results of {nct}.", "label": "SUPPORTED"}
                   for p in papers],
                  spans, list(papers), {nct})


def gen_rel_drugs(nct, rec):
    ivs = get(rec, "protocolSection.armsInterventionsModule.interventions") or []
    drugs = [(k, iv) for k, iv in enumerate(ivs) if iv.get("type") == "DRUG" and iv.get("name")]
    names = [canon(iv["name"]) for _, iv in drugs]
    if len(set(names)) < 2:
        return None
    ans = "; ".join(names)
    return record("relationship", f"Which drugs were compared in {nct}?", ans,
                  [{"text": f"{nct} included the drug intervention {n}.", "label": "SUPPORTED"}
                   for n in names],
                  [ev(nct, f"protocolSection.armsInterventionsModule.interventions[{k}].name",
                      iv["name"]) for k, iv in drugs],
                  [nct], {nct})


IOP = re.compile(r"intraocular pressure|\bIOP\b", re.I)


def gen_semantic(nct, rec, acronym, rng, variant):
    if variant == 0:
        oms = [(i, om) for i, om in single_cell_outcomes(rec) if IOP.search(om["title"])]
        tfs = [canon(om.get("timeFrame", "")) for _, om in oms]
        rng.shuffle(oms)
        for i, om in oms:
            tf = canon(om.get("timeFrame", ""))
            if not tf or tfs.count(tf) > 1 or len(tf) > 80:
                continue                      # time frame must identify the outcome
            got = value_answer(nct, i, om, rng)
            if not got:
                continue
            group, answer, evidence = got
            evidence.append(ev(nct, f"{OM}[{i}].timeFrame", om["timeFrame"]))
            q = f"What eye pressure result did the {group} group have in {acronym} ({tf})?"
            if len(q) <= MAX_QUERY_LEN:
                return record("semantic", q, answer,
                              [{"text": answer, "label": "SUPPORTED"}], evidence, [nct], {nct})
        return None
    info = get(rec, "protocolSection.designModule.enrollmentInfo") or {}
    if info.get("count") is None or info.get("type", "ACTUAL") != "ACTUAL":
        return None
    n = info["count"]
    return record("semantic", f"How many patients took part in the {acronym} trial?",
                  f"{n} participants enrolled ({nct}, actual enrollment).",
                  [{"text": f"{acronym} ({nct}) enrolled {n} participants.", "label": "SUPPORTED"}],
                  [ev(nct, "protocolSection.designModule.enrollmentInfo.count", str(n)),
                   ev(nct, "protocolSection.identificationModule.acronym", acronym)],
                  [nct], {nct})


DUR = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(years?|yrs?|months?|mos?|weeks?|wks?|days?)\b", re.I)
WORD_YEARS = re.compile(r"\b(five|six|seven|eight|nine|ten)[- ]years?\b", re.I)
TO_YEARS = {"y": 1.0, "m": 1 / 12, "w": 1 / 52, "d": 1 / 365}


def _timeframes(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}" if path else k
            if k == "timeFrame" and isinstance(v, str):
                yield p, v
            else:
                yield from _timeframes(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _timeframes(v, f"{path}[{i}]")


def _years(d):
    m = re.fullmatch(r"(\d{4})-(\d{2})(?:-(\d{2}))?", d or "")
    return date(int(m[1]), int(m[2]), int(m[3] or 1)) if m else None


def gen_unanswerable(nct, rec):
    pos = get(rec, PO) or []
    if not pos or not pos[0].get("measure") or len(pos[0]["measure"]) > 100:
        return None
    longest, longest_path, longest_tf = 0.0, None, None
    for p, tf in _timeframes(rec):
        if WORD_YEARS.search(tf):
            return None
        for num, unit in DUR.findall(tf):
            y = float(num) * TO_YEARS[unit[0].lower()]
            if y >= 5:
                return None
            if y > longest:
                longest, longest_path, longest_tf = y, p, tf
    s = _years(get(rec, "protocolSection.statusModule.startDateStruct.date"))
    e = _years(get(rec, "protocolSection.statusModule.completionDateStruct.date"))
    if s is None or e is None or (e - s).days >= 5 * 365 or longest_path is None:
        return None                           # trial could have run 5 years: not provably absent
    measure = canon(pos[0]["measure"])
    return record("unanswerable", f"What was the {measure} at 5 years in {nct}?",
                  f"MISSING: no outcome of {nct} is measured at or beyond 5 years; "
                  f"the longest registered time frame is \"{canon(longest_tf)}\".",
                  [{"text": f"{nct} reports no 5-year result for {measure}.", "label": "MISSING"}],
                  [ev(nct, longest_path, longest_tf), ev(nct, f"{PO}[0].measure", pos[0]["measure"])],
                  [nct], {nct})


def gen_multi_hop(nct, rec, pmc):
    pos = get(rec, PO) or []
    title = paper_title(pmc)
    span = paper_span_with(pmc, nct)
    if not pos or not title or span is None:
        return None
    measures = [canon(p["measure"]) for p in pos if p.get("measure")]
    q = f"What was the primary outcome of the trial reported in the paper \"{title}\"?"
    if len(q) > MAX_QUERY_LEN + 80:
        return None
    return record("multi_hop", q, f"The paper reports {nct}; its registered primary outcome: "
                  + "; ".join(measures),
                  [{"text": f"The paper reports trial {nct}.", "label": "SUPPORTED"}]
                  + [{"text": f"{nct}'s primary outcome is {m}.", "label": "SUPPORTED"}
                     for m in measures],
                  [ev(pmc, span[0], span[1], kind="section")]
                  + [ev(nct, f"{PO}[{k}].measure", p["measure"]) for k, p in enumerate(pos)
                     if p.get("measure")],
                  [pmc, nct], {nct})


# --------------------------------------------------------------------------- main
def main():
    rng = random.Random(SEED)
    trials = {n: load_trial(n) for n in all_trial_ids()}
    print(f"registry records: {len(trials)}")

    results = defaultdict(list)                       # nct -> [pmc] with verdict 'results'
    for nct, pmc, verdict in load_link_review():
        if verdict == "results" and nct in trials and paper_path(pmc):
            results[nct].append(pmc)
    res_trials = sorted(n for n in results if n not in HN_TRIALS)
    print(f"trials with a 'results' paper (excluding hard-negative trials): {len(res_trials)}")

    general = [n for n in trials if n not in HN_TRIALS and n not in results]
    rng.shuffle(general)
    rng.shuffle(res_trials)

    acr_count = defaultdict(int)
    for rec in trials.values():
        a = canon(get(rec, "protocolSection.identificationModule.acronym") or "")
        if a:
            acr_count[a.lower()] += 1

    def need(t):
        return sum(COUNTS[t]) + RESERVE

    pools = defaultdict(list)
    used = set()                                      # one generated query per trial

    def take(t, cand):
        if cand and len(pools[t]) < need(t):
            pools[t].append(cand)
            used.update(cand["_trials"])
            return True
        return False

    # Results-paper trials (~20): multi_hop needs a paper, so it goes first (8 + 3 reserve);
    # the rest give trial→paper relationship queries. Drug relationship queries come from
    # any trial. The two relationship kinds are interleaved so test and dev get both.
    rel_paper, rel_drugs = [], []
    for nct in res_trials:
        if len(pools["multi_hop"]) < sum(COUNTS["multi_hop"]) + 3:
            if take("multi_hop", gen_multi_hop(nct, trials[nct], results[nct][0])):
                continue
        c = gen_rel_paper(nct, results[nct])
        if c and len(rel_paper) < 6:
            rel_paper.append(c)
            used.add(nct)
    for nct in general:
        if len(rel_drugs) >= need("relationship") - len(rel_paper):
            break
        c = gen_rel_drugs(nct, trials[nct])
        if c:
            rel_drugs.append(c)
            used.add(nct)
    while rel_paper or rel_drugs:
        for sub in (rel_paper, rel_drugs):
            if sub:
                pools["relationship"].append(sub.pop(0))

    # Semantic: trials with a unique acronym (not an ID in the query).
    for nct in general:
        if len(pools["semantic"]) >= need("semantic"):
            break
        a = canon(get(trials[nct], "protocolSection.identificationModule.acronym") or "")
        if len(a) < 3 or a.isdigit() or acr_count[a.lower()] != 1 or nct in used:
            continue
        v = len(pools["semantic"]) % 2
        take("semantic", gen_semantic(nct, trials[nct], a, rng, v)
             or gen_semantic(nct, trials[nct], a, rng, 1 - v))

    for nct in general:
        if nct in used:
            continue
        rec = trials[nct]
        if len(pools["exact"]) < need("exact") and take("exact", gen_exact(nct, rec, rng)):
            continue
        if len(pools["temporal"]) < need("temporal"):
            v = len(pools["temporal"]) % 2
            if take("temporal", gen_temporal(nct, rec, rng, v) or gen_temporal(nct, rec, rng, 1 - v)):
                continue
        if len(pools["unanswerable"]) < need("unanswerable"):
            take("unanswerable", gen_unanswerable(nct, rec))

    out, short = [], []
    for t, (n_test, n_dev) in COUNTS.items():
        pool = pools[t]
        if len(pool) < n_test + n_dev:
            short.append(f"{t}: {len(pool)} < {n_test + n_dev}")
        for k, c in enumerate(pool):
            c["id"] = f"G-{t}-{k + 1:02d}"
            c["split"] = "test" if k < n_test else "dev" if k < n_test + n_dev else "reserve"
            out.append(c)

    eval_trials = sorted(set().union(*(c["_trials"] for c in out)) | HN_TRIALS)
    for c in out:
        del c["_trials"]

    EVAL.mkdir(exist_ok=True)
    write_jsonl(EVAL / "candidates.jsonl", out)
    (EVAL / "eval_trials.txt").write_text("\n".join(eval_trials) + "\n", encoding="utf-8")
    write_review(out)

    print("\ncandidates per type (test/dev/reserve):")
    for t in COUNTS:
        s = [c["split"] for c in out if c["type"] == t]
        print(f"  {t:13s} {s.count('test'):2d} / {s.count('dev'):2d} / {s.count('reserve'):2d}")
    print(f"eval trials (exclude from NLI training): {len(eval_trials)}")
    if short:
        print("\nSHORT POOLS:", "; ".join(short))
    print("\nNext: python -m scripts.check_gold eval/candidates.jsonl, "
          "then review eval/candidates_review.md and fill in eval/review.txt")


def write_review(cands):
    lines = ["# Eval candidates: review", "",
             "For each candidate: is the query unambiguous, is the answer correct and complete, "
             "is the evidence the shortest span? Mark it in `eval/review.txt` "
             "(`accept`, `reject <reason>`, or `edit <what>` after editing candidates.jsonl).",
             "Reserves are only needed if a test/dev candidate of the same type is rejected.", ""]
    for c in cands:
        lines += [f"## {c['id']} · {c['type']} · {c['split']}", "",
                  f"**Q:** {c['query']}", "", f"**A:** {c['answer']}", ""]
        for s in c["statements"]:
            lines.append(f"- [{s['label']}] {s['text']}")
        lines.append("")
        for e in c["evidence"]:
            loc = e.get("field") or e.get("section")
            lines.append(f"- `{e['doc_id']}` · `{loc}` · “{e['text']}”")
        lines.append("")
    (EVAL / "candidates_review.md").write_text("\n".join(lines), encoding="utf-8")
    sheet = EVAL / "review.txt"
    if not sheet.exists():                            # never overwrite Fred's review
        sheet.write_text(
            "# id  accept | reject <reason> | edit <what changed>   (reserves: only if needed)\n"
            + "\n".join(f"{c['id']}  " for c in cands) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
