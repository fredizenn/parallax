"""Parallax UI (brief §6). Run from the repo root:  streamlit run app/streamlit_app.py

Tabs:
  Ask      - answer with verified claims (F), plan steps (D), evidence report with
             supported / conflicting / apparent / inference / missing / uncertainty (E),
             D4 evidence-removal button
  Compare  - one query, all six retrieval modes side by side (B, D10)
  Upload   - PDF or .txt into the live index (A: incremental addition, same path as the build)
Frameworks stay at the edges: Streamlit only here.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `import parallax` works

from parallax.generation.templates import answer                      # noqa: E402
from parallax.reasoning.decompose import evidence_removal              # noqa: E402

MODES = ["bm25", "dense", "entity", "linear", "rrf", "adaptive"]
EXAMPLES = [
    "What was diastolic blood pressure at 8 am after 4 weeks of latanoprost in NCT01175902?",
    "What was systolic blood pressure at 12 pm after 4 weeks of dorzolamide/timolol in NCT01175902?",
    "What was IOP at 8 am on latanoprost in the second treatment period of NCT01175902?",
    "Was NCT01175902 masked?",
    "What was the primary outcome of the trial reported in PMC4710520?",
    "What was diastolic blood pressure at 8 am at 5 years in NCT01175902?",
]
COLOURS = {"SUPPORTED": "green", "CONFLICTING": "red", "INFERENCE": "orange"}

st.set_page_config(page_title="Parallax", layout="wide")


@st.cache_resource(show_spinner="Loading index and models …")
def load_store():
    from parallax.chunker import TokenCounter
    from parallax.retrieval.dense import MiniLMEncoder
    from parallax.retrieval.store import Store
    return Store.load("data/index/flat", counter=TokenCounter.from_pretrained(), encoder=MiniLMEncoder())


@st.cache_resource(show_spinner="Loading gazetteer …")
def load_gazetteer():
    with open("data/processed/corpus.pkl", "rb") as f:
        return pickle.load(f)["gazetteer"]


@st.cache_resource(show_spinner="Loading NLI models …")
def load_nli():
    from parallax.nlu.nli import NLI
    claims = NLI("models/nli") if Path("models/nli/config.json").exists() else NLI()
    return claims, NLI()                       # (claims: fine-tuned, free text: BART-MNLI)


store = load_store()
st.title("Parallax")
st.caption("Telling apparent contradictions from genuine ones across glaucoma trial evidence")
with st.sidebar:
    use_nli = st.toggle("NLI (fine-tuned for claims, BART-MNLI for free text)", value=True)
    st.caption("Off: numbers are still checked by rule; text-only claims cannot be verified.")
    n_docs = len(store.docs)
    st.metric("documents in index", n_docs)
nli, text_nli = load_nli() if use_nli else (None, None)

tab_ask, tab_cmp, tab_up = st.tabs(["Ask", "Compare retrievers", "Upload"])

# --------------------------------------------------------------------------- Ask
with tab_ask:
    pick = st.selectbox("Example questions", [""] + EXAMPLES)
    q = st.text_input("Question", value=pick)
    if q:
        t0 = time.perf_counter()
        ans = answer(store, q, nli=nli, text_nli=text_nli)
        ms = (time.perf_counter() - t0) * 1000
        st.caption(f"{ms:.0f} ms · query type: {ans.plan.query_type}" + (" · retried once" if ans.retried else ""))

        st.subheader("Answer")
        if ans.abstained:
            st.warning(f"No answer (abstained): {ans.reason}")
        for c in ans.claims:
            colour = COLOURS.get(c.label.split("/")[0], "blue")
            st.markdown(f":{colour}[**{c.label}**] {c.text}" + (f"  \n_{c.note}_" if c.note else ""))
            st.caption("sources: " + " · ".join(s.ref() for s in c.refs)
                       + f" · verifier: {c.check.verdict} by {c.check.basis}")
        if ans.dropped:
            with st.expander(f"{len(ans.dropped)} claim(s) dropped by the verifier"):
                for c in ans.dropped:
                    st.markdown(f"~~{c.text}~~ — {c.check.verdict}: {c.check.note}")

        with st.expander("How the evidence was gathered (D: plan)", expanded=False):
            st.text(ans.plan.summary())
        with st.expander("Evidence report (E): supported · conflicting · apparent · inference · missing · uncertainty"):
            st.markdown(ans.report.to_markdown() if ans.report else "—")
        if st.button("Evidence-removal test (D4): remove each document and re-answer"):
            with st.spinner("re-running without each document …"):
                rows = evidence_removal(store, q, nli=text_nli)
            st.dataframe(pd.DataFrame([{
                "removed": r["removed"], "answer changed": r["changed"],
                "labelled pairs": len(r["answer"][0]),
                "conflicting": sum(1 for p in r["answer"][0] if p[0] == "CONFLICTING"),
                "missing": len(r["answer"][1])} for r in rows]), hide_index=True)

# --------------------------------------------------------------------------- Compare
with tab_cmp:
    q2 = st.text_input("Query for all retrievers", value=EXAMPLES[0], key="cmp")
    k = st.slider("k", 3, 10, 5)
    if q2:
        cols, lat, hits = {}, {}, {}
        for m in MODES:
            t0 = time.perf_counter()
            res = store.search(q2, m, k)
            lat[m] = (time.perf_counter() - t0) * 1000
            hits[m] = res["results"]
            cols[m] = [h["doc_id"] for h in res["results"]] + [""] * (k - len(res["results"]))
        st.caption(f"query type (rules): {res.get('query_type', '?')} · latencies are single runs, not measurements")
        df = pd.DataFrame(cols, index=[f"#{i}" for i in range(1, k + 1)])
        df.loc["ms"] = [f"{lat[m]:.0f}" for m in MODES]
        st.dataframe(df, use_container_width=True)
        for m in MODES:
            with st.expander(f"{m}: snippets"):
                for h in hits[m]:
                    st.markdown(f"**{h['doc_id']}** · score {h['score']:.4f}  \n{h['chunk'].text[:300]}")
        if not hits["entity"]:
            st.info("entity mode is empty: the query names no drug, trial id, concentration or timepoint "
                    "(it scores only chunks sharing a query entity)")

# --------------------------------------------------------------------------- Upload
with tab_up:
    st.write("Add a PDF or .txt file to the live index. It goes through the same path as the build: "
             "entities → duplicate check → chunks → BM25 → FAISS → entity postings.")
    f = st.file_uploader("Document", type=["pdf", "txt"])
    if f is not None and st.button("Add to index"):
        from parallax.parsers.pdf import parse_upload
        from parallax.processing.entities import extract_entities
        try:
            doc = parse_upload(f.name, f.getvalue())
        except ValueError as err:
            st.error(str(err))
        else:
            extract_entities(doc, load_gazetteer())
            t0 = time.perf_counter()
            report = store.add_document(doc)
            ms = (time.perf_counter() - t0) * 1000
            st.success(f"added {doc.doc_id} in {ms:.0f} ms")
            st.json({"sections": len(doc.sections), "subject trials": doc.subject_nct_ids,
                     "mentioned trials": doc.mentioned_nct_ids,
                     "entities": {lab: sum(e.label == lab for e in doc.entities)
                                  for lab in sorted({e.label for e in doc.entities})},
                     "store report": {k: v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)
                                      for k, v in (report or {}).items()}})
            st.caption("Ask about it in the Ask tab: questions naming its trial id reach it through the hop "
                       "(D), and plain searches find it in every retrieval mode.")