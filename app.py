"""Streamlit UI: Chat (cited answers, routing and fallback trace) and Performance (KPIs, charts).

Run:  streamlit run app.py

The OpenRouter key is typed into the sidebar. It is kept in session memory only:
it is never written to disk, config, logs, or results.
"""
from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from src.config import MODEL_CHOICES, ROOT, ConfigError, load_config
from src.index import Index
from src.logging_utils import log_record, now_iso
from src.pipeline import Assistant
from src.resilience import ChaosFlags

RESULTS = ROOT / "eval" / "results"

EXAMPLES = [
    "What does error E-4021 mean on my router?",
    "How do I factory reset the R200?",
    "How many days does the Cloud Dashboard keep event history?",
    "How long are S50 cloud backups kept?",
    "Can I give my guest access to the Wi-Fi?",
    "What is the warranty period for the NW-X900 in Brazil?",
]

MODE_STYLE = {
    "llm": ("Grounded answer", "#008a17", "#e8f5ea"),
    "extractive": ("Excerpt · AI unavailable", "#b36b00", "#fff4e0"),
    "refused": ("I don't know · escalated", "#dc3c3d", "#fdecec"),
    "conflict": ("Sources disagree · escalated", "#c85a1e", "#fdeee6"),
}
PIPELINE_LABEL = {"v2": "v2 · hybrid + rerank", "v1": "v1 · dense baseline"}

st.set_page_config(page_title="Northwind Support Assistant", page_icon="🛠️",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px;}
  .hero {padding: 1.1rem 1.3rem; border-radius: 14px;
         background: linear-gradient(135deg,#257de0 0%,#1757ac 100%); color: #fff; margin-bottom: 1rem;}
  .hero h1 {font-size: 1.55rem; margin: 0 0 .25rem 0; color:#fff;}
  .hero p {margin: 0; opacity: .92; font-size: .95rem;}
  .chip {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
         font-weight: 600; margin-right: 6px; border: 1px solid rgba(0,0,0,.08);}
  .meta {color: #666; font-size: .82rem; margin-top: .35rem;}
  .kpi-note {color:#666; font-size:.85rem;}
  div[data-testid="stMetricValue"] {font-size: 1.5rem;}
</style>
"""


@st.cache_resource(show_spinner="Loading retrieval index and local models…")
def load_assistant() -> Assistant:
    cfg = load_config()  # refuses to start while hyperparameters are unlocked
    return Assistant(cfg=cfg, index=Index.load())


def badge(mode: str) -> str:
    label, fg, bg = MODE_STYLE[mode]
    return (f'<span class="chip" style="color:{fg};background:{bg};border-color:{fg}33">'
            f"{html.escape(label)}</span>")


def sidebar(assistant: Assistant) -> dict:
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        key = st.text_input("OpenRouter API key", type="password", key="api_key",
                            placeholder="sk-or-…",
                            help="Kept in this browser session only. Never saved to disk or logs.")
        if key:
            st.success("Key set for this session.", icon="🔑")
        else:
            st.info("No API key. Answers are extractive excerpts and questions are escalated.",
                    icon="🔒")

        model = st.selectbox("Model", MODEL_CHOICES, index=0,
                             help="Auto routes each question to Haiku (simple) or Sonnet (complex / high-risk).")
        pipeline = st.segmented_control("Retrieval pipeline", ["v2", "v1"], default="v2",
                                        format_func=lambda v: "v2 · hybrid" if v == "v2" else "v1 · dense",
                                        help="Switch v2 → v1 to see the rollback on the same question.") or "v2"
        st.caption(PIPELINE_LABEL[pipeline])
        product = st.selectbox("Product filter", [None, "NW-R200", "NW-S50", "NW-M10", "NW-APP", "NW-CLOUD"],
                               format_func=lambda v: "All products" if v is None else v)

        with st.expander("🧪 Failure simulation"):
            st.caption("Each switch injects a real failure into the same code path used in production.")
            chaos = ChaosFlags(
                fail_retriever=st.checkbox("v2 retriever fails"),
                fail_dense=st.checkbox("Dense index unavailable"),
                slow_llm=st.checkbox("Primary model times out"),
                fail_primary_model=st.checkbox("Primary model returns an error"),
                fail_all_models=st.checkbox("Both models fail"),
            )

        st.divider()
        cols = st.columns(2)
        if cols[0].button("New chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        if cols[1].button("Clear log", width="stretch"):
            st.session_state.session_log = []
            st.rerun()
        st.caption(f"Index: {len(assistant.index.chunks)} chunks · {assistant.index.embedding_model}")
    return {"api_key": key or None, "model": model, "pipeline": pipeline,
            "product": product, "chaos": chaos}


def render_answer(res: dict) -> None:
    st.markdown(badge(res["mode"]) + f' <span class="meta">{res["latency_ms"]:.0f} ms</span>',
                unsafe_allow_html=True)
    st.markdown(res["text"])

    model = res["model_selected"]
    route = res["route"]
    parts = [f"**Pipeline** {res['pipeline_used']}"
             + (f" (fell back from {res['pipeline_requested']})" if res["pipeline_used"] != res["pipeline_requested"] else ""),
             f"**Model** {model.split('/')[-1] if model else '—'}"]
    if route.get("reason"):
        parts.append(f"**Route** {route['reason']}")
    st.caption(" · ".join(parts))

    if res["escalated"] and res.get("escalation_id") not in (None, "not-written"):
        st.info(f"🎫 Escalated to a human agent · ticket **{res['escalation_id']}**")

    if res["citations"]:
        st.markdown("**Sources**")
        for c in res["citations"]:
            with st.expander(f"[{c['sid']}] {c['title']} · v{c['version'].lstrip('v')} · {c['published_date']}"):
                st.caption(f"{c['doc_id']} · {c['access_tier']} · {c['section_title']}")
                st.markdown(f"> {c['passage'].replace(chr(10), chr(10) + '> ')}")

    with st.expander("🔍 How this answer was produced"):
        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", "—" if res["confidence"] is None else f"{res['confidence']:.2f}")
        m2.metric("Threshold", "—" if res["threshold"] is None else f"{res['threshold']:.2f}")
        m3.metric("Fallback", "none" if res["fallback_stage"] == "none" else "used")
        if res["notes"]:
            for n in res["notes"]:
                st.caption(f"• {n}")
        if res["trace"]:
            df = pd.DataFrame(res["trace"])[["stage", "step", "status", "detail", "ms"]]
            st.dataframe(df, width="stretch", hide_index=True,
                         column_config={"ms": st.column_config.NumberColumn("ms", format="%.0f"),
                                        "status": st.column_config.TextColumn("status")})
        if res["sources"]:
            st.markdown("**Candidates considered**")
            sdf = pd.DataFrame(res["sources"])[["doc_id", "version", "score", "dense", "bm25", "rerank",
                                                 "promoted", "title"]]
            st.dataframe(sdf, width="stretch", hide_index=True,
                         column_config={"score": st.column_config.NumberColumn(format="%.3f"),
                                        "dense": st.column_config.NumberColumn(format="%.3f"),
                                        "bm25": st.column_config.NumberColumn(format="%.2f"),
                                        "rerank": st.column_config.NumberColumn(format="%.2f")})


def feedback(res: dict) -> None:
    qid = res["query_id"]
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("👍 Resolved", key=f"ok_{qid}"):
        log_record({"event": "feedback", "query_id": qid, "resolved": True, "timestamp": now_iso()})
        st.toast("Thanks for the feedback.")
    if c2.button("👎 Not resolved", key=f"no_{qid}"):
        log_record({"event": "feedback", "query_id": qid, "resolved": False, "timestamp": now_iso()})
        st.toast("Feedback recorded. Sorry it did not help.")


def ask(prompt: str, opts: dict, assistant: Assistant) -> dict:
    history = [m["text"] for m in st.session_state.messages if m["role"] == "user"][-3:]
    with st.spinner("Searching the documentation…"):
        res = assistant.answer(
            prompt, pipeline_version=opts["pipeline"], model_choice=opts["model"],
            api_key=opts["api_key"], history=history, product=opts["product"],
            chaos=opts["chaos"], customer_mode=True, write_log=True,
            write_escalation_ticket=True).to_dict()
    st.session_state.session_log.append({
        "time": res["timestamp"][11:19], "question": prompt[:60], "pipeline": res["pipeline_used"],
        "model": (res["model_selected"] or "—").split("/")[-1], "result": res["mode"],
        "fallback": res["fallback_stage"], "ms": res["latency_ms"],
        "sources": ", ".join(s["doc_id"] for s in res["sources"][:3]),
        "escalated": res["escalated"]})
    return res


def chat_tab(opts: dict, assistant: Assistant) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_log" not in st.session_state:
        st.session_state.session_log = []

    pending = st.session_state.pop("pending", None)

    if not st.session_state.messages:
        st.markdown("#### Try one of these")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex_{i}", width="stretch"):
                st.session_state.pending = ex
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🛠️"):
            if m["role"] == "user":
                st.write(m["text"])
            else:
                render_answer(m["result"])
                feedback(m["result"])

    prompt = st.chat_input("Describe the problem, e.g. “my router shows E-4021”") or pending
    if not prompt:
        return
    st.session_state.messages.append({"role": "user", "text": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.write(prompt)
    with st.chat_message("assistant", avatar="🛠️"):
        res = ask(prompt, opts, assistant)
        render_answer(res)
        feedback(res)
    st.session_state.messages.append({"role": "assistant", "result": res})


def load_result(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def kpi_cards(v1: dict, v2: dict) -> None:
    cards = [
        ("recall_at_5", "Recall@5", "higher", True),
        ("false_refusal_rate", "False refusals", "lower", False),
        ("deflection_rate", "Ticket deflection", "higher", True),
        ("answer_rate", "Answer rate", "higher", True),
    ]
    cols = st.columns(len(cards))
    for col, (key, label, _, up_good) in zip(cols, cards):
        a, b = v1["metrics"][key], v2["metrics"][key]
        if b["value"] is None or a["value"] is None:
            col.metric(label, "n/a")
            continue
        delta = b["value"] - a["value"]
        col.metric(label, f"{b['value']:.0%}", f"{delta:+.0%} vs v1",
                   delta_color="normal" if up_good else "inverse")
        col.caption(f"v1 {a['value']:.0%} · n = {b['n']}")


def performance_tab() -> None:
    v1 = load_result("v1_holdout")
    v2 = load_result("v2_holdout")

    st.markdown("#### Holdout evaluation")
    st.caption("40 held-out questions, never used for tuning. "
               f"Run mode: {v2.get('mode') if v2 else 'not run yet'}. "
               "Re-run with `python eval/run_eval.py --version v1|v2`.")

    if not (v1 and v2):
        st.info("No saved evaluation yet. Run `python eval/run_eval.py --version v1` and "
                "`--version v2`.")
        return

    kpi_cards(v1, v2)

    with st.container(border=True):
        st.markdown("**v1 vs v2, every metric**")
        keys = [("recall_at_5", "Recall@5"), ("precision_at_5", "Precision@5"),
                ("citation_accuracy", "Citation accuracy"), ("hallucination_rate", "Hallucination rate"),
                ("refusal_accuracy", "Correct refusal"), ("false_refusal_rate", "False refusal"),
                ("tier_leak_rate", "Tier leak"), ("conflict_escalation_rate", "Conflict escalation"),
                ("answer_rate", "Answer rate"), ("deflection_rate", "Ticket deflection"),
                ("p95_latency_ms", "P95 latency (ms)")]
        rows = []
        for k, label in keys:
            a, b = v1["metrics"][k], v2["metrics"][k]
            delta = None if a["value"] is None or b["value"] is None else b["value"] - a["value"]
            rows.append({"metric": label, "v1": a["value"], "v2": b["value"], "Δ v2−v1": delta,
                         "n (v1/v2)": f"{a['n']}/{b['n']}"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config={"v1": st.column_config.NumberColumn(format="%.3f"),
                                    "v2": st.column_config.NumberColumn(format="%.3f"),
                                    "Δ v2−v1": st.column_config.NumberColumn(format="%+.3f")})
        st.caption("Citation accuracy is a consistency check: the same validator releases answers. "
                   "Deflection and groundedness with live models need a key.")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Retrieval: v1 vs v2**")
        st.bar_chart(pd.DataFrame(
            {"v1": [v1["metrics"]["recall_at_5"]["value"], v1["metrics"]["precision_at_5"]["value"]],
             "v2": [v2["metrics"]["recall_at_5"]["value"], v2["metrics"]["precision_at_5"]["value"]]},
            index=["Recall@5", "Precision@5"]), color=["#257de0", "#f47230"])
    abl = load_result("hybrid_no_rerank_holdout")
    with right, st.container(border=True):
        st.markdown("**Ablation: recall@5 and false refusal**")
        if abl:
            st.dataframe(pd.DataFrame([
                {"variant": "dense only (v1)", "recall@5": v1["metrics"]["recall_at_5"]["value"],
                 "false refusal": v1["metrics"]["false_refusal_rate"]["value"]},
                {"variant": "hybrid, no rerank", "recall@5": abl["metrics"]["recall_at_5"]["value"],
                 "false refusal": abl["metrics"]["false_refusal_rate"]["value"]},
                {"variant": "hybrid + rerank (v2)", "recall@5": v2["metrics"]["recall_at_5"]["value"],
                 "false refusal": v2["metrics"]["false_refusal_rate"]["value"]},
            ]), width="stretch", hide_index=True,
                column_config={"recall@5": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                               "false refusal": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})

    chaos = load_result("chaos_suite")
    if chaos:
        with st.container(border=True):
            st.markdown("**Failure simulation: fallback under each injected failure**")
            st.dataframe(pd.DataFrame([{"failure": k, "fallback rate": v["fallback_rate"]["value"],
                                        "answer rate": v["answer_rate"]["value"],
                                        "citation accuracy": v["citation_accuracy"]["value"],
                                        "tier leak": v["tier_leak_rate"]["value"]}
                                       for k, v in chaos["profiles"].items()]),
                         width="stretch", hide_index=True,
                         column_config={c: st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
                                        for c in ["fallback rate", "answer rate", "citation accuracy", "tier leak"]})

    sweep = RESULTS / "sweeps" / "4_threshold_v2.json"
    if sweep.exists():
        chosen = json.loads(sweep.read_text(encoding="utf-8"))["chosen"]
        with st.container(border=True):
            st.markdown(f"**Confidence gate: “I don't know” cutoff = {chosen['threshold']}** "
                        "(tune split, locked before the holdout run)")
            df = pd.DataFrame(chosen["curve"]).set_index("threshold")[
                ["balanced_accuracy", "answer_recall", "refuse_recall"]]
            df.columns = ["balanced accuracy", "correct answers", "correct refusals"]
            st.line_chart(df, color=["#257de0", "#8a8a8a", "#f47230"])

    with st.container(border=True):
        st.markdown("**Per-question results (v2, holdout)**")
        only_fail = st.toggle("Show only questions that missed the expected source or leaked")
        table = pd.DataFrame([{
            "id": r["id"], "category": r["category"], "question": r["query"], "mode": r["mode"],
            "expected": ", ".join(r["expected_doc_ids"]), "cited": ", ".join(r["cited"]),
            "recall@5": r["r5"], "escalated": r["escalated"], "leak": r["leak"],
        } for r in v2["records"]])
        if only_fail:
            table = table[(table["recall@5"].fillna(1) < 1) | table["leak"]]
        st.dataframe(table, width="stretch", hide_index=True,
                     column_config={"recall@5": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

    with st.container(border=True):
        st.markdown("**This session**")
        log = st.session_state.get("session_log", [])
        if log:
            st.dataframe(pd.DataFrame(log), width="stretch", hide_index=True)
        else:
            st.caption("Ask a question in the Chat tab to see live routing and fallback rows here.")


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>Northwind Support Assistant</h1>'
        "<p>Answers come only from Northwind manuals, wiki pages and resolved tickets. "
        "Every answer is cited. If the documentation does not support an answer, I escalate to an agent.</p></div>",
        unsafe_allow_html=True)
    try:
        assistant = load_assistant()
        opts = sidebar(assistant)
        chat, perf = st.tabs(["💬 Chat", "📊 Performance"])
        with chat:
            chat_tab(opts, assistant)
        with perf:
            performance_tab()
    except ConfigError as exc:
        st.error(f"Configuration is not locked: {exc}. Run `python eval/sweep.py --lock-from-json`.")
    except FileNotFoundError as exc:
        st.error(f"Index missing ({exc}). Run `python -m src.index`.")


if __name__ == "__main__":
    main()
