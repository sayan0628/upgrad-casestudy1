"""Write the rollback, fallback and router evidence files from real pipeline runs.

Run:  python evidence/make_evidence.py
With OPENROUTER_API_KEY set, the fallback and router runs call the live models.
Without it, fallback runs use the offline stub and router decisions are shown without a model call.
Every file records the mode it was produced in. The key is never written.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.index import Index  # noqa: E402
from src.pipeline import Assistant  # noqa: E402
from src.resilience import ChaosFlags  # noqa: E402
from src.stub_llm import StubLLM  # noqa: E402

OUT = Path(__file__).resolve().parent
LOG = Path("/tmp/evidence_queries.jsonl")  # evidence runs are not part of the product log


def assistant(stub: bool) -> Assistant:
    kwargs = {"llm_factory": lambda key: StubLLM(key)} if stub else {}
    return Assistant(cfg=load_config(), index=Index.load(), log_path=LOG, **kwargs)


def rollback(a: Assistant) -> None:
    queries = ["how many days does the cloud dashboard keep event history",
               "what does E-4021 mean",
               "how long are S50 cloud backups kept"]
    d = OUT / "rollback"
    d.mkdir(exist_ok=True)
    for q in queries:
        slug = q.replace(" ", "_")[:40]
        payload = {"query": q, "versions": {}}
        for v in ("v2", "v1"):
            g = a.retrieve_and_gate(q, pipeline_version=v)
            payload["versions"][v] = {
                "pipeline_used": g.pipeline_used,
                "passed_gate": g.passed,
                "confidence": g.confidence,
                "threshold": g.threshold,
                "notes": g.notes,
                "sources": [{"doc_id": c.chunk["doc_id"], "score": round(c.score, 4),
                             "version": c.chunk["version"], "published_date": c.chunk["published_date"],
                             "promoted": c.promoted} for c in g.candidates],
            }
        (d / f"{slug}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("rollback", slug)


def fallback(a: Assistant, api_key: str | None, mode: str) -> None:
    d = OUT / "fallback"
    d.mkdir(exist_ok=True)
    q = "what does E-4021 mean"
    scenarios = {
        "v2_retriever_failure": ChaosFlags(fail_retriever=True),
        "dense_index_down": ChaosFlags(fail_dense=True),
        "primary_model_error": ChaosFlags(fail_primary_model=True),
        "primary_model_timeout": ChaosFlags(slow_llm=True),
        "both_models_fail": ChaosFlags(fail_all_models=True),
    }
    for name, flags in scenarios.items():
        res = a.answer(q, pipeline_version="v2", api_key=api_key, chaos=flags, customer_mode=True,
                       write_log=False, write_escalation_ticket=False)
        payload = {"mode": mode, "query": q, "chaos": flags.active(), "answer_mode": res.mode,
                   "answer": res.text, "pipeline_used": res.pipeline_used, "model_selected": res.model_selected,
                   "fallback_stage": res.fallback_stage, "escalated": res.escalated,
                   "citations": [c["doc_id"] for c in res.citations], "trace": res.trace}
        (d / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print("fallback", name, res.mode, res.pipeline_used, res.model_selected)


def router(a: Assistant, api_key: str | None, mode: str) -> None:
    d = OUT / "router"
    d.mkdir(exist_ok=True)
    queries = ["what does E-4021 mean",
               "how do I factory reset my router",
               "compare the S50 backup retention with the cloud event history and explain the difference",
               "my router light is red and it says no link"]
    rows = []
    for q in queries:
        res = a.answer(q, pipeline_version="v2", model_choice="Auto (router mode)", api_key=api_key,
                       customer_mode=True, write_log=False, write_escalation_ticket=False)
        rows.append({"query": q, "model_selected": res.model_selected, "route": res.route,
                     "answer_mode": res.mode})
        print("router", res.route.get("model_key"), "|", q[:50])
    payload = {"mode": mode, "decisions": rows}
    (d / "routing_decisions.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Router decisions", "", f"Mode: {mode}", "", "| query | route | reason | model called |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['query']} | {r['route'].get('model_key')} | {r['route'].get('reason')} | "
                     f"{r['model_selected'] or 'no call'} |")
    (d / "routing_decisions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY") or None
    stub = api_key is None
    mode = "offline-stub-model" if stub else "live-openrouter"
    a = assistant(stub)
    rollback(a)
    fallback(a, "offline-stub" if stub else api_key, mode)
    router(a, "offline-stub" if stub else api_key, mode)
    print("evidence written with mode:", mode)


if __name__ == "__main__":
    main()
