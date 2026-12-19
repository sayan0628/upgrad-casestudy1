"""Run the golden set through a pipeline and write eval/results/<name>.json.

Examples:
  python eval/run_eval.py --version v1
  python eval/run_eval.py --version v2 --split all
  python eval/run_eval.py --version v2 --ablation hybrid_no_rerank
  python eval/run_eval.py --chaos-suite            # fallback behaviour under each failure
  python eval/run_eval.py --version v2 --stub      # offline stub model exercises generation + fallback

Generation mode:
  * OPENROUTER_API_KEY set in the environment -> real models (key is read from env, never written)
  * --stub -> offline stub model (not an LLM; labelled in the results)
  * neither -> extractive only (the no-key path shown in the UI)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.harness import RelevanceIndex, aggregate, load_golden, run_records, write_result  # noqa: E402
from src.config import load_config  # noqa: E402
from src.index import Index  # noqa: E402
from src.pipeline import Assistant  # noqa: E402
from src.resilience import ChaosFlags  # noqa: E402
from src.stub_llm import StubLLM  # noqa: E402

ALIASES = {"dense_only": "v1", "hybrid_no_rerank": "hybrid_no_rerank", "v1": "v1", "v2": "v2"}
CHAOS_PROFILES = {
    "none": {},
    "fail_retriever": {"fail_retriever": True},
    "fail_dense": {"fail_dense": True},
    "slow_llm": {"slow_llm": True},
    "fail_primary_model": {"fail_primary_model": True},
    "fail_all_models": {"fail_all_models": True},
}


def build_assistant(stub: bool, api_key: str | None):
    cfg = load_config()
    index = Index.load()
    kwargs = {}
    if stub:
        kwargs["llm_factory"] = lambda key: StubLLM(key)
    return Assistant(cfg=cfg, index=index, **kwargs), cfg, index


def mode_label(stub: bool, api_key: str | None) -> str:
    if stub:
        return "offline-stub-model"
    if api_key:
        return "live-openrouter"
    return "extractive-only (no API key)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2", choices=["v1", "v2", "dense_only"])
    ap.add_argument("--ablation", default=None, choices=[None, "hybrid_no_rerank"])
    ap.add_argument("--split", default="holdout", choices=["holdout", "tune", "all"])
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--chaos-suite", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY") or None
    if args.stub:
        api_key = "offline-stub"   # placeholder only; the stub never calls a provider
    assistant, cfg, index = build_assistant(args.stub, api_key)
    relidx = RelevanceIndex(index.chunks)
    recs = load_golden(split=args.split)
    pipeline = ALIASES[args.ablation or args.version]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if args.chaos_suite:
        suite = {}
        for name, flags in CHAOS_PROFILES.items():
            rows = run_records(assistant, recs, "v2", relidx, api_key=api_key,
                               chaos=ChaosFlags(**flags))
            agg = aggregate(rows)
            degraded = [r for r in rows if r["fallback_stage"] != "none"]
            suite[name] = {
                "n": len(rows),
                "fallback_rate": {"value": len(degraded) / len(rows), "n": len(rows)},
                "answer_rate": agg["answer_rate"],
                "citation_accuracy": agg["citation_accuracy"],
                "refusal_accuracy": agg["refusal_accuracy"],
                "tier_leak_rate": agg["tier_leak_rate"],
                "p95_latency_ms": agg["p95_latency_ms"],
                "fallback_paths": sorted({r["fallback_stage"] for r in degraded})[:8],
            }
            print(f"{name:20s} fallback={len(degraded)}/{len(rows)} "
                  f"answer_rate={agg['answer_rate']['value']} citation={agg['citation_accuracy']['value']}")
        path = write_result("chaos_suite", {"started": started, "split": args.split,
                                            "mode": mode_label(args.stub, api_key), "profiles": suite})
        print(f"wrote {path}")
        return

    rows = run_records(assistant, recs, pipeline, relidx, api_key=api_key)
    agg = aggregate(rows)
    name = args.name or f"{pipeline}_{args.split}"
    payload = {
        "pipeline": pipeline, "split": args.split, "mode": mode_label(args.stub, api_key),
        "started": started, "n_records": len(rows), "metrics": agg,
        "config_pipeline": cfg["pipelines"].get(pipeline) or cfg["ablations"].get(pipeline, {}),
        "records": rows,
    }
    path = write_result(name, payload)
    print(f"{name} ({payload['mode']}, split={args.split}, n={len(rows)})")
    for key in ["recall_at_5", "precision_at_5", "refusal_accuracy", "false_refusal_rate",
                "conflict_escalation_rate", "tier_leak_rate", "citation_accuracy", "answer_rate",
                "deflection_rate", "p95_latency_ms"]:
        m = agg[key]
        val = "n/a" if m["value"] is None else (f"{m['value']:.3f}" if isinstance(m["value"], float) else m["value"])
        print(f"  {key:26s} {val}  (n={m['n']})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
