"""Hyperparameter sweeps on the TUNE split. Locks the chosen values into config/versions.yaml.

Sweeps, in dependency order:
  1. chunk size (manual max_tokens; wiki min/max)        -> rebuilds the index per setting
  2. v1 top_k and similarity cutoff                       -> dense baseline
  3. v2 RRF k, fusion pool size, context top_k            -> hybrid pipeline
  4. confidence thresholds for v1, hybrid (no rerank), v2 -> balanced accuracy on tune
  5. router low-margin limits                             -> 25th percentile of tune margins

Selection rules are fixed in advance and written into each result file.
The holdout split is never used here.

Run:  python eval/sweep.py            (writes eval/results/sweeps/*.json and locks config)
      python eval/sweep.py --dry-run  (print choices, do not edit config)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.harness import RelevanceIndex, load_golden  # noqa: E402
from eval.metrics import balanced_accuracy, precision_at_k, recall_at_k  # noqa: E402
from src.config import CONFIG_PATH, load_config  # noqa: E402
from src.index import Index, get_embedder  # noqa: E402
from src.pipeline import Assistant  # noqa: E402

SWEEP_DIR = ROOT / "eval" / "results" / "sweeps"


def _overrides(**kw) -> dict:
    return kw


def tune_records() -> list[dict]:
    return load_golden(split="tune")


def retrieval_scores(assistant: Assistant, recs: list[dict], pipeline: str, relidx: RelevanceIndex) -> dict:
    """Mean P@5 and R@5 over answerable tune records, plus per-record gate inputs."""
    p5, r5, conf, margins, labels = [], [], [], [], []
    for rec in recs:
        g = assistant.retrieve_and_gate(rec["query"], pipeline_version=pipeline, history=rec.get("history") or None,
                                        customer_mode=True)
        retrieved = []
        for c in g.candidates:
            if c.chunk["doc_id"] not in retrieved:
                retrieved.append(c.chunk["doc_id"])
        rel = relidx.relevant(rec["expected_doc_ids"]) if rec["expected_doc_ids"] else set()
        if rec["answerable"] and rel:
            p5.append(precision_at_k(retrieved, rel, 5))
            r5.append(recall_at_k(retrieved, rel, 5))
        conf.append(g.confidence)
        margins.append(g.retrieval.margin if g.retrieval else None)
        should_answer = rec["answerable"] and not rec["expected_escalate"]
        should_refuse = rec["must_refuse"]
        labels.append("answer" if should_answer else "refuse" if should_refuse else None)
    return {
        "precision_at_5": float(np.mean(p5)) if p5 else None,
        "recall_at_5": float(np.mean(r5)) if r5 else None,
        "n": len(r5),
        "_conf": conf, "_margins": margins, "_labels": labels,
    }


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def pick_threshold(conf: list, labels: list) -> dict:
    """Maximise balanced accuracy of 'answer if conf >= t' against the answer/refuse labels.
    Ties go to the higher threshold (the conservative choice: refuse more)."""
    pairs = [(c, l) for c, l in zip(conf, labels) if l is not None]
    pos = [c if c is not None else -np.inf for c, l in pairs if l == "answer"]
    neg = [c if c is not None else -np.inf for c, l in pairs if l == "refuse"]
    candidates = sorted({c for c, _ in pairs if c is not None})
    if not candidates:
        raise ValueError("no confidences to calibrate on")
    grid = [candidates[0] - 1e-6] + [(a + b) / 2 for a, b in zip(candidates, candidates[1:])] + [candidates[-1] + 1e-6]
    best = None
    curve = []
    for t in grid:
        tp = sum(1 for c in pos if c >= t)
        fn = len(pos) - tp
        tn = sum(1 for c in neg if c < t)
        fp = len(neg) - tn
        ba = balanced_accuracy(tp, fn, tn, fp)
        curve.append({"threshold": round(float(t), 4), "balanced_accuracy": ba,
                      "answer_recall": tp / len(pos) if pos else None,
                      "refuse_recall": tn / len(neg) if neg else None})
        if ba is None:
            continue
        if best is None or ba > best[0] or (ba == best[0] and t > best[1]):
            best = (ba, float(t))
    return {"threshold": round(best[1], 4), "balanced_accuracy": best[0],
            "n_answer": len(pos), "n_refuse": len(neg), "curve": curve}


def write_sweep(name: str, payload: dict) -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    (SWEEP_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def set_yaml_values(text: str, updates: dict[tuple[str, ...], object]) -> str:
    """Set scalar values in versions.yaml by key path, keeping comments and layout."""
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    pending = dict(updates)
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)([A-Za-z_][\w]*):(.*)$", line)
        if not m:
            continue
        indent = len(m.group(1))
        key = m.group(2)
        rest = m.group(3)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = tuple(k for _, k in stack) + (key,)
        if path in pending:
            value = pending.pop(path)
            comment = ""
            if "#" in rest:
                comment = "  #" + rest.split("#", 1)[1]
            if value is None:
                rendered = "null"
            elif isinstance(value, bool):
                rendered = "true" if value else "false"
            elif isinstance(value, float):
                rendered = f"{value:.4f}".rstrip("0").rstrip(".") if abs(value) < 1e6 else str(value)
            else:
                rendered = str(value)
            lines[i] = f"{m.group(1)}{key}: {rendered}{comment}"
        if rest.strip() == "" or rest.strip().startswith("#"):
            stack.append((indent, key))
    if pending:
        raise KeyError(f"keys not found in yaml: {sorted(pending)}")
    return "\n".join(lines) + "\n"


def updates_from_locked(decisions: dict) -> dict[tuple[str, ...], object]:
    """Map eval/results/sweeps/locked.json onto config key paths."""
    ch, v1, v2, thr, rt = (decisions["chunking"], decisions["v1"], decisions["v2"],
                           decisions["thresholds"], decisions["router"])
    return {
        ("chunking", "manual", "max_tokens"): ch["manual_max_tokens"],
        ("chunking", "wiki", "min_tokens"): ch["wiki_min_tokens"],
        ("chunking", "wiki", "max_tokens"): ch["wiki_max_tokens"],
        ("pipelines", "v1", "top_k_context"): v1["top_k_context"],
        ("pipelines", "v1", "similarity_cutoff"): v1["similarity_cutoff"],
        ("pipelines", "v1", "confidence_threshold"): thr["v1"],
        ("pipelines", "v2", "rrf_k"): v2["rrf_k"],
        ("pipelines", "v2", "bm25_top_n"): v2["bm25_top_n"],
        ("pipelines", "v2", "dense_top_n"): v2["dense_top_n"],
        ("pipelines", "v2", "fused_top_k"): v2["fused_top_k"],
        ("pipelines", "v2", "top_k_context"): v2["top_k_context"],
        ("pipelines", "v2", "confidence_threshold"): thr["v2"],
        ("ablations", "hybrid_no_rerank", "override", "confidence_threshold"): thr["hybrid_no_rerank"],
        ("router", "low_margin_rerank"): rt["low_margin_rerank"],
        ("router", "low_margin_cosine"): rt["low_margin_cosine"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lock-from-json", action="store_true",
                    help="write locked.json values into config without re-running sweeps")
    args = ap.parse_args()
    if args.lock_from_json:
        decisions = json.loads((SWEEP_DIR / "locked.json").read_text(encoding="utf-8"))
        CONFIG_PATH.write_text(set_yaml_values(CONFIG_PATH.read_text(encoding="utf-8"),
                                               updates_from_locked(decisions)), encoding="utf-8")
        print(f"locked values from {SWEEP_DIR / 'locked.json'} written to {CONFIG_PATH}")
        return

    base_cfg = load_config(allow_null=True)
    recs = tune_records()
    decisions: dict[str, object] = {}
    updates: dict[tuple[str, ...], object] = {}

    # Shared corpus and models (embedding model fixed by config).
    base_index = Index.load()
    relidx = RelevanceIndex(base_index.chunks)
    embedder = get_embedder(base_index.embedding_model)

    # ---- 1. chunk size ----------------------------------------------------------------
    chunk_grid = [
        {"manual": 400, "wiki": (150, 300)},
        {"manual": 800, "wiki": (150, 300)},
        {"manual": 400, "wiki": (250, 500)},
        {"manual": 800, "wiki": (250, 500)},
    ]
    chunk_rows = []
    best_chunk = None
    for cand in chunk_grid:
        cfg = copy.deepcopy(base_cfg)
        cfg["chunking"]["manual"]["max_tokens"] = cand["manual"]
        cfg["chunking"]["wiki"]["min_tokens"], cfg["chunking"]["wiki"]["max_tokens"] = cand["wiki"]
        cfg["pipelines"]["v2"].update({"top_k_context": 5, "bm25_top_n": 20, "dense_top_n": 20,
                                       "rrf_k": 60, "fused_top_k": 20, "confidence_threshold": -1e9})
        with tempfile.TemporaryDirectory() as tmp:
            idx = Index.build(cfg, index_dir=Path(tmp), embedder=embedder)
            a = Assistant(cfg=cfg, index=idx, embedder=embedder, reranker=None)
            s = retrieval_scores(a, recs, "v2", RelevanceIndex(idx.chunks))
        row = {"manual_max_tokens": cand["manual"], "wiki_min_tokens": cand["wiki"][0],
               "wiki_max_tokens": cand["wiki"][1], "chunks": len(idx.chunks), **_strip(s)}
        chunk_rows.append(row)
        print(f"chunk manual<={cand['manual']} wiki={cand['wiki']} chunks={len(idx.chunks)} "
              f"R@5={s['recall_at_5']:.3f} P@5={s['precision_at_5']:.3f}")
    chunk_rows.sort(key=lambda r: (-(r["recall_at_5"] or 0), -(r["precision_at_5"] or 0),
                                   r["manual_max_tokens"], r["wiki_max_tokens"]))
    best_chunk = chunk_rows[0]
    decisions["chunking"] = {"manual_max_tokens": best_chunk["manual_max_tokens"],
                             "wiki_min_tokens": best_chunk["wiki_min_tokens"],
                             "wiki_max_tokens": best_chunk["wiki_max_tokens"],
                             "rule": "max tune recall@5, then precision@5, then smaller chunks"}
    write_sweep("1_chunk_size", {"rows": chunk_rows, "chosen": decisions["chunking"]})
    updates[("chunking", "manual", "max_tokens")] = best_chunk["manual_max_tokens"]
    updates[("chunking", "wiki", "min_tokens")] = best_chunk["wiki_min_tokens"]
    updates[("chunking", "wiki", "max_tokens")] = best_chunk["wiki_max_tokens"]

    # Rebuild the real index with the chosen chunking.
    cfg = copy.deepcopy(base_cfg)
    cfg["chunking"]["manual"]["max_tokens"] = best_chunk["manual_max_tokens"]
    cfg["chunking"]["wiki"]["min_tokens"] = best_chunk["wiki_min_tokens"]
    cfg["chunking"]["wiki"]["max_tokens"] = best_chunk["wiki_max_tokens"]
    index = Index.build(cfg, embedder=embedder)
    relidx = RelevanceIndex(index.chunks)

    # ---- 2. v1 top_k and similarity cutoff ---------------------------------------------
    v1_rows = []
    for k in (3, 5, 8, 10):
        for cutoff in (0.0, 0.3, 0.45):
            c = copy.deepcopy(cfg)
            c["pipelines"]["v1"].update({"top_k_context": k, "similarity_cutoff": cutoff,
                                         "confidence_threshold": -1e9})
            a = Assistant(cfg=c, index=index, embedder=embedder)
            s = retrieval_scores(a, recs, "v1", relidx)
            v1_rows.append({"top_k": k, "similarity_cutoff": cutoff, **_strip(s)})
            print(f"v1 k={k} cutoff={cutoff} R@5={s['recall_at_5']:.3f} P@5={s['precision_at_5']:.3f}")
    best_r = max(r["recall_at_5"] for r in v1_rows if r["recall_at_5"] is not None)
    near = [r for r in v1_rows if r["recall_at_5"] is not None and r["recall_at_5"] >= best_r - 0.01]
    v1_choice = sorted(near, key=lambda r: (r["top_k"], -(r["precision_at_5"] or 0), r["similarity_cutoff"]))[0]
    decisions["v1"] = {"top_k_context": v1_choice["top_k"], "similarity_cutoff": v1_choice["similarity_cutoff"],
                       "rule": "smallest k whose recall@5 is within 0.01 of the best; then precision; then lower cutoff"}
    write_sweep("2_v1_topk_cutoff", {"rows": v1_rows, "chosen": decisions["v1"]})
    updates[("pipelines", "v1", "top_k_context")] = v1_choice["top_k"]
    updates[("pipelines", "v1", "similarity_cutoff")] = v1_choice["similarity_cutoff"]

    # ---- 3. v2 fusion parameters -------------------------------------------------------
    v2_rows = []
    for rrf_k in (10, 30, 60, 100):
        for pool in (10, 20):
            for ctx in (3, 5, 8):
                c = copy.deepcopy(cfg)
                c["pipelines"]["v2"].update({"rrf_k": rrf_k, "bm25_top_n": pool, "dense_top_n": pool,
                                             "fused_top_k": pool, "top_k_context": ctx,
                                             "confidence_threshold": -1e9})
                a = Assistant(cfg=c, index=index, embedder=embedder)
                s = retrieval_scores(a, recs, "v2", relidx)
                v2_rows.append({"rrf_k": rrf_k, "pool": pool, "top_k_context": ctx, **_strip(s)})
                print(f"v2 rrf={rrf_k} pool={pool} ctx={ctx} R@5={s['recall_at_5']:.3f} P@5={s['precision_at_5']:.3f}")
    best_r = max(r["recall_at_5"] for r in v2_rows if r["recall_at_5"] is not None)
    near = [r for r in v2_rows if r["recall_at_5"] is not None and r["recall_at_5"] >= best_r - 0.01]
    v2_choice = sorted(near, key=lambda r: (-(r["precision_at_5"] or 0), r["pool"], r["top_k_context"],
                                            abs(r["rrf_k"] - 60)))[0]
    decisions["v2"] = {"rrf_k": v2_choice["rrf_k"], "bm25_top_n": v2_choice["pool"],
                       "dense_top_n": v2_choice["pool"], "fused_top_k": v2_choice["pool"],
                       "top_k_context": v2_choice["top_k_context"],
                       "rule": "within 0.01 of best recall@5: highest precision@5, then smaller pool, "
                               "then smaller context, then rrf_k nearest 60"}
    write_sweep("3_v2_fusion", {"rows": v2_rows, "chosen": decisions["v2"]})
    updates[("pipelines", "v2", "rrf_k")] = v2_choice["rrf_k"]
    updates[("pipelines", "v2", "bm25_top_n")] = v2_choice["pool"]
    updates[("pipelines", "v2", "dense_top_n")] = v2_choice["pool"]
    updates[("pipelines", "v2", "fused_top_k")] = v2_choice["pool"]
    updates[("pipelines", "v2", "top_k_context")] = v2_choice["top_k_context"]

    # Locked config for the remaining sweeps.
    locked = copy.deepcopy(cfg)
    locked["pipelines"]["v1"].update({"top_k_context": v1_choice["top_k"],
                                      "similarity_cutoff": v1_choice["similarity_cutoff"]})
    locked["pipelines"]["v2"].update({k: decisions["v2"][k] for k in
                                      ("rrf_k", "bm25_top_n", "dense_top_n", "fused_top_k", "top_k_context")})
    locked["pipelines"]["v2"]["confidence_threshold"] = -1e9
    locked["pipelines"]["v1"]["confidence_threshold"] = -1e9
    locked["ablations"]["hybrid_no_rerank"]["override"]["confidence_threshold"] = -1e9
    locked["router"]["low_margin_rerank"] = -1e9
    locked["router"]["low_margin_cosine"] = -1e9

    # ---- 4. confidence thresholds (balanced accuracy on tune) ----------------------------
    thr = {}
    for name, pipe_name in [("v1", "v1"), ("hybrid_no_rerank", "hybrid_no_rerank"), ("v2", "v2")]:
        a = Assistant(cfg=locked, index=index, embedder=embedder)
        s = retrieval_scores(a, recs, pipe_name, relidx)
        picked = pick_threshold(s["_conf"], s["_labels"])
        thr[name] = picked
        print(f"threshold {name}: {picked['threshold']} balanced_acc={picked['balanced_accuracy']:.3f}")
        write_sweep(f"4_threshold_{name}", {"chosen": picked, "n_tune": len(recs)})
    decisions["thresholds"] = {k: v["threshold"] for k, v in thr.items()}
    updates[("pipelines", "v1", "confidence_threshold")] = thr["v1"]["threshold"]
    updates[("pipelines", "v2", "confidence_threshold")] = thr["v2"]["threshold"]
    updates[("ablations", "hybrid_no_rerank", "override", "confidence_threshold")] = thr["hybrid_no_rerank"]["threshold"]
    locked["pipelines"]["v1"]["confidence_threshold"] = thr["v1"]["threshold"]
    locked["pipelines"]["v2"]["confidence_threshold"] = thr["v2"]["threshold"]
    locked["ablations"]["hybrid_no_rerank"]["override"]["confidence_threshold"] = thr["hybrid_no_rerank"]["threshold"]

    # ---- 5. router low-margin limits (25th percentile of tune margins) ----------------
    a = Assistant(cfg=locked, index=index, embedder=embedder)
    s_v2 = retrieval_scores(a, recs, "v2", relidx)
    s_v1 = retrieval_scores(a, recs, "v1", relidx)
    m_rr = [m for m in s_v2["_margins"] if m is not None]
    m_cos = [m for m in s_v1["_margins"] if m is not None]
    low_rr = float(np.percentile(m_rr, 25))
    low_cos = float(np.percentile(m_cos, 25))
    decisions["router"] = {"low_margin_rerank": round(low_rr, 4), "low_margin_cosine": round(low_cos, 4),
                           "rule": "25th percentile of tune top1-top2 margins"}
    write_sweep("5_router_margins", {"chosen": decisions["router"],
                                     "rerank_margin_quartiles": np.percentile(m_rr, [25, 50, 75]).tolist(),
                                     "cosine_margin_quartiles": np.percentile(m_cos, [25, 50, 75]).tolist()})
    updates[("router", "low_margin_rerank")] = round(low_rr, 4)
    updates[("router", "low_margin_cosine")] = round(low_cos, 4)

    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    (SWEEP_DIR / "locked.json").write_text(json.dumps(decisions, indent=2, default=str), encoding="utf-8")
    print(json.dumps(decisions, indent=2, default=str))
    if not args.dry_run:
        CONFIG_PATH.write_text(set_yaml_values(CONFIG_PATH.read_text(encoding="utf-8"), updates), encoding="utf-8")
        print(f"locked values written to {CONFIG_PATH}")


if __name__ == "__main__":
    main()
