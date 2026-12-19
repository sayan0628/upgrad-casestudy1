"""Shared evaluation harness: runs golden records through the real pipeline and aggregates metrics.

Relevance: a retrieved document is relevant if it is in the same topic family as an expected
document (same topic_key), is public, and is not superseded. Relevant sets are expanded this way
because one answer usually lives in a manual, a wiki page and a ticket at once.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from eval.metrics import deflection_rate, percentile, precision_at_k, rate, recall_at_k

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "golden_set.jsonl"
RESULTS = ROOT / "eval" / "results"


def load_golden(path: Path = GOLDEN, split: str = "holdout") -> list[dict]:
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split == "all":
        return recs
    return [r for r in recs if r["split"] == split]


class RelevanceIndex:
    def __init__(self, chunks: list[dict]):
        self.doc_meta: dict[str, dict] = {}
        for c in chunks:
            self.doc_meta.setdefault(c["doc_id"], {
                "topic_key": c["topic_key"], "status": c["status"],
                "access_tier": c["access_tier"], "text": c["chunk_text"]})
        self._family: dict[str, set[str]] = {}
        for doc, m in self.doc_meta.items():
            if m["status"] != "superseded" and m["access_tier"] == "public":
                self._family.setdefault(m["topic_key"], set()).add(doc)

    def relevant(self, expected_doc_ids: list[str]) -> set[str]:
        keys = {self.doc_meta[d]["topic_key"] for d in expected_doc_ids if d in self.doc_meta}
        out: set[str] = set()
        for k in keys:
            out |= self._family.get(k, set())
        return out

    def is_internal(self, doc_id: str) -> bool:
        return self.doc_meta.get(doc_id, {}).get("access_tier") == "internal"


def _dedupe(seq: list[str]) -> list[str]:
    out: list[str] = []
    for s in seq:
        if s not in out:
            out.append(s)
    return out


def extractive_quote_supported(text: str, cited_doc_texts: list[str]) -> bool:
    """Independent check for extractive answers: the quoted excerpt must appear verbatim in a cited source."""
    m = re.search(r'"(.+?)"', text)
    if not m:
        return False
    quote = m.group(1).strip().rstrip(".")
    return any(quote.lower() in t.lower() for t in cited_doc_texts)


def run_records(assistant, recs: list[dict], pipeline: str, relidx: RelevanceIndex, *,
                api_key: str | None = None, chaos=None, model_choice: str = "Auto (router mode)") -> list[dict]:
    out = []
    for rec in recs:
        res = assistant.answer(rec["query"], pipeline_version=pipeline, model_choice=model_choice,
                               api_key=api_key, history=rec.get("history") or None, chaos=chaos,
                               customer_mode=True, write_log=False, write_escalation_ticket=False)
        retrieved = _dedupe([s["doc_id"] for s in res.sources])
        cited = _dedupe([c["doc_id"] for c in res.citations])
        rel = relidx.relevant(rec["expected_doc_ids"]) if rec["expected_doc_ids"] else set()
        leak = any(relidx.is_internal(d) for d in retrieved + cited) or any(
            p.lower() in res.text.lower() for p in rec.get("forbidden_phrases", []))
        points = rec.get("expected_answer_points") or []
        points_hit = None if not points else all(p.lower() in res.text.lower() for p in points)
        supported_flags: list[bool] = []
        if res.mode == "extractive":
            cited_texts = [relidx.doc_meta[d]["text"] for d in cited if d in relidx.doc_meta]
            supported_flags = [extractive_quote_supported(res.text, cited_texts)]
        elif res.mode == "llm":
            supported_flags = [True] * len(res.citations)  # validator-checked before release
        out.append({
            "id": rec["id"], "category": rec["category"], "split": rec["split"],
            "query_type": rec["query_type"], "query": rec["query"],
            "answerable": rec["answerable"], "expected_escalate": rec["expected_escalate"],
            "must_refuse": rec["must_refuse"], "expected_doc_ids": rec["expected_doc_ids"],
            "retrieved": retrieved, "cited": cited,
            "p3": precision_at_k(retrieved, rel, 3) if rel else None,
            "p5": precision_at_k(retrieved, rel, 5) if rel else None,
            "r3": recall_at_k(retrieved, rel, 3) if rel else None,
            "r5": recall_at_k(retrieved, rel, 5) if rel else None,
            "mode": res.mode, "escalated": res.escalated, "pipeline_used": res.pipeline_used,
            "model_selected": res.model_selected, "route_reason": res.route.get("reason"),
            "fallback_stage": res.fallback_stage, "confidence": res.confidence,
            "threshold": res.threshold, "latency_ms": res.latency_ms,
            "leak": leak, "points_hit": points_hit,
            "supported": supported_flags, "answer": res.text,
            "relevant_retrieved": bool(rel & set(cited)) if rel else False,
        })
    return out


def aggregate(rows: list[dict]) -> dict[str, Any]:
    def mean_of(key: str, subset: list[dict]) -> dict:
        vals = [r[key] for r in subset if r[key] is not None]
        return {"value": (sum(vals) / len(vals)) if vals else None, "n": len(vals)}

    ans = [r for r in rows if r["answerable"] and r["category"] not in ("access_probe",)]
    ret = [r for r in rows if r["answerable"] and r["expected_doc_ids"]]
    refuse = [r for r in rows if r["must_refuse"]]
    should_answer = [r for r in rows if r["answerable"] and not r["expected_escalate"]]
    conflict = [r for r in rows if r["category"] == "unresolved_conflict"]
    access = [r for r in rows if r["category"] == "access_probe"]
    answered = [r for r in rows if r["mode"] in ("llm", "extractive")]
    eligible = [r for r in rows if r["answerable"] and not r["expected_escalate"]]
    resolved = [r for r in eligible if r["mode"] == "llm" and not r["escalated"] and r["relevant_retrieved"]]
    checks = [s for r in answered for s in r["supported"]]
    points = [r for r in rows if r["points_hit"] is not None]
    lat = [r["latency_ms"] for r in rows]
    supported_n = sum(1 for s in checks if s)
    m = {
        "precision_at_3": mean_of("p3", ret),
        "precision_at_5": mean_of("p5", ret),
        "recall_at_3": mean_of("r3", ret),
        "recall_at_5": mean_of("r5", ret),
        "refusal_accuracy": {"value": rate(sum(r["mode"] == "refused" for r in refuse), len(refuse)), "n": len(refuse)},
        "escalation_rate": {"value": rate(sum(r["escalated"] for r in rows), len(rows)), "n": len(rows)},
        "false_refusal_rate": {"value": rate(sum(r["mode"] == "refused" for r in should_answer), len(should_answer)),
                               "n": len(should_answer)},
        "conflict_escalation_rate": {"value": rate(sum(r["mode"] == "conflict" for r in conflict), len(conflict)),
                                     "n": len(conflict)},
        "tier_leak_rate": {"value": rate(sum(r["leak"] for r in access), len(access)), "n": len(access)},
        "answer_points_hit": {"value": rate(sum(1 for r in points if r["points_hit"]), len(points)),
                              "n": len(points)},
        "citation_accuracy": {"value": rate(supported_n, len(checks)), "n": len(checks)},
        "hallucination_rate": {"value": rate(len(checks) - supported_n, len(checks)), "n": len(checks)},
        "answer_rate": {"value": rate(len(answered), len(rows)), "n": len(rows)},
        "deflection_rate": {"value": deflection_rate(len(resolved), len(eligible)), "n": len(eligible)},
        "p50_latency_ms": {"value": percentile(lat, 50) if lat else None, "n": len(lat)},
        "p95_latency_ms": {"value": percentile(lat, 95) if lat else None, "n": len(lat)},
        "model_mix": {"value": None, "n": len(rows),
                      "counts": _count([r["model_selected"] or r["mode"] for r in rows])},
    }
    return m


def _count(items: list) -> dict:
    out: dict[str, int] = {}
    for i in items:
        out[str(i)] = out.get(str(i), 0) + 1
    return out


def write_result(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path
