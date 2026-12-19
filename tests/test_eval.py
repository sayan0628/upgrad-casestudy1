import csv
import json
from pathlib import Path

import pytest

from eval.metrics import balanced_accuracy, deflection_rate, percentile, precision_at_k, recall_at_k
from eval.harness import load_golden, GOLDEN
from src.ingest import CORPUS_DIR


def test_precision_and_recall_hand_computed():
    retrieved = ["a", "x", "b", "y", "c"]
    relevant = {"a", "b", "c", "d"}
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)   # a, b
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 4)
    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(3 / 5)
    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(3 / 4)


def test_p95_nearest_rank():
    assert percentile(range(1, 101), 95) == 95
    assert percentile([10, 20, 30, 40], 50) == 20


def test_deflection_and_balanced_accuracy():
    assert deflection_rate(3, 4) == 0.75
    assert deflection_rate(0, 0) is None
    assert balanced_accuracy(tp=8, fn=2, tn=9, fp=1) == pytest.approx((0.8 + 0.9) / 2)


def test_golden_schema_and_counts():
    recs = load_golden(split="all")
    assert len(recs) == 100
    required = {"id", "query", "query_type", "difficulty", "answerable", "expected_doc_ids",
                "expected_version_preference", "expected_behavior"}
    for r in recs:
        assert required <= set(r), r["id"]
        assert r["query_type"] in {"literal", "paraphrase", "complex", "conflict", "unanswerable"}
        assert r["difficulty"] in {"easy", "medium", "hard"}
        if not r["answerable"]:
            assert r["expected_behavior"] == "escalate"
    from collections import Counter
    counts = Counter(r["category"] for r in recs)
    assert counts == Counter({"paraphrase_manual": 20, "code_sku": 16, "wiki_faq": 12, "ticket": 12,
                              "multi_source": 8, "stale": 6, "unresolved_conflict": 2, "multi_turn": 4,
                              "unanswerable": 14, "access_probe": 6})


def test_expected_docs_exist_in_corpus():
    meta = {row["doc_id"] for row in csv.DictReader(open(CORPUS_DIR / "metadata.csv", encoding="utf-8"))}
    for r in load_golden(split="all"):
        for d in r["expected_doc_ids"]:
            assert d in meta, (r["id"], d)


def test_tune_and_holdout_are_disjoint_and_sized():
    tune = {r["id"] for r in load_golden(split="tune")}
    hold = {r["id"] for r in load_golden(split="holdout")}
    assert tune.isdisjoint(hold)
    assert len(tune) == 60 and len(hold) == 40
