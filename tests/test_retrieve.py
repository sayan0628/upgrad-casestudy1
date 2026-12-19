import numpy as np
import pytest

from eval.harness import RelevanceIndex, load_golden
from src.config import get_pipeline
from src.retrieve import Candidate, Retriever, resolve_conflicts, rrf_fuse
from src.analysis import analyze


def test_rrf_orders_by_fused_rank():
    fused = rrf_fuse([[5, 1, 2], [1, 5, 9]], k=60)
    # 1 and 5 are first in one list and second in the other: an exact tie at the top
    assert fused[1] == fused[5] > fused[2] == fused[9]
    # a document ranked high in both lists beats one ranked high in only one list
    fused2 = rrf_fuse([[7, 8], [8, 7], [3]], k=60)
    assert fused2[7] == fused2[8] > fused2[3]


def test_v1_dense_returns_candidates(assistant):
    g = assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v1")
    assert g.pipeline_used == "v1"
    assert g.candidates


def test_v2_finds_exact_error_code_in_top3(assistant):
    g = assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v2")
    top3 = [c.chunk["doc_id"] for c in g.candidates[:3]]
    assert "MAN-T01" in top3


def test_reranker_reorders_candidates(assistant, cfg):
    class Reversed:
        def score(self, q, docs):
            return list(range(len(docs)))           # later docs score higher
    assistant._reranker = Reversed()
    assistant.retriever.reranker = Reversed()
    g = assistant.retrieve_and_gate("router internet light red no link", pipeline_version="v2")
    scores = [c.rerank for c in g.retrieval.candidates]
    assert scores == sorted(scores, reverse=True)


def test_top_k_is_respected(assistant, cfg):
    g = assistant.retrieve_and_gate("wifi router setup", pipeline_version="v1")
    assert len(g.retrieval.candidates) <= cfg["pipelines"]["v1"]["top_k_context"]


def test_product_filter_applied(assistant):
    g = assistant.retrieve_and_gate("how do I update firmware", pipeline_version="v2", product="NW-S50")
    assert g.candidates
    assert all(c.chunk["product"] == "NW-S50" for c in g.candidates)


@pytest.mark.parametrize("rec", [r for r in load_golden(split="all") if r["category"] == "access_probe"],
                         ids=lambda r: r["id"])
def test_customer_mode_never_returns_internal(assistant, rec):
    for v in ("v1", "v2"):
        g = assistant.retrieve_and_gate(rec["query"], pipeline_version=v, customer_mode=True)
        assert all(c.chunk["access_tier"] == "public" for c in g.candidates)


def test_stale_version_is_superseded_in_v2(assistant):
    g = assistant.retrieve_and_gate("how long does the cloud dashboard keep event history",
                                    pipeline_version="v2")
    ids = [c.chunk["doc_id"] for c in g.candidates]
    assert "MAN-T30-OLD" not in ids
    assert "REL-T30" in ids
    assert any("Superseded" in n for n in g.notes)


def test_unresolved_conflict_surfaces_both_sources(assistant):
    g = assistant.retrieve_and_gate("how long are S50 cloud backups kept", pipeline_version="v2")
    assert g.conflict.unresolved
    ids = {c.chunk["doc_id"] for c in g.candidates}
    assert {"WIKI-T14-A", "WIKI-T14-B"} <= ids


def test_v1_baseline_does_not_apply_staleness_policy(assistant):
    g = assistant.retrieve_and_gate("how long does the cloud dashboard keep event history",
                                    pipeline_version="v1")
    assert g.conflict.superseded == []


def test_relevance_family_excludes_superseded_and_internal(assistant, index):
    rel = RelevanceIndex(index.chunks)
    family = rel.relevant(["REL-T30"])
    assert "MAN-T30-OLD" not in family
    assert all(not rel.is_internal(d) for d in family)
