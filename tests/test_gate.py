import json

import pytest

from eval.harness import load_golden
from src.pipeline import Assistant
from tests.conftest import FAKE_KEY, good_answer


def test_below_threshold_never_calls_llm(assistant, fake_llm, cfg):
    assistant.llm_factory = lambda key: fake_llm
    cfg["pipelines"]["v2"]["confidence_threshold"] = 1e9      # nothing can pass
    assistant.cfg = cfg
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False)
    assert res.mode == "refused"
    assert "I don't know" in res.text
    assert res.escalated and res.escalation_id
    assert fake_llm.calls == []


def test_above_threshold_answers(assistant, fake_llm, cfg):
    assistant.llm_factory = lambda key: fake_llm
    fake_llm.replies = [good_answer("S1", "Power-cycle the modem and wait 60 seconds.")]
    cfg["pipelines"]["v2"]["confidence_threshold"] = -1e9
    assistant.cfg = cfg
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False)
    assert res.mode == "llm"
    assert fake_llm.calls


def test_threshold_boundary_is_inclusive(assistant, cfg):
    g = assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v2")
    cfg["pipelines"]["v2"]["confidence_threshold"] = g.confidence
    assistant.cfg = cfg
    assert assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v2").passed


KNOWN_GATE_MISSES = {
    # Score 6.0 for "admin password" on "Northwind forum password": the reranker matches
    # "password" and "reset" and the corpus has no forum topic. Kept as a documented miss,
    # not hidden by tuning the threshold. See README "Known limitations".
    "G-006": "reranker false positive on a shared-word query (documented limitation)",
}


@pytest.mark.parametrize("rec", [pytest.param(r, marks=pytest.mark.xfail(
    strict=True, reason=KNOWN_GATE_MISSES[r["id"]])) if r["id"] in KNOWN_GATE_MISSES else r
    for r in load_golden(split="all") if r["must_refuse"]], ids=lambda r: r["id"])
def test_every_unanswerable_record_is_refused(assistant, rec):
    g = assistant.retrieve_and_gate(rec["query"], pipeline_version="v2")
    assert not g.passed, f"{rec['query']!r} passed the gate with confidence {g.confidence}"
