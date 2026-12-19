import json

import httpx
import pytest

from src.config import model_slug
from src.router import alternate_of
from src.generate import LLMError, OpenRouterClient
from src.resilience import ChaosFlags, Event, run_with_fallback
from tests.conftest import FAKE_KEY, FakeLLM, good_answer


def test_v2_failure_falls_back_to_v1(assistant):
    g = assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v2",
                                    chaos=ChaosFlags(fail_retriever=True))
    assert g.pipeline_used == "v1"
    assert any(e.step == "v2" and e.status == "failed" for e in g.trace)
    assert any("reduced confidence" in n for n in g.notes)


def test_dense_down_falls_back_to_bm25_only(assistant):
    g = assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v2",
                                    chaos=ChaosFlags(fail_dense=True))
    assert g.pipeline_used == "bm25_only"
    assert g.candidates


def test_primary_model_error_uses_alternate(assistant, fake_llm, cfg):
    fake_llm.replies = [good_answer("S1", "Power-cycle the modem and wait 60 seconds.")]
    assistant.llm_factory = lambda key: fake_llm
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False,
                           chaos=ChaosFlags(fail_primary_model=True))
    assert res.mode == "llm"
    primary_key = res.route["model_key"]
    assert res.model_selected == model_slug(cfg, alternate_of(primary_key))
    assert any(e["step"] == primary_key and e["status"] == "failed" for e in res.trace)


def test_llm_timeout_uses_alternate(assistant, fake_llm, cfg):
    fake_llm.replies = [good_answer("S1", "Power-cycle the modem and wait 60 seconds.")]
    assistant.llm_factory = lambda key: fake_llm
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False,
                           chaos=ChaosFlags(slow_llm=True))
    assert res.mode == "llm"
    assert any(e["status"] == "timeout" for e in res.trace)


def test_both_models_fail_gives_extractive_with_citation(assistant, fake_llm):
    assistant.llm_factory = lambda key: fake_llm
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False,
                           chaos=ChaosFlags(fail_all_models=True), write_escalation_ticket=False)
    assert res.mode == "extractive"
    assert res.citations
    assert "AI summary unavailable" in res.text
    assert res.escalated
    assert fake_llm.calls == []


def test_no_api_key_gives_extractive(assistant):
    res = assistant.answer("what does E-4021 mean", api_key=None, write_log=False,
                           write_escalation_ticket=False)
    assert res.mode == "extractive"
    assert any(e["stage"] == "generation" and e["status"] == "skipped" for e in res.trace)


def test_fallback_trace_recorded_in_result(assistant, fake_llm):
    assistant.llm_factory = lambda key: fake_llm
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False,
                           chaos=ChaosFlags(fail_retriever=True, fail_all_models=True),
                           write_escalation_ticket=False)
    assert res.fallback_stage != "none"
    assert any(e["step"] == "v2" for e in res.trace)


@pytest.mark.parametrize("flags", [
    {"fail_retriever": True}, {"fail_dense": True}, {"fail_all_models": True},
    {"fail_primary_model": True}, {"slow_llm": True},
])
def test_no_fallback_path_emits_uncited_answer(assistant, fake_llm, flags):
    assistant.llm_factory = lambda key: fake_llm
    fake_llm.replies = [good_answer("S1", "Power-cycle the modem and wait 60 seconds.")]
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False,
                           chaos=ChaosFlags(**flags), write_escalation_ticket=False)
    if res.mode in ("llm", "extractive", "conflict"):
        assert res.citations


def test_run_with_fallback_records_every_attempt():
    trace = []

    def boom():
        raise ValueError("bad")

    name, result = run_with_fallback("stage", [("a", boom, 1.0), ("b", lambda: 42, 1.0)], trace)
    assert (name, result) == ("b", 42)
    assert [e.status for e in trace] == ["failed", "ok"]


def test_client_retries_once_on_server_error():
    calls = []

    class Http:
        def post(self, url, **kw):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(503, request=httpx.Request("POST", url))
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]},
                                  request=httpx.Request("POST", url))

    sleeps = []
    client = OpenRouterClient("sk-or-x" * 2, http=Http(), retries=1, backoff_s=0.5, sleep=sleeps.append)
    assert client.chat("anthropic/x", [], temperature=0.1, max_tokens=5) == "{}"
    assert len(calls) == 2 and sleeps == [0.5]


def test_client_does_not_retry_client_errors():
    class Http:
        n = 0

        def post(self, url, **kw):
            Http.n += 1
            return httpx.Response(401, request=httpx.Request("POST", url))

    client = OpenRouterClient("sk-or-x" * 2, http=Http(), retries=1, sleep=lambda s: None)
    with pytest.raises(LLMError):
        client.chat("anthropic/x", [], temperature=0.1, max_tokens=5)
    assert Http.n == 1


def test_client_repr_hides_key():
    client = OpenRouterClient("sk-or-secret-value-1")
    assert "secret" not in repr(client)
