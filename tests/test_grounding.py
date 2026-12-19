import json

from src.generate import SourceItem, build_context, build_messages, validate_answer, render_sources
from src.pipeline import Assistant
from tests.conftest import FAKE_KEY, good_answer


def _items(index, doc_id="MAN-T01"):
    chunk = [c for c in index.chunks if c["doc_id"] == doc_id][0]
    return [SourceItem("S1", chunk, chunk["chunk_text"])]


def test_uncited_sentence_rejected(index):
    items = _items(index)
    parsed = {"answer_sentences": [{"text": "Power-cycle the modem.", "cites": []}]}
    v = validate_answer(parsed, items)
    assert not v.ok and any("no citation" in e for e in v.errors)


def test_citation_to_missing_source_rejected(index):
    items = _items(index)
    parsed = {"answer_sentences": [{"text": "Power-cycle the modem.", "cites": ["S9"]}]}
    v = validate_answer(parsed, items)
    assert not v.ok and any("unknown source" in e for e in v.errors)


def test_number_absent_from_cited_chunk_rejected(index):
    items = _items(index)
    parsed = {"answer_sentences": [{"text": "Wait 999 seconds after power-cycling the modem.",
                                    "cites": ["S1"]}]}
    v = validate_answer(parsed, items)
    assert not v.ok and any("not supported" in e for e in v.errors)


def test_valid_answer_passes(index):
    items = _items(index)
    parsed = {"answer_sentences": [{"text": "Power-cycle the modem and wait 60 seconds.",
                                    "cites": ["S1"]}]}
    v = validate_answer(parsed, items)
    assert v.ok and v.sentences[0]["cites"] == ["S1"]


def test_repeated_failure_regenerates_then_extractive(assistant, fake_llm):
    bad = json.dumps({"answer_sentences": [{"text": "Wait 999 seconds.", "cites": ["S1"]}]})
    fake_llm.replies = [bad]
    assistant.llm_factory = lambda key: fake_llm
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False)
    assert res.mode == "extractive"
    assert res.escalated
    assert len(fake_llm.calls) == 2            # primary + one stricter regeneration; no alternate
    assert res.citations


def test_stricter_regeneration_can_recover(assistant, fake_llm):
    bad = json.dumps({"answer_sentences": [{"text": "Wait 999 seconds.", "cites": ["S1"]}]})
    fake_llm.replies = [bad, good_answer("S1", "Power-cycle the modem and wait 60 seconds.")]
    assistant.llm_factory = lambda key: fake_llm
    res = assistant.answer("what does E-4021 mean", api_key=FAKE_KEY, write_log=False)
    assert res.mode == "llm"
    assert len(fake_llm.calls) == 2


def test_conflict_answer_cites_both_versions(assistant):
    res = assistant.answer("how many days are S50 cloud backups kept", api_key=None,
                           write_log=False, write_escalation_ticket=False)
    assert res.mode == "conflict"
    cited = {c["doc_id"] for c in res.citations}
    assert {"WIKI-T14-A", "WIKI-T14-B"} <= cited
    assert res.escalated


def test_stale_question_answers_from_newer_source(assistant):
    res = assistant.answer("how many days does the cloud dashboard keep event history", api_key=None,
                           write_log=False, write_escalation_ticket=False)
    assert res.mode == "extractive"
    assert "90 days" in res.text
    assert all(c["doc_id"] != "MAN-T30-OLD" for c in res.citations)


def test_prompt_carries_sources_as_labelled_untrusted_data(index):
    items = _items(index)
    msgs = build_messages("what does E-4021 mean", None, items)
    assert "untrusted" in msgs[0]["content"]
    assert '<source id="S1"' in msgs[1]["content"]


def test_context_reserves_share_for_top_source(index):
    chunks = [c for c in index.chunks if c["doc_type"] in ("manual", "wiki")][:4]
    items = build_context([type("C", (), {"chunk": c}) for c in chunks],
                          budget_tokens=400, reserve_top1=0.4)
    assert items and items[0].sid == "S1"
    assert len(items[0].text.split()) >= 1
