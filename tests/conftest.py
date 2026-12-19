"""Shared fixtures. Every test runs offline: no API key, no provider calls.

The fake LLM records every call so tests can assert "the model was never called".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.index import Index  # noqa: E402

FAKE_KEY = "sk-or-test-SECRETKEY123456"


class FakeLLM:
    """Scripted model. `replies` is a list of strings returned in order (last one repeats)."""

    def __init__(self, replies=None, raise_exc=None):
        self.replies = list(replies or [])
        self.raise_exc = raise_exc
        self.calls: list[dict] = []

    def __repr__(self):
        return "FakeLLM()"

    def chat(self, model_slug, messages, *, temperature, max_tokens):
        self.calls.append({"model": model_slug, "messages": messages,
                           "temperature": temperature, "max_tokens": max_tokens})
        if self.raise_exc is not None:
            raise self.raise_exc
        if not self.replies:
            raise AssertionError("FakeLLM has no scripted reply")
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def good_answer(sid: str, text: str) -> str:
    return json.dumps({"answer_sentences": [{"text": text, "cites": [sid]}], "escalate": False})


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def index():
    return Index.load()


@pytest.fixture(scope="session")
def embedder(index):
    from src.index import get_embedder
    return get_embedder(index.embedding_model)


@pytest.fixture(scope="session")
def reranker(cfg):
    from src.index import get_reranker
    return get_reranker(cfg["embedding"]["reranker_model"])


@pytest.fixture
def assistant(cfg, index, embedder, reranker, tmp_path, monkeypatch):
    """Assistant with logs and escalation tickets redirected to tmp_path."""
    import src.pipeline as pipeline_mod
    tickets = tmp_path / "escalations"

    def ticket(payload, *, secret=None, directory=tickets):
        from src.logging_utils import write_escalation
        return write_escalation(payload, secret=secret, directory=tickets)

    monkeypatch.setattr(pipeline_mod, "write_escalation", ticket)
    from src.pipeline import Assistant
    return Assistant(cfg=cfg, index=index, embedder=embedder, reranker=reranker,
                     log_path=tmp_path / "queries.jsonl")


@pytest.fixture
def fake_llm():
    return FakeLLM()
