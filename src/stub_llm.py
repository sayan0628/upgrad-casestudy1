"""Offline stand-in for the LLM, used by tests and by eval runs without an API key.

It is NOT a language model. It builds a JSON answer by quoting the best-matching sentence
from the first source, which exercises the same parse, validate, regenerate and fallback
code as a real model. Results from runs using it must be labelled as stub runs.
"""
from __future__ import annotations

import json
import re

from src.generate import WORD_RE, STOP

SOURCE_RE = re.compile(r'<source id="(S\d+)"[^>]*>\n(.*?)\n</source>', re.S)


class StubLLM:
    def __init__(self, api_key: str | None = None, **_: object):
        self.api_key = api_key

    def __repr__(self) -> str:
        return "StubLLM()"

    def chat(self, model_slug: str, messages: list[dict], *, temperature: float,
             max_tokens: int) -> str:
        user = messages[-1]["content"]
        question = user.split("Sources:")[0].split("Question:")[-1].strip()
        sources = [(sid, text.replace("&lt;", "<").replace("&gt;", ">"))
                   for sid, text in SOURCE_RE.findall(user)]
        if not sources:
            return json.dumps({"answer_sentences": [], "escalate": True})
        q_terms = {w for w in WORD_RE.findall(question.lower()) if w not in STOP}
        best = None
        best_score = -1.0
        for sid, text in sources[:2]:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
                sent = re.sub(r"^\d+\.\s*|^#+\s*", "", sent.strip())
                if len(sent) < 12:
                    continue
                words = set(WORD_RE.findall(sent.lower()))
                score = len(q_terms & words) + (0.5 if sid == sources[0][0] else 0)
                if score > best_score:
                    best, best_score = (sent, sid), score
        if best is None:
            return json.dumps({"answer_sentences": [], "escalate": True})
        return json.dumps({"answer_sentences": [{"text": best[0], "cites": [best[1]]}],
                           "escalate": False})
