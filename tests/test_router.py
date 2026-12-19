import pytest

from src.analysis import analyze
from src.config import MODEL_CHOICE_TO_KEY, MODEL_CHOICES
from src.router import route


LIMIT = 0.5


def test_literal_lookup_routes_to_haiku():
    d = route(analyze("what does E-4021 mean"), margin=None, low_margin_limit=LIMIT)
    assert d.model_key == "haiku" and "literal" in d.reason


def test_simple_paraphrase_routes_to_haiku():
    d = route(analyze("my router light is red"), margin=None, low_margin_limit=LIMIT)
    assert d.model_key == "haiku"


def test_multihop_routes_to_sonnet():
    d = route(analyze("compare the R200 and the S50 backup retention and say which is safer"),
              margin=None, low_margin_limit=LIMIT)
    assert d.model_key == "sonnet" and "multi-hop" in d.reason


def test_high_risk_factory_reset_routes_to_sonnet():
    d = route(analyze("how do I factory reset my router"), margin=None, low_margin_limit=LIMIT)
    assert d.model_key == "sonnet" and "high-risk" in d.reason


def test_low_margin_routes_to_sonnet():
    d = route(analyze("what does E-4021 mean"), margin=0.1, low_margin_limit=LIMIT)
    assert d.model_key == "sonnet" and "margin" in d.reason


def test_followup_routes_to_sonnet():
    d = route(analyze("what about the cable?", history=["My R200 shows E-4021."]),
              margin=None, low_margin_limit=LIMIT)
    assert d.model_key == "sonnet" and "follow-up" in d.reason


def test_manual_dropdown_overrides_policy():
    d = route(analyze("what does E-4021 mean"), margin=None, low_margin_limit=LIMIT, manual_choice="sonnet")
    assert d.model_key == "sonnet" and d.mode == "manual"


@pytest.mark.parametrize("q", ["what does E-4021 mean", "factory reset", "compare A and B",
                               "random words here", "E-6003 and then reset the node"])
def test_only_two_models_and_reason_always_present(q):
    d = route(analyze(q), margin=0.2, low_margin_limit=LIMIT)
    assert d.model_key in ("sonnet", "haiku")
    assert d.reason


def test_dropdown_offers_auto_sonnet_and_haiku_only():
    assert MODEL_CHOICES == ["Auto (router mode)", "Claude Sonnet 5.5", "Claude Haiku 5.5"]
    assert MODEL_CHOICE_TO_KEY["Claude Haiku 5.5"] == "haiku"
