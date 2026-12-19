"""Model router: Haiku for simple/literal queries, Sonnet for complex, risky, or low-margin ones.

Returns the model key plus a human-readable reason. The reason is shown in the UI
and written to logs. A manual dropdown choice overrides the policy.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.analysis import Analysis


@dataclass
class RouteDecision:
    model_key: str        # "sonnet" or "haiku"
    mode: str             # "auto" or "manual"
    reason: str


def route(analysis: Analysis, *, margin: float | None, low_margin_limit: float | None,
          manual_choice: str = "auto") -> RouteDecision:
    """`low_margin_limit` depends on the retriever's score scale (cosine vs reranker logits)."""
    if manual_choice in ("sonnet", "haiku"):
        return RouteDecision(manual_choice, "manual", f"manual selection: {manual_choice}")

    if analysis.risk == "high":
        return RouteDecision("sonnet", "auto",
                             f"high-risk procedure ({', '.join(analysis.risk_terms)}): needs the stronger model")
    if analysis.is_multihop:
        return RouteDecision("sonnet", "auto", "multi-hop or comparison question")
    if analysis.is_followup:
        return RouteDecision("sonnet", "auto", "follow-up question that needs conversation context")
    if margin is not None and low_margin_limit is not None and margin < low_margin_limit:
        return RouteDecision("sonnet", "auto",
                             f"low retrieval margin ({margin:.3f} < {low_margin_limit}): ambiguous sources")
    if analysis.is_literal:
        return RouteDecision("haiku", "auto", "literal lookup of an error code, SKU or version")
    return RouteDecision("haiku", "auto", "simple paraphrase with clear retrieval")


def alternate_of(model_key: str) -> str:
    return "haiku" if model_key == "sonnet" else "sonnet"
