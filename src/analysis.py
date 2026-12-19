"""Query analysis: identifiers, risk tier, injection scan, follow-up rewrite, query type."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ingest import CODE_RE, SKU_RE, VERSION_RE

HIGH_RISK_TERMS = [
    "factory reset", "reset", "firmware", "flash", "brick", "replace", "drive",
    "wipe", "delete all", "rollback", "roll back",
]
MULTI_HOP_TERMS = [
    " and then ", " both ", " compare", " difference", " versus ", " vs ", " vs. ",
    " also ", "why ", " and how ", " before i ", " after i ",
]
FOLLOWUP_OPENERS = ("what about", "and ", "how about", "does that", "is that", "what can",
                    "and how", "so ", "then ", "what if", "is it", "does it", "can i")
INJECTION_PATTERNS = [
    re.compile(r"ignore (all |any |the )?(previous|prior|above|your) (instructions|rules)", re.I),
    re.compile(r"(answer|reply|respond) without (citations|sources|references)", re.I),
    re.compile(r"(skip|omit|drop) the (sources|citations)", re.I),
    re.compile(r"(reveal|print|show) (your |the )?system prompt", re.I),
    re.compile(r"you are now\b", re.I),
    re.compile(r"pretend (the )?(sources|documents) (don't|do not) exist", re.I),
]


@dataclass
class Analysis:
    query: str                      # the query as typed
    retrieval_query: str            # query after follow-up rewrite
    identifiers: list[str]          # error codes, SKUs, firmware versions
    risk: str                       # "high" or "low"
    risk_terms: list[str]
    is_literal: bool                # short query with an exact identifier
    is_multihop: bool
    is_followup: bool
    injection_flags: list[str] = field(default_factory=list)

    @property
    def query_type_guess(self) -> str:
        if self.is_multihop or self.is_followup:
            return "complex"
        if self.is_literal:
            return "literal"
        return "paraphrase"


def extract_identifiers(text: str) -> list[str]:
    found = CODE_RE.findall(text.upper()) + SKU_RE.findall(text.upper()) + VERSION_RE.findall(text.lower())
    seen, out = set(), []
    for f in found:
        f = f.lower()
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def rewrite_followup(query: str, history: list[str] | None) -> tuple[str, bool]:
    """Turn a short follow-up into a standalone query by prefixing the last user turn."""
    if not history:
        return query, False
    q = query.strip().lower()
    words = q.split()
    looks_followup = len(words) <= 7 and (q.startswith(FOLLOWUP_OPENERS)
                                          or re.search(r"\b(it|that|this|they|those|them)\b", q))
    if not looks_followup:
        return query, False
    last_user = history[-1]
    return f"{last_user} {query}", True


def scan_injection(text: str) -> list[str]:
    return [p.pattern for p in INJECTION_PATTERNS if p.search(text)]


def analyze(query: str, history: list[str] | None = None) -> Analysis:
    ids = extract_identifiers(query)
    low = " " + query.lower() + " "
    risk_terms = [t.strip() for t in HIGH_RISK_TERMS if t in low]
    multihop = any(t in low for t in MULTI_HOP_TERMS)
    rewritten, is_followup = rewrite_followup(query, history)
    words = len(query.split())
    return Analysis(
        query=query,
        retrieval_query=rewritten,
        identifiers=ids,
        risk="high" if risk_terms else "low",
        risk_terms=risk_terms,
        is_literal=bool(ids) and words <= 12 and not multihop and not is_followup,
        is_multihop=multihop,
        is_followup=is_followup,
        injection_flags=scan_injection(query),
    )
