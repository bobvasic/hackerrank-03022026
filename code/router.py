"""Company router.

Cheap deterministic keyword routing first, with a Claude Haiku fallback
when the input field is `None` (the participant's own classifier needs to
decide which corpus to retrieve from).
"""
from __future__ import annotations

import os
import re
from typing import Optional

from llm import LLMClient
from prompts import COMPANY_ROUTER_SYSTEM


_HACKERRANK_KW = re.compile(
    r"\b(hackerrank|hacker rank|hr (test|assessment|interview)|"
    r"interviewer|recruiter|candidate|test invite|reinvite|"
    r"assessment|coding (test|challenge)|certificate|library question|"
    r"screen test|interviewer panel|mock interview|skillup|engage)\b",
    re.I,
)

_CLAUDE_KW = re.compile(
    r"\b(claude|anthropic|claude\.ai|claude code|claude desktop|"
    r"bedrock|aws bedrock|mcp|model context protocol|lti key|"
    r"claude api|sonnet|opus|haiku)\b",
    re.I,
)

_VISA_KW = re.compile(
    r"\b(visa|traveller'?s? cheques?|merchant|chargeback|"
    r"card (was )?(stolen|lost|blocked)|tarjeta|carte visa|"
    r"dispute (a |the )?charge|fraud(ulent)? (transaction|charge)|"
    r"identity theft|us virgin islands|minimum spend)\b",
    re.I,
)


def keyword_route(text: str) -> Optional[str]:
    """Return company name if keywords clearly identify it, else None."""
    hr = bool(_HACKERRANK_KW.search(text))
    cl = bool(_CLAUDE_KW.search(text))
    vi = bool(_VISA_KW.search(text))
    score = sum([hr, cl, vi])
    if score == 1:
        if hr:
            return "HackerRank"
        if cl:
            return "Claude"
        if vi:
            return "Visa"
    return None


def route_company(
    *,
    declared: str,
    issue: str,
    subject: str,
    llm: Optional[LLMClient] = None,
) -> str:
    """Pick the corpus to search.

    1. If `declared` is a known company, trust it.
    2. Else try keyword heuristics on subject+issue.
    3. Else ask Haiku.
    4. Else "None".
    """
    declared_norm = (declared or "").strip().lower()
    if declared_norm in ("hackerrank", "claude", "visa"):
        return {"hackerrank": "HackerRank", "claude": "Claude", "visa": "Visa"}[declared_norm]

    combined = f"{subject}\n{issue}"
    kw = keyword_route(combined)
    if kw:
        return kw

    # LLM fallback (cheap Haiku call)
    if llm is None:
        return "None"
    try:
        text = llm.complete(
            model=os.environ.get("ANTHROPIC_CLASSIFICATION_MODEL", "claude-haiku-4-5"),
            system=COMPANY_ROUTER_SYSTEM,
            user=f"Subject: {subject}\nIssue: {issue}",
            max_tokens=10,
            temperature=0.0,
        ).strip()
    except Exception:
        return "None"

    for cand in ("HackerRank", "Claude", "Visa", "None"):
        if cand.lower() in text.lower():
            return cand
    return "None"


__all__ = ["route_company", "keyword_route"]
