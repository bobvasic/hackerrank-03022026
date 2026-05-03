"""Grounded response generator.

Takes a ticket + retrieved chunks, calls Claude Sonnet with the strict
"answer only from these documents" prompt, parses structured JSON output,
and falls back to a safe escalation if anything fails.
"""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional

from llm import LLMClient
from prompts import GROUNDED_SYSTEM, GROUNDED_USER_TEMPLATE, doc_block
from schemas import (
    AgentDecision,
    CorpusChunk,
    LLMTriageOutput,
    RequestType,
    Status,
    TicketInput,
)


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> Optional[dict]:
    """Best-effort: find the first balanced JSON object in the text."""
    if not text:
        return None
    # Try direct parse first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Strip code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except Exception:
            pass
    # Greedy: find a {...} block
    m = _JSON_BLOCK_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def generate_grounded(
    *,
    ticket: TicketInput,
    company: str,
    chunks: List[CorpusChunk],
    risk_flags: List[str],
    llm: LLMClient,
) -> AgentDecision:
    model = os.environ.get("ANTHROPIC_GENERATION_MODEL", "claude-sonnet-4-5")
    user = GROUNDED_USER_TEMPLATE.format(
        company=company,
        subject=ticket.subject or "(none)",
        issue=ticket.issue,
        risk_flags=", ".join(risk_flags) if risk_flags else "(none)",
        n=len(chunks),
        docs=doc_block(chunks),
    )

    raw = llm.complete(
        model=model,
        system=GROUNDED_SYSTEM,
        user=user,
        max_tokens=900,
        temperature=0.0,
    )
    parsed = _extract_json(raw)

    if not parsed:
        # Conservative fallback: escalate cleanly.
        return AgentDecision(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=(
                "I wasn't able to confirm a safe, grounded answer for this "
                "request from the available documentation. Escalating to a "
                "human support agent."
            ),
            product_area="general_support",
            status=Status.ESCALATED,
            request_type=RequestType.PRODUCT_ISSUE,
            justification="LLM did not return parseable JSON; escalated as a safety fallback.",
        )

    # Coerce / validate
    try:
        triage = LLMTriageOutput(**parsed)
    except Exception:
        return AgentDecision(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=(
                "I wasn't able to validate the response against the support "
                "documentation. Escalating to a human."
            ),
            product_area="general_support",
            status=Status.ESCALATED,
            request_type=RequestType.PRODUCT_ISSUE,
            justification="LLM JSON failed schema validation; escalated as a safety fallback.",
        )

    status = triage.normalized_status()
    request_type = triage.normalized_request_type()
    product_area = (triage.product_area or "general_support").strip() or "general_support"

    # Soft groundedness check: if claiming `replied` but no chunks were
    # retrieved AND no cited_urls, downgrade to escalated.
    if status == Status.REPLIED and not chunks and not triage.cited_urls:
        status = Status.ESCALATED
        triage.justification = (
            (triage.justification or "")
            + " (Auto-downgraded to escalated: no supporting documents retrieved.)"
        )

    return AgentDecision(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
        response=triage.response.strip(),
        product_area=product_area,
        status=status,
        request_type=request_type,
        justification=triage.justification.strip(),
    )


__all__ = ["generate_grounded"]
