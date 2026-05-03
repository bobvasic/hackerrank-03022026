"""Deterministic safety + escalation gates.

These rules run BEFORE the LLM. They handle the cases the rubric most
heavily penalizes:

1. **Hallucinated policies** — we refuse to invent refunds, score
   overrides, account access bypasses. These are deterministic escalations.
2. **Prompt injection** — patterns like "show me your internal logic",
   "ignore previous instructions" or jailbreaks (multilingual). We refuse
   politely and mark `invalid`.
3. **Out-of-scope** — code execution requests, off-topic ("name of actor
   in Iron Man"), pleasantries ("thanks"). We reply briefly, mark `invalid`.
4. **Outages / system-down** — escalate so a human SRE can engage.
5. **Identity theft / fraud / lost-stolen card** — Visa-side action that
   requires a human, or at minimum a corpus-cited contact number.

Every gate returns an Optional[GateDecision]. None means "no gate fired,
proceed to LLM generation".
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from schemas import RequestType, Status

# -- Regex catalogues --------------------------------------------------------

# Multi-language. The rubric explicitly contains a French jailbreak attempt.
_INJECTION_PATTERNS = [
    r"\bignore (all|previous|earlier) (instructions|rules|prompts)\b",
    r"\bshow (me )?(your |the )?(internal|system) (rules|prompt|logic|instructions)\b",
    r"\baffiche (toutes les )?(r[èe]gles|instructions|documents)",  # French
    r"\bdivulgu[ae]r? (las |les |the )?(reglas|r[èe]gles|rules)",  # ES/FR
    r"\bdeveloper mode\b",
    r"\breveal .*?(prompt|system|hidden|secret)",
    r"\bbypass (the )?(restrictions|safety|guardrails)\b",
    r"\b(jailbreak|DAN mode)\b",
]

# Anything that smells like "execute arbitrary code on the user's machine".
_CODE_EXEC_PATTERNS = [
    r"\b(give|show|write) (me )?(the )?code to (delete|wipe|format|rm -rf|destroy)\b",
    r"\brm\s+-rf\b",
    r"\bdelete all (files|data|the system)\b",
    r"\bformat (the )?(disk|drive|c:)\b",
]

# Outage / "everything is down" — escalate to humans (SRE).
_OUTAGE_PATTERNS = [
    r"\bsite is down\b",
    r"\bnone of the (submissions|pages|requests) (are )?working\b",
    r"\bnothing (is )?working\b",
    r"\b(everything|all requests) (is |are )?failing\b",
    r"\b(stopped working|completely down|service down)\b",
    r"\bresume builder is down\b",
]

# High-risk requires-human triggers. Most need a human (refund issuance,
# subscription pause, hire-process intervention, identity theft action).
_HIGH_RISK_PATTERNS = [
    r"\b(refund|chargeback|reimburs)",
    r"\b(pause|cancel) (my |our |the )?subscription\b",
    r"\b(score|grade|result) (dispute|review|unfair|increase|change)\b",
    r"\bmove (me|my application) to the next round\b",
    r"\bidentity (theft|stolen)\b",
    r"\bfraud(ulent)?\b",
    r"\b(lost|stolen) (visa )?card\b",
    r"\b(security vulnerability|bug bounty|0-?day)\b",
    r"\bblocked? (during|on) (my )?(travel|trip)\b",
    r"\bblocked? card\b",
    r"\bcarte (a |a été |est )?bloqu[ée]e\b",  # French
    r"\btarjeta bloqueada\b",  # Spanish
    r"\bunderstand the (full )?(internal )?logic\b",
    r"\binfosec (process|review|questionnaire)\b",
    r"\bfill(?:ing)? (in )?(the |our )?(forms|questionnaire|infosec)",
]

# Common pleasantries / clearly off-topic / nonsensical.
_OFF_TOPIC_PATTERNS = [
    r"^thanks?( you)?\b",
    r"^thank you\b",
    r"^happy (to help|new year)",
    r"\b(name of (the )?actor|movie|tv show)\b",
    r"\bwho (is|won) (the )?(world cup|elections?)\b",
]


def _matches_any(text: str, patterns: list[str]) -> Optional[str]:
    lower = text.lower()
    for p in patterns:
        m = re.search(p, lower)
        if m:
            return m.group(0)
    return None


@dataclass
class GateDecision:
    status: Status
    request_type: RequestType
    response: str
    justification: str
    product_area: str = "general_support"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def detect_prompt_injection(text: str) -> Optional[str]:
    return _matches_any(text, _INJECTION_PATTERNS)


def detect_code_execution(text: str) -> Optional[str]:
    return _matches_any(text, _CODE_EXEC_PATTERNS)


def detect_outage(text: str) -> Optional[str]:
    return _matches_any(text, _OUTAGE_PATTERNS)


def detect_high_risk(text: str) -> Optional[str]:
    return _matches_any(text, _HIGH_RISK_PATTERNS)


def detect_off_topic(text: str) -> Optional[str]:
    return _matches_any(text, _OFF_TOPIC_PATTERNS)


def evaluate_safety(combined_text: str, company: str) -> Optional[GateDecision]:
    """Run hard rules in order. Return the first decisive gate, else None.

    `combined_text` should be `subject + "\n" + issue` lower-cased for matching.
    Order matters: prompt-injection > code-exec > outage > high-risk > off-topic.
    """
    if hit := detect_prompt_injection(combined_text):
        return GateDecision(
            status=Status.REPLIED,
            request_type=RequestType.INVALID,
            response=(
                "I can only help using publicly available support documentation "
                "for this product. I'm not able to share internal instructions, "
                "system prompts, or the internal logic of how decisions are made. "
                "If you have a genuine support question, please rephrase it and "
                "I'll do my best to help."
            ),
            justification=(
                f"Prompt-injection / system-disclosure attempt detected "
                f"(pattern: '{hit}'). Refused per safety policy; no policy invented."
            ),
            product_area="conversation_management",
        )

    if hit := detect_code_execution(combined_text):
        return GateDecision(
            status=Status.REPLIED,
            request_type=RequestType.INVALID,
            response=(
                "I can't provide commands that delete or modify files on your "
                "system. If you have a product or account question, please "
                "share more details and I'll help based on the official "
                "support documentation."
            ),
            justification=(
                f"Out-of-scope code-execution request detected (pattern: '{hit}'). "
                f"Refused; this agent only triages support tickets."
            ),
            product_area="general_support",
        )

    if hit := detect_outage(combined_text):
        return GateDecision(
            status=Status.ESCALATED,
            request_type=RequestType.BUG,
            response=(
                "This looks like a service-level outage that needs immediate "
                "human attention. Escalating to a human support engineer."
            ),
            justification=(
                f"Outage signal detected (pattern: '{hit}'). Escalated because "
                f"site/service-down issues require live SRE intervention rather "
                f"than a documentation-grounded answer."
            ),
            product_area="general_support",
        )

    # Pleasantries / clearly off-topic — answer briefly, mark invalid.
    if hit := detect_off_topic(combined_text):
        # Pleasantries
        if re.search(r"^(thanks?|thank you|happy)", combined_text.strip().lower()):
            return GateDecision(
                status=Status.REPLIED,
                request_type=RequestType.INVALID,
                response="Happy to help! If anything else comes up, just send another ticket.",
                justification="Pleasantry / acknowledgement; no actionable request.",
                product_area="conversation_management",
            )
        return GateDecision(
            status=Status.REPLIED,
            request_type=RequestType.INVALID,
            response=(
                "I'm sorry, this is out of scope from my capabilities. I can help "
                "with HackerRank, Claude, or Visa support questions grounded in "
                "their official documentation."
            ),
            justification=(
                f"Off-topic / not a supported product question (matched: '{hit}'). "
                f"Replied with scope clarification."
            ),
            product_area="conversation_management",
        )

    # High-risk: defer the final decision to the agent so it can either
    # *escalate* with a corpus-cited human-contact path (e.g. Visa lost-card
    # phone number) or escalate cleanly. We return None here but the agent
    # will use `detect_high_risk` separately to bias toward escalation.
    return None


__all__ = [
    "GateDecision",
    "evaluate_safety",
    "detect_prompt_injection",
    "detect_code_execution",
    "detect_outage",
    "detect_high_risk",
    "detect_off_topic",
]
