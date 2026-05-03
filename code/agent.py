"""End-to-end triage agent.

Orchestrates: input normalization → company routing → safety gates →
hybrid retrieval → grounded generation → final structured output.

This module is UI-agnostic. The CLI runner and the TUI both consume it.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from corpus import load_corpus, shard_by_company
from generator import generate_grounded
from llm import LLMClient
from prompts import doc_block
from retriever import HybridRetriever
from router import route_company
from safety import (
    GateDecision,
    detect_high_risk,
    detect_off_topic,
    detect_outage,
    detect_prompt_injection,
    evaluate_safety,
)
from schemas import AgentDecision, CorpusChunk, RequestType, Status, TicketInput


@dataclass
class TraceStep:
    """A single step recorded for the TUI / debugging."""

    name: str
    detail: str = ""


@dataclass
class TriageResult:
    decision: AgentDecision
    company_used: str
    retrieved: List[CorpusChunk]
    risk_flags: List[str]
    trace: List[TraceStep] = field(default_factory=list)


class TriageAgent:
    """High-level orchestrator. Construct once, reuse across tickets."""

    def __init__(
        self,
        repo_root: Path,
        embedding_model: Optional[str] = None,
    ):
        self.repo_root = Path(repo_root)
        self.data_root = self.repo_root / "data"
        self.cache_root = self.data_root / "index"
        self.llm_cache = self.repo_root / ".cache" / "llm"
        seed = int(os.environ.get("RANDOM_SEED", "42"))
        random.seed(seed)
        np.random.seed(seed)

        self.llm = LLMClient(cache_dir=self.llm_cache)
        self.retriever = HybridRetriever(
            cache_dir=self.cache_root,
            embedding_model_name=(
                embedding_model
                or os.environ.get(
                    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
                )
            ),
        )
        self._loaded = False

    def load(self) -> None:
        """Build (or load from cache) all per-company indexes."""
        if self._loaded:
            return
        chunks = load_corpus(self.data_root)
        shards = shard_by_company(chunks)
        self.retriever.build_or_load(shards)
        self._loaded = True

    # -----------------------------------------------------------------
    # Per-ticket pipeline
    # -----------------------------------------------------------------

    def triage(self, ticket: TicketInput) -> TriageResult:
        if not self._loaded:
            self.load()

        trace: List[TraceStep] = []
        combined = f"{ticket.subject}\n{ticket.issue}".strip()

        # 1. Company routing
        company = route_company(
            declared=ticket.company,
            issue=ticket.issue,
            subject=ticket.subject,
            llm=self.llm,
        )
        trace.append(TraceStep("Company routed", f"declared={ticket.company!r} → used={company!r}"))

        # 2. Risk pre-flags (used both for safety gates and as LLM context)
        risk_flags: List[str] = []
        if hit := detect_prompt_injection(combined):
            risk_flags.append(f"prompt_injection: {hit}")
        if hit := detect_outage(combined):
            risk_flags.append(f"outage: {hit}")
        if hit := detect_high_risk(combined):
            risk_flags.append(f"high_risk: {hit}")
        if hit := detect_off_topic(combined):
            risk_flags.append(f"off_topic: {hit}")
        trace.append(TraceStep("Risk pre-flags", "; ".join(risk_flags) or "(none)"))

        # 3. Hard safety gates (return early when decisive)
        gate = evaluate_safety(combined, company)
        if gate is not None:
            trace.append(TraceStep("Safety gate fired", gate.justification))
            decision = AgentDecision(
                issue=ticket.issue,
                subject=ticket.subject,
                company=ticket.company,
                response=gate.response,
                product_area=gate.product_area,
                status=gate.status,
                request_type=gate.request_type,
                justification=gate.justification,
            )
            return TriageResult(
                decision=decision,
                company_used=company,
                retrieved=[],
                risk_flags=risk_flags,
                trace=trace,
            )

        # 4. Retrieval (only when company is known + not gated).
        # We use top_k=7 and a wider candidate_k=40 so that important but
        # lower-ranked docs (e.g. "how to delete a conversation" buried
        # behind generic "sensitive data" hits) still surface to the LLM.
        retrieved: List[CorpusChunk] = []
        if company in ("HackerRank", "Claude", "Visa"):
            query = (ticket.subject + " " + ticket.issue).strip()
            retrieved = self.retriever.search(
                query, company=company, top_k=7, candidate_k=40
            )
        trace.append(
            TraceStep(
                "Retrieval",
                f"{len(retrieved)} chunks from {company} corpus"
                + (f"; top: {retrieved[0].title}" if retrieved else ""),
            )
        )

        # 5. If company is None and no docs, escalate cleanly.
        if company == "None" and not retrieved:
            decision = AgentDecision(
                issue=ticket.issue,
                subject=ticket.subject,
                company=ticket.company,
                response=(
                    "This ticket doesn't include enough information for me to "
                    "identify which product or platform it relates to. Escalating "
                    "to a human support agent for clarification."
                ),
                product_area="general_support",
                status=Status.ESCALATED,
                request_type=RequestType.INVALID,
                justification=(
                    "Company could not be identified from declared field, "
                    "keywords, or LLM router; no retrieval possible."
                ),
            )
            trace.append(TraceStep("Unknown company → escalate", ""))
            return TriageResult(
                decision=decision,
                company_used=company,
                retrieved=[],
                risk_flags=risk_flags,
                trace=trace,
            )

        # 6. Grounded generation. The LLM receives:
        #   - the ticket
        #   - retrieved corpus chunks (with source_url metadata)
        #   - the risk pre-flags as context (NOT as a hard override)
        # The grounded system prompt is responsible for the final decision:
        #   - If corpus has clear guidance (e.g. Visa contact numbers for a
        #     lost card, deletion steps for a Claude conversation), reply
        #     with those grounded steps even on "sensitive" topics.
        #   - If the request requires the agent to take an action (issue a
        #     refund, change a score, modify an account), escalate.
        #   - If the corpus does not contain a safe answer, escalate.
        decision = generate_grounded(
            ticket=ticket,
            company=company,
            chunks=retrieved,
            risk_flags=risk_flags,
            llm=self.llm,
        )
        trace.append(TraceStep("Final decision", f"{decision.status.value} / {decision.request_type.value}"))

        return TriageResult(
            decision=decision,
            company_used=company,
            retrieved=retrieved,
            risk_flags=risk_flags,
            trace=trace,
        )


__all__ = ["TriageAgent", "TriageResult", "TraceStep"]
