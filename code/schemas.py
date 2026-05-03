"""Pydantic schemas for structured agent I/O.

These schemas are the *contract* between the LLM, the retriever, and the
evaluator's output CSV. We enforce enum values strictly so the agent can
never emit an out-of-spec status / request_type.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Status(str, Enum):
    REPLIED = "replied"
    ESCALATED = "escalated"


class RequestType(str, Enum):
    PRODUCT_ISSUE = "product_issue"
    FEATURE_REQUEST = "feature_request"
    BUG = "bug"
    INVALID = "invalid"


class Company(str, Enum):
    HACKERRANK = "HackerRank"
    CLAUDE = "Claude"
    VISA = "Visa"
    NONE = "None"


class CorpusChunk(BaseModel):
    """A retrieved chunk of support documentation."""

    company: str
    title: str
    source_url: str
    path: str
    text: str
    section: str = ""
    score: float = 0.0


class TicketInput(BaseModel):
    """Raw input row from support_tickets.csv."""

    issue: str
    subject: str = ""
    company: str = "None"

    @field_validator("issue", "subject", "company", mode="before")
    @classmethod
    def _stringify(cls, v):
        if v is None:
            return ""
        return str(v).strip()


class AgentDecision(BaseModel):
    """Final structured output for a single ticket. Maps 1:1 to output.csv."""

    issue: str
    subject: str
    company: str
    response: str = Field(..., description="User-facing answer or escalation message")
    product_area: str = Field(
        ...,
        description="Most relevant support category / domain area",
    )
    status: Status
    request_type: RequestType
    justification: str = Field(
        ...,
        description="Concise rationale referencing retrieved corpus when applicable",
    )

    def to_row(self) -> dict:
        """Output row matching the official output.csv header order."""
        return {
            "issue": self.issue,
            "subject": self.subject,
            "company": self.company,
            "response": self.response,
            "product_area": self.product_area,
            "status": self.status.value,
            "request_type": self.request_type.value,
            "justification": self.justification,
        }


class LLMTriageOutput(BaseModel):
    """Schema the LLM must populate. Keep fields LLM-friendly (no enums in
    the wire format; we coerce to enums after parsing)."""

    status: str
    request_type: str
    product_area: str
    response: str
    justification: str
    cited_urls: List[str] = []

    def normalized_status(self) -> Status:
        s = self.status.strip().lower()
        if s in ("replied", "reply", "answer", "answered"):
            return Status.REPLIED
        if s in ("escalated", "escalate", "human"):
            return Status.ESCALATED
        # Conservative default: when in doubt, escalate.
        return Status.ESCALATED

    def normalized_request_type(self) -> RequestType:
        r = self.request_type.strip().lower().replace("-", "_").replace(" ", "_")
        for rt in RequestType:
            if rt.value == r:
                return rt
        # Conservative default for unknowns: invalid.
        return RequestType.INVALID
