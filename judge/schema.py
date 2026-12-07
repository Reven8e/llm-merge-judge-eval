"""Data contracts shared by the judge, the eval harness and the tests."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, StrictBool


class Excerpt(BaseModel):
    """One side of a pair."""

    text: str
    outlet: str | None = None
    language: Literal["he", "ar", "en"]
    published: str | None = None  # "2026-06-08" or "2026-06-08T21:35" (naive, local)
    url: str | None = None
    ref: str | None = None  # hashed article ref


class JudgeVerdict(BaseModel):
    """Structured-output target. StrictBool: the string "false" must not pass as a bool."""

    same_development: StrictBool
    confidence: float = Field(ge=0.0, le=1.0)


class WhoVerdict(JudgeVerdict):
    """Output of the second-call prompt, which first names who did what in each excerpt."""

    a: str
    b: str


class LegacyVerdict(BaseModel):
    """Output of the v1 prompt (the older same-event wording)."""

    same_event: StrictBool
    confidence: float = Field(ge=0.0, le=1.0)


ErrorKind = Literal["unparseable", "provider_error", "schema_violation"]


class CallOutcome(BaseModel):
    """What ONE model call produced, after parsing."""

    # Raw reply text (prompt_json), or a JSON dump of the parsed object / error text (structured).
    raw: str
    same: bool | None  # None => unparseable or provider error
    confidence: float | None
    error: ErrorKind | None = None
    repaired: bool = False  # True if the parse needed the bounded repair pass
    latency_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


Reason = Literal[
    "same_both_orders",
    "different_ab",
    "different_ba",
    "blocked_served",
    "size_cap",
    "budget_exhausted",
    "low_confidence_cross_lang",
    "unparseable",
    "provider_error",
    "single_call_same",
    "single_call_different",
]

# Reasons where the judge could not answer: the merge fails closed.
ABSTAIN_REASONS: frozenset[str] = frozenset(
    {"unparseable", "provider_error", "budget_exhausted", "low_confidence_cross_lang"}
)


class OrderResult(BaseModel):
    order: Literal["AB", "BA"]
    prompt_version: str
    outcome: CallOutcome


class Decision(BaseModel):
    merge: bool
    reason: Reason
    confidence: float | None
    orders: list[OrderResult]
    calls: int
    version: str
    model: str
    # True when the judge could not answer (see ABSTAIN_REASONS); merge is then always False.
    abstained: bool
