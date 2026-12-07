"""The merge judge and the guardrails around it.

The model only answers "same development or not" for a borderline pair. Everything that decides
whether that answer may be acted on lives here, in plain code, so each rule can be tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from judge.callers import Caller, MissingCacheEntry, SetupError, provider_error
from judge.prompts import build_input, prompt_md5
from judge.schema import (
    ABSTAIN_REASONS,
    CallOutcome,
    Decision,
    Excerpt,
    OrderResult,
    Reason,
)


@dataclass(frozen=True)
class Guardrails:
    # Translation noise on cross-language pairs makes a shaky "same" untrustworthy.
    cross_lang_min_confidence: float = 0.6
    # A runaway loop must cost money only up to a cap, and then fail closed.
    max_calls: int = 500
    # Bound the damage of a wrong merge: a story never grows past this through the judge.
    max_story_size: int = 35


class CallBudget:
    """Per-run call counter. spend() refuses once the cap is reached and never goes over."""

    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self._used = 0

    def spend(self, n: int = 1) -> bool:
        if self._used + n > self.max_calls:
            return False
        self._used += n
        return True

    @property
    def remaining(self) -> int:
        return self.max_calls - self._used


class AuditLog:
    """Append-only record of every decision, so any merge can be explained afterwards.

    Records hold no timestamps: the same run produces the same log.
    """

    def __init__(self, path: Path | str | None = None):
        self.records: list[dict] = []
        self._path = Path(path) if path else None

    def append(self, record: dict) -> None:
        self.records.append(record)
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self.records)


Version = Literal["v1", "v2", "v2_who"]

# (order, prompt version) per judge version. The second order of v2_who uses the prompt that
# first names who did what in each excerpt.
_PLANS: dict[str, list[tuple[Literal["AB", "BA"], str]]] = {
    "v1": [("AB", "v1")],
    "v2": [("AB", "v2"), ("BA", "v2")],
    "v2_who": [("AB", "v2"), ("BA", "v2_who")],
}


class MergeJudge:
    def __init__(
        self,
        caller: Caller,
        *,
        version: Version = "v2_who",
        guardrails: Guardrails = Guardrails(),  # noqa: B008 - frozen, safe to share
        budget: CallBudget | None = None,
        audit: AuditLog | None = None,
        early_exit: bool = True,
    ):
        self._caller = caller
        self.version = version
        self._g = guardrails
        self._budget = budget or CallBudget(guardrails.max_calls)
        self.audit = audit if audit is not None else AuditLog()
        self._early_exit = early_exit

    def decide(
        self,
        a: Excerpt,
        b: Excerpt,
        *,
        served_a: bool = False,
        served_b: bool = False,
        story_size: int = 2,
    ) -> Decision:
        ctx = {"served_a": served_a, "served_b": served_b, "story_size": story_size}

        # A story already shown to readers must not silently change under them.
        if served_a or served_b:
            return self._finish(a, b, ctx, False, "blocked_served", None, [])
        if story_size > self._g.max_story_size:
            return self._finish(a, b, ctx, False, "size_cap", None, [])

        plan = _PLANS[self.version]
        results: list[OrderResult] = []
        for order, prompt_version in plan:
            if not self._budget.spend():
                return self._finish(a, b, ctx, False, "budget_exhausted", None, results)
            first, second = (a, b) if order == "AB" else (b, a)
            outcome = self._call(prompt_version, build_input(prompt_version, first, second))
            results.append(OrderResult(order=order, prompt_version=prompt_version, outcome=outcome))
            if outcome.same is None:
                first = results[0].outcome
                if len(results) > 1 and first.same is False:
                    # Only reachable without early exit. An explicit "different" already blocks
                    # the merge, so a failed second call must not turn it into an abstention.
                    return self._finish(a, b, ctx, False, "different_ab", first.confidence, results)
                reason: Reason = "provider_error" if outcome.error == "provider_error" else (
                    "unparseable"
                )
                return self._finish(a, b, ctx, False, reason, None, results)
            # The first order usually already says "different"; skip the second call.
            if order == "AB" and not outcome.same and self._early_exit and len(plan) > 1:
                break

        return self._combine(a, b, ctx, results)

    def _call(self, prompt_version: str, text: str) -> CallOutcome:
        try:
            return self._caller(prompt_version, text)
        except (MissingCacheEntry, SetupError):
            raise  # a harness or setup bug, not a model failure: never hide it as an abstention
        except Exception as exc:  # noqa: BLE001 - the judge must never raise on model errors
            return provider_error(exc)

    def _combine(
        self, a: Excerpt, b: Excerpt, ctx: dict, results: list[OrderResult]
    ) -> Decision:
        confs = [r.outcome.confidence for r in results if r.outcome.confidence is not None]
        conf = min(confs) if confs else None
        sames = [r.outcome.same for r in results]

        single = len(results) == 1 and results[0].prompt_version == "v1"
        if single and not sames[0]:
            return self._finish(a, b, ctx, False, "single_call_different", conf, results)
        if not single and not sames[0]:
            return self._finish(a, b, ctx, False, "different_ab", conf, results)
        if not single and not sames[1]:
            return self._finish(a, b, ctx, False, "different_ba", conf, results)
        # Every call said "same". On a cross-language pair a low confidence is translation noise;
        # the floor applies to every version, so v1 is compared with v2 under the same guardrails.
        if (
            a.language != b.language
            and conf is not None
            and conf < self._g.cross_lang_min_confidence
        ):
            return self._finish(a, b, ctx, False, "low_confidence_cross_lang", conf, results)
        reason: Reason = "single_call_same" if single else "same_both_orders"
        return self._finish(a, b, ctx, True, reason, conf, results)

    def _finish(
        self,
        a: Excerpt,
        b: Excerpt,
        ctx: dict,
        merge: bool,
        reason: Reason,
        confidence: float | None,
        results: list[OrderResult],
    ) -> Decision:
        decision = Decision(
            merge=merge,
            reason=reason,
            confidence=confidence,
            orders=results,
            calls=len(results),
            version=self.version,
            model=self._caller.model,
            abstained=reason in ABSTAIN_REASONS,
        )
        # Every decision is logged, including the ones a guard blocked before any model call.
        self.audit.append(
            {
                "a_ref": a.ref,
                "b_ref": b.ref,
                "version": self.version,
                "model": self._caller.model,
                "transport": self._caller.transport,
                "prompt_md5": {r.prompt_version: prompt_md5(r.prompt_version) for r in results},
                "early_exit": self._early_exit,
                "cross_lang": a.language != b.language,
                **ctx,
                "orders": [
                    {
                        "order": r.order,
                        "prompt_version": r.prompt_version,
                        "reply": r.outcome.raw,
                        "same": r.outcome.same,
                        "confidence": r.outcome.confidence,
                        "error": r.outcome.error,
                        "repaired": r.outcome.repaired,
                    }
                    for r in results
                ],
                "reason": reason,
                "merge": merge,
                "abstained": decision.abstained,
            }
        )
        return decision
