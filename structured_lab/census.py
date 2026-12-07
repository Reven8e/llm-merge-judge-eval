"""Classify model replies into exactly one reliability class and count them.

Kept self-contained (own small helpers) so the lab runs without the judge package; a test
checks that its verdicts agree with the judge's parser where both apply.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from typing import Any, Literal

from structured_lab.repair import repair_json_text

ReplyClass = Literal[
    "ok", "repaired", "malformed_json", "wrong_type", "missing_field", "refused_or_contradiction"
]
CLASSES: tuple[ReplyClass, ...] = (
    "ok",
    "repaired",
    "malformed_json",
    "wrong_type",
    "missing_field",
    "refused_or_contradiction",
)

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _extract(reply: str) -> dict[str, Any] | None:
    body = _FENCE.sub("", reply.strip()).strip()
    start = body.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(body, start)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _is_number(value: object) -> bool:
    # bool is an int subclass; a confidence of `true` is not a number.
    return isinstance(value, int | float) and not isinstance(value, bool)


def classify_reply(reply: str, *, key: str = "same_development") -> ReplyClass:
    """Name what happened to one reply. Syntax first, then shape, then meaning."""
    obj = _extract(reply)
    was_repaired = False
    if obj is None:
        fixed = repair_json_text(reply)
        obj = json.loads(fixed) if fixed is not None else None
        if obj is None:
            return "malformed_json"
        was_repaired = True
    # Valid JSON that disowns itself: a refusal flag is a semantic problem no schema fixes.
    if obj.get("refused") is True:
        return "refused_or_contradiction"
    if key not in obj or "confidence" not in obj:
        return "missing_field"
    if not isinstance(obj[key], bool) or not _is_number(obj["confidence"]):
        return "wrong_type"
    return "repaired" if was_repaired else "ok"


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _entry(k: int, n: int) -> dict[str, Any]:
    ci = wilson_interval(k, n)
    return {
        "count": k,
        "rate": k / n if n else None,
        "wilson95": [round(ci[0], 6), round(ci[1], 6)] if ci else None,
    }


def census(replies: Iterable[str], *, key: str = "same_development") -> dict[str, Any]:
    """Count replies per class, with rates and 95% Wilson intervals.

    `syntax_failure` is repaired + malformed_json: replies a plain `json.loads` would have
    lost, whether or not the repair pass then recovered them.
    """
    counts = dict.fromkeys(CLASSES, 0)
    for reply in replies:
        counts[classify_reply(reply, key=key)] += 1
    n = sum(counts.values())
    return {
        "n": n,
        "classes": {c: _entry(counts[c], n) for c in CLASSES},
        "syntax_failure": _entry(counts["repaired"] + counts["malformed_json"], n),
    }
