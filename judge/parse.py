"""Hand parsing of a prompt-JSON reply (the transport that asks for JSON in plain text)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence

from judge.schema import CallOutcome

_FENCE = re.compile(r"```[A-Za-z0-9_-]*")


def _candidate(reply: str) -> str | None:
    """The reply without code fences, from its first "{"; None when there is no "{"."""
    text = _FENCE.sub("", reply or "")
    start = text.find("{")
    return text[start:] if start != -1 else None


def extract_json_object(reply: str) -> dict | None:
    """The first JSON object in a reply, tolerating fences and prose around it."""
    text = _candidate(reply)
    if text is None:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _try_repair(reply: str) -> dict | None:
    # Imported lazily: the repair pass is optional and lives in the reliability lab.
    try:
        from structured_lab.repair import repair_json_text
    except ImportError:
        return None
    text = _candidate(reply)
    if text is None:
        return None
    end = text.rfind("}")
    fixed = repair_json_text(text[: end + 1] if end != -1 else text)
    return extract_json_object(fixed) if fixed else None


def _fail(reply: str, error: str, *, repaired: bool = False) -> CallOutcome:
    return CallOutcome(
        raw=reply, same=None, confidence=None, error=error, repaired=repaired  # type: ignore[arg-type]
    )


def parse_reply(
    reply: str,
    *,
    key: str = "same_development",
    strict: bool = True,
    repair: bool = True,
    string_fields: Sequence[str] = (),
) -> CallOutcome:
    """Turn a model reply into a CallOutcome.

    strict=True (default): the value must be a real JSON bool and the confidence a real number.
    strict=False is the legacy behaviour, kept only to document a trap: the value goes through
    bool(), so the string "false" becomes True and would merge two stories.
    repair=True: the bounded repair runs only when no object could be extracted at all, never on
    a reply that already parses.
    string_fields: further keys that must be present as strings (the schema of the structured
    transport requires them, so this parser must too).
    A reply that carries `"refused": true` is rejected whatever else it says: a verdict from a
    reply that disowns itself must not merge anything.
    """
    obj = extract_json_object(reply)
    repaired = False
    if obj is None and repair:
        obj = _try_repair(reply)
        repaired = obj is not None
    if obj is None:
        return _fail(reply, "unparseable")
    if key not in obj:
        return _fail(reply, "schema_violation", repaired=repaired)

    if obj.get("refused") is True or not all(isinstance(obj.get(f), str) for f in string_fields):
        return _fail(reply, "schema_violation", repaired=repaired)

    value = obj[key]
    conf = obj.get("confidence")
    if strict:
        if not isinstance(value, bool):
            return _fail(reply, "schema_violation", repaired=repaired)
        is_num = isinstance(conf, int | float) and not isinstance(conf, bool)
        if not is_num or not math.isfinite(conf):
            return _fail(reply, "schema_violation", repaired=repaired)
        same, confidence = value, float(conf)
    else:
        same = bool(value)
        try:
            confidence = float(conf)
        except (TypeError, ValueError):
            confidence = 0.0
        if not math.isfinite(confidence):
            confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return CallOutcome(raw=reply, same=same, confidence=confidence, repaired=repaired)
