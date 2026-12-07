"""Bounded, syntax-only repair of one failure class in model-written JSON.

The class: an unescaped ASCII double quote between two Hebrew letters inside a JSON string,
the way abbreviations are written (gershayim). A real JSON delimiter is never flanked by
letters on both sides: a closing quote is followed by `,` `}` `:` or whitespace, and an
opening quote is preceded by `{` `,` `:` or whitespace. So the pattern is unambiguous.

Rules, each pinned by a test:
1. It never touches text that already parses; it returns None instead.
2. It only inserts a backslash before such a quote. No value is guessed, added or dropped.
3. The result must parse as a JSON object, otherwise None. Anything else stays unreadable.
4. Input size and the number of edits are capped, so it cannot rewrite a long free-text reply.

Why so strict: a repair that is too clever produces a well-formed verdict the model never
wrote, and nothing downstream can tell it from a genuine one.
"""

from __future__ import annotations

import json
import re

MAX_CHARS = 20_000
MAX_EDITS = 8

# Hebrew letters only (alef..tav); niqqud and punctuation are deliberately excluded.
_HEBREW = "א-ת"
_GERSHAYIM = re.compile(rf'(?<=[{_HEBREW}])"(?=[{_HEBREW}])')
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _parses(text: str, start: int) -> bool:
    try:
        json.JSONDecoder().raw_decode(text, start)
    except ValueError:
        return False
    return True


def repair_json_text(text: str) -> str | None:
    """Return the JSON object text with gershayim quotes escaped, or None.

    None means "nothing to repair or not safely repairable"; the caller keeps the reply
    unreadable. The returned string is the object only (fences and surrounding prose cut).
    """
    if not text or len(text) > MAX_CHARS:
        return None
    body = _FENCE.sub("", text.strip()).strip()
    start = body.find("{")
    end = body.rfind("}")
    if start < 0 or end < start:
        return None
    if _parses(body, start):
        return None  # already readable: repair must never run here
    candidate = body[start : end + 1]
    fixed, edits = _GERSHAYIM.subn(r'\\"', candidate)
    if edits == 0 or edits > MAX_EDITS:
        return None
    try:
        parsed = json.loads(fixed)
    except ValueError:
        return None
    return fixed if isinstance(parsed, dict) else None
