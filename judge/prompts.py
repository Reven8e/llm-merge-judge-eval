"""Prompt files, their pins and the exact text sent to the model."""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path

from pydantic import BaseModel

from judge.schema import Excerpt, JudgeVerdict, LegacyVerdict, WhoVerdict

PROMPTS_DIR = Path(__file__).parent / "prompts"

PROMPT_FILES = {
    "v1": "v1_same_event.txt",
    "v2": "v2_same_development.txt",
    "v2_who": "v2_who.txt",
}
# The boolean field each prompt asks for.
KEY = {"v1": "same_event", "v2": "same_development", "v2_who": "same_development"}
# Fields besides the verdict that the structured schema requires. The prompt-JSON parser checks
# them too, so the two transports accept and reject the same replies.
EXTRA_STRING_FIELDS: dict[str, tuple[str, ...]] = {"v2_who": ("a", "b")}
SCHEMA_FOR: dict[str, type[BaseModel]] = {
    "v1": LegacyVerdict,
    "v2": JudgeVerdict,
    "v2_who": WhoVerdict,
}


@cache
def _prompt_bytes(version: str) -> bytes:
    return (PROMPTS_DIR / PROMPT_FILES[version]).read_bytes()


def load_prompt(version: str) -> str:
    """The prompt exactly as stored: no strip, no reformatting."""
    return _prompt_bytes(version).decode("utf-8")


def prompt_md5(version: str) -> str:
    """Fingerprint recorded with every call so a result names the prompt that produced it."""
    return hashlib.md5(_prompt_bytes(version), usedforsecurity=False).hexdigest()


def _time_label(published: str | None) -> str | None:
    """"2026-06-08" stays a date; "2026-06-08T21:35" becomes "2026-06-08 21:35"."""
    if not published:
        return None
    date, sep, clock = published.partition("T")
    return f"[{date} {clock[:5]}]" if sep else f"[{date}]"


def _side(version: str, ex: Excerpt) -> str:
    if version == "v1":
        return ex.text
    label = _time_label(ex.published)
    return f"{label}\n{ex.text}" if label else ex.text


def build_input(version: str, a: Excerpt, b: Excerpt) -> str:
    """The full model input. v1 sees text only; v2 prompts also see each publish time."""
    return f"{load_prompt(version)}\n\nA:\n{_side(version, a)}\n\nB:\n{_side(version, b)}"
