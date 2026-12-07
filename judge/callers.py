"""Transport layer: how one prompt becomes one CallOutcome.

judge.judge depends only on the Caller protocol, so the same decision logic runs against a live
model, a recorded run, or a scripted fake.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel

from judge.parse import parse_reply
from judge.prompts import EXTRA_STRING_FIELDS, KEY, SCHEMA_FOR, prompt_md5
from judge.schema import CallOutcome


class Caller(Protocol):
    model: str
    transport: str  # "prompt_json" | "structured" | "replay" | "scripted"

    def __call__(self, version: str, text: str) -> CallOutcome: ...


class MissingCacheEntry(KeyError):
    """A replayed run asked for a call that was never recorded."""


class SetupError(RuntimeError):
    """The run cannot work at all (for example a model without tool support).

    The judge lets this through instead of recording an abstention per pair, so a broken setup
    is loud and not a table full of "abstained".
    """


def cache_key(version: str, text: str) -> str:
    return hashlib.sha256(f"{version}\n{text}".encode()).hexdigest()


def message_text(content: Any) -> str:
    """Reply text from AIMessage.content, which is a str or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type", "text") == "text":
            # Only answer text: a reasoning block can carry a "text" key too.
            if isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "\n".join(parts)


def _tokens(message: Any) -> tuple[int | None, int | None]:
    usage = getattr(message, "usage_metadata", None) or {}
    return usage.get("input_tokens"), usage.get("output_tokens")


_KEY_ENV = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
_KEY_SHAPES = re.compile(r"sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}")


def redact(text: str) -> str:
    """Remove API keys from text that will be written to disk.

    Some providers echo the key they rejected in the error message, and error text lands in
    raw.jsonl and decisions.jsonl, which are meant to be shared.
    """
    for name in _KEY_ENV:
        value = os.environ.get(name)
        if value and len(value) >= 8:
            text = text.replace(value, "[redacted]")
    return _KEY_SHAPES.sub("[redacted]", text)


def provider_error(exc: Exception) -> CallOutcome:
    """A model call that raised: recorded as an abstention, never re-raised."""
    return CallOutcome(
        raw=redact(f"{type(exc).__name__}: {exc}")[:500],
        same=None,
        confidence=None,
        error="provider_error",
    )


class PromptJsonCaller:
    """Asks for JSON in plain text and parses the reply by hand."""

    transport = "prompt_json"

    def __init__(self, llm: BaseChatModel, model: str):
        self._llm = llm
        self.model = model

    def __call__(self, version: str, text: str) -> CallOutcome:
        try:
            message = self._llm.invoke(text)
        except Exception as exc:  # noqa: BLE001 - any provider failure must fail closed
            return provider_error(exc)
        outcome = parse_reply(
            message_text(message.content),
            key=KEY[version],
            string_fields=EXTRA_STRING_FIELDS.get(version, ()),
        )
        tin, tout = _tokens(message)
        return outcome.model_copy(update={"input_tokens": tin, "output_tokens": tout})


class StructuredCaller:
    """Uses the provider's structured-output (tool-call) mode with a strict schema."""

    transport = "structured"

    def __init__(self, llm: BaseChatModel, model: str):
        self._llm = llm
        self.model = model
        # Built up front: a model without tool support is a setup error and must fail the run
        # at once, not turn into one abstention per pair.
        try:
            self._runnables = {
                version: llm.with_structured_output(schema, include_raw=True)
                for version, schema in SCHEMA_FOR.items()
            }
        except NotImplementedError as exc:
            raise SetupError(
                f"{model} has no structured-output (tool call) support; use --transport "
                "prompt_json"
            ) from exc

    def __call__(self, version: str, text: str) -> CallOutcome:
        try:
            result = self._runnables[version].invoke(text)
        except Exception as exc:  # noqa: BLE001 - any provider failure must fail closed
            return provider_error(exc)
        tin, tout = _tokens(result.get("raw"))
        parsed = result.get("parsed")
        if parsed is None:
            error = result.get("parsing_error")
            return CallOutcome(
                raw=f"{type(error).__name__}: {error}"[:500] if error else "no parsed output",
                same=None,
                confidence=None,
                error="schema_violation",
                input_tokens=tin,
                output_tokens=tout,
            )
        data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        return CallOutcome(
            raw=json.dumps(data, sort_keys=True, ensure_ascii=False),
            same=data[KEY[version]],
            confidence=data["confidence"],
            input_tokens=tin,
            output_tokens=tout,
        )


class ReplayCaller:
    """Serves outcomes recorded by RecordingCaller, so a run can be reproduced with no model."""

    transport = "replay"

    def __init__(
        self,
        table: dict[str, CallOutcome],
        *,
        model: str,
        replayed_transport: str = "prompt_json",
    ):
        self._table = table
        self.model = model
        self.replayed_transport = replayed_transport  # the transport the records came from

    @classmethod
    def from_jsonl(
        cls, path: Path | str, *, transport: str | None = None, model: str | None = None
    ) -> ReplayCaller:
        """Load raw.jsonl; filter by transport/model when a run holds more than one."""
        records = [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if model is not None:
            records = [r for r in records if r["model"] == model]
        if transport is not None:
            records = [r for r in records if r["transport"] == transport]
        if not records:
            raise MissingCacheEntry(f"no records for model={model!r} transport={transport!r}")
        table: dict[str, CallOutcome] = {}
        for r in records:
            table.setdefault(r["call_hash"], CallOutcome.model_validate(r["outcome"]))
        return cls(table, model=records[0]["model"], replayed_transport=records[0]["transport"])

    def __call__(self, version: str, text: str) -> CallOutcome:
        try:
            return self._table[cache_key(version, text)]
        except KeyError:
            raise MissingCacheEntry(f"no recorded call for prompt {version}") from None


class RecordingCaller:
    """Wraps a Caller and keeps one record per call, optionally appended to a JSONL file."""

    def __init__(self, inner: Caller, path: Path | str | None = None):
        self._inner = inner
        self._path = Path(path) if path else None
        self.records: list[dict] = []
        self.model = inner.model
        self.transport = inner.transport

    def __call__(self, version: str, text: str) -> CallOutcome:
        start = time.perf_counter()
        outcome = self._inner(version, text)
        if outcome.latency_s is None:
            outcome = outcome.model_copy(update={"latency_s": time.perf_counter() - start})
        record = {
            "call_hash": cache_key(version, text),
            "version": version,
            "model": self.model,
            "transport": self.transport,
            "prompt_md5": prompt_md5(version),
            "outcome": outcome.model_dump(),
        }
        self.records.append(record)
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return outcome


def make_chat_model(
    spec: str | None = None, *, temperature: float | None = 0.0, seed: int | None = 7
) -> BaseChatModel:
    """Build a chat model from "google_genai:<model>" or "openai:<model>".

    The spec defaults to the JUDGE_MODEL environment variable. Keys come only from each
    provider's standard environment variables; nothing is read from disk. Pass
    temperature=None to leave the provider default (some models reject temperature 0).
    """
    spec = spec or os.environ.get("JUDGE_MODEL")
    if not spec or ":" not in spec:
        raise ValueError("model spec must look like 'google_genai:<model>' or 'openai:<model>'")
    provider, name = spec.split(":", 1)
    temp = {} if temperature is None else {"temperature": temperature}
    if provider == "google_genai":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "google_genai models need the 'google' extra: pip install '.[google]'"
            ) from exc
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("set GOOGLE_API_KEY (or GEMINI_API_KEY) to use google_genai")
        return ChatGoogleGenerativeAI(model=name, google_api_key=key, **temp)
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "openai models need the 'openai' extra: pip install '.[openai]'"
            ) from exc
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("set OPENAI_API_KEY to use openai")
        return ChatOpenAI(model=name, seed=seed, **temp)
    raise ValueError(f"unknown provider {provider!r}; use google_genai or openai")
