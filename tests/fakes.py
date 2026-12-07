"""Offline stand-ins for a model: a real LangChain chat model and a scripted Caller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from judge.schema import CallOutcome, Excerpt


@dataclass
class ToolReply:
    """A scripted tool call, which is how structured output arrives from a provider."""

    name: str
    args: dict[str, Any]


class FakeToolChatModel(BaseChatModel):
    """A BaseChatModel that replays a script and supports with_structured_output.

    Script items, consumed one per call:
      str / list   -> AIMessage content (text, or a list of content blocks)
      ToolReply    -> an AIMessage carrying one tool call
      Exception    -> raised, like a provider failure
    """

    script: list[Any] = Field(default_factory=list)
    usage: dict[str, int] | None = None
    prompts: list[str] = Field(default_factory=list)
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):  # noqa: ANN001
        return self.bind(tools=[getattr(t, "__name__", str(t)) for t in tools], **kwargs)

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> ChatResult:
        self.prompts.append(str(messages[-1].content))
        item = self.script[self.cursor]
        self.cursor += 1
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ToolReply):
            message = AIMessage(
                content="",
                tool_calls=[{"name": item.name, "args": item.args, "id": f"call_{self.cursor}"}],
            )
        else:
            message = AIMessage(content=item)
        if self.usage:
            message.usage_metadata = {  # type: ignore[assignment]
                **self.usage,
                "total_tokens": sum(self.usage.values()),
            }
        return ChatResult(generations=[ChatGeneration(message=message)])


def outcome(same: bool | None, confidence: float | None = 0.9, **kw: Any) -> CallOutcome:
    """A CallOutcome as a model call would produce it."""
    error = kw.pop("error", None if same is not None else "unparseable")
    return CallOutcome(raw=kw.pop("raw", f"scripted:{same}"), same=same, confidence=confidence,
                       error=error, **kw)


@dataclass
class ScriptedCaller:
    """A Caller that answers from a script and remembers what it was asked.

    Each item is a (same, confidence) tuple, a CallOutcome, or an Exception to raise.
    `fn`, when given, answers instead: fn(version, text) -> item.
    """

    script: list[Any] = field(default_factory=list)
    fn: Callable[[str, str], Any] | None = None
    model: str = "scripted-model"
    transport: str = "scripted"
    calls: list[tuple[str, str]] = field(default_factory=list)

    def __call__(self, version: str, text: str) -> CallOutcome:
        self.calls.append((version, text))
        item = self.fn(version, text) if self.fn else self.script[len(self.calls) - 1]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, CallOutcome):
            return item
        same, confidence = item
        return outcome(same, confidence)

    @property
    def versions(self) -> list[str]:
        return [v for v, _ in self.calls]


def ex(text: str = "text", language: str = "he", ref: str | None = None, **kw: Any) -> Excerpt:
    return Excerpt(text=text, language=language, ref=ref, **kw)  # type: ignore[arg-type]
