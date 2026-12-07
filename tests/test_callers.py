import json
import sys
import types

import pytest
from fakes import FakeToolChatModel, ScriptedCaller, ToolReply, outcome

from judge.callers import (
    MissingCacheEntry,
    PromptJsonCaller,
    RecordingCaller,
    ReplayCaller,
    SetupError,
    StructuredCaller,
    cache_key,
    make_chat_model,
    message_text,
    redact,
)
from judge.prompts import prompt_md5

OK = '{"same_development": true, "confidence": 0.8}'


def test_message_text_handles_str_and_block_lists():
    assert message_text("abc") == "abc"
    blocks = [
        {"type": "thinking", "thinking": "hmm"},
        {"type": "text", "text": '{"same_development": '},
        "true, ",
        {"type": "text", "text": '"confidence": 0.5}'},
    ]
    assert message_text(blocks) == '{"same_development": \ntrue, \n"confidence": 0.5}'
    assert json.loads(message_text(blocks)) == {"same_development": True, "confidence": 0.5}
    assert message_text([]) == ""


def test_message_text_ignores_text_inside_non_text_blocks():
    # A reasoning block may carry a "text" key; only blocks typed "text" are the answer.
    blocks = [
        {"type": "reasoning", "text": 'leaked {"same_development": false, "confidence": 1}'},
        {"type": "text", "text": OK},
    ]
    assert message_text(blocks) == OK
    assert message_text([{"text": OK}]) == OK  # an untyped block is plain text


def test_prompt_json_caller_parses_string_content_and_reads_tokens():
    llm = FakeToolChatModel(script=[OK], usage={"input_tokens": 120, "output_tokens": 9})
    out = PromptJsonCaller(llm, "m")("v2", "the prompt")
    assert (out.same, out.confidence, out.error) == (True, 0.8, None)
    assert (out.input_tokens, out.output_tokens) == (120, 9)
    assert llm.prompts == ["the prompt"]


def test_prompt_json_caller_parses_block_content():
    content = [{"type": "text", "text": f"```json\n{OK}\n```"}]
    out = PromptJsonCaller(FakeToolChatModel(script=[content]), "m")("v2", "p")
    assert out.same is True and out.input_tokens is None


def test_prompt_json_caller_uses_the_prompt_specific_key():
    llm = FakeToolChatModel(script=['{"same_event": false, "confidence": 0.6}'])
    out = PromptJsonCaller(llm, "m")("v1", "p")
    assert (out.same, out.confidence) == (False, 0.6)


def test_prompt_json_caller_maps_failures_without_raising():
    llm = FakeToolChatModel(
        script=["I cannot help with that.", '{"same_development": "false", "confidence": 1}',
                TimeoutError("deadline exceeded")]
    )
    caller = PromptJsonCaller(llm, "m")
    assert caller("v2", "p").error == "unparseable"
    assert caller("v2", "p").error == "schema_violation"
    err = caller("v2", "p")
    assert (err.same, err.error) == (None, "provider_error")
    assert "TimeoutError" in err.raw


def test_structured_caller_goes_through_a_real_tool_call():
    llm = FakeToolChatModel(
        script=[ToolReply("JudgeVerdict", {"same_development": True, "confidence": 0.75})],
        usage={"input_tokens": 50, "output_tokens": 4},
    )
    out = StructuredCaller(llm, "m")("v2", "p")
    assert (out.same, out.confidence, out.error) == (True, 0.75, None)
    assert json.loads(out.raw) == {"same_development": True, "confidence": 0.75}
    assert (out.input_tokens, out.output_tokens) == (50, 4)


def test_structured_caller_uses_the_schema_of_each_version():
    llm = FakeToolChatModel(
        script=[
            ToolReply("LegacyVerdict", {"same_event": False, "confidence": 0.4}),
            ToolReply(
                "WhoVerdict",
                {"a": "x: y", "b": "z: w", "same_development": True, "confidence": 0.9},
            ),
        ]
    )
    caller = StructuredCaller(llm, "m")
    assert caller("v1", "p").same is False
    who = caller("v2_who", "p")
    assert who.same is True and json.loads(who.raw)["a"] == "x: y"


@pytest.mark.parametrize(
    "reply",
    [
        ToolReply("JudgeVerdict", {"same_development": "false", "confidence": 0.5}),
        ToolReply("JudgeVerdict", {"same_development": True, "confidence": 1.5}),
        ToolReply("JudgeVerdict", {"confidence": 0.5}),
        "plain text, no tool call",
    ],
)
def test_structured_caller_schema_violations(reply):
    out = StructuredCaller(FakeToolChatModel(script=[reply]), "m")("v2", "p")
    assert (out.same, out.confidence, out.error) == (None, None, "schema_violation")


def test_structured_caller_provider_error_is_not_raised():
    llm = FakeToolChatModel(script=[RuntimeError("503 unavailable")])
    out = StructuredCaller(llm, "m")("v2", "p")
    assert (out.same, out.error) == (None, "provider_error")


def test_cache_key_depends_on_version_and_text():
    assert cache_key("v2", "x") != cache_key("v2_who", "x")
    assert cache_key("v2", "x") != cache_key("v2", "y")
    assert cache_key("v2", "x") == cache_key("v2", "x")


def test_recording_caller_records_and_measures(tmp_path):
    inner = ScriptedCaller(script=[outcome(True, 0.9, input_tokens=10, output_tokens=2)])
    path = tmp_path / "run" / "raw.jsonl"
    rec = RecordingCaller(inner, path)
    out = rec("v2", "prompt text")
    assert out.latency_s is not None and out.latency_s >= 0
    assert (out.input_tokens, out.output_tokens) == (10, 2)
    (record,) = rec.records
    assert record["call_hash"] == cache_key("v2", "prompt text")
    assert record["prompt_md5"] == prompt_md5("v2")
    assert (record["model"], record["transport"]) == ("scripted-model", "scripted")
    assert json.loads(path.read_text().splitlines()[0]) == record
    assert (rec.model, rec.transport) == (inner.model, inner.transport)


def test_recording_keeps_latency_set_by_the_inner_caller():
    inner = ScriptedCaller(script=[outcome(True, 0.9, latency_s=1.25)])
    assert RecordingCaller(inner)("v2", "t").latency_s == 1.25


def test_replay_reproduces_recorded_outcomes_exactly(tmp_path):
    path = tmp_path / "raw.jsonl"
    rec = RecordingCaller(ScriptedCaller(script=[(True, 0.9), (False, 0.3)]), path)
    first, second = rec("v2", "one"), rec("v2_who", "two")
    replay = ReplayCaller.from_jsonl(path)
    assert replay("v2", "one") == first
    assert replay("v2_who", "two") == second
    assert (replay.model, replay.transport, replay.replayed_transport) == (
        "scripted-model", "replay", "scripted")


def test_replay_missing_entry_raises_and_never_guesses(tmp_path):
    path = tmp_path / "raw.jsonl"
    RecordingCaller(ScriptedCaller(script=[(True, 0.9)]), path)("v2", "one")
    replay = ReplayCaller.from_jsonl(path)
    with pytest.raises(MissingCacheEntry):
        replay("v2", "other text")
    with pytest.raises(MissingCacheEntry):
        replay("v2_who", "one")  # same text, different prompt version


def test_replay_filters_by_transport_and_model(tmp_path):
    path = tmp_path / "raw.jsonl"
    RecordingCaller(ScriptedCaller(script=[(True, 0.9)], transport="prompt_json"), path)("v2", "t")
    RecordingCaller(ScriptedCaller(script=[(False, 0.1)], transport="structured"), path)("v2", "t")
    assert ReplayCaller.from_jsonl(path, transport="structured")("v2", "t").same is False
    assert ReplayCaller.from_jsonl(path, transport="prompt_json")("v2", "t").same is True
    with pytest.raises(MissingCacheEntry):
        ReplayCaller.from_jsonl(path, model="nope")


def test_make_chat_model_rejects_bad_specs(monkeypatch):
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    with pytest.raises(ValueError):
        make_chat_model("gemini-only")
    with pytest.raises(ValueError):
        make_chat_model("mystery:model")
    with pytest.raises(ValueError):
        make_chat_model()


def test_make_chat_model_names_the_extra_when_the_package_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_google_genai", None)
    monkeypatch.setitem(sys.modules, "langchain_openai", None)
    with pytest.raises(ImportError, match="google"):
        make_chat_model("google_genai:m")
    with pytest.raises(ImportError, match="openai"):
        make_chat_model("openai:m")


def test_make_chat_model_reads_keys_only_from_standard_env_vars(monkeypatch):
    seen = {}

    class FakeGoogle:
        def __init__(self, **kw):
            seen.update(kw)

    module = types.ModuleType("langchain_google_genai")
    module.ChatGoogleGenerativeAI = FakeGoogle
    monkeypatch.setitem(sys.modules, "langchain_google_genai", module)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        make_chat_model("google_genai:flash")
    monkeypatch.setenv("GEMINI_API_KEY", "fallback-key")
    monkeypatch.setenv("JUDGE_MODEL", "google_genai:flash")
    make_chat_model()
    assert seen == {"model": "flash", "temperature": 0.0, "google_api_key": "fallback-key"}


def test_structured_caller_fails_loudly_when_the_model_has_no_tool_support():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    llm = GenericFakeChatModel(messages=iter([]))
    with pytest.raises(SetupError, match="prompt_json"):
        StructuredCaller(llm, "m")


def test_who_fields_are_required_by_both_transports():
    # The structured schema requires a and b; the prompt-JSON parser must agree, or a transport
    # comparison would partly measure that validation gap.
    no_who = '{"same_development": true, "confidence": 0.5}'
    prompt = PromptJsonCaller(FakeToolChatModel(script=[no_who]), "m")("v2_who", "p")
    structured = StructuredCaller(
        FakeToolChatModel(script=[ToolReply("WhoVerdict", {"same_development": True,
                                                            "confidence": 0.5})]), "m"
    )("v2_who", "p")
    assert (prompt.same, prompt.error) == (structured.same, structured.error) == (
        None, "schema_violation")
    with_who = '{"a": "x", "b": "y", "same_development": true, "confidence": 0.5}'
    assert PromptJsonCaller(FakeToolChatModel(script=[with_who]), "m")("v2_who", "p").same is True
    # plain v2 does not ask for them
    assert PromptJsonCaller(FakeToolChatModel(script=[no_who]), "m")("v2", "p").same is True


def test_redact_removes_keys_from_error_text(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-aaaaaaaaaaaaaaaaaaaa")
    monkeypatch.setenv("GOOGLE_API_KEY", "short")  # too short to substitute safely
    text = (
        "401 Incorrect API key provided: sk-aaaaaaaaaaaaaaaaaaaa "
        "(also AIzaSyA1b2C3d4E5f6G7h8I9j0K)"
    )
    cleaned = redact(text)
    assert "sk-aaaa" not in cleaned and "AIza" not in cleaned
    assert cleaned.count("[redacted]") == 2
    assert redact("plain failure") == "plain failure"
    assert redact("a short word") == "a short word"  # "short" is not a key worth replacing


def test_redact_removes_a_key_that_has_no_recognisable_shape(monkeypatch):
    # Only the environment value gives this one away.
    monkeypatch.setenv("GEMINI_API_KEY", "plain-xxxxxxxxxxxxxxxx")
    assert redact("rejected plain-xxxxxxxxxxxxxxxx today") == "rejected [redacted] today"


def test_provider_error_text_never_carries_the_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-aaaaaaaaaaaaaaaaaaaa")
    boom = RuntimeError("Incorrect API key provided: sk-aaaaaaaaaaaaaaaaaaaa")
    for caller in (
        PromptJsonCaller(FakeToolChatModel(script=[boom]), "m"),
        StructuredCaller(FakeToolChatModel(script=[boom]), "m"),
    ):
        out = caller("v2", "p")
        assert out.error == "provider_error"
        assert "sk-aaaa" not in out.raw and "[redacted]" in out.raw
