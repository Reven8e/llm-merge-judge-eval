import json

import pytest

from judge import parse
from judge.parse import extract_json_object, parse_reply

CLEAN = '{"same_development": true, "confidence": 0.8}'


def test_clean_reply():
    out = parse_reply(CLEAN)
    assert (out.same, out.confidence, out.error, out.repaired) == (True, 0.8, None, False)
    assert out.raw == CLEAN


def test_fenced_reply_and_prose_around_json():
    assert parse_reply(f"```json\n{CLEAN}\n```").same is True
    assert parse_reply(f"Sure, here it is: {CLEAN} Hope that helps.").confidence == 0.8
    assert extract_json_object("```\n{\"a\": 1}\n```") == {"a": 1}


def test_custom_key_for_the_legacy_prompt():
    out = parse_reply('{"same_event": false, "confidence": 0.7}', key="same_event")
    assert out.same is False
    assert parse_reply('{"same_event": false, "confidence": 0.7}').error == "schema_violation"


@pytest.mark.parametrize("reply", ["", "   ", "no json here", "[1, 2]", '{"same_development": tru'])
def test_unreadable_replies_are_unparseable(reply):
    out = parse_reply(reply, repair=False)
    assert out.same is None and out.confidence is None and out.error == "unparseable"


def test_strict_requires_a_real_bool():
    for bad in ['"false"', '"true"', "1", "0", "null"]:
        out = parse_reply('{"same_development": ' + bad + ', "confidence": 0.9}')
        assert (out.same, out.error) == (None, "schema_violation"), bad


def test_legacy_non_strict_coerces_the_string_false_to_true():
    # The trap this repo documents: bool("false") is True, so a model that answers with the
    # string "false" would have merged two stories under the old parser.
    out = parse_reply('{"same_development": "false", "confidence": 0.9}', strict=False)
    assert out.same is True and out.error is None
    assert parse_reply('{"same_development": "", "confidence": 0.9}', strict=False).same is False


def test_confidence_is_clamped_and_must_be_numeric():
    assert parse_reply('{"same_development": true, "confidence": 1.7}').confidence == 1.0
    assert parse_reply('{"same_development": true, "confidence": -3}').confidence == 0.0
    assert parse_reply('{"same_development": true, "confidence": 1}').confidence == 1.0
    for bad in ['"0.9"', "null", "true", "NaN"]:
        out = parse_reply('{"same_development": true, "confidence": ' + bad + "}")
        assert out.error == "schema_violation", bad
    assert parse_reply('{"same_development": true}').error == "schema_violation"


def test_non_strict_confidence_defaults_to_zero():
    out = parse_reply('{"same_development": true, "confidence": "high"}', strict=False)
    assert (out.same, out.confidence) == (True, 0.0)


def test_missing_key_is_a_schema_violation():
    assert parse_reply('{"other": true, "confidence": 0.5}').error == "schema_violation"


GERSHAYIM = '{"a": "צה"ל: strikes", "b": "x: y", "same_development": true, "confidence": 0.8}'


def test_repair_fixes_gershayim_and_marks_it():
    pytest.importorskip("structured_lab.repair")
    out = parse_reply(GERSHAYIM, key="same_development")
    assert (out.same, out.confidence, out.repaired, out.error) == (True, 0.8, True, None)
    assert out.raw == GERSHAYIM  # the raw reply is kept as the model wrote it


def test_repair_can_be_switched_off():
    out = parse_reply(GERSHAYIM, repair=False)
    assert out.error == "unparseable" and out.repaired is False


def test_repair_never_runs_on_a_reply_that_already_parses(monkeypatch):
    repair_mod = pytest.importorskip("structured_lab.repair")
    called = []
    monkeypatch.setattr(repair_mod, "repair_json_text", lambda t: called.append(t))
    assert parse_reply(CLEAN).repaired is False
    # A parseable reply with a bad value is a violation, not a reason to repair.
    assert parse_reply('{"same_development": "x", "confidence": 1}').error == "schema_violation"
    assert called == []


def test_unrepairable_reply_stays_unparseable(monkeypatch):
    repair_mod = pytest.importorskip("structured_lab.repair")
    monkeypatch.setattr(repair_mod, "repair_json_text", lambda t: None)
    assert parse_reply('{"same_development": tru').error == "unparseable"


def test_missing_repair_module_is_tolerated(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "structured_lab.repair", None)
    out = parse_reply(GERSHAYIM)
    assert out.error == "unparseable" and out.repaired is False
    assert parse.parse_reply(CLEAN).same is True


def test_extract_ignores_trailing_text_and_nested_objects():
    obj = extract_json_object('x {"k": {"n": 1}, "z": [1]} trailing')
    assert obj == {"k": {"n": 1}, "z": [1]}
    assert json.dumps(extract_json_object('{"é": 1}'))


def test_a_refusal_flag_fails_closed_even_with_a_verdict():
    reply = '{"refused": true, "same_development": true, "confidence": 0.9}'
    out = parse_reply(reply)
    assert (out.same, out.error) == (None, "schema_violation")
    assert parse_reply('{"refused": false, "same_development": true, "confidence": 0.9}').same


def test_required_string_fields_must_be_present_strings():
    base = '{"same_development": true, "confidence": 0.9%s}'
    ok = base % ', "a": "x", "b": "y"'
    assert parse_reply(ok, string_fields=("a", "b")).same is True
    for bad in (base % "", base % ', "a": "x"', base % ', "a": "x", "b": 3'):
        out = parse_reply(bad, string_fields=("a", "b"))
        assert (out.same, out.error) == (None, "schema_violation")
    assert parse_reply(base % "").same is True  # not required unless asked
