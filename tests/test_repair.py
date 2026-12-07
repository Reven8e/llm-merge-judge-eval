import json

import pytest

from structured_lab.repair import MAX_CHARS, MAX_EDITS, repair_json_text


def _obj(a: str) -> str:
    return '{"a": "' + a + '", "b": "x", "same_development": false, "confidence": 0.5}'


WHO = '{"a": "דובר צה"ל", "b": "הצבא", "same_development": true, "confidence": 0.8}'


def test_repairs_gershayim_in_actor_string():
    fixed = repair_json_text(WHO)
    assert fixed is not None
    obj = json.loads(fixed)
    assert obj["a"] == 'דובר צה"ל'
    assert obj["b"] == "הצבא"
    assert obj["same_development"] is True
    assert obj["confidence"] == 0.8


@pytest.mark.parametrize("word", ['בג"ץ', 'ח"כ', 'היועמ"ש', 'מו"מ', 'עו"ד', 'יו"ר'])
def test_repairs_different_words(word):
    fixed = repair_json_text(_obj(word))
    assert fixed is not None
    assert json.loads(fixed)["a"] == word


def test_only_inserts_backslashes():
    fixed = repair_json_text(WHO)
    assert fixed.replace("\\", "") == WHO


def test_cuts_fence_and_prose_and_returns_object_only():
    fixed = repair_json_text("```json\n" + WHO + "\n```")
    assert fixed is not None and fixed.startswith("{") and fixed.endswith("}")
    fixed = repair_json_text("התשובה: " + WHO)
    assert fixed is not None and json.loads(fixed)["b"] == "הצבא"


@pytest.mark.parametrize(
    "reply",
    [
        '{"same_development": true, "confidence": 0.9}',
        '```json\n{"same_development": true, "confidence": 0.9}\n```',
        'Answer: {"same_development": true, "confidence": 0.9}',
        '{"a": "דובר צה\\"ל", "same_development": true, "confidence": 0.9}',
    ],
)
def test_never_runs_on_parseable_input(reply):
    assert repair_json_text(reply) is None


@pytest.mark.parametrize(
    "reply",
    [
        '{"a": "the "Knesset" vote", "same_development": true, "confidence": 0.7}',
        '{"a": "גיל 12"ל", "same_development": true, "confidence": 0.7}',
        '{"a": "ה"UN", "same_development": true, "confidence": 0.7}',
    ],
)
def test_ignores_quotes_not_flanked_by_hebrew_letters(reply):
    assert repair_json_text(reply) is None


def test_other_syntax_errors_are_not_fixed():
    reply = '{"a": "צה"ל", "same_development": true, "confidence": 0.8,}'
    assert repair_json_text(reply) is None
    assert repair_json_text('{"a": "צה"ל", "same_development": tr') is None


def test_non_object_result_is_rejected():
    assert repair_json_text('["צה"ל"]') is None


def test_edit_and_size_caps():
    many = 'צה"ל ' * (MAX_EDITS + 1)
    assert repair_json_text(_obj(many)) is None
    ok = 'צה"ל ' * MAX_EDITS
    assert repair_json_text(_obj(ok)) is not None
    big = '{"a": "צה"ל", "pad": "' + "x" * MAX_CHARS + '"}'
    assert repair_json_text(big) is None


@pytest.mark.parametrize("reply", ["", "   ", "no json here", "}{", "{"])
def test_garbage_returns_none(reply):
    assert repair_json_text(reply) is None
