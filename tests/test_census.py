import json
from pathlib import Path

import pytest

from structured_lab.census import CLASSES, census, classify_reply, wilson_interval
from structured_lab.run_census import CASES, load_cases, main

CASES_LIST = load_cases(CASES)


def test_cases_file_is_well_formed_and_covers_every_class():
    assert 20 <= len(CASES_LIST) <= 40
    assert len({c["id"] for c in CASES_LIST}) == len(CASES_LIST)
    for c in CASES_LIST:
        assert set(c) == {"id", "reply", "expected_class", "note"}
        assert c["expected_class"] in CLASSES
    assert {c["expected_class"] for c in CASES_LIST} == set(CLASSES)


def test_cases_are_synthetic_and_short():
    # No article text: every reply is a tiny invented verdict.
    assert all(len(c["reply"]) < 300 for c in CASES_LIST)


@pytest.mark.parametrize("case", CASES_LIST, ids=lambda c: c["id"])
def test_every_case_classifies_as_expected(case):
    assert classify_reply(case["reply"], key="same_development") == case["expected_class"]


def test_gershayim_cases_vary_the_words():
    repaired = [c for c in CASES_LIST if c["expected_class"] == "repaired"]
    assert len(repaired) >= 4
    assert len({c["reply"] for c in repaired}) == len(repaired)


def test_string_false_is_wrong_type_not_a_verdict():
    assert classify_reply('{"same_development": "false", "confidence": 0.5}') == "wrong_type"


def test_bool_confidence_is_wrong_type():
    assert classify_reply('{"same_development": true, "confidence": true}') == "wrong_type"


def test_custom_key():
    assert classify_reply('{"same_event": true, "confidence": 0.5}', key="same_event") == "ok"
    assert classify_reply('{"same_event": true, "confidence": 0.5}') == "missing_field"


def test_census_counts_and_closes_on_n():
    replies = [
        '{"same_development": true, "confidence": 0.9}',
        '{"a": "צה"ל", "same_development": true, "confidence": 0.9}',
        "",
        '{"same_development": "no", "confidence": 0.9}',
    ]
    result = census(replies)
    assert result["n"] == 4
    assert sum(e["count"] for e in result["classes"].values()) == 4
    assert result["classes"]["ok"]["count"] == 1
    assert result["classes"]["repaired"]["count"] == 1
    assert result["syntax_failure"]["count"] == 2
    assert result["classes"]["ok"]["rate"] == 0.25


def test_census_empty_input_has_no_rates():
    result = census([])
    assert result["n"] == 0
    assert result["classes"]["ok"]["rate"] is None
    assert result["syntax_failure"]["wilson95"] is None


def test_wilson_zero_events_matches_hand_value():
    lo, hi = wilson_interval(0, 600)
    assert lo == 0.0
    assert hi == pytest.approx(3.8416 / (600 + 3.8416), rel=1e-3)
    assert wilson_interval(0, 0) is None


def test_wilson_known_value():
    lo, hi = wilson_interval(14, 600)
    assert lo == pytest.approx(0.0140, abs=5e-4)
    assert hi == pytest.approx(0.0387, abs=5e-4)


def test_run_census_exits_zero(capsys):
    assert main() == 0
    out = capsys.readouterr().out
    assert "all cases classified as expected" in out


def test_cases_file_is_utf8_jsonl():
    text = Path(CASES).read_text(encoding="utf-8")
    assert all(json.loads(line) for line in text.splitlines() if line.strip())


def test_agrees_with_judge_parser():
    # Skips while the judge package is absent or incomplete; the lab itself stands alone.
    try:
        from judge.parse import parse_reply
    except ImportError:
        pytest.skip("judge.parse not importable")

    for c in CASES_LIST:
        cls = c["expected_class"]
        out = parse_reply(c["reply"], key="same_development", strict=True, repair=True)
        assert (out.same is not None) == (cls in ("ok", "repaired")), c["id"]
        assert out.repaired == (cls == "repaired"), c["id"]
