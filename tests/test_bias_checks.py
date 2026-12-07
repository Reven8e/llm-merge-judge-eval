import json

import pytest

from eval import bias_checks
from eval.bias_checks import position_swap


def _row(ab, ba, *, orders=("AB", "BA"), transport="prompt_json"):
    answers = {"AB": ab, "BA": ba}
    return {
        "pass": "swap",
        "transport": transport,
        "orders": [{"order": o, "outcome": {"same": answers[o]}} for o in orders],
    }


def test_position_swap_hand_computed():
    rows = [
        _row(True, True),
        _row(False, False),
        _row(False, False),
        _row(True, False),  # said same first, different when swapped
        _row(True, False),
        _row(False, True),  # the other direction
        _row(True, None),  # no answer for one order
    ]
    result = position_swap(rows)
    assert result["n"] == 7
    assert result["unparseable"] == 1
    assert result["consistent"] == 3
    assert result["ab_same_ba_different"] == 2
    assert result["ab_different_ba_same"] == 1
    assert result["flip_rate"] == pytest.approx(3 / 6)
    # (A,B) said "same" on 3 answered pairs; (B,A) overturned 2 of them
    assert result["overturn_rate"] == pytest.approx(2 / 3)


def test_pairs_with_a_missing_order_are_counted_not_dropped():
    # (A,B) failed, so the judge never made the (B,A) call: one order, answer None.
    rows = [
        _row(True, True),
        _row(None, None, orders=("AB",)),  # first call failed, second never made
        _row(True, None, orders=("AB",)),  # second order missing
        _row(None, None, orders=()),  # budget ran out before any call
    ]
    result = position_swap(rows)
    assert (result["n"], result["unparseable"], result["consistent"]) == (4, 3, 1)
    assert result["flip_rate"] == 0.0


def test_perfectly_consistent_judge():
    result = position_swap([_row(True, True), _row(False, False)])
    assert result["flip_rate"] == 0.0
    assert result["overturn_rate"] == 0.0


def test_no_same_answers_means_no_overturn_rate():
    result = position_swap([_row(False, False), _row(False, True)])
    assert result["overturn_rate"] is None
    assert result["flip_rate"] == 0.5


def test_empty_and_unanswered():
    assert position_swap([])["flip_rate"] is None
    assert position_swap([_row(None, None)])["flip_rate"] is None


def test_cli(tmp_path, capsys):
    rows = [_row(True, False), _row(True, True), {**_row(True, True), "pass": "main"}]
    (tmp_path / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert bias_checks.main([str(tmp_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["n"] == 2 and printed["flip_rate"] == 0.5  # the "main" row is ignored


def test_cli_without_swap_rows(tmp_path, capsys):
    (tmp_path / "decisions.jsonl").write_text("")
    assert bias_checks.main([str(tmp_path)]) == 2
    assert "--position-swap" in capsys.readouterr().err
