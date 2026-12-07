import json

import pytest

from eval import cross_model
from eval.cross_model import agreement, cohens_kappa


def test_perfect_agreement_is_one():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0


def test_agreement_at_chance_level_is_zero():
    # Each rater says yes half the time, and they agree on half the items: pure chance.
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_hand_computed_ten_items():
    a = [True] * 4 + [False] * 6
    b = [True] * 3 + [False] * 6 + [True]
    # observed 8/10; chance = 0.4*0.4 + 0.6*0.6 = 0.52; kappa = (0.8 - 0.52) / 0.48
    assert cohens_kappa(a, b) == pytest.approx(0.28 / 0.48)


def test_total_disagreement_is_negative():
    assert cohens_kappa([True, False], [False, True]) == -1.0


def test_undefined_when_chance_agreement_is_one():
    assert cohens_kappa([True] * 5, [True] * 5) is None
    assert cohens_kappa([False] * 5, [False] * 5) is None
    assert cohens_kappa([], []) is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cohens_kappa([True], [True, False])


def _rows(**merges):
    return [{"pair_id": k, "merge": v} for k, v in merges.items()]


def test_agreement_uses_shared_pairs_and_lists_disagreements():
    a = _rows(p1=True, p2=False, p3=False, only_a=True)
    b = _rows(p1=True, p2=True, p3=False, only_b=False)
    result = agreement(a, b)
    assert result["n"] == 3
    assert result["raw_agreement"] == pytest.approx(2 / 3)
    assert result["disagreements"] == ["p2"]
    # pa = 1/3, pb = 2/3: chance = 2/9 + 2/9 = 4/9, kappa = (2/3 - 4/9) / (5/9) = 0.4
    assert result["kappa"] == pytest.approx(0.4)


def test_agreement_with_nothing_shared():
    result = agreement(_rows(x=True), _rows(y=True))
    assert result == {"n": 0, "raw_agreement": None, "kappa": None, "disagreements": []}


def _write_run(path, merges, version="v2_who", transport="prompt_json"):
    path.mkdir()
    lines = [
        {"pass": "main", "version": version, "transport": transport, "pair_id": k, "merge": v}
        for k, v in merges.items()
    ]
    (path / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")


def test_cli_prints_agreement(tmp_path, capsys):
    _write_run(tmp_path / "a", {"p1": True, "p2": False})
    _write_run(tmp_path / "b", {"p1": True, "p2": True})
    assert cross_model.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["n"] == 2 and printed["disagreements"] == ["p2"]


def test_cli_reports_missing_decisions(tmp_path, capsys):
    _write_run(tmp_path / "a", {"p1": True})
    _write_run(tmp_path / "b", {"p1": True}, version="v1")
    assert cross_model.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 2
    assert "no decisions" in capsys.readouterr().err
