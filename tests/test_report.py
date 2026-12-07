import json
import re
from pathlib import Path

import pytest
from fakes_eval import scripted_factory

from eval import report, run_eval

PAIRS = str(Path(__file__).resolve().parent.parent / "eval" / "data" / "real_pairs.jsonl")


@pytest.fixture
def runs(tmp_path, monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    dirs = []
    for name, model in (("run_a", "scripted:model-a"), ("run_b", "scripted:model-b")):
        out = tmp_path / name
        code = run_eval.main(
            ["--model", model, "--version", "v1,v2,v2_who", "--pairs", PAIRS,
             "--position-swap", "--out", str(out)],
            caller_factory=scripted_factory(salt=name, error_every=None),
        )
        assert code == 0
        dirs.append(out)
    return dirs


def test_sections_and_tables(runs):
    text = report.render(runs)
    for heading in (
        "# Results",
        "## Runs",
        "## Judge version `v1`",
        "## Judge version `v2`",
        "## Judge version `v2_who`",
        "## Disagreements with the labels",
        "## Cross-model agreement",
        "## Position swap",
    ):
        assert heading in text
    assert text.index("`v1`") < text.index("`v2`") < text.index("`v2_who`")
    assert "accuracy [Wilson 95%]" in text
    assert "n/a (no price configured)" in text
    assert "| run_a | prompt_json | 10 |" in text and "| run_b | prompt_json | 10 |" in text


def test_every_label_disagreement_is_listed(runs):
    rows = [
        json.loads(line)
        for line in (runs[0] / "decisions.jsonl").read_text().splitlines()
        if json.loads(line)["pass"] == "main"
    ]
    wrong = [r for r in rows if r["merge"] != r["label"]]
    assert wrong, "the scripted model should get at least one pair wrong"
    section = report.render(runs[:1]).split("## Disagreements with the labels")[1]
    for r in wrong:
        line = f"| {r['pair_id']} | run_a | {r['version']} | {r['transport']} |"
        assert line in section
        assert str(r["merge"]).lower() in section


def test_output_is_deterministic_and_order_independent(runs):
    first = report.render(runs)
    assert report.render(runs) == first
    assert report.render(list(reversed(runs))) == first


def test_no_timestamps(runs):
    assert not re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}", report.render(runs))


def test_cross_model_needs_two_different_models(runs):
    assert "## Cross-model agreement" not in report.render(runs[:1])
    twin = runs[0].parent / "run_a_again"
    twin.mkdir()
    for name in ("summary.json", "decisions.jsonl"):
        (twin / name).write_bytes((runs[0] / name).read_bytes())
    assert "## Cross-model agreement" not in report.render([runs[0], twin])


def test_position_swap_section_absent_without_the_pass(tmp_path):
    out = tmp_path / "plain"
    run_eval.main(
        ["--model", "scripted:m", "--version", "v1", "--pairs", PAIRS, "--out", str(out)],
        caller_factory=scripted_factory(),
    )
    text = report.render([out])
    assert "## Position swap" not in text
    assert "## Judge version `v1`" in text and "## Judge version `v2`" not in text


def test_empty_input():
    assert "No runs found." in report.render([])


def test_cli_writes_results_md(runs, tmp_path, capsys):
    target = tmp_path / "out" / "results.md"
    assert report.main([*map(str, runs), "--output", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == report.render(runs)
    assert str(target) in capsys.readouterr().out


def test_reasons_and_unique_calls_are_shown(runs):
    text = report.render(runs)
    assert "| reasons |" in text
    lines = [x for x in text.splitlines() if x.startswith("| run_a | prompt_json | 10 |")]
    main_rows = [x for x in lines if "no price" in x]
    assert main_rows and all(re.search(r"[a-z_]+ \d+ \|$", x) for x in main_rows)
    assert "model calls made: prompt_json" in text


def test_real_pairs_and_fixtures_are_scored_apart(tmp_path):
    out = tmp_path / "mixed"
    run_eval.main(
        ["--model", "scripted:m", "--version", "v2", "--out", str(out)],  # both data files
        caller_factory=scripted_factory(error_every=None),
    )
    text = report.render([out])
    assert "### Judge version `v2`: real pairs and fixtures apart" in text
    assert "| mixed | prompt_json | real | 10 |" in text
    assert "| mixed | prompt_json | synthetic | 20 |" in text
    assert "| mixed | prompt_json | 30 |" in text  # the combined row is still there


def test_old_runs_without_the_synthetic_flag_still_render(tmp_path):
    out = tmp_path / "old"
    run_eval.main(
        ["--model", "scripted:m", "--version", "v1", "--pairs", PAIRS, "--out", str(out)],
        caller_factory=scripted_factory(),
    )
    rows = [json.loads(x) for x in (out / "decisions.jsonl").read_text().splitlines()]
    (out / "decisions.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "synthetic"}) + "\n" for r in rows)
    )
    assert "real pairs and fixtures apart" not in report.render([out])
