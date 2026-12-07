import json
from pathlib import Path

import pytest
from fakes import ScriptedCaller, outcome
from fakes_eval import scripted_factory

from eval import run_eval
from eval.dataset import load_pairs, to_excerpts
from judge import prompts
from judge.prompts import build_input

ROOT = Path(__file__).resolve().parent.parent
MODEL = "scripted:model-a"
LIVE = ["--model", MODEL, "--transport", "both", "--version", "v1,v2,v2_who", "--position-swap"]


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)


def live(out: Path, *extra: str, factory=None) -> int:
    factory = factory or scripted_factory()
    return run_eval.main([*LIVE, "--out", str(out), *extra], caller_factory=factory)


def read_rows(out: Path) -> list[dict]:
    lines = (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_live_run_writes_the_three_files(tmp_path):
    out = tmp_path / "run"
    assert live(out) == 0
    assert {p.name for p in out.iterdir()} == {"raw.jsonl", "decisions.jsonl", "summary.json"}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["model"] == MODEL
    assert summary["config"]["early_exit"] is True
    assert summary["config"]["n_pairs"] == 30
    assert sorted(summary["runs"]) == ["v1", "v2", "v2_who"]
    assert sorted(summary["runs"]["v2"]) == ["prompt_json", "structured"]
    assert summary["runs"]["v2"]["prompt_json"]["n"] == 30
    assert sorted(summary["position_swap"]) == ["prompt_json", "structured"]
    # no timestamps anywhere, and floats are rounded to 4 places
    assert all(len(str(x).split(".")[-1]) <= 4 for x in [summary["runs"]["v1"]["structured"]["f1"]])


def test_decision_rows_carry_pair_label_and_pass(tmp_path):
    out = tmp_path / "run"
    live(out)
    rows = read_rows(out)
    main_rows = [r for r in rows if r["pass"] == "main"]
    assert len(main_rows) == 30 * 3 * 2
    assert {r["pass"] for r in rows} == {"main", "swap"}
    sample = main_rows[0]
    assert {"pair_id", "label", "merge", "reason", "orders", "version", "transport"} <= set(sample)
    assert isinstance(sample["label"], bool)


def test_replay_reproduces_summary_byte_for_byte(tmp_path):
    out, replayed = tmp_path / "run", tmp_path / "replay"
    assert live(out) == 0
    assert run_eval.main(["--from-cache", str(out), "--out", str(replayed)]) == 0
    for name in ("summary.json", "decisions.jsonl"):
        assert (replayed / name).read_bytes() == (out / name).read_bytes()
    assert not (replayed / "raw.jsonl").exists()  # a replay never rewrites the recording


def test_replay_without_out_checks_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "run"
    live(out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert run_eval.main(["--from-cache", str(out)]) == 0
    assert "byte for byte" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_replay_detects_a_changed_summary(tmp_path, capsys):
    out = tmp_path / "run"
    live(out)
    summary = out / "summary.json"
    summary.write_text(summary.read_text().replace('"n": 30', '"n": 31', 1), encoding="utf-8")
    assert run_eval.main(["--from-cache", str(out)]) == 1
    assert "does NOT reproduce" in capsys.readouterr().err


def test_replay_needs_no_key_and_no_network(tmp_path):
    out = tmp_path / "run"
    live(out)
    # a factory that would explode proves the replay never builds a model caller
    def boom(model, transport):
        raise AssertionError("replay must not create a live caller")

    assert run_eval.main(["--from-cache", str(out)], caller_factory=boom) == 0


def test_raw_records_each_distinct_call_once(tmp_path):
    out = tmp_path / "run"
    live(out)
    records = [json.loads(x) for x in (out / "raw.jsonl").read_text().splitlines()]
    keys = [(r["transport"], r["call_hash"]) for r in records]
    assert len(keys) == len(set(keys))
    assert {r["transport"] for r in records} == {"prompt_json", "structured"}
    assert all(r["model"] == MODEL and len(r["prompt_md5"]) == 32 for r in records)


def test_early_exit_setting_is_recorded_and_changes_call_counts(tmp_path):
    clean = scripted_factory(error_every=None)
    on, off = tmp_path / "on", tmp_path / "off"
    assert live(on, factory=clean) == 0
    assert live(off, "--no-early-exit", factory=clean) == 0
    summary_on = json.loads((on / "summary.json").read_text())
    summary_off = json.loads((off / "summary.json").read_text())
    assert summary_on["config"]["early_exit"] is True
    assert summary_off["config"]["early_exit"] is False
    assert summary_on["runs"]["v2"]["prompt_json"]["calls_per_decision"] < 2
    assert summary_off["runs"]["v2"]["prompt_json"]["calls_per_decision"] == 2
    # replaying an early-exit-off run keeps the setting
    assert run_eval.main(["--from-cache", str(off)]) == 0


def test_position_swap_pass_always_calls_both_orders(tmp_path):
    out = tmp_path / "run"
    live(out, factory=scripted_factory(error_every=None))  # early exit stays ON for main
    rows = read_rows(out)
    swap = [r for r in rows if r["pass"] == "swap"]
    assert len(swap) == 30 * 2
    assert all(r["version"] == "v2" and r["calls"] == 2 for r in swap)
    assert any(r["calls"] == 1 for r in rows if r["pass"] == "main" and r["version"] == "v2")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["position_swap"]["prompt_json"]["n"] == 30


def test_model_errors_become_abstentions_not_crashes(tmp_path):
    out = tmp_path / "run"
    live(out, factory=scripted_factory(error_every=2))
    reasons = json.loads((out / "summary.json").read_text())["runs"]["v2"]["prompt_json"]
    assert reasons["abstain_rate"] > 0
    assert reasons["reasons"]["unparseable"] > 0


def test_call_budget_is_enforced_across_the_run(tmp_path):
    out = tmp_path / "run"
    assert live(out, "--max-calls", "5") == 0
    rows = read_rows(out)
    assert sum(r["calls"] for r in rows) <= 5
    assert any(r["reason"] == "budget_exhausted" for r in rows)
    assert all(r["merge"] is False for r in rows if r["reason"] == "budget_exhausted")
    assert run_eval.main(["--from-cache", str(out)]) == 0


def test_cost_is_none_without_a_price_and_set_with_one(tmp_path, monkeypatch):
    assert json.loads((ROOT / "eval" / "prices.json").read_text()) == {}
    plain = tmp_path / "plain"
    live(plain)
    cell = json.loads((plain / "summary.json").read_text())["runs"]["v2"]["prompt_json"]
    assert cell["cost_per_call_usd"] is None

    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"model-a": {"input_per_mtok": 1.0, "output_per_mtok": 3.0}}))
    monkeypatch.setattr(run_eval, "PRICES_PATH", prices)
    monkeypatch.setattr(run_eval, "load_prices", lambda path=prices: json.loads(path.read_text()))
    priced = tmp_path / "priced"
    live(priced)
    cell = json.loads((priced / "summary.json").read_text())["runs"]["v2"]["prompt_json"]
    assert cell["cost_per_call_usd"] == pytest.approx(
        (cell["mean_input_tokens"] * 1.0 + cell["mean_output_tokens"] * 3.0) / 1e6, rel=0.05
    )


def test_pairs_argument_limits_the_run(tmp_path):
    out = tmp_path / "run"
    real = str(ROOT / "eval" / "data" / "real_pairs.jsonl")
    code = run_eval.main(
        ["--model", MODEL, "--version", "v1", "--pairs", real, "--out", str(out)],
        caller_factory=scripted_factory(),
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["config"]["n_pairs"] == 10
    assert summary["runs"]["v1"]["prompt_json"]["n"] == 10
    assert "position_swap" in summary and summary["position_swap"] == {}


def test_unknown_version_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run_eval.main(["--model", MODEL, "--version", "v9", "--out", str(tmp_path)])


@pytest.mark.parametrize(
    ("model", "var"),
    [("openai:some-model", "OPENAI_API_KEY"), ("google_genai:some-model", "GOOGLE_API_KEY")],
)
def test_missing_key_is_a_clear_exit_2(tmp_path, capsys, model, var):
    code = run_eval.main(["--model", model, "--out", str(tmp_path / "run")])
    assert code == 2
    assert var in capsys.readouterr().err
    assert not (tmp_path / "run").exists()  # failed before touching the output directory


def test_missing_model_is_exit_2(capsys):
    assert run_eval.main([]) == 2
    assert "--model" in capsys.readouterr().err


def test_decision_rows_say_whether_the_pair_is_synthetic(tmp_path):
    out = tmp_path / "run"
    live(out)
    rows = [r for r in read_rows(out) if r["pass"] == "main" and r["version"] == "v1"]
    assert {r["pair_id"].split("-")[0] for r in rows if not r["synthetic"]} == {"real"}
    assert sum(r["synthetic"] for r in rows) == 20 * 2  # twenty fixtures, two transports


def test_unique_calls_are_reported_next_to_the_logical_call_counts(tmp_path):
    out = tmp_path / "run"
    live(out, factory=scripted_factory(error_every=None))
    summary = json.loads((out / "summary.json").read_text())
    records = [json.loads(x) for x in (out / "raw.jsonl").read_text().splitlines()]
    for transport in ("prompt_json", "structured"):
        recorded = sum(r["transport"] == transport for r in records)
        assert summary["unique_calls"][transport] == recorded
        main = [r for r in read_rows(out) if r["transport"] == transport and r["pass"] == "main"]
        decided = sum(r["calls"] for r in main)
        assert recorded < decided  # v2 and v2_who share their first call


def test_a_failed_first_order_is_counted_in_the_position_swap(tmp_path):
    a, b = to_excerpts(load_pairs(ROOT / "eval" / "data" / "real_pairs.jsonl")[0])
    first_call = build_input("v2", a, b)  # the (A,B) call of the first pair, and no other

    def factory(model, transport):
        def answer(version, text):
            if text == first_call:
                return outcome(None, None)
            return outcome(True, 0.9)

        return ScriptedCaller(fn=answer, model=model, transport=transport)

    out = tmp_path / "run"
    code = run_eval.main(
        ["--model", MODEL, "--version", "v2", "--position-swap", "--out", str(out)],
        caller_factory=factory,
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    swap = summary["position_swap"]["prompt_json"]
    assert swap["n"] == summary["config"]["n_pairs"] == 30  # nobody silently dropped
    assert swap["unparseable"] == 1


def failing_factory(model, transport):
    fail = outcome(None, None, error="provider_error", raw="AuthError: invalid key")
    return ScriptedCaller(fn=lambda version, text: fail, model=model, transport=transport)


def test_a_run_where_every_call_fails_aborts_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "run"
    code = run_eval.main(["--model", MODEL, "--out", str(out)], caller_factory=failing_factory)
    assert code == 2
    err = capsys.readouterr().err
    assert "first 3 model calls all failed" in err and "AuthError: invalid key" in err
    assert not out.exists()


def test_an_aborted_run_leaves_an_existing_directory_without_a_recording(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    assert run_eval.main(["--model", MODEL, "--out", str(out)], caller_factory=failing_factory) == 2
    assert list(out.iterdir()) == []


def test_occasional_provider_errors_do_not_abort_a_run(tmp_path):
    calls = []

    def factory(model, transport):
        def answer(version, text):
            calls.append(text)
            if len(calls) % 4 == 1:
                return outcome(None, None, error="provider_error", raw="503")
            return outcome(False, 0.9)

        return ScriptedCaller(fn=answer, model=model, transport=transport)

    out = tmp_path / "run"
    assert run_eval.main(["--model", MODEL, "--version", "v1", "--out", str(out)],
                         caller_factory=factory) == 0
    rows = read_rows(out)
    assert any(r["reason"] == "provider_error" for r in rows)


def test_pairs_are_found_relative_to_the_working_directory(tmp_path, monkeypatch, capsys):
    src = ROOT / "eval" / "data" / "real_pairs.jsonl"
    (tmp_path / "mine.jsonl").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    code = run_eval.main(
        ["--model", MODEL, "--version", "v1", "--pairs", "mine.jsonl", "--out", "o"],
        caller_factory=scripted_factory(),
    )
    assert code == 0
    assert json.loads((tmp_path / "o" / "summary.json").read_text())["config"]["n_pairs"] == 10
    # a name that exists nowhere is a clean error, not a traceback
    assert run_eval.main(["--model", MODEL, "--pairs", "nope.jsonl"]) == 2
    assert "nope.jsonl" in capsys.readouterr().err


def test_replay_after_a_prompt_edit_says_which_prompt_changed(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    live(out)
    original = prompts._prompt_bytes
    monkeypatch.setattr(
        prompts, "_prompt_bytes", lambda v: original(v) + (b" " if v == "v2" else b"")
    )
    assert run_eval.main(["--from-cache", str(out)]) == 1
    err = capsys.readouterr().err
    assert "prompt v2 changed since the recording" in err
    assert "Traceback" not in err


def test_replay_of_a_different_selection_says_the_recording_lacks_a_call(tmp_path, capsys):
    out = tmp_path / "run"
    run_eval.main(
        ["--model", MODEL, "--version", "v1", "--out", str(out)], caller_factory=scripted_factory()
    )
    assert run_eval.main(["--from-cache", str(out), "--version", "v2"]) == 1
    assert "recording lacks a call" in capsys.readouterr().err
