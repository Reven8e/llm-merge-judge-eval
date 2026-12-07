import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "JUDGE_MODEL")


def run(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
    )


@pytest.mark.parametrize(
    "module",
    ["eval.run_eval", "eval.report", "eval.cross_model", "eval.bias_checks"],
)
def test_module_help(module):
    result = run("-m", module, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


def test_run_eval_works_as_a_script_too():
    result = run("eval/run_eval.py", "--help")
    assert result.returncode == 0, result.stderr
    assert "--from-cache" in result.stdout


def test_missing_key_exits_2_with_a_readable_message():
    result = run("-m", "eval.run_eval", "--model", "openai:some-model", "--out", "/nonexistent/x")
    assert result.returncode == 2
    assert "OPENAI_API_KEY" in result.stderr
    assert "Traceback" not in result.stderr


def test_replay_of_a_missing_directory_fails_without_a_key(tmp_path):
    result = run("-m", "eval.run_eval", "--from-cache", str(tmp_path), "--model", "x:y")
    assert result.returncode == 2
    assert "raw.jsonl" in result.stderr
