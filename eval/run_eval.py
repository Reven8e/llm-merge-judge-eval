"""Run the merge judge over the labeled pairs and write raw.jsonl, decisions.jsonl, summary.json.

    python -m eval.run_eval --model google_genai:<model> --version v2_who --transport both
    python -m eval.run_eval --from-cache eval/results/<run>      # no key, no network

A live run records every model call. `--from-cache` replays those records through the same
code and must reproduce the committed summary.json byte for byte, which is what makes the
published numbers checkable without paying for a model.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # `python eval/run_eval.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.bias_checks import position_swap  # noqa: E402
from eval.dataset import PairRecord, load_pairs, to_excerpts  # noqa: E402
from eval.metrics import compute_metrics  # noqa: E402
from judge.callers import (  # noqa: E402
    Caller,
    MissingCacheEntry,
    PromptJsonCaller,
    RecordingCaller,
    ReplayCaller,
    SetupError,
    StructuredCaller,
    cache_key,
    make_chat_model,
)
from judge.judge import CallBudget, Guardrails, MergeJudge  # noqa: E402
from judge.prompts import PROMPT_FILES, prompt_md5  # noqa: E402
from judge.schema import CallOutcome  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAIR_FILES = ["eval/data/real_pairs.jsonl", "eval/data/fixtures.jsonl"]
PRICES_PATH = ROOT / "eval" / "prices.json"
VERSIONS = tuple(PROMPT_FILES)
TRANSPORTS = ("prompt_json", "structured")
KEY_ENV = {"google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"), "openai": ("OPENAI_API_KEY",)}

CallerFactory = Callable[[str, str], Caller]  # (model spec, transport) -> Caller


class _Memo:
    """Answers a repeated (prompt version, text) from memory.

    v2 and v2_who send the same first-order prompt, and the position-swap pass repeats v2 calls.
    Asking once keeps a live run cheaper and makes those repeats agree with each other. A failed
    call is remembered too: that is what lets a replay of the recording reproduce the run, at the
    price that one transient failure is shared by every version that sends the same prompt.
    `calls` counts the calls that reached the inner caller, so the summary can report them next
    to the per-decision (logical) call counts.
    """

    def __init__(self, inner: Caller):
        self._inner = inner
        self._seen: dict[str, CallOutcome] = {}
        self.calls = 0
        self.model = inner.model
        self.transport = inner.transport

    def __call__(self, version: str, text: str) -> CallOutcome:
        key = cache_key(version, text)
        if key not in self._seen:
            self.calls += 1
            self._seen[key] = self._inner(version, text)
        return self._seen[key]


FAIL_FAST_AFTER = 3


class _FailFast:
    """Stops a live run whose first calls all fail (an invalid key, a wrong model name).

    Without it every pair is recorded as an abstention and the run ends with a normal-looking
    table of 100% abstention.
    """

    def __init__(self, inner: Caller, state: dict[str, Any]):
        self._inner = inner
        self._state = state  # shared by the callers of every transport
        self.model = inner.model
        self.transport = inner.transport

    def __call__(self, version: str, text: str) -> CallOutcome:
        outcome = self._inner(version, text)
        state = self._state
        if outcome.error != "provider_error":
            state["reached_model"] = True
        elif not state["reached_model"]:
            state["failed"] += 1
            state["first_error"] = state["first_error"] or outcome.raw
            if state["failed"] >= FAIL_FAST_AFTER:
                raise SetupError(
                    f"the first {state['failed']} model calls all failed; "
                    f"first error: {state['first_error']}"
                )
        return outcome


def _round(value: Any) -> Any:
    """Round every float to 4 places so the summary is stable across platforms.

    A per-call price is far below 0.0001 USD, so it keeps 8 places instead of rounding to zero.
    """
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {
            k: round(v, 8) if k == "cost_per_call_usd" and v is not None else _round(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def _dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _pair_path(name: str) -> Path:
    """A path given on the command line: as typed first, then relative to the repo root."""
    path = Path(name)
    return path if path.is_absolute() or path.exists() else ROOT / path


def _portable(path: str) -> str:
    """Repo-relative spelling for files inside the repo, so summaries move between machines."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_prices(path: Path = PRICES_PATH) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _list_arg(values: Sequence[str] | None, allowed: Sequence[str], name: str) -> list[str]:
    items = [x.strip() for v in values or [] for x in v.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad:
        raise SystemExit(f"{name}: unknown {bad}; choose from {list(allowed)}")
    return list(dict.fromkeys(items))


def _temperature(flag: str | None, recorded: float | str) -> float | str:
    value = flag if flag is not None else recorded
    return "default" if value == "default" else float(value)


def _config(args: argparse.Namespace) -> dict[str, Any]:
    """Run settings: flags win; with --from-cache the recorded run fills in what is missing."""
    recorded: dict[str, Any] = {}
    if args.from_cache:
        summary = Path(args.from_cache) / "summary.json"
        if summary.exists():
            recorded = json.loads(summary.read_text(encoding="utf-8"))["config"]
    versions = _list_arg(args.version, VERSIONS, "--version") or recorded.get("versions")
    transports = _list_arg(
        ["prompt_json,structured" if args.transport == "both" else args.transport]
        if args.transport
        else None,
        TRANSPORTS,
        "--transport",
    ) or recorded.get("transports")
    config = {
        "model": args.model or recorded.get("model"),
        "versions": versions or ["v1", "v2", "v2_who"],
        "transports": transports or ["prompt_json"],
        "pairs": [_portable(p) for p in args.pairs]
        if args.pairs
        else recorded.get("pairs", DEFAULT_PAIR_FILES),
        "early_exit": recorded.get("early_exit", True) if args.early_exit is None
        else args.early_exit,
        "position_swap": args.position_swap or recorded.get("position_swap", False),
        "max_calls": args.max_calls or recorded.get("max_calls", Guardrails().max_calls),
        # "default" = leave the provider's own temperature (models that reject 0).
        "temperature": _temperature(args.temperature, recorded.get("temperature", 0.0)),
    }
    return config


def evaluate(
    config: dict[str, Any],
    make_caller: Callable[[str], Caller],
    pairs: Sequence[PairRecord],
    prices: dict[str, dict[str, float]],
) -> tuple[list[dict], dict[str, Any]]:
    """Judge every pair per version and transport. Returns (decision rows, summary)."""
    budget = CallBudget(config["max_calls"])
    guardrails = Guardrails(max_calls=config["max_calls"])
    rows: list[dict] = []
    unique_calls: dict[str, int] = {}

    def run_pass(judge: MergeJudge, pass_name: str, transport: str) -> None:
        for p in pairs:
            a, b = to_excerpts(p)
            d = judge.decide(a, b)
            rows.append(
                {
                    **d.model_dump(),
                    "pass": pass_name,
                    "pair_id": p.pair_id,
                    "label": p.label_same_event,
                    "synthetic": p.synthetic,
                    "lang_pair": p.lang_pair,
                    "transport": transport,
                }
            )

    for transport in config["transports"]:
        caller = _Memo(make_caller(transport))
        for version in config["versions"]:
            judge = MergeJudge(
                caller,
                version=version,
                guardrails=guardrails,
                budget=budget,
                early_exit=config["early_exit"],
            )
            run_pass(judge, "main", transport)
        if config["position_swap"]:
            # Both orders must always be called, whatever the early-exit setting of the main pass.
            swap = MergeJudge(
                caller, version="v2", guardrails=guardrails, budget=budget, early_exit=False
            )
            run_pass(swap, "swap", transport)
        unique_calls[transport] = caller.calls

    runs: dict[str, dict[str, Any]] = {}
    swaps: dict[str, Any] = {}
    for version in config["versions"]:
        for transport in config["transports"]:
            subset = [
                r
                for r in rows
                if r["pass"] == "main" and r["version"] == version and r["transport"] == transport
            ]
            runs.setdefault(version, {})[transport] = compute_metrics(subset, prices)
    if config["position_swap"]:
        for transport in config["transports"]:
            subset = [r for r in rows if r["pass"] == "swap" and r["transport"] == transport]
            swaps[transport] = position_swap(subset)

    summary = {
        "config": {
            **config,
            "n_pairs": len(pairs),
            "prompt_md5": {v: prompt_md5(v) for v in config["versions"] + ["v2"]},
        },
        "runs": runs,
        "position_swap": swaps,
        # Calls that reached the model (or the recording); calls_per_decision counts every call a
        # decision made, including repeats that were answered from memory.
        "unique_calls": unique_calls,
    }
    return rows, _round(summary)


def _missing_key(spec: str) -> str | None:
    provider = spec.split(":", 1)[0]
    names = KEY_ENV.get(provider)
    if names and not any(os.environ.get(n) for n in names):
        return " or ".join(names)
    return None


def _live_factory(
    model: str, out_dir: Path, temperature: float | str = 0.0
) -> Callable[[str], Caller]:
    llm = make_chat_model(model, temperature=None if temperature == "default" else temperature)
    raw = out_dir / "raw.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("", encoding="utf-8")  # a run owns its raw file; append-only while it runs

    def make(transport: str) -> Caller:
        cls = PromptJsonCaller if transport == "prompt_json" else StructuredCaller
        return RecordingCaller(cls(llm, model), raw)

    return make


def _stale_cache_message(replay_dir: Path, exc: MissingCacheEntry) -> str:
    """Say why a replay asked for a call the recording does not hold."""
    summary = replay_dir / "summary.json"
    recorded = (
        json.loads(summary.read_text(encoding="utf-8"))["config"].get("prompt_md5", {})
        if summary.exists()
        else {}
    )
    changed = [v for v, md5 in recorded.items() if v in PROMPT_FILES and prompt_md5(v) != md5]
    if changed:
        return (
            f"error: prompt {', '.join(changed)} changed since the recording was made, so its "
            "calls cannot be replayed; record the run again with the current prompts"
        )
    return (
        f"error: the recording lacks a call this run makes ({exc.args[0]}); "
        "check --model, --version and --pairs against the recorded run"
    )


def _table(config: dict[str, Any], summary: dict[str, Any]) -> str:
    def f(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.3f}"

    lines = [
        f"{'version':8} {'transport':12} {'n':>3} {'acc':>6} {'prec':>6} {'rec':>6} "
        f"{'f1':>6} {'abst':>6} {'calls':>6}"
    ]
    for version in config["versions"]:
        for transport in config["transports"]:
            m = summary["runs"][version][transport]
            lines.append(
                f"{version:8} {transport:12} {m['n']:>3} {f(m['accuracy']):>6} "
                f"{f(m['precision']):>6} {f(m['recall']):>6} {f(m['f1']):>6} "
                f"{f(m['abstain_rate']):>6} {f(m['calls_per_decision']):>6}"
            )
    for transport, s in summary["position_swap"].items():
        lines.append(f"position swap ({transport}): flip_rate={f(s['flip_rate'])} n={s['n']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate the merge judge on labeled pairs.")
    p.add_argument("--version", action="append", help="v1, v2, v2_who (repeat or comma list)")
    p.add_argument("--model", help="google_genai:<model> or openai:<model>")
    p.add_argument("--transport", choices=[*TRANSPORTS, "both"])
    p.add_argument("--pairs", nargs="+", help="JSONL files (default: both data files)")
    p.add_argument("--out", help="output directory (default eval/results/<model>__<transport>)")
    p.add_argument("--from-cache", metavar="DIR", help="replay DIR/raw.jsonl: no key, no network")
    p.add_argument("--max-calls", type=int, help="per-run call budget (guardrail)")
    p.add_argument("--temperature", help="temperature, or 'default' for the provider's own")
    p.add_argument("--no-early-exit", dest="early_exit", action="store_false", default=None)
    p.add_argument("--position-swap", action="store_true", help="also run the order-swap pass")
    return p


def main(argv: Sequence[str] | None = None, *, caller_factory: CallerFactory | None = None) -> int:
    """`caller_factory(model, transport)` replaces the real model; tests pass a scripted one."""
    args = build_parser().parse_args(argv)
    config = _config(args)
    pair_files = [_pair_path(name) for name in config["pairs"]]
    if missing := [str(f) for f in pair_files if not f.is_file()]:
        print(f"error: pairs file not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    pairs = [p for f in pair_files for p in load_pairs(f)]
    prices = load_prices()
    replay_dir = Path(args.from_cache) if args.from_cache else None
    created_dir = False

    if replay_dir:
        if not config["model"]:
            print("--from-cache needs --model or a summary.json in the cache dir", file=sys.stderr)
            return 2
        if not (replay_dir / "raw.jsonl").exists():
            print(f"error: {replay_dir / 'raw.jsonl'} not found", file=sys.stderr)
            return 2
        out_dir = Path(args.out) if args.out else None

        def make(transport: str) -> Caller:
            try:
                return ReplayCaller.from_jsonl(
                    replay_dir / "raw.jsonl", transport=transport, model=config["model"]
                )
            except MissingCacheEntry:
                # A transport that made no calls (e.g. the budget ran out first) has no records;
                # an empty table still fails loudly if the replay ever asks for one.
                return ReplayCaller({}, model=config["model"])

    else:
        if not config["model"]:
            print("--model is required (or use --from-cache)", file=sys.stderr)
            return 2
        if caller_factory is None and (names := _missing_key(config["model"])):
            print(f"error: set {names} to run {config['model']}", file=sys.stderr)
            return 2
        transport_tag = args.transport or "prompt_json"
        run_id = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{config['model']}__{transport_tag}")
        out_dir = Path(args.out) if args.out else ROOT / "eval" / "results" / run_id
        created_dir = not out_dir.exists()
        if caller_factory is None:
            try:
                build = _live_factory(config["model"], out_dir, config["temperature"])
            except (ImportError, RuntimeError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        else:
            raw = out_dir / "raw.jsonl"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text("", encoding="utf-8")

            def build(transport: str) -> Caller:
                return RecordingCaller(caller_factory(config["model"], transport), raw)

        health = {"failed": 0, "first_error": None, "reached_model": False}

        def make(transport: str) -> Caller:
            return _FailFast(build(transport), health)

    try:
        rows, summary = evaluate(config, make, pairs, prices)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if not replay_dir:  # a run that never worked leaves nothing behind to be committed
            (out_dir / "raw.jsonl").unlink(missing_ok=True)
            if created_dir:
                with contextlib.suppress(OSError):
                    out_dir.rmdir()
        return 2
    except MissingCacheEntry as exc:
        if not replay_dir:
            raise
        print(_stale_cache_message(replay_dir, exc), file=sys.stderr)
        return 1
    summary_text = _dump(summary)
    decisions_text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "decisions.jsonl").write_text(decisions_text, encoding="utf-8")
        (out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    print(_table(config, summary))

    if replay_dir and (replay_dir / "summary.json").exists():
        committed = (replay_dir / "summary.json").read_text(encoding="utf-8")
        if committed != summary_text:
            print("replay does NOT reproduce summary.json", file=sys.stderr)
            return 1
        print("replay reproduces summary.json byte for byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
