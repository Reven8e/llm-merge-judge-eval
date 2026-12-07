"""Render eval/results/results.md from run directories. Deterministic: sorted, no timestamps.

    python -m eval.report                       # every run under eval/results/
    python -m eval.report eval/results/run_a eval/results/run_b
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.cross_model import agreement
from eval.metrics import compute_metrics
from judge.prompts import PROMPT_FILES

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NO_PRICE = "n/a (no price configured)"

METRIC_HEADER = [
    "run",
    "transport",
    "n",
    "accuracy [Wilson 95%]",
    "precision",
    "recall",
    "F1",
    "abstain rate",
    "calls/decision",
    "latency p50 (s)",
    "tokens in / out",
    "cost/call",
    "reasons",
]

SUBSET_HEADER = [
    "run",
    "transport",
    "pairs",
    "n",
    "accuracy [Wilson 95%]",
    "precision",
    "recall",
    "F1",
    "abstain rate",
    "reasons",
]


def _num(x: float | None, places: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{places}f}"


def _cost(x: float | None) -> str:
    return NO_PRICE if x is None else f"${x:.6f}"


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return lines + [""]


def _load(run_dir: Path) -> dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    path = run_dir / "decisions.jsonl"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {"name": run_dir.name, "summary": summary, "rows": rows}


def _accuracy(m: dict[str, Any]) -> str:
    ci = m["accuracy_wilson95"]
    return _num(m["accuracy"]) + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def _reasons(m: dict[str, Any]) -> str:
    """Why decisions ended as they did, so a guardrail downgrade is not mistaken for a failure."""
    return ", ".join(f"{k} {v}" for k, v in m["reasons"].items())


def _subset_rows(name: str, transport: str, rows: list[dict[str, Any]]) -> list[list[str]]:
    """Real pairs and invented fixtures scored apart: the fixtures probe the prompt's rules."""
    if not rows or any("synthetic" not in r for r in rows):
        return []
    out = []
    for label, flag in (("real", False), ("synthetic", True)):
        part = [r for r in rows if r["synthetic"] is flag]
        if part:
            m = compute_metrics(part)
            out.append(
                [name, transport, label, str(m["n"]), _accuracy(m), _num(m["precision"]),
                 _num(m["recall"]), _num(m["f1"]), _num(m["abstain_rate"]), _reasons(m)]
            )
    return out


def _metric_row(name: str, transport: str, m: dict[str, Any]) -> list[str]:
    return [
        name,
        transport,
        str(m["n"]),
        _accuracy(m),
        _num(m["precision"]),
        _num(m["recall"]),
        _num(m["f1"]),
        _num(m["abstain_rate"]),
        _num(m["calls_per_decision"], 2),
        _num(m["latency_p50_s"], 2),
        f"{_num(m['mean_input_tokens'], 0)} / {_num(m['mean_output_tokens'], 0)}",
        _cost(m["cost_per_call_usd"]),
        _reasons(m),
    ]


def _unique_calls(summary: dict[str, Any]) -> str:
    counts = summary.get("unique_calls")
    if not counts:
        return ""
    return ", model calls made: " + ", ".join(f"{t} {n}" for t, n in sorted(counts.items()))


def _version_order(version: str) -> tuple[int, str]:
    names = list(PROMPT_FILES)
    return (names.index(version) if version in names else len(names), version)


def _main_rows(run: dict[str, Any], version: str, transport: str) -> list[dict[str, Any]]:
    return [
        r
        for r in run["rows"]
        if r["pass"] == "main" and r["version"] == version and r["transport"] == transport
    ]


def _disagreements(runs: list[dict[str, Any]]) -> list[list[str]]:
    found = [
        (run["name"], row["version"], row["transport"], row["pair_id"], row)
        for run in runs
        for row in run["rows"]
        if row["pass"] == "main" and row["merge"] != row["label"]
    ]
    return [
        [pair_id, name, version, transport, str(row["merge"]).lower(), str(row["label"]).lower()]
        + [row["reason"]]
        for name, version, transport, pair_id, row in sorted(found, key=lambda t: t[:4])
    ]


def _cross_model(runs: list[dict[str, Any]]) -> list[list[str]]:
    """One row per (run pair, version, transport) that both runs hold decisions for."""
    table: list[list[str]] = []
    for a, b in itertools.combinations(runs, 2):
        if a["summary"]["config"]["model"] == b["summary"]["config"]["model"]:
            continue  # the same model twice is a repeat, not a second opinion
        keys = {(r["version"], r["transport"]) for r in a["rows"] if r["pass"] == "main"}
        for version, transport in sorted(keys, key=lambda k: (_version_order(k[0]), k[1])):
            rows_a, rows_b = _main_rows(a, version, transport), _main_rows(b, version, transport)
            if not rows_a or not rows_b:
                continue
            result = agreement(rows_a, rows_b)
            table.append(
                [
                    a["name"],
                    b["name"],
                    version,
                    transport,
                    str(result["n"]),
                    _num(result["raw_agreement"]),
                    _num(result["kappa"]),
                    ", ".join(result["disagreements"]) or "none",
                ]
            )
    return table


def render(run_dirs: Sequence[Path | str]) -> str:
    runs = sorted((_load(Path(d)) for d in run_dirs), key=lambda r: r["name"])
    out = [
        "# Results",
        "",
        "Generated by `python -m eval.report` from each run's `summary.json` and "
        "`decisions.jsonl`. Positive class: merge. Accuracy carries a 95% Wilson interval; with "
        "this few pairs the intervals are wide, so read differences between rows with care. "
        "Calls/decision counts every call a decision made, including repeats answered from "
        "memory within the run; the run list below gives the calls that reached the model.",
        "",
    ]
    if not runs:
        return "\n".join([*out, "No runs found.", ""])

    out += ["## Runs", ""]
    for run in runs:
        c = run["summary"]["config"]
        out.append(
            f"- `{run['name']}`: model `{c['model']}`, {c['n_pairs']} pairs, "
            f"early exit {'on' if c['early_exit'] else 'off'}, call budget {c['max_calls']}"
            + _unique_calls(run["summary"])
        )
    out.append("")

    versions = sorted({v for r in runs for v in r["summary"]["runs"]}, key=_version_order)
    for version in versions:
        body = [
            _metric_row(run["name"], transport, m)
            for run in runs
            for transport, m in sorted(run["summary"]["runs"].get(version, {}).items())
        ]
        out += [f"## Judge version `{version}`", "", *_table(METRIC_HEADER, body)]
        subset = [
            row
            for run in runs
            for transport in sorted(run["summary"]["runs"].get(version, {}))
            for row in _subset_rows(run["name"], transport, _main_rows(run, version, transport))
        ]
        if subset:
            out += [f"### Judge version `{version}`: real pairs and fixtures apart", ""]
            out += _table(SUBSET_HEADER, subset)

    out += ["## Disagreements with the labels", ""]
    misses = _disagreements(runs)
    if misses:
        header = ["pair_id", "run", "version", "transport", "merge", "label", "reason"]
        out += _table(header, misses)
    else:
        out += ["None.", ""]

    cross = _cross_model(runs)
    if cross:
        out += [
            "## Cross-model agreement",
            "",
            "Cohen's kappa on merge decisions for the pairs both runs decided; an abstention "
            "counts as no merge.",
            "",
            *_table(
                ["run A", "run B", "version", "transport", "n", "raw agreement", "kappa",
                 "disagreements"],
                cross,
            ),
        ]

    swaps = [
        (run["name"], transport, s)
        for run in runs
        for transport, s in sorted(run["summary"].get("position_swap", {}).items())
    ]
    if swaps:
        out += [
            "## Position swap",
            "",
            "Each pair judged as (A, B) and as (B, A) with the same prompt, both orders always "
            "called. A consistency check, not an accuracy measure. Pairs with no answer in an "
            "order (including a failed first call) count under unparseable.",
            "",
            *_table(
                ["run", "transport", "n", "consistent", "flip rate", "AB same, BA different",
                 "AB different, BA same", "overturn rate", "unparseable"],
                [
                    [
                        name,
                        transport,
                        str(s["n"]),
                        str(s["consistent"]),
                        _num(s["flip_rate"]),
                        str(s["ab_same_ba_different"]),
                        str(s["ab_different_ba_same"]),
                        _num(s["overturn_rate"]),
                        str(s["unparseable"]),
                    ]
                    for name, transport, s in swaps
                ],
            ),
        ]
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("run_dirs", nargs="*", help="default: every run under eval/results/")
    parser.add_argument("--output", help="default: eval/results/results.md")
    args = parser.parse_args(argv)
    dirs = args.run_dirs or sorted(p.parent for p in RESULTS_DIR.glob("*/summary.json"))
    output = Path(args.output) if args.output else RESULTS_DIR / "results.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(dirs), encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
