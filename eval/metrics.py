"""Metrics over judge decisions. Pure functions: no I/O, no clock, no randomness.

A "row" is one decision as written to decisions.jsonl: the Decision fields plus `label`
(the gold answer: should these two articles merge).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from structured_lab.census import wilson_interval

__all__ = ["compute_metrics", "confusion", "lookup_price", "percentile", "wilson_interval"]


def confusion(decisions: Sequence[bool], labels: Sequence[bool]) -> dict[str, int]:
    """Counts with "merge" as the positive class."""
    if len(decisions) != len(labels):
        raise ValueError("decisions and labels must have the same length")
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for merged, label in zip(decisions, labels, strict=True):
        counts[("t" if merged == label else "f") + ("p" if merged else "n")] += 1
    return counts


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..1): simple, and the result is always an observed value."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _outcomes(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [o["outcome"] for row in rows for o in row.get("orders", [])]


def _cost_per_call(outcomes: list[dict], price: dict | None) -> float | None:
    """Mean cost over the calls that report token counts; None without a configured price."""
    if not price:
        return None
    per_in, per_out = price["input_per_mtok"], price["output_per_mtok"]
    costs = [
        (o["input_tokens"] * per_in + o["output_tokens"] * per_out) / 1_000_000
        for o in outcomes
        if o.get("input_tokens") is not None and o.get("output_tokens") is not None
    ]
    return _mean(costs)


def lookup_price(prices: dict[str, dict[str, float]] | None, model: str) -> dict | None:
    """Price entry for "provider:name" or bare "name"; None when none is configured."""
    if not prices:
        return None
    return prices.get(model) or prices.get(model.split(":", 1)[-1])


def compute_metrics(
    rows: Sequence[dict[str, Any]], prices: dict[str, dict[str, float]] | None = None
) -> dict[str, Any]:
    """Quality, abstention, cost and latency figures for one set of decisions.

    Precision/recall/F1 use "merge" as the positive class and are None when undefined.
    `prices` maps a model name to {"input_per_mtok", "output_per_mtok"}; without an entry for
    the rows' model the cost stays None (it is never guessed).
    """
    n = len(rows)
    counts = confusion([r["merge"] for r in rows], [r["label"] for r in rows])
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    ci = wilson_interval(tp + tn, n)

    outcomes = _outcomes(rows)
    latencies = [o["latency_s"] for o in outcomes if o.get("latency_s") is not None]
    tokens_in = [o["input_tokens"] for o in outcomes if o.get("input_tokens") is not None]
    tokens_out = [o["output_tokens"] for o in outcomes if o.get("output_tokens") is not None]
    models = {r["model"] for r in rows if r.get("model")}
    price = lookup_price(prices, next(iter(models))) if len(models) == 1 else None

    return {
        "n": n,
        "accuracy": _ratio(tp + tn, n),
        "accuracy_wilson95": list(ci) if ci else None,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        **counts,
        "abstain_rate": _ratio(sum(1 for r in rows if r["abstained"]), n),
        "reasons": dict(sorted(Counter(r["reason"] for r in rows).items())),
        "calls_per_decision": _ratio(sum(r["calls"] for r in rows), n),
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "mean_input_tokens": _mean(tokens_in),
        "mean_output_tokens": _mean(tokens_out),
        "cost_per_call_usd": _cost_per_call(outcomes, price),
    }
