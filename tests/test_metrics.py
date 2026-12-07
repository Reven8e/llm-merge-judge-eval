import pytest

from eval.metrics import compute_metrics, confusion, lookup_price, percentile, wilson_interval


def test_wilson_known_values():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.490, abs=5e-4)
    assert hi == pytest.approx(0.943, abs=5e-4)


def test_wilson_edges():
    assert wilson_interval(0, 10) == (0.0, pytest.approx(0.2775, abs=5e-4))
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) is None


def test_percentile_is_nearest_rank():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(values, 0.5) == 3.0
    assert percentile(values, 0.95) == 5.0
    assert percentile(values, 0.0) == 1.0
    assert percentile([], 0.5) is None


def test_confusion_counts_and_length_check():
    assert confusion([True, True, False, False], [True, False, True, False]) == {
        "tp": 1, "fp": 1, "fn": 1, "tn": 1,
    }
    with pytest.raises(ValueError):
        confusion([True], [True, False])


def _outcome(call_no: int) -> dict:
    """Call 1..14 report latency=call_no seconds, 100 tokens in, 10 out; call 15 reports nothing."""
    if call_no == 15:
        return {"latency_s": None, "input_tokens": None, "output_tokens": None}
    return {"latency_s": float(call_no), "input_tokens": 100, "output_tokens": 10}


def _rows() -> list[dict]:
    """Ten decisions with known confusion counts: tp=2 fp=1 fn=3 tn=4, two abstentions."""
    spec = [
        # merge, label, reason, calls, abstained
        (True, True, "same_both_orders", 2, False),
        (True, True, "same_both_orders", 2, False),
        (True, False, "same_both_orders", 2, False),  # fp
        (False, True, "different_ba", 2, False),  # fn
        (False, True, "different_ab", 1, False),  # fn
        (False, False, "different_ab", 1, False),
        (False, False, "different_ab", 1, False),
        (False, False, "different_ab", 1, False),
        (False, False, "unparseable", 1, True),  # tn by luck, abstained
        (False, True, "low_confidence_cross_lang", 2, True),  # fn, abstained
    ]
    rows, call_no = [], 0
    for merge, label, reason, calls, abstained in spec:
        orders = []
        for _ in range(calls):
            call_no += 1
            orders.append({"outcome": _outcome(call_no)})
        rows.append(
            {"merge": merge, "label": label, "reason": reason, "calls": calls,
             "abstained": abstained, "orders": orders, "model": "m"}
        )
    return rows


def test_compute_metrics_hand_computed():
    m = compute_metrics(_rows())
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 3, 4)
    assert m["n"] == 10
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(0.4)
    assert m["f1"] == pytest.approx(0.5)  # 2*tp / (2*tp + fp + fn) = 4 / 8
    assert m["accuracy_wilson95"] == pytest.approx([0.3127, 0.8318], abs=5e-4)
    assert m["abstain_rate"] == pytest.approx(0.2)
    assert m["reasons"] == {
        "different_ab": 4,
        "different_ba": 1,
        "low_confidence_cross_lang": 1,
        "same_both_orders": 3,
        "unparseable": 1,
    }
    assert m["calls_per_decision"] == pytest.approx(1.5)  # 15 calls over 10 decisions
    # 14 calls carry a latency (1..14 s): nearest-rank p50 is the 7th, p95 the 14th
    assert m["latency_p50_s"] == 7.0
    assert m["latency_p95_s"] == 14.0
    # the call without usage is left out of the token means rather than counted as zero
    assert m["mean_input_tokens"] == 100
    assert m["mean_output_tokens"] == 10


def test_cost_only_with_a_configured_price():
    assert compute_metrics(_rows())["cost_per_call_usd"] is None
    assert compute_metrics(_rows(), {"other": {"input_per_mtok": 1, "output_per_mtok": 1}})[
        "cost_per_call_usd"
    ] is None
    prices = {"m": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}
    # (100 * 1 + 10 * 2) / 1e6 per call
    assert compute_metrics(_rows(), prices)["cost_per_call_usd"] == pytest.approx(1.2e-4)


def test_price_lookup_accepts_provider_prefix():
    prices = {"gem": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}
    assert lookup_price(prices, "google_genai:gem") == prices["gem"]
    assert lookup_price(prices, "google_genai:other") is None
    assert lookup_price({}, "gem") is None


def test_undefined_ratios_are_none_not_zero_division():
    rows = [
        {"merge": False, "label": False, "reason": "different_ab", "calls": 1,
         "abstained": False, "orders": [], "model": "m"}
    ]
    m = compute_metrics(rows)
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None
    assert m["accuracy"] == 1.0
    assert m["latency_p50_s"] is None and m["mean_input_tokens"] is None


def test_empty_input():
    m = compute_metrics([])
    assert m["n"] == 0 and m["accuracy"] is None and m["accuracy_wilson95"] is None
