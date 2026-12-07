"""Position-swap check: does the verdict depend on which excerpt is shown first?

Each pair is judged as (A, B) and as (B, A) with the SAME prompt (judge version "v2", early exit
off so both orders are always called). A sound judge answers the same both ways.

This is a consistency check, not an accuracy measure: a judge can be perfectly consistent and
consistently wrong, and the labels are not consulted here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def position_swap(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Order-consistency of the decision rows of the swap pass, one row per pair.

    n               every pair in the pass
    unparseable     pairs with no answer in one or both orders. This includes a failed first
                    call, after which the judge never makes the second one, and a call budget
                    that ran out; these pairs are counted, never dropped from n
    consistent      answered pairs where both orders agree
    flip_rate       share of answered pairs where they disagree (None when nothing answered)
    overturn_rate   of pairs the (A,B) order called "same", the share (B,A) called "different"
    """
    n = unparseable = consistent = ab_same_ba_diff = ab_diff_ba_same = ab_same = 0
    for row in rows:
        n += 1
        by_order = {o["order"]: o["outcome"]["same"] for o in row.get("orders", [])}
        ab, ba = by_order.get("AB"), by_order.get("BA")  # a missing order is no answer
        if ab is None or ba is None:
            unparseable += 1
            continue
        ab_same += ab
        if ab == ba:
            consistent += 1
        elif ab:
            ab_same_ba_diff += 1
        else:
            ab_diff_ba_same += 1
    answered = n - unparseable
    return {
        "n": n,
        "consistent": consistent,
        "flip_rate": (ab_same_ba_diff + ab_diff_ba_same) / answered if answered else None,
        "ab_same_ba_different": ab_same_ba_diff,
        "ab_different_ba_same": ab_diff_ba_same,
        "overturn_rate": ab_same_ba_diff / ab_same if ab_same else None,
        "unparseable": unparseable,
    }


def load_swap_rows(run_dir: Path | str, *, transport: str) -> list[dict[str, Any]]:
    path = Path(run_dir) / "decisions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if r["pass"] == "swap" and r["transport"] == transport]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("run_dir", help="a run directory holding decisions.jsonl")
    parser.add_argument("--transport", default="prompt_json")
    args = parser.parse_args(argv)
    rows = load_swap_rows(args.run_dir, transport=args.transport)
    if not rows:
        print("no position-swap rows; run eval.run_eval with --position-swap", file=sys.stderr)
        return 2
    print(json.dumps(position_swap(rows), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
