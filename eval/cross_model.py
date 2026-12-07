"""Agreement between two models' merge decisions on the same pairs.

Cohen's kappa corrects raw agreement for the agreement two judges would reach by chance, which
matters here because most pairs are "different" and any judge agrees on those cheaply.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """(observed - chance) / (1 - chance); None when chance agreement is 1 (or no data)."""
    if len(a) != len(b):
        raise ValueError("both raters must label the same items")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def agreement(rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare merge decisions on the pair_ids both runs decided.

    An abstention counts as "no merge", which is what the system would have done.
    """
    by_a = {r["pair_id"]: r["merge"] for r in rows_a}
    by_b = {r["pair_id"]: r["merge"] for r in rows_b}
    shared = sorted(by_a.keys() & by_b.keys())
    va = [by_a[p] for p in shared]
    vb = [by_b[p] for p in shared]
    return {
        "n": len(shared),
        "raw_agreement": sum(x == y for x, y in zip(va, vb, strict=True)) / len(shared)
        if shared
        else None,
        "kappa": cohens_kappa(va, vb),
        "disagreements": [p for p in shared if by_a[p] != by_b[p]],
    }


def load_rows(run_dir: Path | str, *, version: str, transport: str) -> list[dict[str, Any]]:
    path = Path(run_dir) / "decisions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [
        r
        for r in rows
        if r["pass"] == "main" and r["version"] == version and r["transport"] == transport
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--version", default="v2_who")
    parser.add_argument("--transport", default="prompt_json")
    args = parser.parse_args(argv)
    rows = [
        load_rows(d, version=args.version, transport=args.transport)
        for d in (args.run_a, args.run_b)
    ]
    if not all(rows):
        print("no decisions for that version/transport in one of the runs", file=sys.stderr)
        return 2
    print(json.dumps(agreement(*rows), indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
