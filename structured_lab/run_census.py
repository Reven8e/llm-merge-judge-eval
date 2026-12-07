"""Print the census over the synthetic cases. Offline; exits 1 if any case is misclassified.

    python -m structured_lab.run_census
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from structured_lab.census import CLASSES, census, classify_reply

CASES = Path(__file__).with_name("cases.jsonl")


def load_cases(path: Path = CASES) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{100 * rate:.1f}%"


def main() -> int:
    cases = load_cases()
    result = census(c["reply"] for c in cases)
    print(f"Synthetic cases: {result['n']} (hand-written; the rates describe this set only)")
    print(f"{'class':<26}{'count':>6}{'share':>9}   Wilson 95%")
    for cls in CLASSES:
        e = result["classes"][cls]
        lo, hi = e["wilson95"]
        print(f"{cls:<26}{e['count']:>6}{_pct(e['rate']):>9}   {_pct(lo)} to {_pct(hi)}")
    s = result["syntax_failure"]
    print(f"syntax failures (repaired + malformed_json): {s['count']} of {result['n']}")
    wrong = [
        (c["id"], c["expected_class"], got)
        for c in cases
        if (got := classify_reply(c["reply"])) != c["expected_class"]
    ]
    for case_id, want, got in wrong:
        print(f"MISMATCH {case_id}: expected {want}, got {got}")
    print("all cases classified as expected" if not wrong else f"{len(wrong)} mismatches")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
