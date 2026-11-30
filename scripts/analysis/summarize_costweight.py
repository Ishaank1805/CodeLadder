"""X23: collect the input-weight runs (results/runs/*/*-k64-lb1-iw<w>) into one small tracked file,
paper/x23_costweight.csv, and print the sub-ladder against model selection comparison.

    python scripts/analysis/summarize_costweight.py [results]
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ("humaneval+mbpp", "livecodebench")
FAMILIES = ("singles", "subsets")
WEIGHTS = ("0", "0.1", "0.3", "1")
OUT = ROOT / "paper" / "x23_costweight.csv"


def run_summary(results: Path, bench: str, family: str, weight: str) -> list[dict] | None:
    name = f"{bench}-t1-t2-t3-t4-resample-agreement_selfconf-{family}-k64-lb1-iw{weight}"
    path = results / "runs" / bench / name / "summary.json"
    return json.loads(path.read_text())["calibrated"] if path.exists() else None


def main() -> int:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    rows = []
    for bench in BENCHMARKS:
        for family in FAMILIES:
            for weight in WEIGHTS:
                for c in run_summary(results, bench, family, weight) or []:
                    rows.append(
                        {
                            "benchmark": bench,
                            "family": family,
                            "input_weight": weight,
                            "alpha": c["alpha"],
                            "solved": round(c["mean_solved"], 4),
                            "coverage": round(c["mean_coverage"], 4),
                            "mean_cost": round(c["mean_test_cost"], 1),
                            "violation_rate": round(c["violation_rate"], 3),
                        }
                    )
    if not rows:
        print("no input-weight runs found; run scripts/experiments/costweight.sh first")
        return 1
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} rows)")
    by = {(r["benchmark"], r["family"], r["input_weight"], r["alpha"]): r for r in rows}
    print("sub-ladder cost / selection cost at input weight " + " / ".join(WEIGHTS))
    for bench in BENCHMARKS:
        for alpha in (0.05, 0.1, 0.2):
            ratios = []
            for weight in WEIGHTS:
                s = by.get((bench, "singles", weight, alpha))
                u = by.get((bench, "subsets", weight, alpha))
                ratios.append(f"{u['mean_cost'] / s['mean_cost']:.2f}" if s and u else "n/a")
            print(f"  {bench} alpha {alpha}: " + " / ".join(ratios))
    return 0


if __name__ == "__main__":
    sys.exit(main())
