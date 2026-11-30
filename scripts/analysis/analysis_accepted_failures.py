"""What wrong code does a certified ladder still accept? (failure analysis for the reports)

    python scripts/analysis/analysis_accepted_failures.py --run humaneval+mbpp-t1-t2-t3-t4-resample-agreement_selfconf-singles-k64 \\
        --alphas 0.05 0.1 0.2 --json results/analysis/accepted_failures_evalplus_selection.json

For each alpha the ladder is certified on all tasks of the run (``live.export_policy``) and
replayed on every task with the run's five sample orders. Every accepted program that fails the
hidden tests is re-run on them to record how it fails (wrong output, crash, too slow) and on
which input, and the failing input is tagged with simple edge-case features (empty, zero,
negative, large). For each such task it also records whether any model's sample passes the
hidden tests (is the task solvable by the ladder at all) and the share of all visible-passing
samples, over every model, that behave like the accepted program on the probe inputs (a wrong
program that most samples share points to a misleading or ambiguous task statement).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from codeladder.bcb import run_bcb, unit_test_methods  # noqa: E402
from codeladder.config import load_experiment  # noqa: E402
from codeladder.controller import run_task  # noqa: E402
from codeladder.generate import _limits, _run, hidden_chunks  # noqa: E402
from codeladder.live import export_policy, policy_from_meta  # noqa: E402
from codeladder.results import find_result  # noqa: E402
from codeladder.scoring import agreement_key, visible_report  # noqa: E402
from codeladder.tasks import load_tasks, prepare_task, release_tests  # noqa: E402
from codeladder.types import TierPool  # noqa: E402

PERMS = 5


def _features(args: Any) -> list[str]:
    """Edge-case tags of one test input (its arguments, recursively)."""
    tags: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            if x == 0:
                tags.add("zero")
            elif x < 0:
                tags.add("negative")
            if abs(x) >= 10_000:
                tags.add("large")
            if isinstance(x, float) and x != int(x):
                tags.add("non-integer float")
        elif isinstance(x, str):
            if not x:
                tags.add("empty")
            elif len(x) >= 100:
                tags.add("large")
        elif isinstance(x, (list, tuple, set, dict)):
            if len(x) == 0:
                tags.add("empty")
            elif len(x) >= 100:
                tags.add("large")
            for v in list(x.values() if isinstance(x, dict) else x)[:200]:
                walk(v)

    walk(args)
    return sorted(tags) or ["ordinary"]


def _first_bcb_failure(task, code: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """BigCodeBench: hidden tests are unit-test methods; record the first one that fails."""
    res = run_bcb(code, task.tests or "", None, None, cfg["execution"])
    if res.get("fatal"):
        return {"kind": res["fatal"], "detail": str(res.get("detail", ""))[-300:],
                "features": ["whole program"]}  # fmt: skip
    for m in unit_test_methods(task.tests or ""):
        st = res["methods"].get(m, {"status": "error", "detail": "not run"})
        if st.get("status") != "pass":
            kind = {"fail": "wrong_answer", "error": "exception"}.get(
                st.get("status"), st.get("status")
            )
            return {"kind": kind, "method": m, "detail": str(st.get("detail", ""))[-300:],
                    "features": ["unit test"]}  # fmt: skip
    return {"kind": "passes on rerun", "features": []}


def _first_hidden_failure(task, code: str, cfg: dict[str, Any]) -> dict[str, Any]:
    if task.benchmark == "bigcodebench":
        return _first_bcb_failure(task, code, cfg)
    lim = _limits(task.hidden_ref_times, len(task.hidden_inputs), cfg["execution"], task)
    for i, j in hidden_chunks(len(task.hidden_inputs)):
        ins, exp = task.hidden_inputs[i:j], task.hidden_expected[i:j]
        run = _run(task, code, ins, lim[i:j], cfg["execution"], memory_mb=4096)
        rate, err, first = visible_report(run, ins, exp, task.atol, task.oracle)
        if rate < 1.0:
            first = first or {}
            k = next(
                (n for n, r in enumerate(run.results or []) if r.get("status") != "ok"
                 or first.get("got") == r.get("out")),
                None,
            )  # fmt: skip
            args = ins[k] if k is not None and k < len(ins) else None
            kind = "exception" if err.startswith("exception") else err
            return {
                "kind": kind,
                "input": first.get("input"),
                "expected": repr(first.get("expected"))[:300],
                "got": repr(first.get("got"))[:300],
                "features": _features(args) if args is not None else ["unknown"],
            }
    return {"kind": "passes on rerun", "features": []}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="evaluate run name (found under results/)")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    cfg = load_experiment()
    run_dir = find_result(ROOT / "results", args.run)
    summary = json.loads((run_dir / "summary.json").read_text())
    tiers = summary["tiers"]
    benches = sorted({b for b in ("humaneval", "mbpp", "livecodebench", "bigcodebench")
                      if b in run_dir.name.split("-")[0].split("+")})  # fmt: skip
    tasks = {t.task_id: t for b in benches for t in load_tasks(b)}
    pools_root = Path(cfg["paths"]["pools"])
    task_ids = summary.get("task_ids") or sorted(tasks)

    def pools_of(tid: str) -> list[TierPool]:
        b = tasks[tid].benchmark
        name = tid.replace("/", "__") + ".json"
        return [
            TierPool.from_dict(json.loads((pools_root / b / t / name).read_text())) for t in tiers
        ]

    out: dict[str, Any] = {"run": args.run, "alphas": []}
    for a in args.alphas:
        meta = export_policy(run_dir, cfg, a)
        pol = policy_from_meta(meta)
        cases, n_accept, n_runs = [], 0, 0
        for tid in task_ids:
            pools = pools_of(tid)
            seen: set[str] = set()
            for k in range(PERMS):
                o = run_task(pools, pol, perm_seed=k)
                n_runs += 1
                if o.accepted is None:
                    continue
                n_accept += 1
                c = o.accepted
                if c.hidden_pass or c.cand_id in seen:
                    continue
                seen.add(c.cand_id)
                vis = [s for p in pools for s in p.samples if s.passes_visible]
                same = sum(agreement_key(s) == agreement_key(c) for s in vis) / max(len(vis), 1)
                cases.append({
                    "task_id": tid,
                    "rung": tiers[o.tier_index],
                    "cand_id": c.cand_id,
                    "solvable": any(s.hidden_pass for p in pools for s in p.samples),
                    "share_like_accepted": round(same, 3),
                    "code": c.code,
                })  # fmt: skip

        # One thread per task: preparing and releasing a task's hidden tests is not shared.
        by_task: dict[str, list[dict[str, Any]]] = {}
        for case in cases:
            by_task.setdefault(case["task_id"], []).append(case)

        def failures(tid: str, groups: dict = by_task) -> None:
            t = tasks[tid]
            if t.benchmark != "bigcodebench":
                prepare_task(t)
            try:
                for case in groups[tid]:
                    case["failure"] = _first_hidden_failure(t, case["code"], cfg)
            finally:
                if t.benchmark != "bigcodebench":
                    release_tests(t)

        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(failures, by_task))
        kinds = Counter(x["failure"]["kind"] for x in cases)
        feats = Counter(f for x in cases for f in x["failure"]["features"])
        row = {
            "alpha": a,
            "setting": meta["setting"],
            "accepted_runs": n_accept,
            "replays": n_runs,
            "wrong_programs": len(cases),
            "wrong_tasks": len({x["task_id"] for x in cases}),
            "by_benchmark": dict(Counter(tasks[x["task_id"]].benchmark for x in cases)),
            "by_rung": dict(Counter(x["rung"] for x in cases)),
            "failure_kind": dict(kinds),
            "input_features": dict(feats),
            "unsolvable_tasks": len({x["task_id"] for x in cases if not x["solvable"]}),
            "majority_like_accepted": sum(x["share_like_accepted"] >= 0.5 for x in cases),
            "cases": cases,
        }
        out["alphas"].append(row)
        print(
            f"alpha {a}: setting {meta['setting']}; {len(cases)} wrong programs on "
            f"{row['wrong_tasks']} tasks; by benchmark {row['by_benchmark']}; by rung "
            f"{row['by_rung']}; kinds {dict(kinds)}; inputs {dict(feats)}; no model right on "
            f"{row['unsolvable_tasks']} tasks; most samples behave like it in "
            f"{row['majority_like_accepted']}"
        )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
