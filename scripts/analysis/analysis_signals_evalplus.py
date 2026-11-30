"""How well does each confidence score separate right from wrong code on HumanEval+/MBPP+?

    python scripts/analysis/analysis_signals_evalplus.py [--json results/analysis/signals_evalplus.json]

For each Qwen tier, every task's 20 cached samples are scored with the controller's own scores
(scoring.phi_scores: agreement, log-probability, self-confidence and their product), and the
AUROC of each score for "passes the hidden tests" is computed over the samples that pass the
visible tests. Also reported per tier: the share of those samples that are wrong, the share of
self-ratings at the maximum (100), the mean agreement of right and of wrong samples, and the share
of wrong samples that most samples of their task agree with (agreement of at least 0.5), and
for each score the share of wrong samples among those scoring at least 0.95 (what a strict
threshold would still accept).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from analysis_stdin_signals import auroc  # noqa: E402

from codeladder.scoring import checks_ok, phi_scores  # noqa: E402
from codeladder.types import TierPool  # noqa: E402

SCORES = ("agreement", "logprob", "selfconf", "agreement_selfconf")


def tier_stats(tier: str) -> dict:
    vals: dict[str, list[tuple[float, bool]]] = {s: [] for s in SCORES}
    n_vis = n_wrong = n_max = 0
    agree_right: list[float] = []
    agree_wrong: list[float] = []
    for bench in ("humaneval", "mbpp"):
        for f in sorted((ROOT / "data" / "pools" / bench / tier).glob("*.json")):
            pool = TierPool.from_dict(json.loads(f.read_text()))
            cands = pool.samples
            scores = {s: phi_scores(cands, s) for s in SCORES}
            for i, c in enumerate(cands):
                if not checks_ok(c):
                    continue
                n_vis += 1
                n_wrong += not c.hidden_pass
                n_max += (c.extra.get("self_conf") or 0.0) >= 1.0
                (agree_right if c.hidden_pass else agree_wrong).append(scores["agreement"][i])
                for s in SCORES:
                    vals[s].append((scores[s][i], bool(c.hidden_pass)))
    if not n_vis or not agree_wrong or not agree_right:
        return {}
    out = {
        "visible_passing": n_vis,
        "wrong_share": n_wrong / n_vis,
        "rating_at_max_share": n_max / n_vis,
        "mean_agreement_right": sum(agree_right) / len(agree_right),
        "mean_agreement_wrong": sum(agree_wrong) / len(agree_wrong),
        "wrong_with_majority_agreement": sum(a >= 0.5 for a in agree_wrong) / len(agree_wrong),
    }
    for s in SCORES:
        pos = [v for v, y in vals[s] if y]
        neg = [v for v, y in vals[s] if not y]
        out[f"auroc_{s}"] = auroc(pos, neg)
        top = [y for v, y in vals[s] if v >= 0.95]
        out[f"top_n_{s}"] = len(top)
        out[f"top_wrong_{s}"] = (len(top) - sum(top)) / len(top) if top else float("nan")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiers", nargs="+", default=["t1", "t2", "t3", "t4"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = {t: tier_stats(t) for t in args.tiers}
    for t in [t for t, r in res.items() if not r]:
        print(f"{t}: no visible-passing candidates (missing pools?); skipped")
        del res[t]
    for t, r in res.items():
        print(
            f"{t}: {r['visible_passing']} visible-passing, wrong {r['wrong_share']:.3f}, "
            f"rating at 100 {r['rating_at_max_share']:.3f}; agreement right "
            f"{r['mean_agreement_right']:.2f} wrong {r['mean_agreement_wrong']:.2f}, wrong with "
            f"majority {r['wrong_with_majority_agreement']:.3f}; AUROC "
            + " ".join(f"{s} {r[f'auroc_{s}']:.3f}" for s in SCORES)
            + "; wrong among score >= 0.95: "
            + " ".join(f"{s} {r[f'top_wrong_{s}']:.3f} (n={r[f'top_n_{s}']})" for s in SCORES)
        )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
