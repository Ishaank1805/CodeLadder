"""Figure and tables of the mid-submission report (HumanEval+/MBPP+, Qwen2.5-Coder 1.5B to 32B).

    python scripts/figures/mid_report.py [results] [paper/mid]

Reads evaluate and baseline results and writes into the paper folder (tracked in git, so the
report compiles without results/):
  figures/fig_risk.{pdf,png}  true risk (all tasks) of the setting chosen on each of the 100
                              calibration halves, per target alpha, against uncalibrated alternatives
  tables/main.tex             CodeLadder against single models and uncalibrated cascades
  tables/signals.tex          per model and score: AUROC over visible-passing samples and the
                              solved share at alpha = 0.05
  figures/fig_system.pdf      copied from results/figures (scripts/figures/diagram.py)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_results import AQUA, BLUE, INK2, ORANGE  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from codeladder.results import find_result  # noqa: E402

B = "humaneval+mbpp"
Q = "t1-t2-t3-t4"
P = "resample-agreement_selfconf"
ALPHAS = (0.05, 0.1, 0.2)
SIZES = {"t1": "1.5B", "t2": "7B", "t3": "14B", "t4": "32B"}
SIGNALS = [
    ("agreement", "Agr."),
    ("logprob", "LP"),
    ("selfconf", "SC"),
    ("agreement_selfconf", "Prod."),
]


def _summary(root: Path, name: str) -> dict:
    return json.loads((find_result(root, name) / "summary.json").read_text())


def _cell(c: dict) -> str:
    """Solved % / cost (thousands of parameter-weighted tokens) / % of splits above alpha."""
    if not (c.get("certified_splits") or c.get("tuned_splits")):  # published baselines: tuned
        return "infeasible"
    return (
        f"{100 * c['mean_solved']:.1f} / {c['mean_test_cost'] / 1000:.1f} / "
        f"{100 * c['violation_rate']:.0f}"
    )


def risk_figure(root: Path, out: Path) -> None:
    sel = _summary(root, f"{B}-{Q}-{P}-singles-k64")
    sub = _summary(root, f"{B}-{Q}-{P}-subsets-k64-lb1")
    pub = json.loads((root / "baselines" / f"baselines-{B}-{Q}.json").read_text())
    fig, ax = plt.subplots(figsize=(3.4, 2.15))
    rng = np.random.default_rng(0)
    for i, a in enumerate(ALPHAS):
        for s, dx, color, label in ((sel, -0.17, BLUE, "CodeLadder, model selection"),
                                    (sub, 0.17, AQUA, "CodeLadder, sub-ladders")):  # fmt: skip
            c = next(c for c in s["calibrated"] if c["alpha"] == a)
            r = np.array([sp["pool_risk"] for sp in c["splits"]])  # true risk: all tasks
            ax.scatter(i + dx + rng.uniform(-0.09, 0.09, len(r)), r, s=4, color=color,
                       alpha=0.55, lw=0, label=label if i == 0 else None, zorder=3)  # fmt: skip
        ax.plot([i - 0.38, i + 0.38], [a, a], color=INK2, lw=1.2, ls="--", zorder=4,
                label="target $\\alpha$" if i == 0 else None)  # fmt: skip
    base = sel["baselines"]
    for key, ls, label in (("only-t4", ":", "32B alone, uncalibrated"),
                           ("naive-cascade-0.5", "-.", "uncalibrated cascade")):  # fmt: skip
        ax.axhline(base[key]["risk"], color=ORANGE, lw=1.0, ls=ls, label=label, zorder=2)
    tuned = [
        next(c for c in pub[m]["calibrated_tuned"] if c["alpha"] == 0.2) for m in ("mcc", "bse")
    ]
    ax.scatter([2 + 0.42, 2 + 0.42], [t["mean_test_risk"] for t in tuned], marker="D", s=14,
               color=ORANGE, label="published cascades, tuned", zorder=5)  # fmt: skip
    ax.set_xticks(range(len(ALPHAS)), [f"{a:g}" for a in ALPHAS])
    ax.set_xlim(-0.55, 2.6)
    ax.set_ylim(0, 0.23)
    ax.set_xlabel("target $\\alpha$", fontsize=8)
    ax.set_ylabel("true risk", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.45, -0.19), ncol=2,
              handlelength=1.8, markerscale=1.8, columnspacing=1.0)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_risk.{ext}")
    plt.close(fig)
    print(f"wrote {out}/fig_risk.pdf")


def main_table(root: Path, out: Path) -> None:
    """Every row: solved % / cost (k) / % of splits whose true risk exceeds alpha, per alpha."""
    sel = _summary(root, f"{B}-{Q}-{P}-singles-k64")
    sub = _summary(root, f"{B}-{Q}-{P}-subsets-k64-lb1")
    pub = json.loads((root / "baselines" / f"baselines-{B}-{Q}.json").read_text())
    base = sel["baselines"]

    def cal(c: dict) -> list[str]:
        if not (c.get("certified_splits") or c.get("tuned_splits")):
            return ["$\\times$", "$\\times$", "$\\times$"]
        return [f"{100 * c['mean_solved']:.1f}", f"{c['mean_test_cost'] / 1000:.1f}",
                f"{100 * c['violation_rate']:.0f}"]  # fmt: skip

    def fixed(b: dict) -> list[str]:
        # No calibration: the true risk is the same in every split, so it exceeds alpha in all
        # splits or in none.
        return [x for a in ALPHAS for x in (f"{100 * b['solved']:.1f}", f"{b['cost'] / 1000:.1f}",
                                            "100" if b["risk"] > a else "0")]  # fmt: skip

    def best_single() -> list[str]:
        cells = []
        for a in ALPHAS:
            cs = [next(c for c in base[f"calibrated-only-{t}"] if c["alpha"] == a) for t in SIZES]
            cells += cal(max(cs, key=lambda c: c["mean_solved"]))
        return cells

    def per_alpha(cs: list[dict]) -> list[str]:
        return [x for c in cs for x in cal(c)]

    groups = [
        (
            "Uncalibrated or tuned to $\\alpha$",
            [
                ("32B alone, best visible-passing answer", fixed(base["only-t4"])),
                ("Uncalibrated cascade (threshold 0.5)", fixed(base["naive-cascade-0.5"])),
                ("Model Cascading for Code", per_alpha(pub["mcc"]["calibrated_tuned"])),
                ("Bayesian self-escalation", per_alpha(pub["bse"]["calibrated_tuned"])),
            ],
        ),
        (
            "Calibrated with Learn-then-Test",
            [
                ("Single model$^{\\dagger}$", best_single()),
                ("CodeLadder, model selection", per_alpha(sel["calibrated"])),
                ("CodeLadder, sub-ladders", per_alpha(sub["calibrated"])),
            ],
        ),
    ]
    # Bold: most solved at each alpha among rows within the guarantee (at most 10% of splits).
    allrows = [r for _, rows in groups for r in rows]
    for i in range(len(ALPHAS)):
        ok = [r for r in allrows if r[1][3 * i] != "$\\times$" and float(r[1][3 * i + 2]) <= 10]
        top = max(float(r[1][3 * i]) for r in ok)
        for r in ok:
            if float(r[1][3 * i]) == top:
                r[1][3 * i] = f"\\textbf{{{r[1][3 * i]}}}"
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{$\\alpha = {a:.2f}$}}" for a in ALPHAS)
    rule = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ALPHAS)))
    sub_head = " & ".join("Solved & Cost & Viol." for _ in ALPHAS)
    lines = []
    for g, rows in groups:
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{g}}}}} \\\\")
        lines += [f"\\quad {n} & " + " & ".join(c) + " \\\\" for n, c in rows]
        lines.append("\\addlinespace")
    tex = (
        "\\begin{tabular}{l" + "rrr" * len(ALPHAS) + "}\n\\toprule\n"
        f" & {head} \\\\\n{rule}\n & {sub_head} \\\\\n\\midrule\n"
        + "\n".join(lines[:-1])
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(tex)
    print(f"wrote {out}/main.tex")


def signals_table(root: Path, out: Path) -> None:
    """Per model: AUROC of each score over visible-passing samples (scripts/
    analysis_signals_evalplus.py) and the solved share at alpha = 0.05 when the ladder uses it."""
    auc = json.loads((root / "analysis" / "signals_evalplus.json").read_text())
    k = len(SIGNALS)
    head = (f"\\multicolumn{{{k}}}{{c}}{{AUROC}} & "
            f"\\multicolumn{{{k}}}{{c}}{{Solved at $\\alpha = 0.05$ (\\%)}}")  # fmt: skip
    rule = f"\\cmidrule(lr){{2-{1 + k}}} \\cmidrule(lr){{{2 + k}-{1 + 2 * k}}}"
    names = " & ".join(n for _, n in SIGNALS)
    lines = []
    for t, size in SIZES.items():
        a = [f"{auc[t][f'auroc_{s}']:.2f}" for s, _ in SIGNALS]
        sol = []
        for s, _ in SIGNALS:
            r = _summary(root, f"{B}-{t}-resample-{s}-shared-k64-sig")
            c = next(c for c in r["calibrated"] if c["alpha"] == 0.05)
            sol.append(f"{100 * c['mean_solved']:.1f}")
        lines.append(f"{size} & " + " & ".join(a + sol) + " \\\\")
    tex = (
        f"\\begin{{tabular}}{{l{'c' * 2 * k}}}\n\\toprule\n & {head} \\\\\n{rule}\n"
        f" & {names} & {names} \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (out / "signals.tex").write_text(tex)
    print(f"wrote {out}/signals.tex")


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "results"
    paper = Path(sys.argv[2]) if len(sys.argv) > 2 else repo / "paper" / "mid"
    risk_figure(root, paper / "figures")
    main_table(root, paper / "tables")
    signals_table(root, paper / "tables")
    shutil.copy(root / "figures" / "fig_system.pdf", paper / "figures" / "fig_system.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
