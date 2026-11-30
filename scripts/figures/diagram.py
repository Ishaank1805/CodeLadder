"""System diagram of CodeLadder for the reports and the demo video.

    python scripts/figures/diagram.py [results]

Writes results/figures/fig_system.{pdf,png}: top, how a certified ladder answers one task
(rungs from the cheapest model up; at each rung draw candidates, run the visible tests and
probes, score, then accept, resample / repair, escalate or abstain); bottom, how the thresholds
are certified offline (replay every setting on labelled calibration tasks, Learn-then-Test,
choose the cheapest certified setting).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_results import AQUA, BLUE, INK, INK2, ORANGE  # noqa: E402

plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]  # DejaVu for glyphs Inter lacks
YELLOW = "#eda100"
PALE = {BLUE: "#e7f0fb", AQUA: "#e3f6ef", ORANGE: "#fdece4", YELLOW: "#fdf3dc", INK2: "#f1f0ee"}


def box(ax, x, y, w, h, text, color=INK2, bold=False, size=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                linewidth=1.1, edgecolor=color, facecolor=PALE.get(color, "white")))  # fmt: skip
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)  # fmt: skip


def arrow(ax, a, b, color=INK2, text=None, rad=0.0, tx=0.0, ty=0.012, ha="center", size=6.1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, linewidth=1.0,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))  # fmt: skip
    if text:
        ax.text((a[0] + b[0]) / 2 + tx, (a[1] + b[1]) / 2 + ty, text, ha=ha, va="bottom",
                fontsize=size, color=color)  # fmt: skip


def polyline_arrow(ax, pts, color=INK2):
    """Orthogonal connector: straight segments, arrowhead on the last one."""
    xs, ys = zip(*pts, strict=True)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.0, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color)


def main() -> int:
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results"
    )
    # Wide and short, to span a two-column page without taking much height.
    fig = plt.figure(figsize=(7.0, 2.95))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- online: answering one task
    ax.text(0.015, 0.955, "Answering a task with a certified ladder", fontsize=7.8,
            fontweight="bold", color=INK)  # fmt: skip
    h = 0.15
    task_x, rung_x, chk_x, sc_x, acc_x = 0.015, 0.18, 0.395, 0.62, 0.825
    rung_w, chk_w, sc_w, acc_w = 0.16, 0.17, 0.15, 0.15
    rung_c, sc_c = rung_x + rung_w / 2, sc_x + sc_w / 2
    rows = [(0.77, "rung 1: cheapest model", "λ₁"), (0.47, "rung k: next model up", "λₖ")]
    box(ax, task_x, 0.77 - h / 2, 0.11, h, "Task:\nprompt and\nvisible tests", INK2)
    arrow(ax, (task_x + 0.11, 0.77), (rung_x, 0.77))
    for y, model, lam in rows:
        box(
            ax,
            rung_x,
            y - h / 2,
            rung_w,
            h,
            f"{model}\ndraws a candidate\n(sample or repair)",
            BLUE,
        )
        box(
            ax,
            chk_x,
            y - h / 2,
            chk_w,
            h,
            "checks: visible tests,\nprobe inputs\n(sandboxed)",
            AQUA,
        )
        box(ax, sc_x, y - h / 2, sc_w, h, f"score = agreement\n× confidence,\ncompared with {lam}",
            YELLOW)  # fmt: skip
        arrow(ax, (rung_x + rung_w, y), (chk_x, y))
        arrow(ax, (chk_x + chk_w, y), (sc_x, y))
        box(ax, acc_x, y - 0.05, acc_w, 0.10, "score ≥ " + lam + ":\naccept the code", AQUA,
            bold=True, size=6.3)  # fmt: skip
        arrow(ax, (sc_x + sc_w, y), (acc_x, y), AQUA)
        # below the threshold with draws left: back to the same rung
        arrow(ax, (sc_c, y + h / 2), (rung_c, y + h / 2), ORANGE,
              "below " + lam + ", draws left: resample or repair", rad=0.07, ty=0.058, size=5.9)  # fmt: skip
    # budget spent at this rung: escalate to the next model
    ym = 0.665
    polyline_arrow(
        ax, [(sc_c, 0.77 - h / 2), (sc_c, ym), (rung_c, ym), (rung_c, 0.47 + h / 2 + 0.003)]
    )
    ax.text(sc_c + 0.01, ym, "draws spent: escalate", fontsize=5.9, color=INK2, va="center")
    # last rung spent: abstain
    box(ax, acc_x, 0.305, acc_w, 0.085, "last rung spent:\nabstain", ORANGE, bold=True, size=6.3)
    polyline_arrow(
        ax, [(sc_c + 0.03, 0.47 - h / 2), (sc_c + 0.03, 0.3475), (acc_x, 0.3475)], ORANGE
    )
    ax.text(0.015, 0.47, "Guarantee: with\nprobability at least\n1 − δ, at most α of\ntasks end with\naccepted but\nwrong code.",
            fontsize=6.1, color=BLUE, va="center", fontstyle="italic", linespacing=1.2)  # fmt: skip

    # ---- offline: certifying the thresholds
    ax.plot([0.015, 0.985], [0.275, 0.275], color="#d9d7d2", lw=0.8, ls="--")
    ax.text(0.015, 0.232, "Certifying the thresholds (offline, once per ladder and α)", fontsize=7.8,
            fontweight="bold", color=INK)  # fmt: skip
    steps = [
        ("Candidate pools\nfor calibration tasks,\nlabelled by hidden tests", INK2),
        ("Replay the ladder\nfor every setting λ:\nrisk and cost per task", BLUE),
        ("Learn-then-Test: keep\nsettings with risk ≤ α\nwith prob. ≥ 1 − δ", YELLOW),
        ("Choose the cheapest\ncertified setting\n(cost + κ × abstention)", AQUA),
    ]
    w, gap, x0 = 0.19, 0.0617, 0.015
    for i, (text, color) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(ax, x, 0.02, w, 0.16, text, color)
        if i:
            arrow(ax, (x - gap, 0.10), (x, 0.10))
    xl = x0 + 3 * (w + gap) + w / 2
    polyline_arrow(ax, [(xl, 0.18), (xl, 0.255), (sc_x + 0.02, 0.255), (sc_x + 0.02, 0.47 - h / 2 - 0.003)],
                   AQUA)  # fmt: skip
    ax.text(sc_x + 0.008, 0.34, "certified\nthresholds\nλ₁ ... λₖ", fontsize=5.9, color=AQUA,
            va="center", ha="right")  # fmt: skip
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_system.{ext}", dpi=200)
    print(f"wrote {out}/fig_system.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
