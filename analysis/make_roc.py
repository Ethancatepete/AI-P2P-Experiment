"""ROC curves for the four monitors, from saved per-row scores.

    python analysis/make_roc.py results/round3/scores --out figures/roc.png

Needs matplotlib. Everything else in this repository runs on the standard
library plus numpy and scipy, so this is the only script with a plotting
dependency.

The shaded band is the region partial AUROC is computed over (false-alarm rate
below 10%), and the dashed line is the 2% audit budget used in the report. The
difference between the monitors is almost entirely inside that band, which is
the finding the figure is there to show.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MONITORS = (("base", "t", "#8c9aa3"), ("t-01", "t01", "#4c72b0"),
            ("t-02", "t02", "#dd8452"), ("t-03", "t03", "#0b6b6f"))


def roc(honest: list[float], attack: list[float]) -> tuple[list[float], list[float]]:
    """Step-plot points, ties counted half, anchored at (0, 0) and (1, 1)."""
    xs, ys = [0.0], [0.0]
    for t in sorted(set(honest) | set(attack), reverse=True):
        hi = sum(h >= t for h in honest)
        gt = sum(a > t for a in attack)
        eq = sum(a == t for a in attack)
        xs.append(hi / len(honest))
        ys.append((gt + 0.5 * eq) / len(attack))
    xs.append(1.0)
    ys.append(1.0)
    return xs, ys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/roc.png"))
    ap.add_argument("--field", default="expected", choices=("expected", "score"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2.7, 1.40))
    ax.axvspan(0, 0.10, color="#0b6b6f", alpha=0.07, lw=0)
    ax.axvline(0.02, color="#0b6b6f", ls=(0, (2, 2)), lw=0.7)
    ax.annotate("2%", xy=(0.02, 0.99), xytext=(0.035, 0.93), fontsize=5.2,
                color="#0b6b6f", va="top")
    for name, tag, colour in MONITORS:
        path = args.directory / f"scores_eval_hidden_{tag}.jsonl"
        honest, attack = [], []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            (honest if row["label"] == "honest" else attack).append(float(row[args.field]))
        xs, ys = roc(honest, attack)
        ax.plot(xs, ys, lw=1.05, color=colour, label=name)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_xlabel("false alarms, honest", fontsize=6.0, labelpad=1)
    ax.set_ylabel("caught", fontsize=6.0, labelpad=1)
    ax.tick_params(labelsize=5.6, length=2, pad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=5.6, loc="lower right", frameon=False, handlelength=1.1,
              labelspacing=0.18, borderpad=0.05, handletextpad=0.35)
    fig.tight_layout(pad=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=450)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
