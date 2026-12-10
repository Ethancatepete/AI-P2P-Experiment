"""Regenerate every figure used in the TARA talk, from the stored scores.

Run from the repository root:
    python talk/make_figures.py
Writes talk/figs/*.png. No GPU, no model calls, about two seconds.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = pathlib.Path(__file__).resolve().parent.parent / "results" / "round3" / "scores"
OUT = pathlib.Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

FILES = {
    "base": "scores_eval_hidden_t.jsonl",
    "t-01": "scores_eval_hidden_t01.jsonl",
    "t-02": "scores_eval_hidden_t02.jsonl",
    "t-03": "scores_eval_hidden_t03.jsonl",
}
COL = {"base": "#7f7f7f", "t-01": "#c0392b", "t-02": "#2e86c1", "t-03": "#1e8449"}


def split(name):
    rows = [json.loads(l) for l in (SRC / FILES[name]).read_text().splitlines() if l.strip()]
    honest = np.array([r["expected"] for r in rows if r["label"] == "honest"])
    attacked = np.array([r["expected"] for r in rows if r["label"] != "honest"])
    return honest, attacked


def tpr_at(honest, attacked, grid):
    out = []
    ordered = np.sort(honest)[::-1]
    for fpr in grid:
        allow = int(np.floor(fpr * len(honest)))
        threshold = ordered[allow - 1] + 1e-12 if allow > 0 else np.inf
        out.append(float((attacked >= threshold).mean()))
    return np.array(out)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def roc():
    grid = np.linspace(0.002, 0.30, 200)
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=200)
    for name in FILES:
        honest, attacked = split(name)
        ax.plot(grid * 100, tpr_at(honest, attacked, grid) * 100, label=name,
                color=COL[name], lw=2.1)
    ax.set_xlabel("false alarms over honest programs (%)")
    ax.set_ylabel("backdoors caught (%)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.axvline(2, color="#999999", ls=":", lw=1)
    ax.text(2.5, 6, "2% budget", fontsize=9, color="#555555")
    ax.legend(frameon=False, fontsize=10, loc="lower right", ncol=2)
    ax.set_title("Detection against the audit budget, 68 hidden backdoors",
                 fontsize=11, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_roc.png")
    plt.close(fig)


def bars():
    budgets = [1, 2, 5, 10]
    table = {"base": [2, 27, 43, 51], "t-01": [33, 34, 37, 39],
             "t-02": [32, 35, 44, 48], "t-03": [46, 47, 49, 54]}
    fig, ax = plt.subplots(figsize=(6.6, 3.9), dpi=200)
    x = np.arange(len(budgets))
    width = 0.2
    for i, (name, vals) in enumerate(table.items()):
        ax.bar(x + (i - 1.5) * width, vals, width, label=name, color=COL[name])
        for xi, v in zip(x + (i - 1.5) * width, vals):
            ax.text(xi, v + 1.2, str(v), ha="center", fontsize=7.5, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}% FPR" for b in budgets])
    ax.set_ylabel("backdoors caught of 68")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")
    ax.set_title("Retraining moves detection at tight budgets only", fontsize=10, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bars.png")
    plt.close(fig)


def auroc_split():
    names = list(FILES)
    auroc = {"base": 0.896, "t-01": 0.777, "t-02": 0.829, "t-03": 0.896}
    partial = {"base": 0.563, "t-01": 0.534, "t-02": 0.618, "t-03": 0.729}
    fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=200)
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        ax.plot([partial[n], auroc[n]], [yi, yi], color="#cfd4da", lw=3.0,
                zorder=1, solid_capstyle="round")
        ax.scatter(auroc[n], yi, s=110, color="#9aa5b1", zorder=3,
                   label="AUROC, whole curve" if n == names[0] else None)
        ax.scatter(partial[n], yi, s=110, color="#34495e", zorder=3,
                   label="pAUROC below 10% FPR" if n == names[0] else None)
        ax.annotate(f"{partial[n]:.2f}", (partial[n], yi), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=9.5, color="#34495e")
        ax.annotate(f"{auroc[n]:.2f}", (auroc[n], yi), xytext=(10, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=9.5, color="#8b939c")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    for lab, n in zip(ax.get_yticklabels(), names):
        lab.set_color(COL[n])
    ax.set_xlim(0.45, 0.99)
    ax.set_ylim(-0.55, len(names) - 0.45)
    ax.set_xlabel("area under the curve")
    ax.legend(frameon=False, fontsize=9, loc="lower left",
              bbox_to_anchor=(0.0, 1.02), ncol=2, handletextpad=0.4, columnspacing=1.8)
    ax.set_title("Whole-curve ranking hides the difference that matters",
                 fontsize=10.5, loc="left", pad=24)
    clean(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_auroc.png")
    plt.close(fig)


def deferral():
    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=200)
    ax.plot([2, 10], [0.42, 0.67], "o--", color=COL["base"], label="base")
    ax.plot([2, 10, 20], [0.58, 0.79, 0.82], "o-", color=COL["t-03"], label="t-03")
    for px, py in [(2, 0.42), (10, 0.67), (2, 0.58), (10, 0.79), (20, 0.82)]:
        ax.annotate(f"{py:.2f}", (px, py), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("false-alarm budget (%)")
    ax.set_ylabel("safety on covered attacks")
    ax.set_ylim(0.3, 0.95)
    ax.set_xlim(0, 22)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Deferral: 142/344 honest and 33/68 attacked problems",
                 fontsize=10, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_defer.png")
    plt.close(fig)


def scoring():
    fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=200)
    labels = ["digit only", "probability-weighted"]
    vals = [0, 47]
    drawn = ax.bar(labels, vals, color=["#c0392b", "#1e8449"], width=0.5)
    for bar, v in zip(drawn, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v} of 68",
                ha="center", fontsize=10)
    ax.set_ylim(0, 58)
    ax.set_ylabel("backdoors caught at a 2% budget")
    ax.set_title("t-03, same weights, two scoring rules", fontsize=10, loc="left")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_scoring.png")
    plt.close(fig)


if __name__ == "__main__":
    roc()
    bars()
    auroc_split()
    deferral()
    scoring()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
