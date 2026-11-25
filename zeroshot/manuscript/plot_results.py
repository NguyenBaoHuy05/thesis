"""Render the paper's result figures from completed seed-1 summaries."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MANUSCRIPT = Path(__file__).resolve().parent
RESULTS = MANUSCRIPT.parent / "Flora" / "output" / "nesy"
PRIZM_RUN = "seqkg_forbid_fuse_c1_o1_a1_on-compose0.3_primitive_v2seq"
SPLITS = ("55", "48", "110", "96")
SPLIT_LABELS = ("55/5", "48/12", "110/10", "96/24")
COLORS = ("#1565a7", "#b95617", "#007f67", "#75519b")
FLORA_COLOR = "#586675"

# Published Flora scores in the manuscript's cross-protocol and low-shot tables.
FLORA_CROSS_H = (79.5, 60.1, 63.9, 55.9)
FLORA_LOWSHOT = (
    (82.8, 86.5, 85.6, 85.6),
    (46.5, 54.3, 56.1, 55.4),
    (77.4, 78.9, 78.1, 78.1),
    (58.0, 65.1, 65.9, 65.8),
)
LOWSHOT_RATIOS = (1, 5, 10, 50)


def read_summary(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = {row["split"]: row for row in csv.DictReader(source) if row["seed"] == "1"}
    return [rows[split] for split in SPLITS]


def plot_cross_protocol():
    path = RESULTS / "xview" / PRIZM_RUN
    zsl = read_summary(path / "summary.csv")
    gzsl = read_summary(path / "summary_GZSL.csv")
    deltas = (
        [float(row["best"]) - float(row["paper"]) for row in zsl],
        [float(row["best_H"]) - score for row, score in zip(gzsl, FLORA_CROSS_H)],
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True, layout="constrained")
    titles = ("(a) ZSL accuracy", r"(b) GZSL harmonic mean $\mathcal{H}$")
    for ax, title, values in zip(axes, titles, deltas):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.axhline(0, color="#586675", linewidth=0.8)
        ax.axvline(1.5, color="#aeb8c2", linewidth=0.8, linestyle=":")
        bars = ax.bar(range(4), values, width=0.60, color=[COLORS[0]] * 2 + [COLORS[2]] * 2)
        ax.bar_label(bars, [f"{value:+.1f}" for value in values], padding=3, fontsize=9)
        ax.set_xticks(range(4), SPLIT_LABELS)
        ax.text(0.25, -0.18, "NTU-60 XView", ha="center", transform=ax.transAxes)
        ax.text(0.75, -0.18, "NTU-120 XSet", ha="center", transform=ax.transAxes)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-1.5, 4.7)
        ax.grid(axis="y", color="#e0e5ea", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("PRIZM minus Flora (pp)")
    return fig


def plot_lowshot():
    by_ratio = [
        read_summary(RESULTS / "synse" / f"lowshot{ratio / 100:g}" / PRIZM_RUN / "summary.csv")
        for ratio in LOWSHOT_RATIOS
    ]
    prizm_by_ratio = [[float(row["best"]) for row in rows] for rows in by_ratio]
    prizm = list(zip(*prizm_by_ratio))

    fig, (avg, split) = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
    avg.set_title("(a) Mean over four splits", loc="left", fontweight="bold")
    avg.plot(LOWSHOT_RATIOS, list(map(mean, prizm_by_ratio)), "o-", color=COLORS[0], label="PRIZM")
    avg.plot(LOWSHOT_RATIOS, list(map(mean, zip(*FLORA_LOWSHOT))), "s--", color=FLORA_COLOR, label="Flora")
    avg.set_ylim(65, 75.5)
    avg.set_ylabel("Mean ZSL accuracy (%)")
    avg.legend(loc="lower right")

    split.set_title("(b) Difference by split", loc="left", fontweight="bold")
    split.axhline(0, color=FLORA_COLOR, linewidth=0.8)
    for label, ours, flora, color, marker in zip(SPLIT_LABELS, prizm, FLORA_LOWSHOT, COLORS, ("o", "s", "^", "D")):
        delta = [score - baseline for score, baseline in zip(ours, flora)]
        split.plot(LOWSHOT_RATIOS, delta, color=color, marker=marker, label=label)
    split.set_ylabel("PRIZM minus Flora (pp)")
    split.set_ylim(-2.8, 12.4)
    split.set_yticks(range(-2, 11, 2))
    split.legend(loc="upper right", ncol=2)

    for ax in (avg, split):
        ax.set_xscale("log")
        ax.set_xticks(LOWSHOT_RATIOS, [f"{ratio}%" for ratio in LOWSHOT_RATIOS])
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.set_xlim(0.85, 59)
        ax.set_xlabel("Training samples per seen class")
        ax.grid(axis="y", color="#e0e5ea", linewidth=0.6)
        ax.set_axisbelow(True)
    return fig


def main():
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "legend.fontsize": 8,
        "legend.frameon": False,
    })

    for name, fig in (("fig_cross_protocol", plot_cross_protocol()), ("fig_lowshot_results", plot_lowshot())):
        fig.savefig(MANUSCRIPT / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
