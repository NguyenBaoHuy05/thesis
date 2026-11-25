"""Run a matched PPC ablation and plot reversed-pair errors on PURLS."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
import numpy as np

import nesy_common as C
from nesy4_1_forbid import ForbidTrainer, order_only_pairs
from nesy4_seqkg import DST_PRIMS, DST_RULES
from utils.utils import init_seed, task_definition

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FLORA = Path(__file__).resolve().parent
OUTPUT = FLORA / "output" / "nesy" / "purls_ppc"
FIGURE = FLORA.parent / "manuscript" / "fig_purls_confusion.png"
VARIANTS = {"ore": 0.0, "ore_ppc": 1.0}


class PredictionTrainer(ForbidTrainer):
    def test_zsl(self, nb_iter):
        model = self.mapping_model
        predict = model.predict_zsl
        labels, predictions = [], []

        def record(skeleton, classes, semantics, label):
            result = predict(skeleton, classes, semantics, label)
            labels.append(label.cpu().numpy())
            predictions.append(result["predictions_idx"].cpu().numpy())
            return result

        previous_best = self.best_accuracy[0]
        model.predict_zsl = record
        try:
            super().test_zsl(nb_iter)
        finally:
            del model.predict_zsl
        if self.best_accuracy[0] > previous_best:
            unseen = np.asarray(self.unseen_classes)
            self.best_predictions = {
                "target": unseen[np.concatenate(labels)],
                "prediction": unseen[np.concatenate(predictions)],
                "iteration": nb_iter,
                "zsl": self.best_accuracy[0],
            }


def run_split(task, variant):
    run_dir = OUTPUT / task / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    flags = dict(
        kg_mode="compose", kg_beta=0.3, kg_prims=DST_PRIMS, kg_rules=DST_RULES,
        kg_compose_src="avg", kg_compose_at="post", kg_compose_half="both",
        eval_class_chunk=8, test_batch_size=256,
    )
    extra = dict(forbid_lam=VARIANTS[variant], forbid_order_only=1)
    args = C.build_args(task, 1, str(run_dir), flags, extra)
    init_seed(1)
    trainer = PredictionTrainer(args)
    trainer.train()
    temporary = run_dir / "predictions.tmp.npz"
    np.savez_compressed(temporary, **trainer.best_predictions)
    temporary.replace(run_dir / "predictions.npz")


def collect_pairs():
    pairs = {}
    for task, _, _ in C.SPLITS.values():
        num_classes, unseen, *_ = task_definition(task)
        eligible = [
            (a, b) for a, b in order_only_pairs(DST_RULES, num_classes)
            if a in unseen and b in unseen
        ]
        if eligible:
            pairs[task] = eligible
    return pairs


def collect_results(pairs, rerun):
    rules = json.loads(Path(DST_RULES).read_text(encoding="utf-8"))["rules"]
    names = {rule["id"] - 1: rule["class"] for rule in rules}
    rows = []
    for task, task_pairs in pairs.items():
        runs = {}
        for variant in VARIANTS:
            cache = OUTPUT / task / variant / "predictions.npz"
            if rerun or not cache.is_file():
                subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "--single", task, variant],
                    check=True,
                )
            with np.load(cache, allow_pickle=False) as data:
                runs[variant] = dict(data)
        if not np.array_equal(runs["ore"]["target"], runs["ore_ppc"]["target"]):
            raise ValueError(f"Ground-truth predictions do not align for {task}")
        seen = task.split("_")[-2].removeprefix("seen")
        unseen = task.split("_")[-1].removeprefix("unseen")
        protocol = f'{task.split("_")[0].replace("ntu", "NTU-")} {seen}/{unseen}'
        for a, b in task_pairs:
            for variant, data in runs.items():
                in_pair = np.isin(data["target"], [a, b])
                target, pred = data["target"][in_pair], data["prediction"][in_pair]
                if not (np.any(target == a) and np.any(target == b)):
                    raise ValueError(f"Missing class samples for {task}: {a}, {b}")
                correct = int(np.count_nonzero(pred == target))
                a_to_b = int(np.count_nonzero((target == a) & (pred == b)))
                b_to_a = int(np.count_nonzero((target == b) & (pred == a)))
                rows.append(dict(
                    split=protocol, action_a=names[a], action_b=names[b], variant=variant,
                    n=int(target.size), correct=correct, a_to_b=a_to_b, b_to_a=b_to_a,
                    other=int(target.size) - correct - a_to_b - b_to_a,
                    checkpoint=int(data["iteration"]), full_zsl=round(float(data["zsl"]), 4),
                ))
    return rows


def plot_results(rows):
    group_rows = rows[::2]
    correct = [100 * r["correct"] / r["n"] for r in rows]
    reversed_pair = [100 * (r["a_to_b"] + r["b_to_a"]) / r["n"] for r in rows]
    x_max = math.ceil((max(correct + reversed_pair) + 3) / 5) * 5
    fig, axes = plt.subplots(1, 2, figsize=(8, 1.8 + 0.61 * len(group_rows)), sharey=True,
                             layout="constrained")
    styles = (("#475970", "o", "KG + ORE"), ("#B64A1E", "D", "KG + ORE + PPC"))
    for ax, values, title in zip(axes, (correct, reversed_pair), ("Correct label", "Reversed counterpart")):
        for i in range(len(group_rows)):
            levels = (i - 0.14, i + 0.14)
            rates = values[2 * i:2 * i + 2]
            ax.plot(rates, levels, color="#AEB6C2", linewidth=1.1, zorder=2)
            for rate, level, (color, marker, label) in zip(rates, levels, styles):
                ax.scatter(rate, level, color=color, marker=marker, s=28,
                           label=label if i == 0 else None, zorder=3)
                ax.annotate(f"{rate:.1f}", (rate, level), xytext=(5, 0),
                            textcoords="offset points", va="center", color=color, fontsize=9)
        ax.set(xlim=(0, x_max), ylim=(len(group_rows) - 0.52, -0.62), title=title)
        ax.set_xticks(np.arange(0, x_max + 1, max(5, 5 * math.ceil(x_max / 30))))
        ax.grid(axis="x", color="#E0E4EA", linewidth=0.8, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)

    axes[0].set_yticks(range(len(group_rows)), [
        f'{r["split"]}  ($n$ = {r["n"]:,})\n{r["action_a"]} / {r["action_b"]}'
        for r in group_rows
    ], fontsize=9)
    handles, variants = axes[0].get_legend_handles_labels()
    fig.legend(handles, variants, loc="outside upper center", ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Share of samples in the pair (%)", fontsize=10)
    fig.savefig(FIGURE, dpi=280)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="replace saved ablation predictions")
    parser.add_argument("--list-pairs", action="store_true", help="list eligible pairs without training")
    parser.add_argument("--single", nargs=2, metavar=("TASK", "VARIANT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(FLORA)
    C.set_feat("hard")
    if args.single:
        run_split(*args.single)
        return

    pairs = collect_pairs()
    if args.list_pairs:
        for task, eligible in pairs.items():
            print(task, eligible)
        return
    rows = collect_results(pairs, args.rerun)
    with (OUTPUT / "pair_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows)
    print(f"[plot] saved {FIGURE}", flush=True)


if __name__ == "__main__":
    main()
