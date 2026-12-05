"""Sweep the Top-K cap on saved STAR ZSL predictions, without training.

Each split uses its saved best checkpoint at K_max=5, alpha=0.05 for every
cap. This is a fixed-checkpoint analysis, not a best-checkpoint-per-cap sweep.
Writes manuscript/fig_topk_sensitivity.pdf, .png and topk_sensitivity.csv.

Usage: python plot_topk_sweep.py [--dump-root PATH] [--out-dir PATH]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
SPLITS = [('55/5', 'ntu60_xsub_seen55_unseen5'),
          ('48/12', 'ntu60_xsub_seen48_unseen12'),
          ('110/10', 'ntu120_xsub_seen110_unseen10'),
          ('96/24', 'ntu120_xsub_seen96_unseen24')]
CAPS = np.arange(1, 11)
ALPHA = 0.05
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
MARKERS = ['o', 's', '^', 'D']
INK, MUTED, GRID = '#1a1a19', '#6b6a63', '#e4e3de'


def effective_k(cap, n_classes):
    return min(int(cap), max(2, n_classes // 2), n_classes)


def arbitrate(mse, z, diff_mat, cap, alpha=ALPHA):
    """NumPy evaluation of model_cr.differential_topk_arbitrate."""
    if alpha <= 0 or cap <= 1:
        return mse.argmin(axis=1)
    k = effective_k(cap, mse.shape[1])
    idx = np.argsort(mse, axis=1, kind='stable')[:, :k]
    top = np.take_along_axis(mse, idx, axis=1)
    e1 = np.maximum(top[:, :1], 1e-6)
    gap = (top - e1) / e1
    evidence = (diff_mat[idx, idx[:, :1]] * z[:, None, :]).sum(axis=-1)
    utility = -gap + alpha * evidence
    return idx[np.arange(len(mse)), utility.argmax(axis=1)]


def collect(dump_root):
    rows, accuracies = [], []
    for split, task in SPLITS:
        path = dump_root / f'{task}_ZSL_seed1' / 'dump_zsl_best.npz'
        with np.load(path, allow_pickle=False) as d:
            mse, z, diff, labels = (d[k] for k in ('mse_fm', 'z_sim', 'diff_mat', 'labels'))
            if not np.isclose(float(d['alpha']), ALPHA) or int(d['topk']) != 5:
                raise ValueError(f'{path}: expected checkpoint selected at alpha=0.05, cap=5')
            if not all(np.isfinite(a).all() for a in (mse, z, diff)):
                raise ValueError(f'{path}: non-finite scores')
            values = []
            baseline = 100.0 * (mse.argmin(axis=1) == labels).mean()
            for cap in CAPS:
                predictions = arbitrate(mse, z, diff, cap)
                accuracy = 100.0 * (predictions == labels).mean()
                if cap == 5 and not np.isclose(accuracy, float(d['acc']), atol=1e-4, rtol=0):
                    raise ValueError(f'{path}: replay {accuracy} differs from saved {d["acc"]}')
                values.append(accuracy)
                rows.append(dict(feature='STAR', seed=1, split=split,
                                 iteration=int(d['iteration']), samples=len(labels),
                                 cap=int(cap), effective_k=effective_k(cap, mse.shape[1]),
                                 alpha=ALPHA, accuracy=accuracy, delta_vs_k1=accuracy - baseline))
            accuracies.append(values)
    return rows, np.asarray(accuracies)


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axvline(5, color=MUTED, linestyle='--', linewidth=0.8)
    ax.set_xticks(CAPS)
    ax.set_xlabel(r'Top-$K$ cap $K_{\max}$', fontsize=9, color=INK)
    ax.set_xlim(0.7, 10.3)


def plot(accuracies, out_dir):
    plt.rcParams['font.family'] = 'serif'
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'wspace': 0.32})
    mean = accuracies.mean(axis=0)
    axes[0].plot(CAPS, mean, color=COLORS[0], marker='o', markersize=4, linewidth=1.6)
    axes[0].set_ylabel('Mean ZSL accuracy (%)', fontsize=9, color=INK)
    axes[0].set_title('(a) Mean over the four Xsub splits', fontsize=9, color=INK)
    axes[0].annotate(f'{mean[4]:.2f}%', (5, mean[4]), xytext=(8, 10),
                     textcoords='offset points', fontsize=8, color=INK)
    axes[0].margins(y=0.25)
    for i, (split, _) in enumerate(SPLITS):
        delta = accuracies[i] - accuracies[i, 0]
        axes[1].plot(CAPS, delta, color=COLORS[i], marker=MARKERS[i],
                     markersize=4, linewidth=1.6, label=split)
    axes[1].axhline(0, color=MUTED, linewidth=0.8)
    axes[1].set_ylabel(r'$\Delta$ accuracy vs. $K_{\max}=1$ (pp)', fontsize=9, color=INK)
    axes[1].set_title(r'(b) Per split, STAR, $\alpha=0.05$', fontsize=9, color=INK)
    axes[1].legend(fontsize=7, frameon=False, loc='upper right', ncol=2)
    axes[1].margins(y=0.22)
    for ax in axes:
        style(ax)
    for ext in ('pdf', 'png'):
        fig.savefig(out_dir / f'fig_topk_sensitivity.{ext}', bbox_inches='tight', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dump-root', type=Path, default=ROOT / 'runs_dump/star/gf_arb')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'manuscript')
    args = parser.parse_args()
    rows, accuracies = collect(args.dump_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / 'topk_sensitivity.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(accuracies, args.out_dir)
    print('Cap:', ' '.join(str(k) for k in CAPS))
    for (split, _), values in zip(SPLITS, accuracies):
        print(split, ' '.join(f'{v:.4f}' for v in values))
    print('Mean', ' '.join(f'{v:.4f}' for v in accuracies.mean(axis=0)))
    print(f'Written to {args.out_dir}')


if __name__ == '__main__':
    main()
