"""Sensitivity of CODA ZSL accuracy to the arbitration weight alpha (Xsub, seed 1).

Reads the `[a=...] ZSL Accuracy` lines that every gf_arb ZSL run logs for its alpha sweep and takes the
best of the 20 evaluations per alpha, as for the reported results.
Output: manuscript/fig_alpha_sensitivity.pdf (+ .png)

Usage: python plot_alpha_sweep.py
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(CMAP_DIR, 'runs')
OUT = os.path.join(CMAP_DIR, 'manuscript', 'fig_alpha_sensitivity')
ALPHA = 0.05
SPLITS = [('55/5', 'ntu60_xsub_seen55_unseen5'), ('48/12', 'ntu60_xsub_seen48_unseen12'),
          ('110/10', 'ntu120_xsub_seen110_unseen10'), ('96/24', 'ntu120_xsub_seen96_unseen24')]
FEATS = [('star', 'STAR'), ('synse', 'SynSE')]
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
MARKERS = ['o', 's', '^', 'D']
INK, MUTED, GRID = '#1a1a19', '#6b6a63', '#e4e3de'
LINE_RE = re.compile(r'\[a=([\d.]+)\] ZSL Accuracy: ([\d.]+)%')


def sweep(feat, task):
    best = {}
    with open(os.path.join(RUNS, feat, 'gf_arb', f'{task}_ZSL_seed1', 'run.log'), encoding='utf-8') as f:
        for a, acc in LINE_RE.findall(f.read()):
            best[float(a)] = max(best.get(float(a), 0.0), float(acc))
    return best


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axvline(ALPHA, color=MUTED, linestyle='--', linewidth=0.8)
    ax.set_xlabel(r'Arbitration weight $\alpha$', fontsize=9, color=INK)


def main():
    data = {f: {name: sweep(f, task) for name, task in SPLITS} for f, _ in FEATS}
    alphas = sorted(data['star']['55/5'])

    plt.rcParams['font.family'] = 'serif'
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'wspace': 0.32})

    # (a) four-split mean, both feature types
    ax = axes[0]
    for i, (f, label) in enumerate(FEATS):
        mean = [sum(data[f][s][a] for s, _ in SPLITS) / len(SPLITS) for a in alphas]
        ax.plot(alphas, mean, color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.6)
        ax.annotate(label, (alphas[-1], mean[-1]), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK)
    ax.set_ylabel('Mean ZSL accuracy (%)', fontsize=9, color=INK)
    ax.set_title('(a) Mean over the four Xsub splits', fontsize=9, color=INK)
    ax.set_xlim(-0.01, 0.35)
    style(ax)

    # (b) per-split change relative to alpha = 0, STAR
    ax = axes[1]
    for i, (s, _) in enumerate(SPLITS):
        d = [data['star'][s][a] - data['star'][s][0.0] for a in alphas]
        ax.plot(alphas, d, color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.6, label=s)
        ax.annotate(s, (alphas[-1], d[-1]), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylabel(r'$\Delta$ accuracy vs. $\alpha=0$ (pp)', fontsize=9, color=INK)
    ax.set_title('(b) Per split, STAR', fontsize=9, color=INK)
    ax.set_xlim(-0.01, 0.37)
    ax.legend(fontsize=7, frameon=False, loc='lower left', ncol=1, handlelength=1.6)
    style(ax)

    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}.{ext}', bbox_inches='tight', dpi=300)
    for f, label in FEATS:
        for s, _ in SPLITS:
            print(label, s, ' '.join(f'{a:g}:{data[f][s][a]:.2f}' for a in alphas))


if __name__ == '__main__':
    main()
