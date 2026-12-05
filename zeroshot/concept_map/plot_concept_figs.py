"""Analysis figures of CODA on the NTU Xsub splits (STAR features, seed 1).

Needs the per-sample dumps written with CODA_DUMP=1 (trainer_cr.py) into runs_dump/star/gf_arb/<task>_ZSL_seed1/:
  dump_concepts.npz  - concept head outputs on the unseen test set after Stage 0
  dump_zsl_best.npz  - DiT velocity errors and concept activations at the best-ZSL checkpoint
and the [GF-EVAL] lines of runs/<feat>/gf_arb/<task>_ZSL_seed1/run.log.

Figures (manuscript/, .pdf + .png):
  fig_concept_auc     - macro AUC / AP of the concept head on unseen samples
  fig_concept_heatmap - mean calibrated activation per unseen class (48/12) vs. annotated concepts
  fig_arb_cases       - concept contributions behind the most frequent corrected confusions
  fig_arb_flips       - corrected / broken predictions as a function of the DiT margin

Usage: python plot_concept_figs.py
"""
import json
import os
import re
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(CMAP_DIR, 'runs')
DUMP = os.path.join(CMAP_DIR, 'runs_dump', 'star', 'gf_arb')
OUT = os.path.join(CMAP_DIR, 'manuscript')
ANN = os.path.join(CMAP_DIR, 'concepts', 'ntu120_concept_annotations.json')
SPLITS = [('55/5', 'ntu60_xsub_seen55_unseen5'), ('48/12', 'ntu60_xsub_seen48_unseen12'),
          ('110/10', 'ntu120_xsub_seen110_unseen10'), ('96/24', 'ntu120_xsub_seen96_unseen24')]
FEATS = [('star', 'STAR'), ('synse', 'SynSE')]
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, MUTED, GRID, NEUTRAL = '#1a1a19', '#6b6a63', '#e4e3de', '#f0efec'
AXIS_NAMES = {'topo': 'topology', 'zone': 'zone', 'dyn': 'dynamics', 'inter': 'interaction',
              'temp': 'temporal', 'intent': 'intent'}
EVAL_RE = re.compile(r'\[GF-EVAL\] Unseen Concept Head AUC=([\d.]+) \(AP=([\d.]+).*?Concept-only ZSL=([\d.]+)%')

CLASS_NAMES = {d['class_id'] - 1: d['class_name'] for d in json.load(open(ANN, encoding='utf-8'))}


def short(name, n=22):
    return name if len(name) <= n else name[:n - 1] + '…'


def concept_label(cid):
    return cid.split('.', 1)[1].replace('_', ' ')


def style(ax, grid_axis='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)


def load(task, name):
    return np.load(os.path.join(DUMP, f'{task}_ZSL_seed1', f'{name}.npz'), allow_pickle=True)


def arbitrate(mse, z, D, topk, alpha):
    """numpy copy of ConceptArbitratedMappingNet.differential_topk_arbitrate; also returns the details."""
    B, C = mse.shape
    K = min(int(topk), max(2, C // 2), C)
    idx = np.argsort(mse, axis=1, kind='stable')[:, :K]
    top = np.take_along_axis(mse, idx, axis=1)
    e1 = np.maximum(top[:, :1], 1e-6)
    gap = (top - e1) / e1
    d = D[idx, idx[:, :1]]                       # (B, K, P) = D[c_k, c_1, :]
    ds = (d * z[:, None, :]).sum(-1)
    util = -gap + alpha * ds
    pick = idx[np.arange(B), util.argmax(1)]
    return pick, idx, gap, ds


# ---------------------------------------------------------------- figure 2: concept AUC / AP

def fig_concept_auc():
    res = {}
    for f, _ in FEATS:
        for s, task in SPLITS:
            text = open(os.path.join(RUNS, f, 'gf_arb', f'{task}_ZSL_seed1', 'run.log'), encoding='utf-8').read()
            auc, ap, conly = (float(x) for x in EVAL_RE.search(text).groups())
            res[f, s] = (auc, ap, conly)
    chance = {}
    for s, task in SPLITS:   # AP of a random scorer = macro mean prevalence over the evaluated concepts
        d = load(task, 'dump_concepts')
        y = d['class_concepts'][d['labels']]
        prev = y.mean(0)
        chance[s] = float(prev[(prev > 0) & (prev < 1)].mean())

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={'wspace': 0.28})
    x = np.arange(len(SPLITS))
    w = 0.36
    for j, (metric, title) in enumerate([(0, '(a) Macro AUC'), (1, '(b) Macro AP')]):
        ax = axes[j]
        for i, (f, label) in enumerate(FEATS):
            vals = [res[f, s][metric] for s, _ in SPLITS]
            ax.bar(x + (i - 0.5) * w, vals, w - 0.03, color=[BLUE, ORANGE][i], label=label)
        ref = [0.5] * len(SPLITS) if metric == 0 else [chance[s] for s, _ in SPLITS]
        for k, r in enumerate(ref):
            ax.plot([k - 0.42, k + 0.42], [r, r], color=INK, linestyle=':', linewidth=1.0,
                    label='random scorer' if k == 0 else None)
        ax.set_xticks(x, [s for s, _ in SPLITS])
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel('Score on unseen samples', fontsize=9, color=INK)
    axes[1].legend(fontsize=7, frameon=False, loc='upper right', ncol=3, bbox_to_anchor=(1.0, 1.0))
    plt.close(fig)   # numbers go to tab:concept-auc; the figure is no longer used
    return res, chance


# ---------------------------------------------------------------- figure 8: concept heatmap

def fig_concept_heatmap(split='48/12'):
    task = dict(SPLITS)[split]
    d = load(task, 'dump_concepts')
    z, lab, W = d['z_sim'], d['labels'], d['class_concepts']
    ids = [str(c) for c in d['concept_ids']]
    seen_mask = d['seen_mask']
    classes = [int(c) for c in d['unseen_classes']]
    used = np.nonzero(W[classes].sum(0) > 0)[0]
    axis_of = [ids[p].split('.')[0] for p in used]
    order = sorted(range(len(used)), key=lambda i: (list(AXIS_NAMES).index(axis_of[i]), ids[used[i]]))
    used = used[order]
    M = np.stack([z[lab == c][:, used].mean(0) for c in classes])
    G = W[classes][:, used] > 0

    lim = float(np.abs(M).max())
    cmap = LinearSegmentedColormap.from_list('div', [BLUE, NEUTRAL, ORANGE])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    rr, cc = np.nonzero(G)
    ax.scatter(cc, rr, s=7, facecolors='none', edgecolors=INK, linewidths=0.7, label='annotated concept')
    ax.set_yticks(range(len(classes)), [short(CLASS_NAMES[c], 26) for c in classes], fontsize=7, color=INK)
    xl = [concept_label(ids[p]) + (' *' if seen_mask[p] == 0 else '') for p in used]
    ax.set_xticks(range(len(used)), xl, rotation=90, fontsize=5.5, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # axis separators and names
    names = [ids[p].split('.')[0] for p in used]
    start = 0
    for k in range(1, len(names) + 1):
        if k == len(names) or names[k] != names[start]:
            if k < len(names):
                ax.axvline(k - 0.5, color='white', linewidth=1.5)
            ax.text((start + k - 1) / 2, -0.9, AXIS_NAMES[names[start]], ha='center', va='bottom',
                    fontsize=7, color=INK)
            start = k
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    cb.set_label('mean calibrated activation $z$', fontsize=7, color=INK)
    save(fig, 'fig_concept_heatmap')
    hit = (M * G).sum() / G.sum(), (M * ~G).sum() / (~G).sum()
    return hit


# ---------------------------------------------------------------- figures 5 & 6: arbitration

def collect_flips():
    rows = []
    for s, task in SPLITS:
        d = load(task, 'dump_zsl_best')
        mse, z, D, lab = d['mse_fm'], d['z_sim'], d['diff_mat'], d['labels']
        pick, idx, gap, ds = arbitrate(mse, z, D, int(d['topk']), float(d['alpha']))
        base = idx[:, 0]
        cls = d['unseen_classes']
        rows.append(dict(split=s, mse=mse, z=z, D=D, lab=lab, pick=pick, base=base, gap=gap, ds=ds, idx=idx,
                         cls=cls, acc=float(d['acc']), alpha=float(d['alpha'])))
    return rows


def fig_arb_flips(rows, n_groups=10):
    # pool the four splits and cut them into groups of equal size by the relative DiT gap r_2
    gap = np.concatenate([r['gap'][:, 1] for r in rows])       # relative DiT gap between Top-1 and Top-2
    ok_d = np.concatenate([r['base'] == r['lab'] for r in rows])
    ok_c = np.concatenate([r['pick'] == r['lab'] for r in rows])
    order = np.argsort(gap, kind='stable')
    groups = np.array_split(order, n_groups)
    acc_dit = np.array([100 * ok_d[g].mean() for g in groups])
    acc_coda = np.array([100 * ok_c[g].mean() for g in groups])
    edges = np.array([gap[g].max() for g in groups])
    fixed, broken = int((~ok_d & ok_c).sum()), int((ok_d & ~ok_c).sum())

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = (np.arange(n_groups) + 0.5) * 100 / n_groups
    ax.plot(x, acc_dit, color=BLUE, marker='o', markersize=4, linewidth=1.6, label=r'DiT only ($\alpha=0$)')
    ax.plot(x, acc_coda, color=ORANGE, marker='s', markersize=4, linewidth=1.6, label=r'CODA ($\alpha=0.05$)')
    for k in range(n_groups):
        d = acc_coda[k] - acc_dit[k]
        if abs(d) >= 0.5:
            ax.annotate(f'{d:+.1f}'.replace('-', '−'), (x[k], max(acc_dit[k], acc_coda[k])), xytext=(0, 4),
                        textcoords='offset points', ha='center', fontsize=6.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel('Test samples ranked by DiT gap $r_2$ (percentile)', fontsize=8, color=INK)
    ax.set_ylabel('ZSL accuracy (%)', fontsize=8, color=INK)
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    style(ax)
    save(fig, 'fig_arb_flips')
    return fixed, broken, len(gap), acc_dit, acc_coda, edges


def fig_arb_cases(rows, n_cases=3, n_concepts=6):
    # most frequent corrected confusions (DiT Top-1 -> ground truth), counted over all four splits
    cnt, brk = Counter(), Counter()
    for ri, r in enumerate(rows):
        for i in np.nonzero((r['base'] != r['lab']) & (r['pick'] == r['lab']))[0]:
            cnt[ri, int(r['lab'][i]), int(r['base'][i])] += 1
        for i in np.nonzero((r['base'] == r['lab']) & (r['pick'] != r['lab']))[0]:
            brk[ri, int(r['pick'][i]), int(r['base'][i])] += 1
    ids = [str(c) for c in load(SPLITS[0][1], 'dump_concepts')['concept_ids']]
    cases = []
    used_pairs = set()
    # rank by net corrections: corrected (DiT w -> truth t) minus broken (truth w, DiT w -> t)
    for (ri, t, w), n in sorted(cnt.items(), key=lambda kv: -(kv[1] - brk[kv[0]])):
        cls = rows[ri]['cls']
        pair = frozenset((int(cls[t]), int(cls[w])))
        if pair in used_pairs:
            continue
        used_pairs.add(pair)
        cases.append((ri, t, w, n, brk[ri, t, w]))
        if len(cases) == n_cases:
            break

    fig, axes = plt.subplots(1, len(cases), figsize=(7.2, 2.6), gridspec_kw={'wspace': 1.3})
    info = []
    for ax, (ri, t, w, n, nb) in zip(np.atleast_1d(axes), cases):
        r = rows[ri]
        sel = (r['base'] == w) & (r['pick'] == t) & (r['lab'] == t)
        contrib = r['D'][t, w] * r['z'][sel].mean(0)        # D[c_k=t, c_1=w, p] * z_p
        order = np.argsort(-np.abs(contrib))[:n_concepts]
        order = order[np.argsort(contrib[order])]
        vals = contrib[order]
        ax.barh(range(len(order)), vals, 0.66, color=[AQUA if v > 0 else ORANGE for v in vals])
        ax.set_yticks(range(len(order)), [concept_label(ids[p]) for p in order], fontsize=6.5, color=INK)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        name_t, name_w = CLASS_NAMES[int(r['cls'][t])], CLASS_NAMES[int(r['cls'][w])]
        ax.set_title(f'GT: {name_t}\nDiT Top-1: {name_w}', fontsize=6.5, color=INK, loc='right')
        ax.set_xlabel('$D\\cdot z$', fontsize=7, color=INK)
        style(ax, grid_axis='x')
        info.append((r['split'], name_t, name_w, n, nb, float(r['gap'][sel, 1].mean()), float(r['ds'][sel].max())))
    save(fig, 'fig_arb_cases')
    return info


def main():
    plt.rcParams['font.family'] = 'serif'
    res, chance = fig_concept_auc()
    for (f, s), v in res.items():
        print(f'AUC/AP/C-only {f} {s}: {v}  chanceAP {chance[s]:.3f}')
    print('heatmap mean z on annotated / other cells:', fig_concept_heatmap())
    rows = collect_flips()
    for r in rows:
        print(f"{r['split']}: acc dump {r['acc']:.2f} | recomputed CODA {100 * (r['pick'] == r['lab']).mean():.2f}"
              f" | DiT {100 * (r['base'] == r['lab']).mean():.2f}")
    fixed, broken, total, acc_dit, acc_coda, edges = fig_arb_flips(rows)
    print('fixed', fixed, 'broken', broken, 'total', total)
    print('acc DiT ', acc_dit.round(2))
    print('acc CODA', acc_coda.round(2))
    print('upper r2 of each group', edges.round(3))
    for c in fig_arb_cases(rows):
        print('case', c)


if __name__ == '__main__':
    main()
