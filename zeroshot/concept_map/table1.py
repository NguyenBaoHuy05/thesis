"""Table 1 of the PRIZM manuscript (tab:ntu-comparison) for CODA: NTU-60 / NTU-120 Xsub, ZSL Acc + GZSL S / U / H.

Rows: Flora and PRIZM as published in main.tex, Flora rerun (if --variants flora was run), CODA (gf_arb).
STAR rows have no mark, SynSE rows carry the dagger, as in main.tex. Writes <out-root>/table1.md and table1.tex
(LaTeX rows to paste under the PRIZM rows).

Usage: python zeroshot/concept_map/table1.py [--out-root DIR] [--seed 1]
"""
import argparse
import os
import sys

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CMAP_DIR)
import run_cr as R  # noqa: E402
import nesy_common as C  # noqa: E402

SPLITS = ['55', '48', '110', '96']
HEAD = ['55/5', '48/12', '110/10', '96/24']
# (ZSL, S, U, H) per split, main.tex Table 1
PUBLISHED = [
    ('Flora', 'star', [(85.8, 77.7, 75.6, 76.6), (61.5, 66.9, 49.0, 56.6), (80.7, 59.8, 70.5, 64.7), (64.1, 53.7, 52.2, 52.9)]),
    ('Flora', 'synse', [(86.3, 75.9, 78.8, 77.4), (65.3, 63.7, 57.5, 60.5), (79.6, 66.2, 66.0, 66.1), (66.4, 55.9, 50.7, 53.2)]),
    ('PRIZM', 'star', [(85.1, 78.0, 74.4, 76.2), (63.8, 70.8, 49.7, 58.4), (80.6, 59.6, 72.4, 65.4), (67.0, 50.5, 61.6, 55.5)]),
    ('PRIZM', 'synse', [(85.3, 78.3, 74.0, 76.1), (64.7, 68.4, 52.3, 59.3), (81.4, 62.9, 72.9, 67.5), (66.8, 53.1, 53.8, 53.4)]),
]


def measured(out_root, feat, variant, seed):
    C.set_feat(feat)
    cells = []
    for t in SPLITS:
        task = C.SPLITS[t][0]
        z = R.parse_gf_log(R.run_dir_of(out_root, feat, variant, task, 'ZSL', seed))
        g = R.parse_gzsl(R.run_dir_of(out_root, feat, variant, task, 'GZSL', seed))
        cells.append((z['best'] if z else None,
                      g['best_seen'] if g else None, g['best_unseen'] if g else None, g['best_H'] if g else None))
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-root', default=R.DRIVE_OUT_CR if os.path.isdir('/content/drive/MyDrive')
                    else os.path.join(CMAP_DIR, 'runs'))
    ap.add_argument('--seed', type=int, default=1)
    opts = ap.parse_args()

    rows = list(PUBLISHED)
    for name, variant in (('Flora (rerun)', 'flora'), ('CODA', 'gf_arb')):
        for feat in ('star', 'synse'):
            cells = measured(opts.out_root, feat, variant, opts.seed)
            if variant == 'gf_arb' or any(v is not None for c in cells for v in c):
                rows.append((name, feat, cells))

    fmt = lambda v: '—' if v is None else f'{v:.1f}'
    label = lambda name, feat: name + ('†' if feat == 'synse' else '')
    md = ['| Method | ' + ' | '.join(f'{h} ZSL | {h} S | {h} U | {h} H' for h in HEAD) + ' | mean ZSL | mean H |',
          '|---|' + '---:|' * (4 * len(SPLITS) + 2)]
    for name, feat, cells in rows:
        zs, hs = [c[0] for c in cells], [c[3] for c in cells]
        mz = sum(zs) / len(zs) if None not in zs else None
        mh = sum(hs) / len(hs) if None not in hs else None
        md.append(f'| {label(name, feat)} | ' + ' | '.join(fmt(v) for c in cells for v in c) + f' | {fmt(mz)} | {fmt(mh)} |')

    tex = []
    for name, feat, cells in rows:
        if name != 'CODA':
            continue
        mark = '$^{\\dagger}$' if feat == 'synse' else ''
        vals = ' & '.join('--' if v is None else f'{v:.1f}' for c in cells for v in c)
        tex.append(f'\\textbf{{CODA (Ours)}}{mark} & This work & {vals} \\\\')

    print(f'Table 1 (NTU Xsub, seed {opts.seed}; † = SynSE features, otherwise STAR)\n')
    print('\n'.join(md))
    print('\nLaTeX rows for main.tex Table 1:\n' + '\n'.join(tex))
    os.makedirs(opts.out_root, exist_ok=True)
    with open(os.path.join(opts.out_root, 'table1.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(opts.out_root, 'table1.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(tex) + '\n')
    print(f'\n-> {os.path.join(opts.out_root, "table1.md")}, table1.tex')


if __name__ == '__main__':
    main()
