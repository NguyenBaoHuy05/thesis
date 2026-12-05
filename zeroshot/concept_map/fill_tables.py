"""Write CODA's current results into the comparison tables of manuscript/main.tex.

Baseline rows are kept from the tables already in main.tex; only the CODA
rows are filled from <out-root>, and the best / second-best marks of every column are recomputed. Each table sits
between "% <auto-table LABEL>" and "% </auto-table LABEL>" in main.tex; text outside the markers is not touched.
Tables removed from main.tex are skipped; restore their markers to include them again.

Only runs whose run.log is newer than --since are used, so results of an older model version are never mixed in.
Missing (pending) runs are written as $-$.

Usage: python zeroshot/concept_map/fill_tables.py [--since "2026-12-02 08:30"] [--dry-run]
"""
import argparse
import datetime
import os
import re
import sys

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CMAP_DIR)
import run_cr as R  # noqa: E402
import nesy_common as C  # noqa: E402

MAIN = os.path.join(CMAP_DIR, 'manuscript', 'main.tex')
TEMPLATE = MAIN   # baseline rows (incl. CRAFT) are kept from main.tex itself
PENDING = ' Pending runs are marked with $-$.'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-root', default=os.path.join(CMAP_DIR, 'runs'))
    ap.add_argument('--since', default='2026-12-02 08:30', help='ignore runs whose run.log is older')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true', help='print the tables, do not write main.tex')
    ap.add_argument('--cal', choices=['fixed', 'select', 'flora'], default='fixed',
                    help='GZSL: common fixed threshold (default), diagnostic test-tuned sweep, or original config')
    ap.add_argument('--fixed-cal', type=float, default=R.FIXED_GZSL_CALIBRATION,
                    help='fixed NTU GZSL calibration factor (default: 0.75)')
    ap.add_argument('--pku-cal', type=float, default=0.5,
                    help='fixed PKU GZSL calibration factor (default: 0.50)')
    opts = ap.parse_args()
    since = datetime.datetime.strptime(opts.since, '%Y-%m-%d %H:%M').timestamp()

    def fresh(d):
        log = os.path.join(d, 'run.log')
        return os.path.exists(log) and os.path.getmtime(log) >= since

    def zsl(feat, split, pct=None):
        C.set_feat(feat)
        d = R.run_dir_of(opts.out_root, feat, 'gf_arb', C.SPLITS[split][0], 'ZSL', opts.seed,
                         pct is not None, pct)
        r = R.parse_gf_log(d) if fresh(d) else None
        return r['best'] if r else None

    def gzsl(feat, split):
        C.set_feat(feat)
        d = R.run_dir_of(opts.out_root, feat, 'gf_arb', C.SPLITS[split][0], 'GZSL', opts.seed)
        calibration = opts.pku_cal if feat == 'pku' or (feat == 'sadave' and split.startswith('46')) else opts.fixed_cal
        r = ((R.parse_gzsl_fixed(d, calibration) if opts.cal == 'fixed' else R.parse_gzsl(d))
             if fresh(d) else None)
        if r is None:
            return [None] * 3
        if opts.cal == 'select' and r['sweep']:   # diagnostic threshold selection on test
            return list(r['sweep'][:3])
        return [r['best_seen'], r['best_unseen'], r['best_H']]

    def full(feat, splits):   # ZSL, S, U, H per split
        return [v for s in splits for v in [zsl(feat, s)] + gzsl(feat, s)]

    def mean(vals):
        return None if None in vals else sum(vals) / len(vals)

    def random_row():
        out = []
        for n in ('55', '110', '46'):
            ks = [f'{n}s{k}' for k in (1, 2, 3)]
            out += [mean([zsl('sadave', k) for k in ks]), mean([gzsl('sadave', k)[2] for k in ks])]
        return out

    # label -> {CODA row key ('' = STAR / single, 'dagger' = SynSE): values}
    tables = {
        'tab:ntu-comparison': {'': full('star', ['55', '48', '110', '96']),
                               'dagger': full('synse', ['55', '48', '110', '96'])},
        'tab:lowshot': {'dagger': [zsl('synse', s, p) for s in ('55', '48', '110', '96')
                                   for p in (0.01, 0.05, 0.1, 0.5)]},
        'tab:cross': {'': full('xview', ['55', '48', '110', '96'])},
        'tab:pku-basic': {'': full('pku', ['46', '39', '46v', '39v'])},
        'tab:random': {'': random_row()},
        'tab:hard': {'': [zsl('hard', s) for s in ('40', '30', '80', '60')]},
    }

    template = open(TEMPLATE, encoding='utf-8').read()
    main_tex = open(MAIN, encoding='utf-8').read()
    for label, coda in tables.items():
        start, end = f'% <auto-table {label}>\n', f'% </auto-table {label}>'
        i, j = main_tex.find(start), main_tex.find(end)
        if i < 0 and j < 0:
            print(f'{label}: skipped (table absent from manuscript)')
            continue
        if i < 0 or j < i:
            sys.exit(f'invalid markers for {label} in {MAIN}')
        block = render(table_block(template, label), coda)
        if opts.dry_run:
            print(block + '\n')
            continue
        main_tex = main_tex[:i + len(start)] + block + '\n' + main_tex[j:]
        n_pending = sum(v is None for vals in coda.values() for v in vals)
        print(f'{label}: {sum(len(v) for v in coda.values()) - n_pending} values, {n_pending} pending')
    if not opts.dry_run:
        with open(MAIN, 'w', encoding='utf-8') as f:
            f.write(main_tex)
        print(f'-> {MAIN}')


def table_block(text, label):
    k = text.index(f'\\label{{{label}}}')
    i = text.rindex('\\begin{table', 0, k)
    m = re.compile(r'\\end\{table\*?\}').search(text, k)
    return text[i:m.end()]


MARK_RE = re.compile(r'\\(?:best|second)\{([^{}]*)\}')


def render(block, coda):
    lines = block.split('\n')
    rows = []   # (line index, head cells, value cells)
    for i, line in enumerate(lines):
        s = line.strip()
        if ' & ' not in s or not s.endswith('\\\\') or s.startswith('&') or 'multicolumn' in s:
            continue
        cells = [c.strip() for c in s[:-2].split(' & ')]
        if cells[0].startswith('\\textbf{CODA'):
            vals = coda['dagger' if 'dagger' in cells[0] else '']
            cells = cells[:len(cells) - len(vals)] + ['$-$' if v is None else f'{v:.1f}' for v in vals]
        else:
            cells = [MARK_RE.sub(r'\1', c) for c in cells]
        rows.append((i, cells))
    n_val = len(next(iter(coda.values())))
    for col in range(-n_val, 0):   # best / second-best per column, ties marked alike
        nums = sorted({float(c[col]) for _, c in rows if c[col] != '$-$'}, reverse=True)
        for _, c in rows:
            if c[col] != '$-$' and nums and float(c[col]) == nums[0]:
                c[col] = f'\\best{{{c[col]}}}'
            elif c[col] != '$-$' and len(nums) > 1 and float(c[col]) == nums[1]:
                c[col] = f'\\second{{{c[col]}}}'
    for i, cells in rows:
        lines[i] = ' & '.join(cells) + ' \\\\'
    out = '\n'.join(lines)
    # caption: drop the old "pending" sentence, add a generic one if anything is still missing
    out = re.sub(r' Pending [^.]*marked with \$-\$\.', '', out)
    if any(v is None for vals in coda.values() for v in vals):
        out = re.sub(r'(\\caption\{.*)\}\n', lambda m: m.group(1) + PENDING + '}\n', out, count=1)
    return out


if __name__ == '__main__':
    main()
