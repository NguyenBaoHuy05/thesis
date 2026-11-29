"""Collect every finished CODA run into PRIZM-style tables (same sections as zeroshot/PRIZMFlora_RESULTS.md).

Reads <out-root>/<feat>[/lowshot<p>]/<variant>/<task>_<setting>_seed<k>/run.log written by run_cr.py and writes
<out-root>/CODA_RESULTS.md. Missing runs show as "—", so it can be called after any subset of the grid.
Reference columns: Flora paper numbers (nesy_common.FEAT_SPLITS and Flora's tables) and PRIZM seed 1
(PRIZMFlora_RESULTS.md / manuscript main.tex).

Usage: python zeroshot/concept_map/collect_results.py [--out-root DIR] [--seeds 1 2 3]
"""
import argparse
import os
import statistics
import sys

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CMAP_DIR)
import run_cr as R  # noqa: E402  (also puts Flora/ on sys.path)
import nesy_common as C  # noqa: E402

XSUB = ['55', '48', '110', '96']
NAMES = {'55': '55/5', '48': '48/12', '110': '110/10', '96': '96/24', '40': '40/20', '30': '30/30', '80': '80/40',
         '60': '60/60', '46': '46/5 Xsub', '39': '39/12 Xsub', '46v': '46/5 Xview', '39v': '39/12 Xview'}

# ---- reference numbers (seed 1 for PRIZM) -------------------------------------------------------------
PRIZM_ZSL = {'star': dict(zip(XSUB, (85.1, 63.8, 80.6, 67.0))),
             'synse': dict(zip(XSUB, (85.3, 64.7, 81.4, 66.8))),
             'xview': dict(zip(XSUB, (85.8, 65.4, 79.0, 67.6))),
             'pku': {'46': 67.07, '39': 55.26, '46v': 65.60, '39v': 60.71},
             'hard': {'40': 31.05, '30': 34.64, '80': 38.80, '60': 30.10}}
FLORA_GZSL = {'star': dict(zip(XSUB, ((77.7, 75.6, 76.6), (66.9, 49.0, 56.6), (59.8, 70.5, 64.7), (53.7, 52.2, 52.9)))),
              'synse': dict(zip(XSUB, ((75.9, 78.8, 77.4), (63.7, 57.5, 60.5), (66.2, 66.0, 66.1), (55.9, 50.7, 53.2)))),
              'xview': dict(zip(XSUB, ((82.7, 76.5, 79.5), (75.4, 50.0, 60.1), (62.8, 65.1, 63.9), (55.4, 56.3, 55.9)))),
              'pku': {'46': (76.0, 65.9, 70.6), '39': (74.5, 52.3, 61.5), '46v': (76.0, 71.4, 73.7), '39v': (77.2, 55.6, 64.6)}}
PRIZM_GZSL = {'star': dict(zip(XSUB, ((78.0, 74.4, 76.2), (70.8, 49.7, 58.4), (59.6, 72.4, 65.4), (50.5, 61.6, 55.5)))),
              'synse': dict(zip(XSUB, ((78.3, 74.0, 76.1), (68.4, 52.3, 59.3), (62.9, 72.9, 67.5), (53.1, 53.8, 53.4)))),
              'xview': dict(zip(XSUB, ((81.3, 76.4, 78.8), (76.0, 50.5, 60.7), (62.6, 71.1, 66.5), (56.7, 60.4, 58.5)))),
              'pku': {'46': (78.78, 66.67, 72.22), '39': (72.40, 53.51, 61.54), '46v': (84.77, 63.61, 72.68),
                      '39v': (79.59, 56.44, 66.05)}}
LOWSHOT = {  # SynSE ZSL, (Flora, PRIZM) as reported in PRIZMFlora_RESULTS.md
    0.01: ((82.8, 46.5, 77.4, 58.0), (81.6, 55.0, 81.2, 58.0)),
    0.05: ((86.5, 54.3, 78.9, 65.1), (85.1, 63.3, 81.6, 66.5)),
    0.1: ((85.6, 56.1, 78.1, 65.9), (84.8, 62.6, 83.4, 66.8)),
    0.5: ((85.6, 55.4, 78.1, 65.8), (85.7, 63.0, 82.6, 66.1)),
}
RANDOM_REF = {  # 3-split mean (ZSL, H): (Flora paper, PRIZM seed 1)
    'sadave': {'55': ((88.6, 80.2), (88.6, 81.4)), '110': ((71.2, 63.0), (72.9, 64.8)), '46': ((71.6, 59.5), (69.0, 58.3))},
    'starsmie': {'55': ((85.1, 71.7), (81.9, 71.6)), '46': ((76.5, 68.4), (69.5, 61.5))},
}
ABLATION = [('flora', 'Flora (rerun, no concepts)'),
            ('gf_uncentered', 'Uncentered CLIP, no axis heads'),
            ('gf_no_group', '− axis group heads'),
            ('gf_novae', '− Concept-Grounded VAE'),
            ('gf_nogate', '− uncertainty gate'),
            ('gf_arb@a0', 'CODA without arbitration (a = 0)'),
            ('gf_arb', '**CODA (full)**'),
            ('gf_soft', 'CODA + soft LLM distillation')]


def f(x, d=1):
    return '—' if x is None else f'{x:.{d}f}'


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


class Runs:
    def __init__(self, out_root, seeds):
        self.out_root, self.seeds = out_root, seeds

    def _dir(self, feat, variant, split, setting, seed, low):
        C.set_feat(feat)
        task = C.SPLITS[split][0]
        return R.run_dir_of(self.out_root, feat, variant, task, setting, seed, low is not None, low)

    def zsl(self, feat, variant, split, low=None, key='best', seeds=None):
        """Mean over the finished seeds (None if none finished); variant 'gf_arb@a0' = alpha 0 column."""
        base, a0 = (variant[:-3], True) if variant.endswith('@a0') else (variant, False)
        vals = []
        for s in seeds or self.seeds:
            res = R.parse_gf_log(self._dir(feat, base, split, 'ZSL', s, low))
            if res:
                vals.append(res['tags'].get('a=0.00') if a0 else res[key])
        return mean(vals)

    def zsl_seeds(self, feat, variant, split):
        out = []
        for s in self.seeds:
            res = R.parse_gf_log(self._dir(feat, variant, split, 'ZSL', s, None))
            out.append(res['best'] if res else None)
        return out

    def gzsl(self, feat, variant, split, seed=None):
        res = R.parse_gzsl(self._dir(feat, variant, split, 'GZSL', seed or self.seeds[0], None))
        return res


def sec_zsl_xsub(r, feat, title):
    C.set_feat(feat)
    L = [f'### {title}', '',
         '| Split | Flora paper | Flora (rerun) | PRIZM (s1) | **CODA** | a = 0 | Δ vs paper | Δ vs PRIZM | Δ vs rerun |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    cols = {k: [] for k in ('paper', 'flora', 'prizm', 'coda', 'a0')}
    for t in XSUB:
        paper, prizm = C.SPLITS[t][2], PRIZM_ZSL[feat][t]
        fl, co, a0 = r.zsl(feat, 'flora', t), r.zsl(feat, 'gf_arb', t), r.zsl(feat, 'gf_arb@a0', t)
        for k, v in zip(cols, (paper, fl, prizm, co, a0)):
            cols[k].append(v)
        d = lambda ref: f'{co - ref:+.2f}' if co is not None and ref is not None else '—'
        L.append(f'| {NAMES[t]} | {paper:.1f} | {f(fl, 2)} | {prizm:.1f} | **{f(co, 2)}** | {f(a0, 2)} | '
                 f'{d(paper)} | {d(prizm)} | {d(fl)} |')
    full = lambda k: mean(cols[k]) if all(v is not None for v in cols[k]) else None
    m = {k: full(k) for k in cols}
    d = lambda ref: f'{m["coda"] - m[ref]:+.2f}' if m['coda'] is not None and m[ref] is not None else '—'
    L.append(f'| mean | {f(m["paper"], 2)} | {f(m["flora"], 2)} | {f(m["prizm"], 2)} | **{f(m["coda"], 2)}** | '
             f'{f(m["a0"], 2)} | {d("paper")} | {d("prizm")} | {d("flora")} |')
    if len(r.seeds) > 1:
        L += ['', 'Per-seed CODA best (' + ' / '.join(f's{s}' for s in r.seeds) + '), mean ± std:', '']
        for t in XSUB:
            v = r.zsl_seeds(feat, 'gf_arb', t)
            ok = [x for x in v if x is not None]
            sd = f' ± {statistics.stdev(ok):.2f}' if len(ok) > 1 else ''
            L.append(f'- {NAMES[t]}: ' + ' / '.join(f(x, 2) for x in v) + (f' → {mean(ok):.2f}{sd}' if ok else ''))
    return L + ['']


def sec_ablation(r, feat='star'):
    L = [f'### Component ablation (ZSL, {feat.upper()}, best, mean of seeds {r.seeds})', '',
         '| Variant | ' + ' | '.join(NAMES[t] for t in XSUB) + ' | Mean |', '|---|' + '---:|' * (len(XSUB) + 1)]
    C.set_feat(feat)
    L.append('| Flora (paper) | ' + ' | '.join(f'{C.SPLITS[t][2]:.1f}' for t in XSUB) +
             f' | {mean([C.SPLITS[t][2] for t in XSUB]):.1f} |')
    for v, name in ABLATION:
        vals = [r.zsl(feat, v, t) for t in XSUB]
        if all(x is None for x in vals):
            continue
        m = mean(vals) if all(x is not None for x in vals) else None
        L.append(f'| {name} | ' + ' | '.join(f(x, 2) for x in vals) + f' | {f(m, 2)} |')
    return L + ['', '`a = 0` is the same gf_arb run evaluated without arbitration (Concept-Grounded VAE + DiT only).', '']


def sec_concepts(r):
    L = ['### Unseen concept inference (gf_arb, seed %d, `[GF-EVAL]` after Stage 0)' % r.seeds[0], '',
         '| Feat | Split | Head AUC | AP | Seen-cov AUC | Unseen-only AUC | IDF concept-only ZSL |', '|---|---|---:|---:|---:|---:|---:|']
    for feat in ('star', 'synse'):
        C.set_feat(feat)
        for t in XSUB:
            res = R.parse_gf_log(r._dir(feat, 'gf_arb', t, 'ZSL', r.seeds[0], None))
            if res:
                L.append(f'| {feat} | {NAMES[t]} | {res["head_auc"]:.4f} | {res["head_ap"]:.4f} | '
                         f'{res["seen_auc"]:.4f} | {res["unseen_auc"]:.4f} | {res["c_only_zsl"]:.2f} |')
    return L + ['', 'PRIZM primitive probe reference (STAR, `nesy0_probe.py`): MLP AUC 0.859 / 0.871 / 0.858 / 0.882.', '']


def sus(x):
    return '— / — / —' if x is None else f'{x[0]:.1f} / {x[1]:.1f} / {x[2]:.1f}'


def coda_sus(res):
    return None if res is None else (res['best_seen'], res['best_unseen'], res['best_H'])


def sec_gzsl(r, feats, splits, title):
    L = [f'### {title}', '', 'S / U / H (%) at the checkpoint with the highest H.', '',
         '| Feat | Split | Flora paper | PRIZM (s1) | Flora (rerun) | **CODA** | CODA H last-10 | CODA H (γ = 0) | Δ H vs paper | Δ H vs PRIZM |',
         '|---|---|---|---|---|---|---:|---:|---:|---:|']
    for feat in feats:
        hs = {'paper': [], 'prizm': [], 'coda': []}
        for t in splits:
            fp, pp = FLORA_GZSL.get(feat, {}).get(t), PRIZM_GZSL.get(feat, {}).get(t)
            fl, co = coda_sus(r.gzsl(feat, 'flora', t)), r.gzsl(feat, 'gf_arb', t)
            c = coda_sus(co)
            g0 = co['gamma'].get('0.00', (None,) * 3)[2] if co else None
            dH = lambda ref: f'{c[2] - ref[2]:+.1f}' if c and ref else '—'
            L.append(f'| {feat} | {NAMES[t]} | {sus(fp)} | {sus(pp)} | {sus(fl)} | **{sus(c)}** | '
                     f'{f(co["last10_H"] if co else None)} | {f(g0)} | {dH(fp)} | {dH(pp)} |')
            hs['paper'].append(fp[2] if fp else None)
            hs['prizm'].append(pp[2] if pp else None)
            hs['coda'].append(c[2] if c else None)
        m = {k: (mean(v) if all(x is not None for x in v) else None) for k, v in hs.items()}
        L.append(f'| {feat} | mean H | {f(m["paper"])} | {f(m["prizm"])} | | **{f(m["coda"])}** | | | | |')
    return L + ['', '`γ = 0` is the same run with Flora\'s domain rule (no concept margin); the calibration/γ sweep in the '
                'log is tuned on test and is not reported as a result.', '']


def sec_lowshot(r):
    L = ['### Low-shot ZSL (SynSE, seed %d)' % r.seeds[0], '',
         '| Fraction | Method | ' + ' | '.join(NAMES[t] for t in XSUB) + ' | Mean |', '|---|---|' + '---:|' * 5]
    for p, (fl_ref, pr_ref) in LOWSHOT.items():
        rows = [('Flora (PRIZM report)', list(fl_ref)), ('PRIZM', list(pr_ref)),
                ('Flora (rerun)', [r.zsl('synse', 'flora', t, low=p) for t in XSUB]),
                ('**CODA**', [r.zsl('synse', 'gf_arb', t, low=p) for t in XSUB])]
        for name, vals in rows:
            m = mean(vals) if all(v is not None for v in vals) else None
            L.append(f'| {p * 100:g}% | {name} | ' + ' | '.join(f(v) for v in vals) + f' | {f(m)} |')
    return L + ['']


def sec_zsl_simple(r, feat, splits, title):
    C.set_feat(feat)
    L = [f'### {title}', '', '| Split | Flora paper | PRIZM (s1) | Flora (rerun) | **CODA** | Δ vs paper | Δ vs PRIZM |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for t in splits:
        paper, prizm = C.SPLITS[t][2], PRIZM_ZSL.get(feat, {}).get(t)
        fl, co = r.zsl(feat, 'flora', t), r.zsl(feat, 'gf_arb', t)
        d = lambda ref: f'{co - ref:+.2f}' if co is not None and ref is not None else '—'
        L.append(f'| {NAMES[t]} | {paper:.1f} | {f(prizm, 2)} | {f(fl, 2)} | **{f(co, 2)}** | {d(paper)} | {d(prizm)} |')
    return L + ['']


def sec_random(r, feat, title):
    C.set_feat(feat)
    L = [f'### {title}', '', 'Mean over the three random splits; per-split CODA in brackets.', '',
         '| Dataset | Flora paper ZSL / H | PRIZM ZSL / H | **CODA ZSL / H** | CODA per split ZSL | CODA per split H |',
         '|---|---|---|---|---|---|']
    names = {'55': 'NTU-60 55/5', '110': 'NTU-120 110/10', '46': 'PKU-MMD I 46/5'}
    for base, (fl, pr) in RANDOM_REF[feat].items():
        z = [r.zsl(feat, 'gf_arb', f'{base}s{k}') for k in (1, 2, 3)]
        h = [coda_sus(r.gzsl(feat, 'gf_arb', f'{base}s{k}')) for k in (1, 2, 3)]
        h = [x[2] if x else None for x in h]
        mz = mean(z) if all(v is not None for v in z) else None
        mh = mean(h) if all(v is not None for v in h) else None
        L.append(f'| {names[base]} | {fl[0]:.1f} / {fl[1]:.1f} | {pr[0]:.1f} / {pr[1]:.1f} | **{f(mz)} / {f(mh)}** | '
                 + ' / '.join(f(v, 2) for v in z) + ' | ' + ' / '.join(f(v, 2) for v in h) + ' |')
    return L + ['']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-root', default=R.DRIVE_OUT_CR if os.path.isdir('/content/drive/MyDrive')
                    else os.path.join(CMAP_DIR, 'runs'))
    ap.add_argument('--seeds', nargs='+', type=int, default=[1])
    opts = ap.parse_args()
    r = Runs(opts.out_root, opts.seeds)

    L = ['# CODA experiment results (PRIZM protocol)', '',
         f'Generated by `collect_results.py` from `{opts.out_root}`. Seeds: {opts.seeds}. ZSL `best` = best checkpoint '
         'on unseen; GZSL = checkpoint with the highest H. "Flora (rerun)" = `--variants flora` in the same session.', '',
         '## 1. Standard Xsub benchmarks', '']
    L += sec_zsl_xsub(r, 'star', 'ZSL, STAR features')
    L += sec_zsl_xsub(r, 'synse', 'ZSL, SynSE features (Flora†)')
    L += sec_ablation(r, 'star')
    L += sec_concepts(r)
    L += sec_gzsl(r, ('star', 'synse'), XSUB, 'GZSL, STAR and SynSE')
    L += ['## 2. Low-shot', ''] + sec_lowshot(r)
    L += ['## 3. Other protocols', '']
    L += sec_zsl_simple(r, 'xview', XSUB, 'ZSL, NTU-60 Xview (55/5, 48/12) and NTU-120 Xset (110/10, 96/24), STAR')
    L += sec_gzsl(r, ('xview',), XSUB, 'GZSL, NTU-60 Xview / NTU-120 Xset, STAR')
    L += sec_zsl_simple(r, 'pku', ['46', '39', '46v', '39v'], 'ZSL, PKU-MMD I basic splits, STAR')
    L += sec_gzsl(r, ('pku',), ['46', '39', '46v', '39v'], 'GZSL, PKU-MMD I basic splits, STAR')
    L += sec_zsl_simple(r, 'hard', ['40', '30', '80', '60'], "ZSL, PURLS challenging splits (Flora's 1s-Shift-GCN)")
    L += sec_random(r, 'sadave', 'Random splits, SA-DVAE ST-GCN features')
    L += sec_random(r, 'starsmie', 'Random splits, SMIE–STAR Shift-GCN features')

    text = '\n'.join(L)
    print(text)
    path = os.path.join(opts.out_root, 'CODA_RESULTS.md')
    os.makedirs(opts.out_root, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text + '\n')
    print(f'\n-> {path}')


if __name__ == '__main__':
    main()
