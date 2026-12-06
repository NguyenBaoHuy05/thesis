"""Runner for Group-Factorized Centered CLIPConceptHead + Differential Top-K Arbitration (CODA).

Ablates each new component cleanly on 48/12 and 110/10:
  - gf_arb       : Full model (Centered CLIP + 6-axis Group Heads + Concept-Grounded VAE + Top-K Diff Arbitration)
  - gf_arb_b     : gf_arb + Proposal B (Cross-Domain Differential Debate at GZSL gate; ZSL unchanged)
  - gf_arb_c     : gf_arb + Proposal C (Seen-fitted LOCO Adaptive GZSL Gate; ZSL unchanged)
  - gf_arb_bc    : gf_arb + Proposals B + C (Cross-Domain Debate + LOCO Adaptive GZSL Gate; ZSL unchanged)
  - gf_novae     : Without Concept-Grounded VAE (use_vae_latent=0, lambda_vae_c=0)
  - gf_soft      : Full model + Soft LLM Text Distillation (lambda_soft=0.2)
  - gf_no_group  : Single shared CLIP projection without the axis group heads (use_groups=0)
  - gf_uncentered: Uncentered CLIP primitive space (center_clip=0, use_groups=0)
  - flora        : Plain Flora (trainer.Trainer, kg_mode=none) in the same session/GPU, = PRIZM's "No KG" rerun

Note: every CODA variant logs `a=0.00` (no arbitration) alongside other alphas in AlphaSweep. Because the
Concept-Grounded VAE adds a concept loss to Phase 1, `a=0.00` is NOT plain Flora; use the `flora` variant.

Protocols (--feat), same as PRIZM's nesy_common.FEAT_SPLITS:
  star / synse (Xsub 55 48 110 96), sadave (55s1..3 110s1..3 46s1..3), hard (40 30 80 60),
  xview (55 48 = NTU-60 Xview, 110 96 = NTU-120 Xset), pku (46 39 46v 39v), starsmie (55s1..3 46s1..3).
PKU-MMD I tasks use concepts/pku51_concept_annotations.json (build_pku51_concepts.py).

Run dirs: <out-root>/<feat>[/lowshot<p>]/<variant>/<task>_<setting>_seed<k>/run.log

Usage (Colab):
  !python zeroshot/concept_map/run_cr.py --feat star --tasks 48 110 --seeds 1 --variants flora gf_arb
  !python zeroshot/concept_map/run_cr.py --feat synse --tasks 55 48 110 96 --setting GZSL --eval-class-chunk 16
  !python zeroshot/concept_map/run_cr.py --feat synse --tasks 55 48 110 96 --low-shot --percentage 0.05
"""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
LAUNCH_DIR = os.getcwd()  # nesy_common changes cwd during import
FLORA_DIR = os.path.normpath(os.path.join(CMAP_DIR, '..', 'Flora'))
if FLORA_DIR not in sys.path:
    sys.path.insert(0, FLORA_DIR)
if CMAP_DIR not in sys.path:
    sys.path.insert(0, CMAP_DIR)

import nesy_common as C

DRIVE_OUT_CR = '/content/drive/MyDrive/BaoHuy/zeroshot/concept_map_step1'
DEFAULT_ANN = os.path.join(CMAP_DIR, 'concepts', 'ntu120_concept_annotations.json')
PKU_ANN = os.path.join(CMAP_DIR, 'concepts', 'pku51_concept_annotations.json')
FIXED_GZSL_CALIBRATION = 0.75

VARIANTS = {
    'gf_arb':        dict(center_clip=1, use_groups=1, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05),
    'gf_arb_b':      dict(center_clip=1, use_groups=1, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05, use_cross_debate=1, use_meta_arbiter=0),
    'gf_arb_c':      dict(center_clip=1, use_groups=1, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05, use_cross_debate=0, use_meta_arbiter=1),
    'gf_arb_bc':     dict(center_clip=1, use_groups=1, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05, use_cross_debate=1, use_meta_arbiter=1),
    'gf_novae':      dict(center_clip=1, use_groups=1, use_vae_latent=0, lambda_vae_c=0.0,  lambda_soft=0.0, arb_topk=5, arb_alpha=0.05),
    'gf_soft':       dict(center_clip=1, use_groups=1, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.2, arb_topk=5, arb_alpha=0.05),
    'gf_no_group':   dict(center_clip=1, use_groups=0, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05),
    'gf_uncentered': dict(center_clip=0, use_groups=0, use_vae_latent=1, lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05),
    'flora':         None,   # plain Flora Trainer
}

GF_EVAL_RE = re.compile(
    r'\[GF-EVAL\] Unseen Concept Head AUC=([\d.nan]+) \(AP=([\d.nan]+), n_prims=(\d+)\) \| '
    r'Seen-cov AUC=([\d.nan]+) \(\d+\), Unseen-only AUC=([\d.nan]+) \(\d+\) \| '
    r'IDF Concept-only ZSL=([\d.nan]+)%'
)
SWEEP_BEST_RE = re.compile(
    r'Best GZSL \(calibration(?:/gamma)? sweep, tuned on test\): S=([\d.]+)% U=([\d.]+)% '
    r'H=([\d.]+)% at calibration_factor=([\d.]+)'
)

FLORA_OVERRIDES = ('eval_class_chunk', 'test_batch_size', 'num_worker')


def run_dir_of(out_root, feat, variant, task, setting, seed, low_shot=False, percentage=None):
    parts = [out_root, feat]
    if low_shot:
        parts.append(f'lowshot{percentage:g}')
    parts += [variant, f'{task}_{setting}_seed{seed}']
    return os.path.join(*parts)


def concept_ann_for(task, ann):
    """PKU-MMD I needs its own 51-class annotations unless a custom file was given."""
    if task.startswith('pku51') and os.path.abspath(ann) == os.path.abspath(DEFAULT_ANN):
        if not os.path.exists(PKU_ANN):
            sys.exit(f'[cr] không thấy {PKU_ANN}: chạy python {CMAP_DIR}/concepts/build_pku51_concepts.py trước')
        return PKU_ANN
    return ann


def parse_gf_log(run_dir):
    if not C.run_done(run_dir, 'ZSL'):   # a run still in progress has partial accuracies only
        return None
    acc_list, tags = C.read_log(run_dir)
    if not acc_list:
        return None
    text = open(os.path.join(run_dir, 'run.log'), encoding='utf-8').read()
    m = GF_EVAL_RE.search(text)
    nan = float('nan')
    return {
        'best': max(acc_list),
        'last10': sum(acc_list[-10:]) / min(len(acc_list), 10),
        'head_auc': float(m.group(1)) if m else nan,
        'head_ap': float(m.group(2)) if m else nan,
        'seen_auc': float(m.group(4)) if m else nan,
        'unseen_auc': float(m.group(5)) if m else nan,
        'c_only_zsl': float(m.group(6)) if m else nan,
        'tags': {k: max(v) for k, v in tags.items()},
    }


def parse_gzsl(run_dir):
    """S / U / H at the best-H checkpoint, last-10 H, plus diagnostic calibration sweep."""
    if not C.run_done(run_dir, 'GZSL'):
        return None
    rows = C.read_gzsl_log(run_dir)
    if not rows:
        return None
    res = C.gzsl_stats(rows)
    text = open(os.path.join(run_dir, 'run.log'), encoding='utf-8').read()
    m = SWEEP_BEST_RE.search(text)
    res['sweep'] = tuple(float(x) for x in m.groups()) if m else None
    return res


def parse_gzsl_fixed(run_dir, calibration_factor=FIXED_GZSL_CALIBRATION):
    """Best H at one fixed threshold; require all 20 evaluations at that value."""
    if not C.run_done(run_dir, 'GZSL'):
        return None
    from select_gzsl_threshold import observations, ITERATIONS
    observed, _ = observations(Path(run_dir))
    rows = [(it, *values) for (cal, it), values in observed.items()
            if math.isclose(cal, calibration_factor, abs_tol=1e-8) and it in ITERATIONS]
    if {row[0] for row in rows} != ITERATIONS:
        return None
    res = C.gzsl_stats(sorted(rows))
    res.update(sweep=None, calibration_factor=calibration_factor)
    return res


def run_single(opts):
    os.chdir(FLORA_DIR)
    C.set_feat(opts.feat)
    import utils.utils as U

    task = C.SPLITS[opts.task][0]
    out_dir = run_dir_of(opts.out_root, opts.feat, opts.variant, task, opts.setting, opts.seed,
                         opts.low_shot, opts.percentage)
    if C.run_done(out_dir, opts.setting) and not opts.force:
        print(f'[skip] {out_dir}')
        return
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)   # Flora's logger appends; never mix two runs in one log
    os.makedirs(out_dir, exist_ok=True)

    flora_ov = dict(kg_mode='none', setting=opts.setting)
    if opts.setting == 'GZSL':
        flora_ov['calibration_factor'] = opts.calibration_factor
    for key in FLORA_OVERRIDES:
        if getattr(opts, key) is not None:
            flora_ov[key] = getattr(opts, key)
    if opts.low_shot:
        flora_ov.update(low_shot=True, percentage=opts.percentage)
    for kv in opts.flora_set:   # config sensitivity checks: KEY=VALUE, VALUE parsed as YAML
        import yaml
        key, value = kv.split('=', 1)
        flora_ov[key] = yaml.safe_load(value)

    if opts.variant == 'flora':
        from trainer import Trainer
        args = C.build_args(task, opts.seed, out_dir, flora_overrides=flora_ov)
        U.init_seed(args.seed)
        Trainer(args).train()
        return

    from trainer_cr import ConceptArbitratedTrainer
    vcfg = dict(VARIANTS[opts.variant])
    if opts.arb_alpha is not None:
        vcfg['arb_alpha'] = opts.arb_alpha
    if opts.arb_topk is not None:
        vcfg['arb_topk'] = opts.arb_topk
    if opts.use_b is not None:
        vcfg['use_cross_debate'] = opts.use_b
    if opts.use_c is not None:
        vcfg['use_meta_arbiter'] = opts.use_c
    if opts.debate_beta is not None:
        vcfg['debate_beta'] = opts.debate_beta
    if opts.meta_calib_samples is not None:
        vcfg['meta_calib_samples'] = opts.meta_calib_samples
    vcfg['concept_bank'] = os.path.abspath(opts.concept_bank)
    vcfg['concept_ann'] = os.path.abspath(concept_ann_for(task, opts.concept_ann))
    vcfg['concept_iters'] = opts.concept_iters
    vcfg['concept_lr'] = opts.concept_lr

    args = C.build_args(task, opts.seed, out_dir, flora_overrides=flora_ov, extra=vcfg)
    U.init_seed(args.seed)
    ConceptArbitratedTrainer(args).train()


def summarize(opts):
    rows = []
    zsl = opts.setting == 'ZSL'
    print(f'\n=== CODA (feat={opts.feat}, setting={opts.setting}'
          f'{f", low-shot {opts.percentage:g}" if opts.low_shot else ""}) ===')
    if zsl:
        hdr = (f'{"Variant":<14} {"Split":<6} {"Seed":>4} {"Paper":>6} {"Best":>7} {"Last10":>7} {"a=0":>7} '
               f'{"C-Only":>7} {"HeadAUC":>8} {"UnseenC":>8}')
    else:
        hdr = (f'{"Variant":<14} {"Split":<6} {"Seed":>4} {"S":>7} {"U":>7} {"H":>7} {"H-last10":>8} '
               f'sweep(tuned on test)')
    print(hdr)
    print('-' * len(hdr))
    for variant in opts.variants:
        for t in opts.tasks:
            task, _, paper = C.SPLITS[t]
            for s in opts.seeds:
                d = run_dir_of(opts.out_root, opts.feat, variant, task, opts.setting, s, opts.low_shot, opts.percentage)
                row = dict(feat=opts.feat, setting=opts.setting, low_shot=opts.percentage if opts.low_shot else '',
                           variant=variant, split=t, task=task, seed=s)
                if zsl:
                    res = parse_gf_log(d)
                    if not res:
                        print(f'{variant:<14} {t:<6} {s:>4}   (incomplete)')
                        continue
                    a0 = res['tags'].get('a=0.00', float('nan'))
                    row.update(paper=paper, best=res['best'], last10=res['last10'], a0=a0,
                               c_only=res['c_only_zsl'], head_auc=res['head_auc'], unseen_auc=res['unseen_auc'])
                    print(f'{variant:<14} {t:<6} {s:>4} {paper:6.1f} {res["best"]:7.2f} {res["last10"]:7.2f} '
                          f'{a0:7.2f} {res["c_only_zsl"]:7.2f} {res["head_auc"]:8.4f} {res["unseen_auc"]:8.4f}')
                else:
                    res = parse_gzsl_fixed(d, opts.calibration_factor)
                    if not res:
                        print(f'{variant:<14} {t:<6} {s:>4}   (incomplete)')
                        continue
                    sw = res['sweep']
                    row.update(S=res['best_seen'], U=res['best_unseen'], H=res['best_H'],
                               calibration_factor=res['calibration_factor'],
                               H_last10=res['last10_H'],
                               sweep_H=sw[2] if sw else '', sweep_cal=sw[3] if sw else '')
                    sw_s = f'H={sw[2]:.2f} (cal={sw[3]:.2f})' if sw else '-'
                    print(f'{variant:<14} {t:<6} {s:>4} {res["best_seen"]:7.2f} {res["best_unseen"]:7.2f} '
                          f'{res["best_H"]:7.2f} {res["last10_H"]:8.2f}  {sw_s}')
                rows.append(row)
    if rows:
        tag = f'_lowshot{opts.percentage:g}' if opts.low_shot else ''
        path = os.path.join(opts.out_root, opts.feat, f'summary_{opts.setting}{tag}.csv')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        old = []
        if os.path.exists(path):   # keep rows of other variants/splits from earlier calls
            keys = {(r['variant'], r['split'], str(r['seed'])) for r in rows}
            old = [r for r in csv.DictReader(open(path, encoding='utf-8'))
                   if (r['variant'], r['split'], r['seed']) not in keys]
        fields = list(dict.fromkeys(k for r in old + rows for k in r))
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(old + rows)
        print(f'-> {path}')


def main():
    ap = argparse.ArgumentParser(description='Group-Factorized CLIPConceptHead + Differential Top-K Arbitration')
    ap.add_argument('--feat', choices=list(C.FEAT_SPLITS), default='star')
    ap.add_argument('--setting', choices=['ZSL', 'GZSL'], default='ZSL')
    ap.add_argument('--calibration-factor', type=float, default=FIXED_GZSL_CALIBRATION,
                    help='fixed GZSL threshold; use a separate --out-root for threshold experiments')
    ap.add_argument('--tasks', '--splits', dest='tasks', nargs='+', default=['48', '110'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1])
    ap.add_argument('--variants', nargs='+', default=['gf_arb'])
    ap.add_argument('--out-root', '--out_dir', dest='out_root',
                    default=DRIVE_OUT_CR if os.path.isdir('/content/drive/MyDrive')
                    else os.path.join(CMAP_DIR, 'runs'))
    ap.add_argument('--concept-bank', default=os.path.join(CMAP_DIR, 'concepts', 'concept_bank_v1.json'))
    ap.add_argument('--concept-ann', default=DEFAULT_ANN,
                    help='per-class concept annotations; PKU-MMD I tasks switch to pku51_concept_annotations.json')
    ap.add_argument('--concept-iters', type=int, default=250)
    ap.add_argument('--concept-lr', type=float, default=5e-4)
    ap.add_argument('--arb-alpha', '--arb_alpha', dest='arb_alpha', type=float, default=None)
    ap.add_argument('--arb-topk', '--arb_topk', '--arb_top_k', dest='arb_topk', type=int, default=None)
    ap.add_argument('--use-b', '--use_b', dest='use_b', type=int, choices=[0, 1], default=None,
                    help='toggle Proposal B (Cross-Domain Differential Debate at GZSL gate; 0/1)')
    ap.add_argument('--use-c', '--use_c', dest='use_c', type=int, choices=[0, 1], default=None,
                    help='toggle Proposal C (Seen-fitted LOCO Adaptive GZSL Gate; 0/1)')
    ap.add_argument('--debate-beta', '--debate_beta', dest='debate_beta', type=float, default=None,
                    help='weight beta for Proposal B when C=0 (default 0.05)')
    ap.add_argument('--meta-calib-samples', '--meta_calib_samples', dest='meta_calib_samples', type=int, default=None,
                    help='max seen training samples used to fit LOCO GZSL Gate C (default 512)')
    ap.add_argument('--low-shot', action='store_true',
                    help='Flora low-shot training: keep --percentage of each seen class; runs go to <feat>/lowshot<p>/')
    ap.add_argument('--percentage', type=float, default=0.1)
    ap.add_argument('--eval-class-chunk', type=int, default=None,
                    help='classes evaluated together (GZSL NTU-120: 16 keeps VRAM ~8 GB)')
    ap.add_argument('--test-batch-size', type=int, default=None)
    ap.add_argument('--num-worker', type=int, default=None)
    ap.add_argument('--summary-only', action='store_true', help='only print/save the summary of finished runs')
    ap.add_argument('--flora-set', nargs='+', default=[], metavar='KEY=VALUE',
                    help='override Flora config keys (e.g. max_length=60 "mixed_weights=[1, 0.4]"); '
                         'use a separate --out-root so the default runs are not replaced')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--single', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--task', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--seed', type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument('--variant', default=None, help=argparse.SUPPRESS)
    opts = ap.parse_args()
    if opts.calibration_factor <= 0:
        ap.error('--calibration-factor must be positive')
    opts.out_root = os.path.abspath(os.path.join(LAUNCH_DIR, opts.out_root))

    if opts.single:
        run_single(opts)
        return

    C.set_feat(opts.feat)
    bad = [v for v in opts.variants if v not in VARIANTS]
    if bad:
        ap.error(f'unknown variants {bad}; choose from {list(VARIANTS)}')
    bad = [t for t in opts.tasks if t not in C.SPLITS]
    if bad:
        ap.error(f'--tasks {bad} không có với --feat {opts.feat}; chọn trong {list(C.SPLITS)}')

    if not opts.summary_only:
        os.chdir(FLORA_DIR)   # data paths in Flora configs are relative to Flora/
        for variant in opts.variants:
            for t in opts.tasks:
                task = C.SPLITS[t][0]
                if not os.path.exists(C.data_path(task)):
                    print(f'[thiếu feature] {os.path.join(FLORA_DIR, C.data_path(task))}: bỏ qua {variant} | {t}')
                    continue
                for s in opts.seeds:
                    run_dir = run_dir_of(opts.out_root, opts.feat, variant, task, opts.setting, s,
                                         opts.low_shot, opts.percentage)
                    if C.run_done(run_dir, opts.setting) and not opts.force:
                        print(f'[skip] {variant} | {t} | seed {s}')
                        continue
                    cmd = [
                        sys.executable, os.path.abspath(__file__),
                        '--single', '--feat', opts.feat, '--setting', opts.setting,
                        '--calibration-factor', str(opts.calibration_factor),
                        '--task', t, '--seed', str(s), '--variant', variant,
                        '--out-root', opts.out_root,
                        '--concept-bank', opts.concept_bank,
                        '--concept-ann', opts.concept_ann,
                        '--concept-iters', str(opts.concept_iters),
                        '--concept-lr', str(opts.concept_lr),
                        '--percentage', str(opts.percentage),
                    ]
                    for flag, key in (('--arb-alpha', 'arb_alpha'), ('--arb-topk', 'arb_topk'),
                                      ('--use-b', 'use_b'), ('--use-c', 'use_c'),
                                      ('--debate-beta', 'debate_beta'),
                                      ('--meta-calib-samples', 'meta_calib_samples'),
                                      ('--eval-class-chunk', 'eval_class_chunk'),
                                      ('--test-batch-size', 'test_batch_size'), ('--num-worker', 'num_worker')):
                        if getattr(opts, key) is not None:
                            cmd += [flag, str(getattr(opts, key))]
                    if opts.low_shot:
                        cmd.append('--low-shot')
                    if opts.flora_set:
                        cmd += ['--flora-set'] + opts.flora_set
                    if opts.force:
                        cmd.append('--force')
                    print(f'\n[run] {variant} | feat={opts.feat} | split={t} | seed={s} | {opts.setting}'
                          f'{f" | low-shot {opts.percentage:g}" if opts.low_shot else ""}', flush=True)
                    p = subprocess.run(cmd)
                    if p.returncode != 0:   # keep going: one OOM/crash must not stop the grid
                        print(f'[lỗi] {variant} | {t} | seed {s}: exit={p.returncode}', flush=True)

    summarize(opts)


if __name__ == '__main__':
    main()
