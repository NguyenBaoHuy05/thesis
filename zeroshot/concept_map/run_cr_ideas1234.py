"""Experimental runner for CODA Ideas 1-4 (isolated from baseline run_cr.py).

Ideas:
  - Idea 1 (--use-1): All-Pairs / Runoff Top-K Differential Debate
  - Idea 2 (--use-2): Top-K Multi-Timestep Flow-Matching Velocity Refinement
  - Idea 3 (--use-3): Axis-Balanced Zero-Sum Differential Tensor
  - Idea 4 (--use-4): Concept-Hard Negative Sampling in Phase 2 DiT

Fast 2-run full 16-combination sweep on ZSL (~4 min total on NTU-60 48/12):
  python zeroshot/concept_map/run_cr_ideas1234.py --feat star --setting ZSL --tasks 48 110 --variants base_diag i4_diag

Single custom combo:
  python zeroshot/concept_map/run_cr_ideas1234.py --feat star --setting ZSL --tasks 48 --variants i1234 --hard-neg-weight 0.5
"""
import argparse
import os
import shutil
import subprocess
import sys

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
LAUNCH_DIR = os.getcwd()
FLORA_DIR = os.path.normpath(os.path.join(CMAP_DIR, '..', 'Flora'))
if FLORA_DIR not in sys.path:
    sys.path.insert(0, FLORA_DIR)
if CMAP_DIR not in sys.path:
    sys.path.insert(0, CMAP_DIR)

import nesy_common as C
import run_cr as BASE

BASE_CFG = dict(
    center_clip=1, use_groups=1, use_vae_latent=1,
    lambda_vae_c=0.15, lambda_soft=0.0, arb_topk=5, arb_alpha=0.05,
)

VARIANTS_1234 = {
    # 1-run diagnostic presets: train once (I4=0 or I4=1) and evaluate ALL inference combos (000..111 + runoff)
    'base_diag': dict(BASE_CFG, use_1=0, use_2=0, use_3=0, use_4=0, diag_all=1),
    'i4_diag':   dict(BASE_CFG, use_1=0, use_2=0, use_3=0, use_4=1, diag_all=1),
    # Individual & combined presets
    'i1':        dict(BASE_CFG, use_1=1, use_2=0, use_3=0, use_4=0, diag_all=1),
    'i2':        dict(BASE_CFG, use_1=0, use_2=1, use_3=0, use_4=0, diag_all=1),
    'i3':        dict(BASE_CFG, use_1=0, use_2=0, use_3=1, use_4=0, diag_all=1),
    'i4':        dict(BASE_CFG, use_1=0, use_2=0, use_3=0, use_4=1, diag_all=1),
    'i123':      dict(BASE_CFG, use_1=1, use_2=1, use_3=1, use_4=0, diag_all=1),
    'i1234':     dict(BASE_CFG, use_1=1, use_2=1, use_3=1, use_4=1, diag_all=1),
}


def run_single(opts):
    os.chdir(FLORA_DIR)
    C.set_feat(opts.feat)
    import utils.utils as U

    task = C.SPLITS[opts.task][0]
    out_dir = BASE.run_dir_of(
        opts.out_root, opts.feat, opts.variant, task, opts.setting, opts.seed,
        opts.low_shot, opts.percentage,
    )
    if C.run_done(out_dir, opts.setting) and not opts.force:
        print(f'[skip] {out_dir}')
        return
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    flora_ov = dict(kg_mode='none', setting=opts.setting)
    if opts.setting == 'GZSL':
        flora_ov['calibration_factor'] = opts.calibration_factor
    for key in BASE.FLORA_OVERRIDES:
        if getattr(opts, key) is not None:
            flora_ov[key] = getattr(opts, key)
    if opts.low_shot:
        flora_ov.update(low_shot=True, percentage=opts.percentage)
    for kv in opts.flora_set:
        import yaml
        key, value = kv.split('=', 1)
        flora_ov[key] = yaml.safe_load(value)

    from trainer_cr_ideas1234 import Ideas1234Trainer
    vcfg = dict(VARIANTS_1234[opts.variant])
    for opt_k, cfg_k in (
        ('arb_alpha', 'arb_alpha'),
        ('arb_topk', 'arb_topk'),
        ('use_1', 'use_1'),
        ('use_2', 'use_2'),
        ('use_3', 'use_3'),
        ('use_4', 'use_4'),
        ('i1_mode', 'i1_mode'),
        ('mt_timesteps', 'mt_timesteps'),
        ('hard_neg_weight', 'hard_neg_weight'),
        ('diag_all', 'diag_all'),
    ):
        val = getattr(opts, opt_k)
        if val is not None:
            vcfg[cfg_k] = val
    vcfg['concept_bank'] = os.path.abspath(opts.concept_bank)
    vcfg['concept_ann'] = os.path.abspath(BASE.concept_ann_for(task, opts.concept_ann))
    vcfg['concept_iters'] = opts.concept_iters
    vcfg['concept_lr'] = opts.concept_lr

    args = C.build_args(task, opts.seed, out_dir, flora_overrides=flora_ov, extra=vcfg)
    U.init_seed(args.seed)
    Ideas1234Trainer(args).train()


def print_diag_tables(opts):
    """Echo the final ranked IDEAS-1234 summary block from each completed run.log."""
    for variant in opts.variants:
        for t in opts.tasks:
            task = C.SPLITS[t][0]
            for s in opts.seeds:
                d = BASE.run_dir_of(
                    opts.out_root, opts.feat, variant, task, opts.setting, s,
                    opts.low_shot, opts.percentage,
                )
                log_path = os.path.join(d, 'run.log')
                if not os.path.exists(log_path):
                    continue
                lines = open(log_path, encoding='utf-8').read().splitlines()
                start = next((i for i, ln in enumerate(lines) if '=== IDEAS-1234 ' in ln), None)
                if start is None:
                    continue
                print(f'\n--- {variant} | feat={opts.feat} | split={t} | seed={s} | {opts.setting} ---')
                for ln in lines[start:]:
                    # Strip timestamp prefix if present
                    idx = ln.find('INFO ')
                    print(ln[idx + 5:] if idx != -1 else ln)


def main():
    ap = argparse.ArgumentParser(description='CODA Experimental Runner: Ideas 1-4 (isolated)')
    ap.add_argument('--feat', choices=list(C.FEAT_SPLITS), default='star')
    ap.add_argument('--setting', choices=['ZSL', 'GZSL'], default='ZSL')
    ap.add_argument('--calibration-factor', type=float, default=BASE.FIXED_GZSL_CALIBRATION)
    ap.add_argument('--tasks', '--splits', dest='tasks', nargs='+', default=['48', '110'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1])
    ap.add_argument('--variants', nargs='+', default=['base_diag', 'i4_diag'])
    ap.add_argument('--out-root', '--out_dir', dest='out_root',
                    default=os.path.join(CMAP_DIR, 'runs_ideas1234'))
    ap.add_argument('--concept-bank', default=os.path.join(CMAP_DIR, 'concepts', 'concept_bank_v1.json'))
    ap.add_argument('--concept-ann', default=BASE.DEFAULT_ANN)
    ap.add_argument('--concept-iters', type=int, default=250)
    ap.add_argument('--concept-lr', type=float, default=5e-4)
    ap.add_argument('--arb-alpha', type=float, default=None)
    ap.add_argument('--arb-topk', type=int, default=None)
    # Independent toggles for Ideas 1, 2, 3, 4
    ap.add_argument('--use-1', type=int, choices=[0, 1], default=None,
                    help='Idea 1: All-Pairs / Runoff Top-K Differential Debate (0/1)')
    ap.add_argument('--i1-mode', choices=['allpairs', 'runoff'], default=None,
                    help='Idea 1 debate mode (default: allpairs)')
    ap.add_argument('--use-2', type=int, choices=[0, 1], default=None,
                    help='Idea 2: Multi-Timestep Top-K DiT Velocity Refinement (0/1)')
    ap.add_argument('--mt-timesteps', type=str, default=None,
                    help='Comma-separated timesteps for Idea 2 (default: 0.25,0.5,0.75)')
    ap.add_argument('--use-3', type=int, choices=[0, 1], default=None,
                    help='Idea 3: Axis-Balanced Zero-Sum Differential Tensor (0/1)')
    ap.add_argument('--use-4', type=int, choices=[0, 1], default=None,
                    help='Idea 4: Concept-Hard Negative Sampling in Phase 2 DiT (0/1)')
    ap.add_argument('--hard-neg-weight', type=float, default=None,
                    help='Mixing weight for hard negatives in Idea 4 (default: 0.5)')
    ap.add_argument('--diag-all', type=int, choices=[0, 1], default=None,
                    help='Evaluate all inference combos 000..111 + runoff on every eval (default: 1)')
    ap.add_argument('--low-shot', action='store_true')
    ap.add_argument('--percentage', type=float, default=0.1)
    ap.add_argument('--eval-class-chunk', type=int, default=None)
    ap.add_argument('--test-batch-size', type=int, default=None)
    ap.add_argument('--num-worker', type=int, default=None)
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--flora-set', nargs='+', default=[], metavar='KEY=VALUE')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--single', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--task', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--seed', type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument('--variant', default=None, help=argparse.SUPPRESS)
    opts = ap.parse_args()
    opts.out_root = os.path.abspath(os.path.join(LAUNCH_DIR, opts.out_root))

    if opts.single:
        run_single(opts)
        return

    C.set_feat(opts.feat)
    bad = [v for v in opts.variants if v not in VARIANTS_1234]
    if bad:
        ap.error(f'unknown variants {bad}; choose from {list(VARIANTS_1234)}')
    bad = [t for t in opts.tasks if t not in C.SPLITS]
    if bad:
        ap.error(f'--tasks {bad} không có với --feat {opts.feat}; chọn trong {list(C.SPLITS)}')

    if not opts.summary_only:
        os.chdir(FLORA_DIR)
        for variant in opts.variants:
            for t in opts.tasks:
                task = C.SPLITS[t][0]
                if not os.path.exists(C.data_path(task)):
                    print(f'[thiếu feature] {os.path.join(FLORA_DIR, C.data_path(task))}: bỏ qua {variant} | {t}')
                    continue
                for s in opts.seeds:
                    run_dir = BASE.run_dir_of(
                        opts.out_root, opts.feat, variant, task, opts.setting, s,
                        opts.low_shot, opts.percentage,
                    )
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
                    for flag, key in (
                        ('--arb-alpha', 'arb_alpha'), ('--arb-topk', 'arb_topk'),
                        ('--use-1', 'use_1'), ('--i1-mode', 'i1_mode'),
                        ('--use-2', 'use_2'), ('--mt-timesteps', 'mt_timesteps'),
                        ('--use-3', 'use_3'), ('--use-4', 'use_4'),
                        ('--hard-neg-weight', 'hard_neg_weight'), ('--diag-all', 'diag_all'),
                        ('--eval-class-chunk', 'eval_class_chunk'),
                        ('--test-batch-size', 'test_batch_size'), ('--num-worker', 'num_worker'),
                    ):
                        if getattr(opts, key) is not None:
                            cmd += [flag, str(getattr(opts, key))]
                    if opts.low_shot:
                        cmd.append('--low-shot')
                    if opts.flora_set:
                        cmd += ['--flora-set'] + opts.flora_set
                    if opts.force:
                        cmd.append('--force')
                    print(f'\n[run] {variant} | feat={opts.feat} | split={t} | seed={s} | {opts.setting}', flush=True)
                    p = subprocess.run(cmd)
                    if p.returncode != 0:
                        print(f'[lỗi] {variant} | {t} | seed {s}: exit={p.returncode}', flush=True)

    BASE.summarize(opts)
    print_diag_tables(opts)


if __name__ == '__main__':
    main()
