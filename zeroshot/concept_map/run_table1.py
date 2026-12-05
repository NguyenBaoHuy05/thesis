"""Table 1 of PRIZM (tab:ntu-comparison) for CODA: NTU-60 / NTU-120 Xsub, splits 55/5 48/12 110/10 96/24,
ZSL + GZSL, STAR and SynSE (dagger) features, seed 1 -> 16 CODA runs, then table1.py builds the table.

Runs are independent processes (`run_cr.py --single`), --jobs of them at once on the GPU, longest first
(GZSL NTU-120 takes ~1 h, ZSL ~1 min). Each job's output: <out-root>/_jobs/<job>.log.

Default: every run is redone (--force), even if it already finished.
  --resume      keep finished runs (use after an interruption)
  --with-flora  also rerun plain Flora on the same GPU ("Flora (rerun)" rows; PRIZM's Table 1 uses paper numbers)
  --jobs N      parallel processes (default 4)
Log: <out-root>/run_table1.log ; table: <out-root>/table1.md and table1.tex

Usage: python run_table1.py [--jobs 4] [--resume] [--with-flora] [--seed 1] [--out-root DIR]
"""
import argparse
import datetime
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

CMAP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CMAP_DIR)
import run_cr as R  # noqa: E402
import nesy_common as C  # noqa: E402

SPLITS = ('55', '48', '110', '96')
COST = {('GZSL', '110'): 4, ('GZSL', '96'): 4, ('GZSL', '55'): 2, ('GZSL', '48'): 2}   # rough order, longest first


def main():
    ap = argparse.ArgumentParser(description='CODA Table 1 (NTU Xsub, ZSL + GZSL, STAR + SynSE), parallel')
    ap.add_argument('--jobs', type=int, default=4, help='runs at once on the GPU')
    ap.add_argument('--resume', action='store_true', help='keep finished runs instead of redoing them')
    ap.add_argument('--with-flora', action='store_true', help='also rerun plain Flora')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out-root', default=os.path.join(CMAP_DIR, 'runs'))
    ap.add_argument('--settings', nargs='+', default=['ZSL', 'GZSL'], choices=['ZSL', 'GZSL'])
    ap.add_argument('--feats', nargs='+', default=['star', 'synse'], choices=['star', 'synse'])
    ap.add_argument('--splits', nargs='+', default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument('--eval-class-chunk', type=int, default=16,
                    help='GZSL classes evaluated together (Flora default 16; smaller = less VRAM, slower)')
    ap.add_argument('--no-table', action='store_true', help='do not build table1.md at the end')
    opts = ap.parse_args()
    opts.out_root = os.path.abspath(opts.out_root)

    job_dir = os.path.join(opts.out_root, '_jobs')
    os.makedirs(job_dir, exist_ok=True)
    log_path = os.path.join(opts.out_root, 'run_table1.log')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    variants = ['flora', 'gf_arb'] if opts.with_flora else ['gf_arb']
    lock = threading.Lock()

    def say(msg):
        line = f'==== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
        with lock:
            print(line, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(line + '\n')

    def result(feat, setting, split, variant):
        C.set_feat(feat)
        d = R.run_dir_of(opts.out_root, feat, variant, C.SPLITS[split][0], setting, opts.seed)
        if setting == 'ZSL':
            r = R.parse_gf_log(d)
            return f'ZSL best {r["best"]:.2f}' if r else 'no result'
        r = R.parse_gzsl_fixed(d)
        return f'S {r["best_seen"]:.2f} U {r["best_unseen"]:.2f} H {r["best_H"]:.2f}' if r else 'no result'

    jobs = [(feat, setting, split, variant) for setting in opts.settings for feat in opts.feats
            for split in opts.splits for variant in variants]
    jobs.sort(key=lambda j: -COST.get((j[1], j[2]), 1))
    done = [0]

    def run(job):
        feat, setting, split, variant = job
        name = f'{variant}_{feat}_{setting}_{split}'
        argv = [sys.executable, '-u', os.path.join(CMAP_DIR, 'run_cr.py'), '--single', '--feat', feat,
                '--setting', setting, '--task', split, '--seed', str(opts.seed), '--variant', variant,
                '--out-root', opts.out_root]
        if setting == 'GZSL':
            argv += ['--eval-class-chunk', str(opts.eval_class_chunk)]   # only batching: same results
        if not opts.resume:
            argv.append('--force')
        say(f'start {name}')
        t0 = time.time()
        with open(os.path.join(job_dir, f'{name}.log'), 'w', encoding='utf-8') as out:
            code = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=CMAP_DIR).returncode
        with lock:
            done[0] += 1
            k = done[0]
        status = result(feat, setting, split, variant) if code == 0 else f'FAILED exit={code} (see _jobs/{name}.log)'
        say(f'[{k}/{len(jobs)}] {name}  {(time.time() - t0) / 60:.1f} min  {status}')
        return code

    say(f'start  out={opts.out_root}  seed={opts.seed}  variants={" ".join(variants)}  jobs={opts.jobs}  '
        f'force={not opts.resume}  runs={len(jobs)}')
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        codes = list(pool.map(run, jobs))
    say(f'all runs finished in {(time.time() - t0) / 60:.1f} min, failed: {sum(c != 0 for c in codes)}')
    if opts.no_table:
        return

    p = subprocess.run([sys.executable, os.path.join(CMAP_DIR, 'table1.py'), '--out-root', opts.out_root,
                        '--seed', str(opts.seed)], capture_output=True, text=True, encoding='utf-8', env=env)
    print(p.stdout + p.stderr)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(p.stdout + p.stderr)


if __name__ == '__main__':
    main()
