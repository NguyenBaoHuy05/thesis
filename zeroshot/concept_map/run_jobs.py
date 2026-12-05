"""Run a list of CODA (gf_arb) jobs in the given order, --jobs of them at once on the GPU.

Each job is FEAT:SPLIT (e.g. xview:55, pku:46v, sadave:110s1). Finished runs are skipped unless --force.
Each job's output: <out-root>/_jobs/<variant>_<feat>_<setting>_<split>.log ; progress: <out-root>/run_jobs.log

Usage: python run_jobs.py --setting GZSL --jobs 2 xview:55 xview:48 pku:46 ...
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
LAUNCH_DIR = os.getcwd()  # importing nesy_common changes cwd to Flora/
sys.path.insert(0, CMAP_DIR)
import run_cr as R  # noqa: E402
import nesy_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='ordered parallel CODA job queue')
    ap.add_argument('jobs_list', nargs='+', metavar='FEAT:SPLIT')
    ap.add_argument('--setting', choices=['ZSL', 'GZSL'], default='GZSL')
    ap.add_argument('--variant', default='gf_arb')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--test-batch-size', type=int, default=None)
    ap.add_argument('--eval-class-chunk', type=int, default=None)
    ap.add_argument('--num-worker', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out-root', default=os.path.join(CMAP_DIR, 'runs'))
    opts = ap.parse_args()
    opts.out_root = os.path.abspath(os.path.join(LAUNCH_DIR, opts.out_root))
    jobs = [tuple(j.split(':', 1)) for j in opts.jobs_list]
    for feat, split in jobs:
        assert split in C.FEAT_SPLITS[feat], f'{feat}:{split} unknown'

    job_dir = os.path.join(opts.out_root, '_jobs')
    os.makedirs(job_dir, exist_ok=True)
    log_path = os.path.join(opts.out_root, 'run_jobs.log')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    lock = threading.Lock()
    done = [0]

    def say(msg):
        line = f'==== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
        with lock:
            print(line, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(line + '\n')

    def result(feat, split):
        C.set_feat(feat)
        d = R.run_dir_of(opts.out_root, feat, opts.variant, C.SPLITS[split][0], opts.setting, opts.seed)
        if opts.setting == 'ZSL':
            r = R.parse_gf_log(d)
            return f'ZSL best {r["best"]:.2f}' if r else 'no result'
        r = R.parse_gzsl_fixed(d)
        return f'S {r["best_seen"]:.2f} U {r["best_unseen"]:.2f} H {r["best_H"]:.2f}' if r else 'no result'

    def run(job):
        feat, split = job
        name = f'{opts.variant}_{feat}_{opts.setting}_{split}'
        argv = [sys.executable, '-u', os.path.join(CMAP_DIR, 'run_cr.py'), '--single', '--feat', feat,
                '--setting', opts.setting, '--task', split, '--seed', str(opts.seed), '--variant', opts.variant,
                '--out-root', opts.out_root]
        if opts.force:
            argv.append('--force')
        for flag, value in (('--test-batch-size', opts.test_batch_size),
                            ('--eval-class-chunk', opts.eval_class_chunk),
                            ('--num-worker', opts.num_worker)):
            if value is not None:
                argv += [flag, str(value)]
        say(f'start {name}')
        t0 = time.time()
        with open(os.path.join(job_dir, f'{name}.log'), 'w', encoding='utf-8') as out:
            code = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=CMAP_DIR).returncode
        with lock:
            done[0] += 1
            k = done[0]
        status = result(feat, split) if code == 0 else f'FAILED exit={code} (see _jobs/{name}.log)'
        say(f'[{k}/{len(jobs)}] {name}  {(time.time() - t0) / 60:.1f} min  {status}')
        return code

    say(f'start queue: {len(jobs)} {opts.setting} jobs, {opts.jobs} parallel, '
        f'test_batch_size={opts.test_batch_size}, out={opts.out_root}')
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:   # jobs start in list order
        codes = list(pool.map(run, jobs))
    say(f'queue finished in {(time.time() - t0) / 60:.1f} min, failed: {sum(c != 0 for c in codes)}')


if __name__ == '__main__':
    main()
