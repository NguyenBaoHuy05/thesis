"""Shared runner for the NeSy experiments on Flora (nesy1_logic.py ... nesy4_seqkg.py).

Each experiment file defines its method (usually a Trainer subclass) and calls `main(...)`.
`python nesyX.py` then:
  1. runs the plain-Flora baselines it compares against (none, compose), skipping finished runs;
  2. runs the method on every (split, seed);
  3. prints and saves a table of best / last10 ZSL accuracy and the gain over the baselines.

Run directories follow flora_nesy.ipynb, so baselines already trained there are reused:
  <out-root>/none/<task>_ZSL_seed<k>/run.log
  <out-root>/kg_compose_a0.5_b0.3/<task>_ZSL_seed<k>/run.log
  <out-root>/<method label>/<task>_ZSL_seed<k>/run.log

Every run is a separate subprocess (the same script with --single), so a crash or an OOM in one
run does not stop the grid, and CUDA memory is released between runs.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                      # Flora configs and data paths are relative to this folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Two feature sets, as in Flora's Table 1:
#   star  = STAR-based 1s-Shift-GCN features  (rows "Flora (Ours)")
#   synse = SynSE-based 4s-Shift-GCN features (rows "Flora (Ours)†"; Flora's ablations also use these)
# short name -> (task, Flora config with the split's hyper-parameters, ZSL top-1 Flora reports for that feature set)
FEAT_SPLITS = {
    'star': {
        '55':  ('ntu60_xsub_seen55_unseen5',    'configs/star/ntu60_xsub_unseen5.yaml',    85.8),
        '48':  ('ntu60_xsub_seen48_unseen12',   'configs/synse/ntu60_xsub_unseen12.yaml',  61.5),
        '110': ('ntu120_xsub_seen110_unseen10', 'configs/synse/ntu120_xsub_unseen10.yaml', 80.7),
        '96':  ('ntu120_xsub_seen96_unseen24',  'configs/synse/ntu120_xsub_unseen24.yaml', 64.1),
    },
    'synse': {
        '55':  ('ntu60_xsub_seen55_unseen5',    'configs/synse/ntu60_xsub_unseen5.yaml',   86.3),
        '48':  ('ntu60_xsub_seen48_unseen12',   'configs/synse/ntu60_xsub_unseen12.yaml',  65.3),
        '110': ('ntu120_xsub_seen110_unseen10', 'configs/synse/ntu120_xsub_unseen10.yaml', 79.6),
        '96':  ('ntu120_xsub_seen96_unseen24',  'configs/synse/ntu120_xsub_unseen24.yaml', 66.4),
    },
    # Flora's Table 3: SA-DVAE random splits with ST-GCN features. Flora reports only the mean over the
    # three splits (ZSL 88.6 / 71.2 / 71.6), so the per-split paper column is empty. PKU-MMD uses the KG of
    # kg_pku51.py (see kg_for_task).
    'sadave': {
        f'{n}s{k}': (f'{task}_sadave_split{k}', f'configs/sadave_random_split/{cfg}_split{k}.yaml', float('nan'))
        for n, task, cfg in (('55', 'ntu60_xsub_seen55_unseen5', 'ntu60_xsub_unseen5'),
                             ('110', 'ntu120_xsub_seen110_unseen10', 'ntu120_xsub_unseen10'),
                             ('46', 'pku51_xsub_seen46_unseen5', 'pku51_xsub_unseen5'))
        for k in (1, 2, 3)
    },
    # Flora's Table 13 (Appendix): PURLS challenging splits with Flora's 1s-Shift-GCN features (flora_features/).
    'hard': {
        '40': ('ntu60_xsub_seen40_unseen20',  'configs/purls_flora/ntu60_xsub_unseen20.yaml',  31.1),
        '30': ('ntu60_xsub_seen30_unseen30',  'configs/purls_flora/ntu60_xsub_unseen30.yaml',  35.7),
        '80': ('ntu120_xsub_seen80_unseen40', 'configs/purls_flora/ntu120_xsub_unseen40.yaml', 40.1),
        '60': ('ntu120_xsub_seen60_unseen60', 'configs/purls_flora/ntu120_xsub_unseen60.yaml', 29.0),
    },
    # Flora's Table 10 (Appendix): NTU-60 Xview and NTU-120 Xset with STAR features. Flora released only the
    # 55/5 Xview config; the others copy the Xsub config of the same split.
    'xview': {
        '55':  ('ntu60_xview_seen55_unseen5',   'configs/star/ntu60_xview_unseen5.yaml',  85.2),
        '48':  ('ntu60_xview_seen48_unseen12',  'configs/star/ntu60_xview_unseen12.yaml', 64.9),
        '110': ('ntu120_xset_seen110_unseen10', 'configs/star/ntu120_xset_unseen10.yaml', 76.0),
        '96':  ('ntu120_xset_seen96_unseen24',  'configs/star/ntu120_xset_unseen24.yaml', 63.7),
    },
    # Flora's Table 11 (Appendix): PKU-MMD I basic splits with STAR features (configs copy the released
    # STAR-SMIE PKU config). 'v' = Xview.
    'pku': {
        '46':  ('pku51_xsub_seen46_unseen5',   'configs/star/pku51_xsub_unseen5.yaml',   79.1),
        '39':  ('pku51_xsub_seen39_unseen12',  'configs/star/pku51_xsub_unseen12.yaml',  55.4),
        '46v': ('pku51_xview_seen46_unseen5',  'configs/star/pku51_xview_unseen5.yaml',  76.3),
        '39v': ('pku51_xview_seen39_unseen12', 'configs/star/pku51_xview_unseen12.yaml', 58.7),
    },
    # Flora's Table 12 (Appendix): STAR-SMIE random splits with Shift-GCN features. Flora reports only the
    # mean over the three splits (ZSL 85.1 NTU-60, 76.5 PKU-MMD I); splits 2-3 reuse the split-1 config.
    'starsmie': {
        f'{n}s{k}': (f'{task}_starsmie_split{k}', f'configs/starsmie_random_split/{cfg}_split{k}.yaml', float('nan'))
        for n, task, cfg in (('55', 'ntu60_xsub_seen55_unseen5', 'ntu60_xsub_unseen5'),
                             ('46', 'pku51_xsub_seen46_unseen5', 'pku51_xsub_unseen5'))
        for k in (1, 2, 3)
    },
}

# KG files of other datasets, keyed by the NTU file they replace (same vocabulary, own class rules)
KG_BY_DATASET = {
    'pku51': {'primitive_v2.json': 'primitive_v2.json', 'kg_rules_v2.json': 'kg_rules_pku51_v2.json',
              'primitive_v2seq.json': 'primitive_pku51seq.json', 'kg_rules_v2seq.json': 'kg_rules_pku51seq.json'},
}


def kg_for_task(task, prims, rules):
    """KG files to use for a task: unchanged for NTU, the dataset's own version otherwise."""
    swap = KG_BY_DATASET.get(task.split('_')[0])
    if swap is None:
        return prims, rules
    out = []
    for path in (prims, rules):
        base = os.path.basename(path)
        if base not in swap:
            raise ValueError(f'{task}: no {task.split("_")[0]} version of KG file {path}')
        out.append(os.path.join(os.path.dirname(path), swap[base]))
    return tuple(out)
FEAT = 'star'                       # set by main() from --feat
SPLITS = FEAT_SPLITS[FEAT]


def set_feat(feat):
    global FEAT, SPLITS
    FEAT, SPLITS = feat, FEAT_SPLITS[feat]


def data_path(task):
    """Feature file of a task. STAR files are named by task; SynSE files keep the name in Flora's synse config."""
    if FEAT == 'star':
        return f'skeleton_features/star_features/{task}.npz'
    import yaml
    cfg_path = next(v[1] for v in SPLITS.values() if v[0] == task)
    with open(cfg_path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)['data_path']
DRIVE_OUT = '/content/drive/MyDrive/BaoHuy/zeroshot/flora_nesy'
BASELINE_LABEL = {'none': 'none', 'compose': 'kg_compose_a0.5_b0.3'}   # names used by flora_nesy.ipynb

ZSL_RE = re.compile(r'Iter (\d+): ZSL Accuracy: ([\d.]+)%')
GZSL_RE = re.compile(r'Iter (\d+): Seen Accuracy: ([\d.]+)%\s+Unseen Accuracy: ([\d.]+)%\s+Harmonic Mean: ([\d.]+)%')
TAG_RE = re.compile(r'Iter (\d+): \[([^\]]+)\] ZSL Accuracy: ([\d.]+)%')   # extra accuracies a method logs


# ---------------------------------------------------------------- config

def build_args(task, seed, out_dir, flora_overrides=None, extra=None):
    """Flora args exactly as main.py builds them from the split's config, plus our overrides.
    flora_overrides: keys Flora's parser knows (kg_mode, kg_beta, ...). extra: method-only attributes."""
    import yaml
    import options
    cfg_path = next(v[1] for v in SPLITS.values() if v[0] == task)
    with open(cfg_path) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg.update(task_name=task, data_path=data_path(task), use_features=True,
               shiftgcn_checkpoint_path=None, clip_checkpoint_path='openai/clip-vit-large-patch14-336',
               num_worker=2, setting='ZSL', seed=seed, out_dir=out_dir)
    cfg.update(flora_overrides or {})
    parser = options.get_args_parser()
    known = {a.dest for a in parser._actions}
    bad = [k for k in cfg if k not in known]
    assert not bad, f'unknown Flora args: {bad}'
    parser.set_defaults(**cfg)
    args = parser.parse_args([])
    for k, v in (extra or {}).items():
        setattr(args, k, v)
    return args


# ---------------------------------------------------------------- logs

def run_done(run_dir, setting='ZSL'):
    log = os.path.join(run_dir, 'run.log')
    if not os.path.exists(log):
        return False
    text = open(log).read()
    expected = 'Best GZSL' if setting == 'GZSL' else 'Best ZSL'
    return expected in text


def read_log(run_dir):
    """(main ZSL accuracies per eval, {tag: accuracies per eval}) or (None, {})."""
    log = os.path.join(run_dir, 'run.log')
    if not os.path.exists(log):
        return None, {}
    text = open(log).read()
    main_acc = [float(m.group(2)) for m in ZSL_RE.finditer(text)]
    if not main_acc:
        # For GZSL, summary.csv's best/last10 columns refer to harmonic mean.
        main_acc = [float(m.group(4)) for m in GZSL_RE.finditer(text)]
    tags = {}
    for m in TAG_RE.finditer(text):
        tags.setdefault(m.group(2), []).append(float(m.group(3)))
    return (main_acc or None), tags


def read_gzsl_log(run_dir):
    """Return (iteration, seen, unseen, H) rows from a completed GZSL run."""
    log = os.path.join(run_dir, 'run.log')
    if not os.path.exists(log):
        return None
    rows = [(int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
            for m in GZSL_RE.finditer(open(log).read())]
    return rows or None


def gzsl_stats(rows):
    """Metrics at the highest-H checkpoint plus the final-ten evaluation mean."""
    _, seen, unseen, h = max(rows, key=lambda row: row[3])
    tail = rows[-10:]
    return dict(best_seen=seen, best_unseen=unseen, best_H=h,
                last10_seen=sum(row[1] for row in tail) / len(tail),
                last10_unseen=sum(row[2] for row in tail) / len(tail),
                last10_H=sum(row[3] for row in tail) / len(tail))


def stats(acc):
    return dict(best=max(acc), last10=sum(acc[-10:]) / len(acc[-10:]))


# ---------------------------------------------------------------- one run (inside the subprocess)

def run_single(trainer_cls, task, seed, run_dir, flora_overrides, extra):
    import utils.utils as utils
    os.makedirs(run_dir, exist_ok=True)
    args = build_args(task, seed, run_dir, flora_overrides, extra)
    utils.init_seed(seed)
    trainer = trainer_cls(args)
    trainer.train()


def spawn(argv, label, run_dir, setting='ZSL', force=False):
    if not force and run_done(run_dir, setting):
        print(f'[skip] {label}: completed')
        return
    if run_done(run_dir, setting):
        print(f'[skip] {label}: đã xong')
        return
    shutil.rmtree(run_dir, ignore_errors=True)   # Flora's logger appends; never mix two runs in one log
    os.makedirs(os.path.dirname(run_dir), exist_ok=True)
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.abspath(sys.argv[0])] + argv, capture_output=True, text=True)
    print(f'[{label}] exit={p.returncode}  {(time.time() - t0) / 60:.1f} phút', flush=True)
    if p.returncode != 0:
        print(p.stderr[-3000:], flush=True)
    else:
        keep = lambda l: 'Best ZSL' in l or 'primitive acc' in l or '[nesy' in l or \
            ('Iter 1200:' in l and 'ZSL Accuracy' in l)          # all Flora configs use total_iter = 1200
        tail = [l for l in p.stdout.splitlines() if keep(l)]
        print('\n'.join(tail[-14:]), flush=True)


# ---------------------------------------------------------------- the experiment grid

def main(name, trainer_cls, method_args=(), default_kg_mode='compose', label_keys=(), prepare=None,
         flora_from_method=None, defaults=None):
    """name: label prefix. trainer_cls: Trainer subclass running the method.
    method_args: [(flag, kwargs for add_argument)], attributes set on Flora args.
    label_keys: [(dest, short)] that go into the run-dir label.
    prepare(opts): optional, runs once in the parent before the grid (e.g. build a KG file).
    flora_from_method(opts) -> dict: extra Flora args derived from method options."""
    ap = argparse.ArgumentParser(description=f'{name} on Flora', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--feat', default='star', choices=list(FEAT_SPLITS),
                    help='skeleton features: star (1s-Shift-GCN), synse (4s-Shift-GCN, Flora†), '
                         'sadave (ST-GCN random), hard (Flora 1s-Shift-GCN PURLS splits), '
                         'xview (STAR NTU-60 Xview / NTU-120 Xset), pku (STAR PKU-MMD I), or starsmie (Shift-GCN random); '
                         'non-star runs go to <out-root>/<feat>/')
    ap.add_argument('--tasks', nargs='+', default=['48', '110'],
                    choices=sorted({k for splits in FEAT_SPLITS.values() for k in splits}),
                    help='splits to run (hard: 40 30 80 60; sadave: 55s1..55s3, 110s1..110s3, 46s1..46s3; '
                         'xview: 55 48 110 96; pku: 46 39 46v 39v; starsmie: 55s1..55s3, 46s1..46s3)')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1])
    out_default = DRIVE_OUT if os.path.isdir(os.path.dirname(DRIVE_OUT)) else os.path.join(HERE, 'output', 'nesy')
    ap.add_argument('--out-root', default=out_default)
    ap.add_argument('--setting', default='ZSL', choices=['ZSL', 'GZSL'],
                    help='Flora evaluation protocol; GZSL summaries use harmonic mean')
    ap.add_argument('--kg-mode', default=default_kg_mode, choices=['none', 'compose'],
                    help='semantic side under the method: Flora alone, or with compose')
    ap.add_argument('--kg-beta', type=float, default=0.3)
    ap.add_argument('--kg-compose-src', choices=['avg', 'text', 'mix'],
                    help='KG compose source; text encodes the class primitive sentence coherently; '
                         'mix = fixed 0.5 text + 0.5 IDF (Text+IDF without the learned gate)')
    ap.add_argument('--kg-compose-at', choices=['post'],
                    help='where to add compose semantics (learned gate currently supports post only)')
    ap.add_argument('--kg-compose-half', choices=['both', 'csv', 'llm'],
                    help='half of Flora semantic embedding that receives KG composition')
    ap.add_argument('--kg-compose-idf', action='store_true',
                    help='use inverse KG rule frequency when averaging primitive embeddings')
    ap.add_argument('--kg-learned-gate', action='store_true',
                    help='learn a per-class text-compose vs IDF-compose gate on seen classes')
    ap.add_argument('--kg-gate-hidden', type=int,
                    help='hidden width of the learned text/IDF compose gate')
    ap.add_argument('--kg-prims', default='kg/primitive_v2.json',
                    help='KG used by the method and by compose; nesy4_seqkg.py writes kg/primitive_v2seq.json')
    ap.add_argument('--kg-rules', default='kg/kg_rules_v2.json')
    ap.add_argument('--test-batch-size', type=int, help='override Flora evaluation batch size')
    ap.add_argument('--num-worker', type=int, help='override Flora DataLoader worker count')
    ap.add_argument('--eval-class-chunk', type=int,
                    help='classes evaluated together; 0 means all classes in one GPU batch')
    ap.add_argument('--train-batch-size', type=int, help='override Flora training batch size')
    ap.add_argument('--total-iter', type=int, help='override Flora total iterations')
    ap.add_argument('--align-iter', type=int, help='override Flora phase-1 iterations')
    ap.add_argument('--eval-iter', type=int, help='override Flora evaluation interval')
    ap.add_argument('--low-shot', action='store_true',
                    help='Flora low-shot training: keep --percentage of the training samples of each seen class; '
                         'runs go to <out-root>/lowshot<percentage>/')
    ap.add_argument('--percentage', type=float, default=0.1, help='fraction of training samples kept with --low-shot')
    ap.add_argument('--no-baselines', action='store_true', help='do not train missing none/compose baselines')
    ap.add_argument('--baselines', nargs='+', choices=['none', 'compose'], default=['none', 'compose'],
                    help='reference runs to train/reuse before the method; use --baselines compose for SeqKG Compose only')
    ap.add_argument('--rerun-baselines', action='store_true',
                    help='replace completed none/compose baseline runs, but keep the method run')
    ap.add_argument('--baselines-only', action='store_true',
                    help='only train none/compose (not the method) and print compose vs none per seed')
    ap.add_argument('--single', nargs=2, metavar=('TASK', 'SEED'), help=argparse.SUPPRESS)
    ap.add_argument('--baseline', choices=['none', 'compose'], help=argparse.SUPPRESS)
    ap.add_argument('--run-dir', help=argparse.SUPPRESS)
    for flag, kw in method_args:
        ap.add_argument(flag, **kw)
    if defaults:
        ap.set_defaults(**defaults)
    opts = ap.parse_args()
    set_feat(opts.feat)
    bad_tasks = [t for t in opts.tasks if t not in SPLITS]
    if bad_tasks:
        ap.error(f'--tasks {bad_tasks} không có với --feat {opts.feat}; chọn trong {list(SPLITS)}')
    method_dests = [ap._option_string_actions[flag].dest for flag, _ in method_args]
    extra = {d: getattr(opts, d) for d in method_dests}
    flora = dict(kg_mode=opts.kg_mode, kg_beta=opts.kg_beta, kg_prims=opts.kg_prims,
                 kg_rules=opts.kg_rules, setting=opts.setting)
    for key in ('kg_compose_src', 'kg_compose_at', 'kg_compose_half', 'kg_gate_hidden'):
        value = getattr(opts, key)
        if value is not None:
            flora[key] = value
    if opts.kg_compose_idf:
        flora['kg_compose_idf'] = True
    if opts.kg_learned_gate:
        flora['kg_learned_gate'] = True
    for key in ('train_batch_size', 'test_batch_size', 'num_worker', 'eval_class_chunk', 'total_iter', 'align_iter', 'eval_iter'):
        value = getattr(opts, key)
        if value is not None:
            flora[key] = value
    if opts.low_shot:
        flora.update(low_shot=True, percentage=opts.percentage)
    if flora_from_method:
        flora.update(flora_from_method(opts))

    # ---- inside a subprocess: one run
    if opts.single:
        task, seed = opts.single[0], int(opts.single[1])
        flora['kg_prims'], flora['kg_rules'] = kg_for_task(task, flora['kg_prims'], flora['kg_rules'])
        if opts.baseline:
            from trainer import Trainer
            baseline_flora = dict(flora)
            # Baselines must remain the original Flora variants.  Do not let
            # an experimental compose option (text/IDF/gate) leak into the
            # `compose` reference run.
            baseline_flora.update(kg_mode=opts.baseline,
                                  kg_compose_src='avg',
                                  kg_compose_idf=False,
                                  kg_learned_gate=False)
            run_single(Trainer, task, seed, opts.run_dir, baseline_flora, {})
        else:
            run_single(trainer_cls, task, seed, opts.run_dir, flora, extra)
        return

    # ---- parent: the grid
    if opts.feat != 'star':
        opts.out_root = os.path.join(opts.out_root, opts.feat)   # keep SynSE runs and baselines apart from STAR ones
    if opts.feat == 'pku':
        opts.out_root = os.path.join(opts.out_root, 'text_l30')  # do not reuse STAR basic runs with truncated text
    if opts.low_shot:
        opts.out_root = os.path.join(opts.out_root, f'lowshot{opts.percentage:g}')   # never mix with full-data runs
    feat_dir = os.path.dirname(data_path(SPLITS[opts.tasks[0]][0]))
    if not os.path.isdir(feat_dir):
        sys.exit(f'[nesy] không thấy {os.path.join(HERE, feat_dir)}: chưa chạy cell tải feature '
                 f'(cell đó tạo symlink star_features và synse_features; sau mỗi lần restart runtime phải chạy lại).')
    if prepare:
        prepare(opts)
    kg_tag = '' if opts.kg_prims.endswith('primitive_v2.json') else '_' + os.path.splitext(os.path.basename(opts.kg_prims))[0]
    compose_tag = ''
    if opts.kg_compose_src:
        compose_tag += f'_{opts.kg_compose_src}'
    if opts.kg_compose_idf:
        compose_tag += '_idf'
    if opts.kg_learned_gate:
        compose_tag += '_gate'
    label = name + ''.join(f'_{short}{getattr(opts, d)}' for d, short in label_keys) + f'_on-{opts.kg_mode}' + \
        (f'{opts.kg_beta}' if opts.kg_mode == 'compose' else '') + compose_tag + kg_tag
    print(f'[nesy] {label}  feat={opts.feat} tasks={opts.tasks} seeds={opts.seeds}  out={opts.out_root}', flush=True)
    passthrough = [a for a in sys.argv[1:]]
    for short in opts.tasks:
        task = SPLITS[short][0]
        if not os.path.exists(data_path(task)):
            print(f'[thiếu feature] {data_path(task)}: bỏ qua')
            continue
        for seed in opts.seeds:
            if not opts.no_baselines:
                for b in opts.baselines:
                    d = f'{opts.out_root}/{BASELINE_LABEL[b]}/{task}_{opts.setting}_seed{seed}'
                    spawn(passthrough + ['--single', task, str(seed), '--baseline', b, '--run-dir', d],
                          f'{b} {short} seed{seed}', d, opts.setting, force=opts.rerun_baselines)
            if opts.baselines_only:
                continue
            d = f'{opts.out_root}/{label}/{task}_{opts.setting}_seed{seed}'
            spawn(passthrough + ['--single', task, str(seed), '--run-dir', d], f'{label} {short} seed{seed}', d, opts.setting)
    if opts.baselines_only:
        summarize_baselines(opts)
    else:
        summarize(opts, label)


def summarize_baselines(opts):
    """compose vs none (Flora re-run), per split and seed, plus mean ± std over seeds."""
    if opts.setting == 'GZSL':
        return summarize_gzsl_baselines(opts)
    import pandas as pd
    rows = []
    for short in opts.tasks:
        task, _, paper = SPLITS[short]
        for seed in opts.seeds:
            st = {}
            for b in opts.baselines:
                acc, _ = read_log(f'{opts.out_root}/{BASELINE_LABEL[b]}/{task}_{opts.setting}_seed{seed}')
                st[b] = stats(acc) if acc else None
            if not (st.get('none') and st.get('compose')):
                continue
            rows.append(dict(split=short, seed=seed, paper=paper if opts.setting == 'ZSL' else float('nan'),
                             none_best=st['none']['best'], compose_best=st['compose']['best'],
                             none_last10=st['none']['last10'], compose_last10=st['compose']['last10'],
                             d_best=st['compose']['best'] - st['none']['best'],
                             d_last10=st['compose']['last10'] - st['none']['last10']))
    if not rows:
        print('[nesy] chưa có cặp none/compose nào xong')
        return
    df = pd.DataFrame(rows).round(2)
    out = f'{opts.out_root}/baselines_compose_vs_none.csv'
    df.to_csv(out, index=False)
    with pd.option_context('display.max_columns', 50, 'display.width', 250):
        print(df.to_string(index=False))
        g = df.drop(columns=['seed']).groupby('split', sort=False)
        agg = g.mean(numeric_only=True).round(2).join(g.std(numeric_only=True).round(2), rsuffix='_std')
        agg.insert(0, 'n_seeds', g.size())
        print('\nmean (và _std) qua seed:\n' + agg[['n_seeds', 'paper', 'none_best', 'none_best_std', 'compose_best', 'compose_best_std',
              'd_best', 'd_best_std', 'none_last10', 'compose_last10', 'd_last10', 'd_last10_std']].to_string())
    print(f'[nesy] saved {out}')


def summarize(opts, label):
    if opts.setting == 'GZSL':
        return summarize_gzsl(opts, label)
    import pandas as pd
    rows = []
    for short in opts.tasks:
        task, _, paper = SPLITS[short]
        for seed in opts.seeds:
            base = {}
            for b in opts.baselines:
                acc, _ = read_log(f'{opts.out_root}/{BASELINE_LABEL[b]}/{task}_{opts.setting}_seed{seed}')
                base[b] = stats(acc) if acc else None
            acc, tags = read_log(f'{opts.out_root}/{label}/{task}_{opts.setting}_seed{seed}')
            if not acc:
                continue
            s = stats(acc)
            row = dict(split=short, seed=seed, paper=paper if opts.setting == 'ZSL' else float('nan'),
                       best=s['best'], last10=s['last10'])
            for b in opts.baselines:
                row[f'd_best_vs_{b}'] = s['best'] - base[b]['best'] if base[b] else float('nan')
                row[f'd_last10_vs_{b}'] = s['last10'] - base[b]['last10'] if base[b] else float('nan')
            for t, a in tags.items():
                row[f'best[{t}]'] = max(a)
            rows.append(row)
    if not rows:
        print('[nesy] chưa có run nào xong')
        return
    df = pd.DataFrame(rows).round(2)
    out = f'{opts.out_root}/{label}/summary.csv'
    df.to_csv(out, index=False)
    with pd.option_context('display.max_columns', 50, 'display.width', 250):
        print(df.to_string(index=False))
        mean = df.drop(columns=['seed']).groupby('split', sort=False).mean(numeric_only=True).round(2)
        print('\nmean over seeds:\n' + mean.to_string())
    print(f'[nesy] saved {out}')


def summarize_gzsl_baselines(opts):
    """Compare GZSL baselines by H while retaining seen/unseen accuracy."""
    import pandas as pd
    rows = []
    for short in opts.tasks:
        task, _, _ = SPLITS[short]
        for seed in opts.seeds:
            values = {b: read_gzsl_log(f'{opts.out_root}/{BASELINE_LABEL[b]}/{task}_{opts.setting}_seed{seed}')
                      for b in opts.baselines}
            if not all(values.values()):
                continue
            row = dict(split=short, seed=seed)
            for b, value in values.items():
                s = gzsl_stats(value)
                row.update({f'{b}_best_S': s['best_seen'], f'{b}_best_U': s['best_unseen'], f'{b}_best_H': s['best_H']})
            if 'none' in values and 'compose' in values:
                row['d_best_H'] = row['compose_best_H'] - row['none_best_H']
            rows.append(row)
    if not rows:
        print('[nesy] chÆ°a cÃ³ cáº·p GZSL none/compose nÃ o xong')
        return
    df = pd.DataFrame(rows).round(2)
    out = f'{opts.out_root}/baselines_compose_vs_none_GZSL.csv'
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f'[nesy] saved {out}')


def summarize_gzsl(opts, label):
    """GZSL table with S/U/H at the best-H checkpoint and final-ten means."""
    import pandas as pd
    rows = []
    for short in opts.tasks:
        task, _, _ = SPLITS[short]
        for seed in opts.seeds:
            base = {b: read_gzsl_log(f'{opts.out_root}/{BASELINE_LABEL[b]}/{task}_{opts.setting}_seed{seed}')
                    for b in opts.baselines}
            method = read_gzsl_log(f'{opts.out_root}/{label}/{task}_{opts.setting}_seed{seed}')
            if method is None:
                continue
            s = gzsl_stats(method)
            row = dict(split=short, seed=seed,
                       best_S=s['best_seen'], best_U=s['best_unseen'], best_H=s['best_H'],
                       last10_S=s['last10_seen'], last10_U=s['last10_unseen'], last10_H=s['last10_H'])
            for b in opts.baselines:
                if base[b]:
                    ref = gzsl_stats(base[b])
                    row[f'd_best_H_vs_{b}'] = s['best_H'] - ref['best_H']
                    row[f'd_last10_H_vs_{b}'] = s['last10_H'] - ref['last10_H']
                else:
                    row[f'd_best_H_vs_{b}'] = float('nan')
                    row[f'd_last10_H_vs_{b}'] = float('nan')
            rows.append(row)
    if not rows:
        print('[nesy] chÆ°a cÃ³ GZSL run nÃ o xong')
        return
    df = pd.DataFrame(rows).round(2)
    out = f'{opts.out_root}/{label}/summary_GZSL.csv'
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f'[nesy] saved {out}')
