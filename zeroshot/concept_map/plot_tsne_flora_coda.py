"""Compare unseen VAE motion/text latent means of Flora and CODA on STAR.

Default: plot cached latents only. --train-missing explicitly enables Phase-1
training in separate processes. Encoders freeze in Phase 2, so flow training
is unnecessary for this latent-space visualization. Existing result runs are
never reused as output directories or overwritten.

Local: python plot_tsne_flora_coda.py --train-missing
Colab: !python zeroshot/concept_map/plot_tsne_flora_coda.py --train-missing
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
FLORA = ROOT.parent / 'Flora'
TASKS = {'55': 'ntu60_xsub_seen55_unseen5', '48': 'ntu60_xsub_seen48_unseen12',
         '110': 'ntu120_xsub_seen110_unseen10', '96': 'ntu120_xsub_seen96_unseen24'}
SPLIT_NAMES = {'55': '55/5', '48': '48/12', '110': '110/10', '96': '96/24'}
MODELS = ('flora', 'coda')


def cache_path(cache_dir, model_name, task_key, seed):
    return cache_dir / f'{model_name}_{task_key}_seed{seed}_anchors.npz'


def extract(task_key, model_name, cache_dir, seed, workers):
    import torch
    sys.path[:0] = [str(ROOT), str(FLORA)]
    import nesy_common as C
    import utils.utils as U
    from trainer import Trainer
    from trainer_cr import ConceptArbitratedTrainer
    from run_cr import VARIANTS

    os.chdir(FLORA)
    C.set_feat('star')
    target = cache_path(cache_dir, model_name, task_key, seed)
    if target.exists():
        print(f'[skip] {target}', flush=True)
        return
    # Keep failed attempts and all original experiment directories intact.
    import tempfile
    run_dir = Path(tempfile.mkdtemp(prefix=f'{model_name}_{task_key}_', dir=cache_dir))
    extra = dict(VARIANTS['gf_arb']) if model_name == 'coda' else {}
    extra.update(concept_iters=250, concept_lr=5e-4)
    args = C.build_args(TASKS[task_key], seed, str(run_dir),
                        dict(kg_mode='none', setting='ZSL', num_worker=workers), extra)
    U.init_seed(seed)
    trainer = (Trainer if model_name == 'flora' else ConceptArbitratedTrainer)(args)
    trainer.train_learning_phase()
    model = trainer.mapping_model
    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for motion, labels, *_ in trainer.zsl_loader:
            motion = motion.to(trainer.device, dtype=torch.float32, non_blocking=True)
            sk = motion.unsqueeze(1).expand(-1, args.max_length + 1, -1)
            _, mu, _ = model.motion_encoder(sk)
            zs.append(mu[:, 0].float().cpu().numpy())
            ys.append(labels.numpy())
        semantics = trainer.current_attuned_semantics()[trainer.unseen_classes]
        _, text_mu, _ = model.semantic_encoder(semantics)
        anchors = text_mu.mean(dim=1).float().cpu().numpy()
    dataset = trainer.zsl_loader.dataset
    np.savez_compressed(target, z=np.concatenate(zs), y=np.concatenate(ys),
                        sample_ids=np.asarray(dataset.sample_name),
                        unseen_classes=np.asarray(trainer.unseen_classes),
                        text_anchors=anchors,
                        model=model_name, task=TASKS[task_key], seed=seed,
                        phase1_iterations=args.align_iter, feature='star',
                        representation='motion_encoder_mu', run_dir=str(run_dir))
    print(f'[saved] {target}', flush=True)


def load_pair(cache_dir, task_key, seed):
    pair = {}
    for model in MODELS:
        path = cache_path(cache_dir, model, task_key, seed)
        with np.load(path, allow_pickle=False) as d:
            pair[model] = {key: d[key] for key in d.files}
        d = pair[model]
        if not np.isfinite(d['z']).all() or d['z'].ndim != 2:
            raise ValueError(f'{path}: invalid latent matrix')
        if d['text_anchors'].shape != (len(d['unseen_classes']), d['z'].shape[1]):
            raise ValueError(f'{path}: text anchor shape mismatch')
        if not np.isfinite(d['text_anchors']).all():
            raise ValueError(f'{path}: non-finite text anchors')
    for key in ('y', 'sample_ids', 'unseen_classes'):
        if not np.array_equal(pair['flora'][key], pair['coda'][key]):
            raise ValueError(f'{task_key}: models have different {key}')
    if pair['flora']['z'].shape != pair['coda']['z'].shape:
        raise ValueError(f'{task_key}: latent dimensions differ')
    return pair


def project(z, seed, perplexity):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import normalize
    # No labels enter normalization, PCA, or t-SNE.
    normalized = normalize(z, norm='l2')
    x = PCA(n_components=min(50, *normalized.shape), random_state=seed).fit_transform(normalized)
    import inspect
    iteration_key = 'max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
    tsne = TSNE(n_components=2, perplexity=perplexity, init='pca',
                learning_rate='auto', random_state=seed, **{iteration_key: 1500})
    xy = tsne.fit_transform(x)
    return xy, float(tsne.kl_divergence_)


def align_to_reference(reference, current, n_samples):
    """Rigid alignment on paired samples; reflection allowed, no scaling/warping."""
    ref_mean = reference[:n_samples].mean(axis=0)
    cur_mean = current[:n_samples].mean(axis=0)
    u, _, vt = np.linalg.svd((current[:n_samples] - cur_mean).T @
                            (reference[:n_samples] - ref_mean))
    rotation = u @ vt
    aligned = (current - cur_mean) @ rotation + ref_mean
    return aligned, rotation, ref_mean - cur_mean @ rotation


def write_summary(pairs, out_dir, seed, max_per_class):
    """Metrics in the original latent space, independent of the 2-D layout."""
    from sklearn.metrics import silhouette_score
    rows = []
    for task_key, pair in pairs.items():
        labels = pair['flora']['y']
        rng = np.random.default_rng(seed)
        keep = np.concatenate([np.sort(rng.permutation(np.flatnonzero(labels == c))[:max_per_class])
                               for c in np.unique(labels)])
        for model_name, d in pair.items():
            z = d['z'] / np.maximum(np.linalg.norm(d['z'], axis=1, keepdims=True), 1e-12)
            a = d['text_anchors'] / np.maximum(
                np.linalg.norm(d['text_anchors'], axis=1, keepdims=True), 1e-12)
            cos = z @ a.T
            correct_idx = np.array([int(np.flatnonzero(d['unseen_classes'] == c)[0]) for c in labels])
            correct_cos = cos[np.arange(len(labels)), correct_idx]
            wrong_cos = cos.copy()
            wrong_cos[np.arange(len(labels)), correct_idx] = -np.inf
            rows.append(dict(split=SPLIT_NAMES[task_key], model=model_name,
                             samples=len(labels), silhouette_samples=len(keep),
                             cosine_silhouette=float(silhouette_score(z[keep], labels[keep], metric='cosine')),
                             nearest_text_anchor_accuracy=100.0 * float(
                                 (d['unseen_classes'][cos.argmax(1)] == labels).mean()),
                             mean_correct_text_cosine=float(correct_cos.mean()),
                             mean_correct_vs_wrong_text_margin=float((correct_cos - wrong_cos.max(1)).mean())))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'tsne_flora_coda_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_pair(pair, task_key, out_dir, seed, max_per_class, perplexity, colors,
              reuse_projections=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import silhouette_score

    labels = pair['flora']['y']
    classes = np.unique(labels)
    rng = np.random.default_rng(seed)
    keep = np.concatenate([np.sort(rng.permutation(np.flatnonzero(labels == c))[:max_per_class])
                           for c in classes])
    sampled_labels = labels[keep]
    names = {row['class_id'] - 1: row['class_name'] for row in json.loads(
        (ROOT / 'concepts/ntu120_concept_annotations.json').read_text(encoding='utf-8'))}
    plt.rcParams['font.family'] = 'serif'
    legend_rows = int(np.ceil((len(classes) + 1) / 3))
    height = 4.4 + 0.24 * legend_rows
    fig, axes = plt.subplots(1, 2, figsize=(9.2, height))
    fig.subplots_adjust(bottom=(0.4 + legend_rows * 0.24) / height,
                        wspace=0.06, top=1 - 0.5 / height)
    metadata = {'split': SPLIT_NAMES[task_key], 'feature': 'STAR', 'seed': seed,
                'representation': 'Joint skeleton/text VAE means, L2 normalization, PCA-50 then t-SNE',
                'alignment': 'CODA rigidly aligned to Flora on paired skeleton samples; reflection allowed; no scaling',
                'perplexity': perplexity, 'tsne_iterations': 1500,
                'selection': 'same random subset per class for both models',
                'samples': len(keep), 'max_per_class': max_per_class, 'models': {}}
    embeddings = {'sample_indices': keep, 'labels': sampled_labels, 'anchor_classes': classes}
    projected = {}
    base = out_dir / f'fig_tsne_flora_coda_{task_key}'
    if reuse_projections:
        old_meta = json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
        if old_meta['seed'] != seed or old_meta['perplexity'] != perplexity:
            raise ValueError('Cached projection parameters differ')
        with np.load(base.with_suffix('.npz'), allow_pickle=False) as old:
            for key in ('sample_indices', 'labels', 'anchor_classes'):
                if not np.array_equal(old[key], embeddings[key]):
                    raise ValueError(f'Cached projection {key} differs')
            for model_name in MODELS:
                projected[model_name] = (
                    np.concatenate([old[f'{model_name}_xy'], old[f'{model_name}_text_xy']]),
                    old_meta['models'][model_name]['tsne_kl_divergence'])
            for key in ('coda_raw_xy', 'alignment_rotation', 'alignment_translation'):
                embeddings[key] = old[key]
    else:
        for model_name in MODELS:
            d = pair[model_name]
            anchor_order = [int(np.flatnonzero(d['unseen_classes'] == c)[0]) for c in classes]
            vectors = np.concatenate([d['z'][keep], d['text_anchors'][anchor_order]])
            projected[model_name] = project(vectors, seed, perplexity)
        aligned, rotation, translation = align_to_reference(
            projected['flora'][0], projected['coda'][0], len(keep))
        embeddings['coda_raw_xy'] = projected['coda'][0]
        embeddings['alignment_rotation'] = rotation
        embeddings['alignment_translation'] = translation
        projected['coda'] = aligned, projected['coda'][1]
    all_xy = np.concatenate([v[0] for v in projected.values()])
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    center, half_span = (lo + hi) / 2, (hi - lo).max() * 0.55
    for ax, model_name in zip(axes, MODELS):
        z = pair[model_name]['z'][keep]
        xy, kl = projected[model_name]
        sample_xy, anchor_xy = xy[:len(keep)], xy[len(keep):]
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_aspect('equal', adjustable='box')
        annotations = []
        for j, c in enumerate(classes):
            pts = sample_xy[sampled_labels == c]
            ax.scatter(pts[:, 0], pts[:, 1], s=6, color=colors[int(c)],
                       alpha=0.55, linewidths=0, rasterized=True)
            ax.scatter(*anchor_xy[j], marker='*', s=150, color=colors[int(c)],
                       edgecolors='#151515', linewidths=0.8, zorder=10)
            ann = ax.annotate(str(int(c) + 1), anchor_xy[j], xytext=(7, 7),
                              textcoords='offset points', fontsize=7, color='#151515',
                              zorder=11, bbox=dict(facecolor='white', edgecolor='none',
                                                  alpha=0.8, pad=0.3),
                              arrowprops=dict(arrowstyle='-', linewidth=0.4, color='#555555'))
            annotations.append(ann)
        ax.set_title(f'{"Flora" if model_name == "flora" else "CODA"}  |  {SPLIT_NAMES[task_key]}',
                     fontsize=12, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        # Move labels only; keep every anchor and sample at its computed location.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        occupied = []
        offsets = [(7, 7), (7, -15), (-20, 7), (-20, -15),
                   (14, 18), (14, -25), (-28, 18), (-28, -25)]
        for ann in annotations:
            for offset in offsets:
                ann.set_position(offset)
                box = ann.get_window_extent(renderer).expanded(1.1, 1.1)
                if not any(box.overlaps(other) for other in occupied):
                    break
            occupied.append(box)
        for spine in ax.spines.values():
            spine.set_color('#cbd5e1')
        embeddings[f'{model_name}_xy'] = sample_xy
        embeddings[f'{model_name}_text_xy'] = anchor_xy
        metadata['models'][model_name] = {
            'cosine_silhouette_original_latent': float(silhouette_score(z, sampled_labels, metric='cosine')),
            'tsne_kl_divergence': kl,
            'phase1_iterations': int(pair[model_name]['phase1_iterations']),
            'source_run': str(pair[model_name]['run_dir'])}
    handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=6,
                          color=colors[int(c)], label=f'{int(c)+1}: {names[int(c)]}') for c in classes]
    handles.append(plt.Line2D([], [], marker='*', linestyle='', markersize=10,
                              color='white', markeredgecolor='#151515', label='Text anchor (class ID)'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.015), columnspacing=1.7)
    for ext in ('pdf', 'png'):
        fig.savefig(base.with_suffix(f'.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    np.savez_compressed(base.with_suffix('.npz'), **embeddings)
    base.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'[figure] {base}.png', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'runs_tsne')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'manuscript')
    parser.add_argument('--tasks', nargs='+', choices=list(TASKS), default=['55', '48'])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--max-per-class', type=int, default=250)
    parser.add_argument('--perplexity', type=float, default=30)
    parser.add_argument('--num-worker', type=int, default=2)
    parser.add_argument('--train-missing', action='store_true')
    parser.add_argument('--reuse-projections', action='store_true',
                        help='redraw existing 2-D projections without rerunning t-SNE')
    parser.add_argument('--extract', choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.cache_dir = args.cache_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if args.extract:
        extract(args.tasks[0], args.extract, args.cache_dir, args.seed, args.num_worker)
        return
    missing = [(task, model) for task in args.tasks for model in MODELS
               if not cache_path(args.cache_dir, model, task, args.seed).exists()]
    if missing and not args.train_missing:
        parser.error(f'Missing latent caches: {missing}. Supply caches or use --train-missing to train Phase 1.')
    for task, model in missing:
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--tasks', task,
               '--extract', model, '--cache-dir', str(args.cache_dir),
               '--seed', str(args.seed), '--num-worker', str(args.num_worker)]
        print(f'[Phase 1] {model} / {task}', flush=True)
        subprocess.run(cmd, check=True)
    import matplotlib.pyplot as plt
    pairs = {task: load_pair(args.cache_dir, task, args.seed) for task in args.tasks}
    all_classes = sorted({int(c) for pair in pairs.values() for c in pair['flora']['y']})
    color_order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    palette = [plt.get_cmap(name)(i) for name in ('tab20', 'tab20b', 'tab20c') for i in color_order]
    colors = {c: palette[i % len(palette)] for i, c in enumerate(all_classes)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(pairs, args.out_dir, args.seed, args.max_per_class)
    for task, pair in pairs.items():
        plot_pair(pair, task, args.out_dir, args.seed, args.max_per_class, args.perplexity, colors,
                  reuse_projections=args.reuse_projections)


if __name__ == '__main__':
    main()
