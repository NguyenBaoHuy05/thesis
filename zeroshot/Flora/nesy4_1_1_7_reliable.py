"""PRIZA with reliability-controlled COA-Fuse (standalone experiment).

Run from Flora, or pass this script's absolute path::

    python nesy4_1_1_7_reliable.py --tasks 48 110 --seeds 1 2 3 --no-baselines
    python nesy4_1_1_7_reliable.py --rel-confidence uniform --tasks 48 --no-baselines

Differences from nesy4_1_1_fuse.py:
* ambiguity is averaged over the nearest TEXT neighbours, not maximized globally;
* nearly parallel KG residuals are attenuated and norm restoration is capped;
* class KG weights are gated by primitive reliability measured using ONLY seen
  training class centroids and analytic leave-one-class-out predictions.

The auxiliary ridge probe uses require=+1, forbid=-1; absent rules are UNKNOWN,
not negatives. Ordered primitives are excluded: pooled features cannot certify
temporal order. Reliability is an empirical transfer proxy, not ground-truth
primitive annotation. The KG/fusion remains fixed; the probe is fitted once on
seen training data, with no test fitting or new end-to-end trainable module.
Both ZSL and GZSL use the existing runner. All method options enter a short run
fingerprint so ablations do not accidentally reuse another configuration's log.
"""

import argparse
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import nesy_common as C
from kg_semantics import PrimitiveKG
from nesy4_1_forbid import ForbidTrainer
from nesy4_1_1_fuse import prepare_seq_kg
from nesy4_seqkg import DST_PRIMS, DST_RULES


class SeenPrimitiveProbe:
    """Balanced kernel ridge on seen class centroids; exact class-LOO reliability."""

    def __init__(self, data, labels, seen, kg, ridge=0.1, min_side=2,
                 temperature=0.5, derive_neg=False, within_weight=0.0,
                 square_margin=True):
        if ridge <= 0 or min_side < 2 or temperature <= 0 or within_weight < 0:
            raise ValueError('probe-ridge/temperature must be > 0; probe-min-side >= 2; within_weight >= 0')
        x = np.asarray(data)
        labels = np.asarray(labels, dtype=np.int64)
        seen = np.asarray(seen, dtype=np.int64)
        if x.ndim != 2 or len(x) != len(labels) or not np.isfinite(x).all():
            raise ValueError('Primitive probe needs finite pooled features (N,D)')
        if not np.isin(labels, seen).all():
            raise ValueError('Primitive probe received a non-seen training label')
        centers, classes = [], []
        xn = None
        sigma_w = None
        if within_weight > 0:
            x64 = x.astype(np.float64)
            xn = x64 / np.maximum(np.linalg.norm(x64, axis=1, keepdims=True), 1e-8)
            sigma_w = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
        for c in seen:
            mask = labels == c
            if mask.any():
                values = x[mask]
                centers.append(values.mean(0, dtype=np.float64))
                classes.append(c)
                if sigma_w is not None:
                    centered = xn[mask] - xn[mask].mean(0, keepdims=True)
                    sigma_w += (centered.T @ centered) / len(centered)
        if not centers:
            raise ValueError('No seen training samples for primitive probe')
        centers = np.asarray(centers)
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
        # An unnormalized constant coordinate provides a regularized intercept.
        design = np.column_stack((centers, np.ones(len(centers))))
        eigvals = eigvecs = centers_u = None
        if sigma_w is not None:
            sigma_w /= len(classes)
            sigma_w = 0.5 * (sigma_w + sigma_w.T)
            eigvals, eigvecs = np.linalg.eigh(sigma_w)
            eigvals = np.maximum(eigvals, 0.0)
            centers_u = centers @ eigvecs
        prims = getattr(kg, 'prims', None)
        groups = {}
        two_person_idx = None
        if derive_neg and prims is not None:
            for idx_p, meta in enumerate(prims):
                pid = meta.get('id', '')
                if pid == 'inter.two_person':
                    two_person_idx = idx_p
                if pid.startswith('seq.'):
                    continue
                group = meta.get('exclusive_group')
                if group:
                    groups.setdefault(group, []).append(idx_p)
        self.coef = np.zeros((design.shape[1], len(kg.prim_ids)), np.float32)
        self.reliability = np.zeros(len(kg.prim_ids), np.float32)
        self.temperature = temperature
        self.square_margin = bool(square_margin)
        self.centers = centers.astype(np.float32)
        self.observed = np.zeros(len(kg.prim_ids), dtype=bool)
        for p, primitive in enumerate(kg.prim_ids):
            if primitive.startswith('seq.'):
                continue
            y = np.sign(kg.W[classes, p]).astype(np.float64)
            if derive_neg and prims is not None:
                meta = prims[p]
                group = meta.get('exclusive_group')
                if group:
                    peers = [q for q in groups.get(group, ()) if q != p]
                    if peers:
                        derived = (y == 0) & (kg.W[classes][:, peers] > 0).any(axis=1)
                        y[derived] = -1.0
                if (meta.get('part') == 'interaction'
                        and two_person_idx is not None and p != two_person_idx):
                    derived = (y == 0) & (kg.W[classes, two_person_idx] < 0)
                    y[derived] = -1.0
            known = y != 0
            target = y[known]
            np_, nn_ = int((target > 0).sum()), int((target < 0).sum())
            if min(np_, nn_) < min_side:
                continue
            # Each polarity contributes half of the total training weight.
            w = np.where(target > 0, len(target) / (2 * np_),
                         len(target) / (2 * nn_))
            root = np.sqrt(w)
            if within_weight > 0:
                m = len(target)
                inv_sqrt_d = 1.0 / np.sqrt(within_weight * m * eigvals + ridge)
                inv_sqrt_b = 1.0 / np.sqrt(ridge)
                z_tilde = np.column_stack((centers_u[known] * inv_sqrt_d,
                                           np.full(m, inv_sqrt_b)))
                weighted = z_tilde * root[:, None]
                matrix = weighted @ weighted.T + np.eye(m)
                inverse = np.linalg.solve(matrix, np.eye(m))
                alpha = inverse @ (root * target)
                theta_tilde = weighted.T @ alpha
                self.coef[:-1, p] = eigvecs @ (theta_tilde[:-1] * inv_sqrt_d)
                self.coef[-1, p] = theta_tilde[-1] * inv_sqrt_b
            else:
                z = design[known]
                weighted = z * root[:, None]
                matrix = weighted @ weighted.T + ridge * np.eye(len(target))
                inverse = np.linalg.solve(matrix, np.eye(len(target)))
                alpha = inverse @ (root * target)
                self.coef[:, p] = weighted.T @ alpha
            # Delete one entire class centroid, not one training example.
            loo = target - alpha / (np.diag(inverse) * root)
            balanced = 0.5 * ((loo[target > 0] > 0).mean()
                              + (loo[target < 0] < 0).mean())
            support = min(np_, nn_) / (min(np_, nn_) + min_side)
            self.reliability[p] = max(2 * balanced - 1, 0) * support
            self.observed[p] = True

    def evidence(self, features):
        """Return P(primitive present) and sample/primitive confidence (B,P)."""
        features = F.normalize(features.float().flatten(1), dim=-1)
        coeff = torch.as_tensor(self.coef, device=features.device)
        design = torch.cat((features, torch.ones_like(features[:, :1])), dim=-1)
        margin = design @ coeff
        probability = torch.sigmoid(margin / self.temperature)
        reliability = torch.as_tensor(self.reliability, device=features.device)
        centers = torch.as_tensor(self.centers, device=features.device)
        proximity = (features @ centers.T).amax(1).clamp(0, 1)
        confidence = reliability[None] * proximity[:, None]
        if self.square_margin:
            # A weak margin is uncertain even if class-LOO reliability is high.
            confidence = confidence * (2 * probability - 1).abs()
        return probability, confidence


def class_rule_confidence(kg, reliability):
    """Unsupported required primitives reduce confidence instead of disappearing."""
    required = (kg.W > 0).astype(np.float32)
    return (required @ reliability) / np.maximum(required.sum(1), 1)


def reliable_fusion(text, kg_term, text_similarity, rule_similarity, confidence,
                    *, beta=0.3, center=True, orthogonal=True, adaptive=True,
                    neighbors=5, clip=3.0, scale_max=3.0, residual_floor=0.05):
    """Pure tensor fusion helper, shared with tests; arithmetic stays in float32."""
    if (neighbors < 1 or beta < 0 or clip <= 0 or scale_max < 1
            or not 0 < residual_floor <= 1):
        raise ValueError('Invalid reliability fusion hyperparameters')
    dtype = text.dtype
    text, add = text.float(), kg_term.float()
    n = len(text)
    if center:
        add = add - add.mean(0, keepdim=True)
    retention = torch.ones(n, device=text.device)
    scale = torch.ones_like(retention)
    if orthogonal:
        centered_text = text - text.mean(0, keepdim=True)
        coef = (add * centered_text).sum(-1, keepdim=True)
        coef = coef / centered_text.square().sum(-1, keepdim=True).clamp_min(1e-8)
        residual = add - coef * centered_text
        original_norm = add.flatten(1).norm(dim=1)
        residual_norm = residual.flatten(1).norm(dim=1)
        ratio = residual_norm / original_norm.clamp_min(1e-8)
        retention = (ratio / residual_floor).clamp(0, 1)
        scale = (original_norm / residual_norm.clamp_min(1e-8)).clamp(max=scale_max)
        add = residual * scale[:, None, None]
    ambiguity = torch.ones(n, device=text.device)
    if adaptive and n > 1:
        off = ~torch.eye(n, dtype=torch.bool, device=text.device)

        def standardize(matrix):
            matrix = matrix.to(text.device).float()
            values = matrix[off]
            return (matrix - values.mean()) / values.std(unbiased=False).clamp_min(1e-8)

        ts = text_similarity.to(text.device).float()
        idx = ts.masked_fill(~off, float('-inf')).topk(min(neighbors, n - 1), 1).indices
        disagreement = (standardize(ts) - standardize(rule_similarity)).clamp_min(0)
        ambiguity = disagreement.gather(1, idx).mean(1)
        ambiguity = (ambiguity / ambiguity.mean().clamp_min(1e-8)).clamp(max=clip)
    confidence = torch.as_tensor(confidence, device=text.device, dtype=torch.float32)
    if confidence.shape != (n,) or not torch.isfinite(confidence).all():
        raise ValueError('Class confidence must be a finite vector of length n')
    weights = beta * ambiguity * confidence.clamp(0, 1) * retention
    result = text + weights[:, None, None] * add
    return result.to(dtype), dict(beta=weights, retention=retention, scale=scale)


FUSION_ARGS = [
    ('--forbid-lam', dict(type=float, default=1.0)),
    ('--forbid-order-only', dict(type=int, default=1, choices=[0, 1])),
    ('--fuse-center', dict(type=int, default=1, choices=[0, 1])),
    ('--fuse-orth', dict(type=int, default=1, choices=[0, 1])),
    ('--fuse-adaptive', dict(type=int, default=1, choices=[0, 1])),
    ('--fuse-clip', dict(type=float, default=3.0)),
    ('--rel-neighbors', dict(type=int, default=5, help='nearest text neighbours for ambiguity')),
    ('--rel-scale-max', dict(type=float, default=3.0, help='maximum residual norm restoration')),
    ('--rel-residual-floor', dict(type=float, default=0.05, help='attenuate residual ratios below this')),
    ('--rel-confidence', dict(default='seen', choices=['seen', 'uniform'], help='class-LOO reliability or ablation')),
    ('--probe-ridge', dict(type=float, default=0.1)),
    ('--probe-min-side', dict(type=int, default=2, help='minimum known seen classes per polarity')),
    ('--probe-temperature', dict(type=float, default=0.5)),
    ('--variant-tag', dict(default='', help=argparse.SUPPRESS)),
]


def prepare_reliable(opts):
    prepare_seq_kg(opts)
    # Paths and every method argument are included, but machine-specific run
    # directories/tasks/seeds are deliberately excluded from the variant name.
    keys = [flag[2:].replace('-', '_') for flag, _ in FUSION_ARGS
            if flag != '--variant-tag']
    keys += [k for k in vars(opts) if k.startswith('sample_')]
    keys += ['kg_beta', 'kg_prims', 'kg_rules', 'kg_compose_src', 'kg_compose_half',
             'kg_compose_at', 'kg_compose_idf', 'kg_learned_gate', 'total_iter',
             'align_iter', 'eval_iter', 'train_batch_size', 'test_batch_size',
             'eval_class_chunk']
    config = {key: getattr(opts, key, None) for key in keys}
    for key in ('kg_prims', 'kg_rules', 'sample_rule_data'):
        path = config.get(key)
        if path and os.path.isfile(path):
            if key.startswith('kg_'):
                with open(path, 'rb') as source:
                    config[key + '_sha256'] = hashlib.sha256(source.read()).hexdigest()
            else:
                stat = os.stat(path)
                config[key + '_stat'] = [stat.st_size, stat.st_mtime_ns]
    # The effective PKU KG and per-task raw sidecars can differ from the paths
    # before dataset substitution; bind those inputs as well.
    effective_inputs = {}
    for task, cfg_path, _ in C.SPLITS.values():
        paths = list(C.kg_for_task(task, opts.kg_prims, opts.kg_rules)) + [cfg_path]
        for path in paths:
            if os.path.isfile(path):
                with open(path, 'rb') as source:
                    effective_inputs[path] = hashlib.sha256(source.read()).hexdigest()
        raw_path = getattr(opts, 'sample_rule_data', '').format(task=task)
        if raw_path and os.path.isfile(raw_path):
            stat = os.stat(raw_path)
            effective_inputs[raw_path] = [stat.st_size, stat.st_mtime_ns]
    config['inputs'] = effective_inputs
    opts.variant_tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


class ReliableFuseTrainer(ForbidTrainer):
    def load_prototypes(self):
        super().load_prototypes()
        a = self.args
        if a.kg_compose_at != 'post' or a.kg_compose_half != 'both':
            raise ValueError('Reliable fusion requires compose-at=post, compose-half=both')
        sem = self.attuned_semantics
        kg_term = self.kg_info['signed'].to(sem.device, sem.dtype)
        kg_term = torch.cat([kg_term] * (sem.shape[-1] // kg_term.shape[-1]), dim=-1)
        text = sem - a.kg_beta * kg_term
        self.rule_kg = PrimitiveKG(a.kg_prims, a.kg_rules, len(sem), a.kg_forbid_weight)
        self.primitive_probe = None
        if a.rel_confidence == 'seen':
            self.ensure_primitive_probe()
            confidence = class_rule_confidence(self.rule_kg, self.primitive_probe.reliability)
        else:
            confidence = np.ones(len(sem), np.float32)
        self.attuned_semantics, stats = reliable_fusion(
            text, kg_term, self.text_similarity,
            torch.from_numpy(self.rule_kg.similarity()), confidence,
            beta=a.kg_beta, center=bool(a.fuse_center), orthogonal=bool(a.fuse_orth),
            adaptive=bool(a.fuse_adaptive), neighbors=a.rel_neighbors, clip=a.fuse_clip,
            scale_max=a.rel_scale_max, residual_floor=a.rel_residual_floor)
        b = stats['beta']
        self.logger.info(f'[reliable] confidence={a.rel_confidence}; '
                         f'class confidence mean={np.mean(confidence):.4f}; '
                         f'beta min/mean/max={b.min():.4f}/{b.mean():.4f}/{b.max():.4f}; '
                         f'max residual scale={stats["scale"].max():.3f}; '
                         f'attenuated classes={(stats["retention"] < 1).sum().item()}')
        self.logger.info('[reliable] options: ' + json.dumps({
            flag[2:].replace('-', '_'): getattr(a, flag[2:].replace('-', '_'))
            for flag, _ in FUSION_ARGS}, sort_keys=True))

    def ensure_primitive_probe(self):
        if self.primitive_probe is None:
            ds = self.data_loader['train'].dataset
            a = self.args
            self.primitive_probe = SeenPrimitiveProbe(
                ds.data, ds.label, self.seen_classes, self.rule_kg,
                a.probe_ridge, a.probe_min_side, a.probe_temperature)
            p = self.primitive_probe
            self.logger.info(f'[reliable] seen-only probe: {len(p.centers)} classes, '
                             f'{p.observed.sum()} supported primitives, '
                             f'{(p.reliability > 0).sum()} with positive class-LOO reliability; '
                             'no temporal-order claims from pooled features')
        return self.primitive_probe


if __name__ == '__main__':
    C.main('seqkg_reliable', ReliableFuseTrainer, method_args=FUSION_ARGS,
           prepare=prepare_reliable, defaults=dict(kg_prims=DST_PRIMS, kg_rules=DST_RULES),
           label_keys=[('variant_tag', 'v')])
