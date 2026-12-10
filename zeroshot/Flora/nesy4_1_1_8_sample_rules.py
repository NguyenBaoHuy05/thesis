"""PRIZA: confidence-weighted rule correction for EACH test sample.

Training/semantic fusion is the original COA-Fuse; only inference is changed.
Two evidence sources are explicit, never silently substituted:

  feature (default): seen-only class-centroid primitive probe. Works with the
    existing pooled feature NPZs. Require/forbid supervision only, unknown rules
    ignored, confidence from class-LOO prediction. DOES NOT measure time/order.
  raw: soft geometric primitive proxies and strict temporal transitions on raw
    NTU-format skeletons. Unsupported primitives have ZERO confidence. This is
    an initial geometric subset, not an implementation of all 82 definitions.

Examples (from Flora)::

    python nesy4_1_1_8_sample_rules.py --tasks 48 110 --seeds 1 2 3 --no-baselines
    python nesy4_1_1_8_sample_rules.py --sample-strength 0 --tasks 48 --no-baselines
    python nesy4_1_1_8_sample_rules.py --sample-source raw --tasks 48 --no-baselines \
        --sample-rule-data "data/rules/{task}.npz"

Raw sidecar contract (NO label-based matching): zsl_skeleton / gzsl_skeleton,
shape (N,3,T,25,M) or flattened (N,T,150), in exactly the corresponding feature
NPZ row order. Mandatory zsl_feature_sha256 / gzsl_feature_sha256 arrays bind
each row to its pooled feature. Generate these with feature_fingerprints() below
AFTER aligning skeletons by original sample IDs. Do not align using labels.
Optional zsl_lengths / gzsl_lengths remove trailing padding/repeated last poses.
Skeleton coordinates must retain anatomy, with +Y up. Local L is median
root-to-spine-shoulder distance. --sample-forward-sign controls handedness.

Scores: -z(MSE) + strength * R(x,c), within the DiT top-k (0=all). R is a bounded,
confidence-weighted require - forbid + temporal score; it is NOT z-scored, so
tiny evidence cannot become a large correction. GZSL retains Flora's original
seen/unseen ratio gate and reranks within the selected pool. Strength=0 exactly
recovers the same inference draw's baseline. No test labels enter rule scoring,
confidence fitting, calibration or hyperparameter selection. Logs report paired
base/corrected accuracy, fixes, regressions and coverage, without a test grid.
"""

import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import nesy_common as C
from kg_semantics import PrimitiveKG
from nesy4_1_1_fuse import FuseTrainer
from nesy4_1_1_7_reliable import (
    FUSION_ARGS, SeenPrimitiveProbe, prepare_reliable,
)
from nesy4_seqkg import DST_PRIMS, DST_RULES


def feature_fingerprints(features):
    """Stable row identities for float32 pooled features; no labels involved."""
    return np.asarray([
        hashlib.sha256(np.asarray(row, dtype='<f4').tobytes(order='C')).hexdigest()
        for row in features
    ], dtype='U64')


def ordered_transition(first, second, gap=1):
    """Strongest fuzzy a-before-b match minus b-before-a (strict frame order)."""
    first, second = np.asarray(first), np.asarray(second)
    if len(first) <= gap:
        return 0.0

    def before(a, b):
        prior = np.maximum.accumulate(a)[:-gap]
        return np.minimum(prior, b[gap:]).max(initial=0.0)

    return float(before(first, second) - before(second, first))


def geometric_evidence(skeleton, primitive_ids, *, softness=0.05,
                       forward_sign=1, order_gap=0.05, length=None):
    """Single raw sequence -> probability/confidence over the KG vocabulary.

    Geometric proxies currently cover hand heights/contact zones, elbow angle,
    hand proximity and second-person presence; seq.a>b is supported only when
    BOTH endpoints have geometric detectors. No eval() of definition strings.
    """
    x = np.asarray(skeleton, dtype=np.float64)
    if x.ndim == 2 and x.shape[-1] == 150:
        x = x.reshape(len(x), 2, 25, 3).transpose(3, 0, 2, 1)
    if x.ndim != 4 or x.shape[0] != 3 or x.shape[2] != 25 or x.shape[3] < 1:
        raise ValueError('Raw skeleton must have shape (3,T,25,M) or (T,150)')
    if softness <= 0 or not 0 <= order_gap < 1 or forward_sign not in (-1, 1):
        raise ValueError('Invalid geometric evidence hyperparameters')
    if length is not None:
        if int(length) != length or not 0 <= int(length) <= x.shape[1]:
            raise ValueError('Invalid raw sequence length')
        x = x[:, :int(length)]
    probability = np.full(len(primitive_ids), 0.5, np.float32)
    confidence = np.zeros(len(primitive_ids), np.float32)
    if x.shape[1] == 0:
        return probability, confidence
    # (T,M,V,3); joint-level missingness is retained, never filled as a pose.
    points = x.transpose(1, 3, 2, 0)
    valid = np.isfinite(points).all(-1) & (np.linalg.norm(np.nan_to_num(points), axis=-1) > 1e-8)
    points = np.nan_to_num(points)
    tracked = valid.sum(-1) >= 8
    frame_valid = tracked.any(1)
    if not frame_valid.any():
        return probability, confidence
    # Trim outer zero padding but retain INTERNAL tracking gaps. Removing these
    # gaps would incorrectly make the temporal detector see continuous evidence.
    active = np.flatnonzero(frame_valid)
    recording = slice(int(active[0]), int(active[-1]) + 1)
    points, valid, tracked = points[recording], valid[recording], tracked[recording]
    actor = int(tracked.sum(0).argmax())
    p, v = points[:, actor], valid[:, actor]
    # A centered root at the coordinate origin can still be valid.
    v[:, 0] |= tracked[:, actor]
    scale_valid = v[:, 0] & v[:, 20]
    scales = np.linalg.norm(p[:, 20] - p[:, 0], axis=-1)
    usable = scale_valid & (scales > 1e-6)
    if not usable.any():
        return probability, confidence
    scale = float(np.median(scales[usable]))
    p = p / scale
    width = np.linalg.norm(p[:, 8] - p[:, 4], axis=-1)
    lateral = p[:, 8] - p[:, 4]
    lateral[:, 1] = 0
    lateral_norm = np.linalg.norm(lateral, axis=-1)
    lateral = lateral / np.maximum(lateral_norm[:, None], 1e-8)
    forward = forward_sign * np.cross(lateral, np.array([0., 1., 0.]))
    orientation_valid = v[:, 4] & v[:, 8] & (lateral_norm > 1e-6)
    series, masks = {}, {}

    def high(value, threshold):
        return 1 / (1 + np.exp(-np.clip((value - threshold) / softness, -40, 40)))

    def low(value, threshold):
        return high(-value, -threshold)

    def register(name, value, joints, mask=None):
        good = v[:, joints].all(1)
        if mask is not None:
            good &= mask
        series[name] = np.asarray(value).clip(0, 1) * good
        masks[name] = good

    hands = p[:, [7, 11]]
    hand_y = hands[:, :, 1]
    highest, lowest = hand_y.max(1), hand_y.min(1)
    register('hand.below_hip', low(highest, p[:, 0, 1]), [0, 7, 11])
    register('hand.torso_level', high(highest, p[:, 0, 1]) * low(highest, p[:, 20, 1]), [0, 7, 11, 20])
    register('hand.head_level', high(highest, p[:, 20, 1]) * low(highest, p[:, 3, 1] + .15), [3, 7, 11, 20])
    register('hand.above_head', high(highest, p[:, 3, 1] + .15), [3, 7, 11])
    register('both_hands.above_head', high(lowest, p[:, 3, 1] + .1), [3, 7, 11])
    offset = hands - p[:, None, 1]
    depth = np.einsum('thd,td->th', offset, forward)
    side = np.abs(np.einsum('thd,td->th', offset, lateral))
    behind = low(depth, -.15) * low(side, width[:, None])
    register('hand.behind_torso', behind.max(1), [1, 4, 7, 8, 11], orientation_valid)
    face_offset = hands - p[:, None, 3]
    face_dist = np.linalg.norm(face_offset, axis=-1)
    face_depth = np.einsum('thd,td->th', face_offset, forward)
    face_side = np.abs(np.einsum('thd,td->th', face_offset, lateral))
    register('hand.at_face', (low(face_dist, .35) * high(face_depth, 0) * low(face_side, .15)).max(1),
             [3, 4, 7, 8, 11], orientation_valid)
    register('hand.at_head_side', (low(face_dist, .35) * high(face_side, .15)).max(1),
             [3, 4, 7, 8, 11], orientation_valid)
    register('hand.at_head_top', (low(face_dist, .4) * high(hand_y, p[:, None, 3, 1] + .05)).max(1),
             [3, 7, 11])
    neck_dist = np.linalg.norm(hands - p[:, None, 2], axis=-1)
    register('hand.at_neck', low(neck_dist.min(1), .2) * (1 - series['hand.at_face']),
             [2, 3, 4, 7, 8, 11], orientation_valid)
    hip_dist = np.linalg.norm(hands[:, :, None] - p[:, None, [12, 16]], axis=-1).min((1, 2))
    register('hand.at_hip', low(hip_dist, .25), [7, 11, 12, 16])
    foot_dist = np.linalg.norm(hands[:, :, None] - p[:, None, [14, 15, 18, 19]], axis=-1).min((1, 2))
    register('hand.at_foot', low(foot_dist, .3), [7, 11, 14, 15, 18, 19])
    # Distance to root->spine-shoulder segment, plus the signed depth constraint.
    segment = p[:, 20] - p[:, 0]
    relative = hands - p[:, None, 0]
    fraction = np.einsum('thd,td->th', relative, segment)
    fraction /= np.maximum((segment * segment).sum(-1)[:, None], 1e-8)
    closest = p[:, None, 0] + fraction.clip(0, 1)[:, :, None] * segment[:, None]
    distance = np.linalg.norm(hands - closest, axis=-1)
    register('hand.at_torso_front', (low(distance, .25) * high(depth, 0) * low(depth, .2)).max(1),
             [0, 1, 4, 7, 8, 11, 20], orientation_valid)
    hand_distance = np.linalg.norm(hands[:, 0] - hands[:, 1], axis=-1)
    register('hands.touching', low(hand_distance, .12), [7, 11])
    register('hands.near', high(hand_distance, .12) * low(hand_distance, .35), [7, 11])
    upper = p[:, [4, 8]] - p[:, [5, 9]]
    lower = p[:, [6, 10]] - p[:, [5, 9]]
    denom = np.linalg.norm(upper, axis=-1) * np.linalg.norm(lower, axis=-1)
    cosine = (upper * lower).sum(-1) / np.maximum(denom, 1e-8)
    angles = np.degrees(np.arccos(cosine.clip(-1, 1)))
    register('arm.extended', high(angles.max(1) / 180, 150 / 180), [4, 5, 6, 8, 9, 10], (denom > 1e-8).all(1))
    register('arm.flexed', low(angles.min(1) / 180, 80 / 180), [4, 5, 6, 8, 9, 10], (denom > 1e-8).all(1))
    # Presence is assessed only in the active recording, excluding zero padding.
    present = (tracked.mean(0) >= .5).sum() >= 2
    series['inter.two_person'] = np.full(len(p), float(present))
    masks['inter.two_person'] = np.ones(len(p), dtype=bool)
    minimum_frames = max(1, int(np.ceil(.03 * len(p))))
    for i, name in enumerate(primitive_ids):
        if name in series:
            good = masks[name]
            if good.any():
                values = series[name][good]
                take = min(minimum_frames, len(values))
                probability[i] = np.partition(values, -take)[-take:].mean()
                confidence[i] = good.mean()
        elif name.startswith('seq.'):
            pair = name[4:].split('>')
            if len(pair) != 2 or any(endpoint not in series for endpoint in pair):
                continue
            first, second = pair
            good = masks[first] & masks[second]
            # Do not bridge missing observations to fabricate a transition.
            if good.all() and len(p) >= 2:
                gap = max(1, int(np.ceil(order_gap * len(p))))
                direction = ordered_transition(series[first], series[second], gap)
                probability[i] = .5 * (1 + direction)
                confidence[i] = min(series[first].max(), series[second].max())
    return probability, confidence


def rule_scores(probability, confidence, kg, forbid_weight=0.5, order_weight=1.0,
                support_damping=1.0):
    """Bounded rule evidence; absent/unsupported predicates contribute zero."""
    if forbid_weight < 0 or order_weight < 0:
        raise ValueError('Sample rule weights must be nonnegative')
    signed = (2 * probability - 1) * confidence
    req = torch.as_tensor(kg.W > 0, device=signed.device, dtype=signed.dtype)
    forb = torch.as_tensor(kg.W < 0, device=signed.device, dtype=signed.dtype)
    temporal = torch.tensor([p.startswith('seq.') for p in kg.prim_ids], device=signed.device)
    use_supported = support_damping is not None and support_damping >= 0
    supported = (confidence > 0).to(signed.dtype) if use_supported else None

    def average(mask):
        if not use_supported:
            return signed @ mask.T / mask.sum(1).clamp_min(1)
        count = supported @ mask.T
        denom = (count + support_damping).clamp_min(1e-8)
        return torch.where(count > 0, (signed @ mask.T) / denom, torch.zeros_like(count))

    ordinary = (~temporal).to(signed.dtype)
    ordered = temporal.to(signed.dtype)
    return (average(req * ordinary) - forbid_weight * average(forb * ordinary)
            + order_weight * (average(req * ordered) - average(forb * ordered)))


def corrected_predictions(mse, rules, *, strength=0.5, top=5, seen=None,
                          unseen=None, calibration_factor=1.0):
    """Return paired base/corrected column indices; preserve GZSL domain gate."""
    if (mse.ndim != 2 or mse.shape != rules.shape or mse.shape[1] < 1
            or strength < 0 or top < 0 or not torch.isfinite(mse).all()
            or not torch.isfinite(rules).all()):
        raise ValueError('Invalid sample correction scores/options')
    eligible = torch.ones_like(mse, dtype=torch.bool)
    if seen is not None:
        seen = torch.as_tensor(seen, device=mse.device, dtype=torch.long)
        unseen = torch.as_tensor(unseen, device=mse.device, dtype=torch.long)
        ratio = mse[:, seen].amin(1) / mse[:, unseen].amin(1).clamp_min(1e-12)
        choose_unseen = ratio > calibration_factor
        columns = torch.zeros(mse.shape[1], device=mse.device, dtype=torch.bool)
        columns[unseen] = True
        eligible = torch.where(choose_unseen[:, None], columns[None], ~columns[None])
    restricted = mse.masked_fill(~eligible, float('inf'))
    base = restricted.argmin(1)
    if strength == 0 or top == 1:
        return base, base.clone()
    if top:
        candidates = restricted.topk(min(top, mse.shape[1]), dim=1, largest=False).indices
        mask = torch.zeros_like(eligible).scatter_(1, candidates, True)
        mask.scatter_(1, base[:, None], True)
        eligible &= mask
    # Use the full MSE row to set a common scale, never normalize tiny rule scores.
    scale = mse.std(1, keepdim=True, unbiased=False).clamp_min(1e-8)
    score = -(mse - mse.mean(1, keepdim=True)) / scale + strength * rules
    corrected = score.masked_fill(~eligible, float('-inf')).argmax(1)
    # Preserve Flora's first-index tie rule, including a row with no evidence.
    improved = score.gather(1, corrected[:, None]) > score.gather(1, base[:, None])
    return base, torch.where(improved[:, 0], corrected, base)


SAMPLE_ARGS = [
    ('--sample-source', dict(default='feature', choices=['feature', 'raw'])),
    ('--sample-rule-data', dict(default='', help='raw sidecar NPZ; accepts {task} in path')),
    ('--sample-strength', dict(type=float, default=0.5)),
    ('--sample-top', dict(type=int, default=5, help='rerank top-k per domain; 0=all')),
    ('--sample-forbid-weight', dict(type=float, default=0.5)),
    ('--sample-order-weight', dict(type=float, default=1.0)),
    ('--sample-derive-neg', dict(type=int, default=1, choices=[0, 1],
                                 help='derive seen negatives from exclusive_group and interaction entailment')),
    ('--sample-within-weight', dict(type=float, default=1.0,
                                    help='within-class scatter weight for SeenPrimitiveProbe (0=centroid-only)')),
    ('--sample-square-margin', dict(type=int, default=0, choices=[0, 1],
                                    help='1=legacy confidence*|2p-1| squaring; 0=single margin factor')),
    ('--sample-support-damping', dict(type=float, default=1.0,
                                      help='damping tau for supported-primitive denominator; <0=legacy all-predicate mean')),
    ('--sample-softness', dict(type=float, default=0.05)),
    ('--sample-forward-sign', dict(type=int, default=1, choices=[-1, 1])),
    ('--sample-order-gap', dict(type=float, default=0.05)),
]
BASE_ARGS = [(flag, kw) for flag, kw in FUSION_ARGS if not flag.startswith('--rel-')]


class SampleRuleTrainer(FuseTrainer):
    def load_prototypes(self):
        a = self.args
        if (a.sample_strength < 0 or a.sample_top < 0 or a.sample_forbid_weight < 0
                or a.sample_order_weight < 0 or a.sample_within_weight < 0
                or a.sample_softness <= 0 or not 0 <= a.sample_order_gap < 1):
            raise ValueError('Invalid sample rule correction hyperparameters')
        self._raw_path = a.sample_rule_data.format(task=a.task_name)
        if a.sample_source == 'raw' and not os.path.isfile(self._raw_path):
            raise FileNotFoundError('Raw rule correction needs --sample-rule-data with aligned skeletons')
        super().load_prototypes()
        self.rule_kg = PrimitiveKG(a.kg_prims, a.kg_rules, self.num_classes, a.kg_forbid_weight)
        self._probe = None
        if a.sample_source == 'feature':
            ds = self.data_loader['train'].dataset
            self._probe = SeenPrimitiveProbe(
                ds.data, ds.label, self.seen_classes, self.rule_kg,
                a.probe_ridge, a.probe_min_side, a.probe_temperature,
                derive_neg=bool(a.sample_derive_neg),
                within_weight=a.sample_within_weight,
                square_margin=bool(a.sample_square_margin),
            )
            self.logger.info(
                f'[sample-rules] probe: classes={len(self._probe.centers)}; '
                f'observed={int(self._probe.observed.sum())}/{len(self.rule_kg.prim_ids)}; '
                f'positive_loo={int((self._probe.reliability > 0).sum())}; '
                f'derive_neg={a.sample_derive_neg}; within_weight={a.sample_within_weight}; '
                f'square_margin={a.sample_square_margin}; support_damping={a.sample_support_damping}'
            )
        self._evidence_cache = {}
        self.logger.info(f'[sample-rules] source={a.sample_source}; strength={a.sample_strength}; '
                         f'top={a.sample_top}; temporal grounding={a.sample_source == "raw"}; '
                         f'raw={self._raw_path or "none"}; GZSL ratio gate unchanged')
        self.logger.info('[sample-rules] options: ' + json.dumps({
            flag[2:].replace('-', '_'): getattr(a, flag[2:].replace('-', '_'))
            for flag, _ in BASE_ARGS + SAMPLE_ARGS}, sort_keys=True))
        # Fail on malformed/misaligned raw sidecars before expensive training.
        if a.sample_source == 'raw':
            self._evidence('zsl' if a.setting == 'ZSL' else 'gzsl')

    def _evidence(self, split):
        if split in self._evidence_cache:
            return self._evidence_cache[split]
        ds = self.data_loader['test_' + split].dataset
        if self._probe is not None:
            probabilities, confidences = [], []
            with torch.no_grad():
                for start in range(0, len(ds.data), 1024):
                    p, q = self._probe.evidence(torch.as_tensor(np.asarray(ds.data[start:start + 1024]), dtype=torch.float32))
                    probabilities.append(p)
                    confidences.append(q)
            result = torch.cat(probabilities), torch.cat(confidences)
        else:
            with np.load(self._raw_path, allow_pickle=False) as sidecar:
                raw_key, hash_key = split + '_skeleton', split + '_feature_sha256'
                if raw_key not in sidecar or hash_key not in sidecar:
                    raise ValueError(f'Raw sidecar needs {raw_key} and {hash_key}')
                raw = sidecar[raw_key]
                identities = sidecar[hash_key].astype('U64')
                expected = feature_fingerprints(ds.data)
                if len(raw) != len(ds.data) or not np.array_equal(identities, expected):
                    raise ValueError('Raw/feature row alignment mismatch; align by original sample IDs')
                lengths = sidecar[split + '_lengths'] if split + '_lengths' in sidecar else [None] * len(raw)
                if len(lengths) != len(raw):
                    raise ValueError('Raw lengths do not match sample count')
                probabilities, confidences = [], []
                for row, length in zip(raw, lengths):
                    p, q = geometric_evidence(
                        row, self.rule_kg.prim_ids, softness=self.args.sample_softness,
                        forward_sign=self.args.sample_forward_sign,
                        order_gap=self.args.sample_order_gap, length=length)
                    probabilities.append(p)
                    confidences.append(q)
                result = (torch.from_numpy(np.asarray(probabilities)),
                          torch.from_numpy(np.asarray(confidences)))
        self._evidence_cache[split] = result
        self.logger.info(f'[sample-rules] {split} cached {len(ds.data)} samples; '
                         f'mean primitive confidence={result[1].mean():.4f}; '
                         f'supported primitives={(result[1] > 0).any(0).sum().item()}/{len(self.rule_kg.prim_ids)}')
        return result

    def _mse(self, features, classes):
        """Same latent sampling, velocity error and candidate chunking as Flora."""
        m, a = self.mapping_model, self.args
        b = len(features)
        skeleton = features.unsqueeze(1).expand(-1, a.max_length + 1, -1)
        z1, _, _ = m.motion_encoder(skeleton)
        z0, _, _ = m.semantic_encoder(self.current_attuned_semantics()[classes])
        time = torch.full((b,), float(a.step_ratio), device=features.device)
        chunk = a.eval_class_chunk or len(classes)
        errors = []
        for start in range(0, len(classes), chunk):
            current = z0[start:start + chunk]
            nc = len(current)
            text = current[None].expand(b, -1, -1, -1).reshape(b * nc, *current.shape[1:])
            motion = z1[:, None].expand(-1, nc, -1, -1).reshape(b * nc, *z1.shape[1:])
            t = time[:, None].expand(-1, nc).reshape(-1)
            interpolated = m.psi(t, text, motion)
            error = F.mse_loss(m.velocity_predictor(interpolated, t),
                               m.Dt_psi(t, text, motion), reduction='none')
            errors.append(error.mean((1, 2)).reshape(b, nc))
        return torch.cat(errors, 1)

    def _evaluate(self, split, iteration):
        if not self.args.use_features:
            raise ValueError('Use pre-extracted Flora features; raw skeletons go in the sidecar')
        probability, confidence = self._evidence(split)
        classes = self.unseen_classes if split == 'zsl' else list(range(self.num_classes))
        predictions, bases, labels = [], [], []
        model = self.mapping_model
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                for features, target, _, _, indices in self.data_loader['test_' + split]:
                    features = features.to(self.device, dtype=torch.float32, non_blocking=True)
                    errors = self._mse(features, classes)
                    idx = torch.as_tensor(indices, dtype=torch.long, device='cpu')
                    rules = rule_scores(probability[idx].to(self.device), confidence[idx].to(self.device),
                                        self.rule_kg, self.args.sample_forbid_weight,
                                        self.args.sample_order_weight,
                                        support_damping=self.args.sample_support_damping)[:, classes]
                    gzsl = dict(seen=self.seen_classes, unseen=self.unseen_classes,
                                calibration_factor=self.args.calibration_factor) if split == 'gzsl' else {}
                    base, corrected = corrected_predictions(
                        errors, rules, strength=self.args.sample_strength, top=self.args.sample_top, **gzsl)
                    class_ids = torch.as_tensor(classes, device=self.device, dtype=torch.long)
                    predictions.append(class_ids[corrected].cpu())
                    bases.append(class_ids[base].cpu())
                    labels.append(torch.as_tensor(target).cpu())
        finally:
            model.train(was_training)
        pred, base, target = torch.cat(predictions), torch.cat(bases), torch.cat(labels)
        fixed = ((base != target) & (pred == target)).sum().item()
        broken = ((base == target) & (pred != target)).sum().item()
        if split == 'zsl':
            accuracy = 100 * (pred == target).float().mean().item()
            base_accuracy = 100 * (base == target).float().mean().item()
            self.best_accuracy[0] = max(self.best_accuracy[0], accuracy)
            self.logger.info(f'Iter {iteration}: ZSL Accuracy: {accuracy:.2f}% ')
            self.logger.info(f'Iter {iteration}: [base] ZSL Accuracy: {base_accuracy:.2f}%')
            detail = f'base={base_accuracy:.2f} corrected={accuracy:.2f}'
        else:
            seen_mask = torch.isin(target, torch.as_tensor(self.seen_classes))

            def metrics(values):
                s = 100 * (values[seen_mask] == target[seen_mask]).float().mean().item() if seen_mask.any() else 0.
                u = 100 * (values[~seen_mask] == target[~seen_mask]).float().mean().item() if (~seen_mask).any() else 0.
                return s, u, 2 * s * u / (s + u) if s + u else 0.

            s, u, h = metrics(pred)
            bs, bu, bh = metrics(base)
            if h > self.best_accuracy[3]:
                self.best_accuracy[1:] = [s, u, h]
            self.logger.info(f'Iter {iteration}: Seen Accuracy: {s:.2f}% \t '
                             f'Unseen Accuracy: {u:.2f}% \t Harmonic Mean: {h:.2f}%')
            detail = f'base S/U/H={bs:.2f}/{bu:.2f}/{bh:.2f}; corrected H={h:.2f}'
        self.logger.info(f'[sample-rules] iter={iteration} {detail}; fixed={fixed}; broken={broken}')

    def test_zsl(self, nb_iter):
        self._evaluate('zsl', nb_iter)

    def test_gzsl(self, nb_iter):
        self._evaluate('gzsl', nb_iter)


if __name__ == '__main__':
    C.main('seqkg_sample_rules', SampleRuleTrainer, method_args=BASE_ARGS + SAMPLE_ARGS,
           prepare=prepare_reliable, defaults=dict(kg_prims=DST_PRIMS, kg_rules=DST_RULES),
           label_keys=[('variant_tag', 'v')])
