"""PRIZA: confidence-weighted sample-level rule reranking on pooled features.

Training and semantic fusion stay identical to COA-Fuse (FuseTrainer); only
inference adds a bounded symbolic rule score for each test sample using a
seen-only ridge probe (SeenPrimitiveProbe) with exclusive-group derived
negatives, within-class scatter regularization, and analytic class-LOO
reliability. Ordered (`seq.*`) primitives are ignored since pooled features do
not encode temporal order.

Examples (from Flora)::

    python nesy4_1_1_8_sample_rules.py --tasks 55 48 110 96 --seeds 1 2 3 --no-baselines
    python nesy4_1_1_8_sample_rules.py --sample-strength 0 --tasks 48 --no-baselines

Scores: -z(MSE) + strength * R(x, c), within the DiT top-k (0=all). R is a
bounded, confidence-weighted require - forbid score; it is NOT z-scored, so
tiny evidence cannot become a large correction. GZSL retains Flora's original
seen/unseen ratio gate and reranks within the selected pool. Strength=0
exactly recovers the same inference draw's baseline. No test labels enter rule
scoring, confidence fitting, calibration or hyperparameter selection.
"""

import json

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


def rule_scores(probability, confidence, kg, forbid_weight=0.5,
                support_damping=-1.0):
    """Bounded rule evidence over non-temporal KG predicates."""
    if forbid_weight < 0:
        raise ValueError('Sample rule weights must be nonnegative')
    signed = (2 * probability - 1) * confidence
    req = torch.as_tensor(kg.W > 0, device=signed.device, dtype=signed.dtype)
    forb = torch.as_tensor(kg.W < 0, device=signed.device, dtype=signed.dtype)
    ordinary = torch.tensor([not p.startswith('seq.') for p in kg.prim_ids],
                            device=signed.device, dtype=signed.dtype)
    use_supported = support_damping is not None and support_damping >= 0
    supported = (confidence > 0).to(signed.dtype) if use_supported else None

    def average(mask):
        if not use_supported:
            return signed @ mask.T / mask.sum(1).clamp_min(1)
        count = supported @ mask.T
        denom = (count + support_damping).clamp_min(1e-8)
        return torch.where(count > 0, (signed @ mask.T) / denom, torch.zeros_like(count))

    return average(req * ordinary) - forbid_weight * average(forb * ordinary)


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
    ('--sample-strength', dict(type=float, default=0.5)),
    ('--sample-top', dict(type=int, default=5, help='rerank top-k per domain; 0=all')),
    ('--sample-forbid-weight', dict(type=float, default=0.5)),
    ('--sample-derive-neg', dict(type=int, default=1, choices=[0, 1],
                                 help='derive seen negatives from KG exclusive_group')),
    ('--sample-within-weight', dict(type=float, default=1.0,
                                    help='within-class scatter weight for SeenPrimitiveProbe (0=centroid-only)')),
    ('--sample-square-margin', dict(type=int, default=1, choices=[0, 1],
                                    help='1=confidence*|2p-1| noise gate; 0=linear margin')),
    ('--sample-support-damping', dict(type=float, default=-1.0,
                                      help='damping tau for supported-primitive denominator; <0=all-predicate mean')),
]
BASE_ARGS = [(flag, kw) for flag, kw in FUSION_ARGS if not flag.startswith('--rel-')]


class SampleRuleTrainer(FuseTrainer):
    def load_prototypes(self):
        a = self.args
        if (a.sample_strength < 0 or a.sample_top < 0 or a.sample_forbid_weight < 0
                or a.sample_within_weight < 0):
            raise ValueError('Invalid sample rule correction hyperparameters')
        super().load_prototypes()
        self.rule_kg = PrimitiveKG(a.kg_prims, a.kg_rules, self.num_classes, a.kg_forbid_weight)
        ds = self.data_loader['train'].dataset
        self._probe = SeenPrimitiveProbe(
            ds.data, ds.label, self.seen_classes, self.rule_kg,
            a.probe_ridge, a.probe_min_side, a.probe_temperature,
            derive_neg=bool(a.sample_derive_neg),
            within_weight=a.sample_within_weight,
            square_margin=bool(a.sample_square_margin),
        )
        self._evidence_cache = {}
        self.logger.info(
            f'[sample-rules] probe: classes={len(self._probe.centers)}; '
            f'observed={int(self._probe.observed.sum())}/{len(self.rule_kg.prim_ids)}; '
            f'positive_loo={int((self._probe.reliability > 0).sum())}; '
            f'derive_neg={a.sample_derive_neg}; within_weight={a.sample_within_weight}; '
            f'square_margin={a.sample_square_margin}; support_damping={a.sample_support_damping}'
        )
        self.logger.info(f'[sample-rules] strength={a.sample_strength}; top={a.sample_top}; '
                         'GZSL ratio gate unchanged')
        self.logger.info('[sample-rules] options: ' + json.dumps({
            flag[2:].replace('-', '_'): getattr(a, flag[2:].replace('-', '_'))
            for flag, _ in BASE_ARGS + SAMPLE_ARGS}, sort_keys=True))

    def _evidence(self, split):
        if split in self._evidence_cache:
            return self._evidence_cache[split]
        ds = self.data_loader['test_' + split].dataset
        probabilities, confidences = [], []
        with torch.no_grad():
            for start in range(0, len(ds.data), 1024):
                p, q = self._probe.evidence(
                    torch.as_tensor(np.asarray(ds.data[start:start + 1024]), dtype=torch.float32)
                )
                probabilities.append(p)
                confidences.append(q)
        result = torch.cat(probabilities), torch.cat(confidences)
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
            raise ValueError('SampleRuleTrainer requires pre-extracted Flora features')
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
