"""Experimental CODA Trainer for Ideas 1-4 (isolated from baseline trainer_cr.py).

Supports:
  - Idea 1 (--use-1): All-Pairs / Runoff Top-K Differential Debate
  - Idea 2 (--use-2): Top-K Multi-Timestep DiT Velocity Refinement
  - Idea 3 (--use-3): Axis-Balanced Zero-Sum Differential Tensor
  - Idea 4 (--use-4): Concept-Hard Negative Sampling in Phase 2 DiT
  - --diag-all 1 (default): evaluates all inference combos (000..111 + runoff) on the same run
    and prints a ranked summary table at the end of training.
"""
import csv
import math
import os
import torch
import torch.optim as optim

from trainer_cr import ConceptArbitratedTrainer
from model_cr import _preserve_rng_state
from model_cr_ideas1234 import Ideas1234MappingNet


class Ideas1234Trainer(ConceptArbitratedTrainer):
    """ConceptArbitratedTrainer wired to Ideas1234MappingNet with 1-run multi-combo diagnostics."""

    def load_mapping_model(self):
        self.mapping_model = Ideas1234MappingNet(args=self.args)
        self.logger.info('Loading Ideas1234MappingNet done.')
        self.mapping_model.cuda()
        self.mapping_model.train()

        with _preserve_rng_state():
            self._init_concepts()
            concept_params = (
                list(self.mapping_model.concept_encoder.parameters())
                + list(self.mapping_model.concept_head.parameters())
            )
            vae_concept_params = (
                list(self.mapping_model.concept_encoder.vae_net.parameters())
                + list(self.mapping_model.concept_encoder.out_norm.parameters())
                + list(self.mapping_model.concept_head.parameters())
                if self.mapping_model.use_vae_latent and self.mapping_model.lambda_vae_c > 0.0
                else []
            )
            concept_ids = {id(p) for p in concept_params}
            flora_params = [p for p in self.mapping_model.parameters() if id(p) not in concept_ids]
            phase1_params = flora_params + vae_concept_params
            concept_lr = float(getattr(self.args, 'concept_lr', 1e-3))
            self.optimizer_concept = optim.AdamW(concept_params, lr=concept_lr, weight_decay=3e-2)

        self.optimizer_mapping = optim.AdamW(
            phase1_params, lr=self.args.lr, weight_decay=self.args.weight_decay
        )
        m = self.mapping_model
        self.logger.info(
            f'[IDEAS-1234] Active flags: use_1={int(m.use_1)}({m.i1_mode}), '
            f'use_2={int(m.use_2)}(ts={m.mt_timesteps}), use_3={int(m.use_3)}, '
            f'use_4={int(m.use_4)}(w={m.hard_neg_weight}), diag_all={int(getattr(self.args, "diag_all", 1))}'
        )

    def test_zsl(self, nb_iter):
        """Evaluate active (use_1, use_2, use_3) ZSL config + optional full 8-way inference diagnostic."""
        m = self.mapping_model
        m.eval()
        diag_all = bool(getattr(self.args, 'diag_all', 1))
        need_mt = m.use_2 or diag_all

        mse_base_l, mse_mt_l, zsim_l, labels_l = [], [], [], []
        sem = self.current_attuned_semantics()
        for gt_motion, label_idx, _, _, _ in self.zsl_loader:
            with torch.no_grad():
                gt_motion = gt_motion.to(self.device, dtype=torch.float32, non_blocking=True)
                label_idx = label_idx.to(self.device, non_blocking=True)
                labels = self.zsl_target_lookup[label_idx]
                if need_mt:
                    mse_b, mse_m, mu_ske_p = m.compute_fm_mse_with_multit(
                        gt_motion, self.unseen_classes, sem, return_mu=True
                    )
                    mse_mt_l.append(mse_m)
                else:
                    mse_b, mu_ske_p = m.compute_fm_mse(
                        gt_motion, self.unseen_classes, sem, return_mu=True
                    )
                _, _, z_sim = m.infer_concepts(gt_motion, mu_ske_p=mu_ske_p)
                mse_base_l.append(mse_b)
                zsim_l.append(z_sim)
                labels_l.append(labels)

        mse_base = torch.cat(mse_base_l, dim=0)
        mse_mt = torch.cat(mse_mt_l, dim=0) if need_mt else None
        z_sim = torch.cat(zsim_l, dim=0)
        labels = torch.cat(labels_l, dim=0)

        diff_std = m.get_diff_matrix(self.unseen_classes, axis_balanced=False)
        diff_ax = m.get_diff_matrix(self.unseen_classes, axis_balanced=True)

        mse_active = mse_mt if m.use_2 else mse_base
        diff_active = diff_ax if m.use_3 else diff_std
        preds = m.arbitrate(
            mse_active, z_sim, diff_active, topk=m.arb_topk, alpha=m.arb_alpha,
            use_1=m.use_1, i1_mode=m.i1_mode,
        )
        acc = 100.0 * (preds == labels).float().mean().item()
        self.best_accuracy[0] = max(self.best_accuracy[0], acc)
        self.logger.info(f'Iter {nb_iter}: ZSL Accuracy: {acc:.2f}% ')

        if diag_all:
            hist = getattr(self, '_zsl_diag_hist', None)
            if hist is None:
                hist = self._zsl_diag_hist = {}
            a = m.arb_alpha
            k = m.arb_topk
            specs = [
                ('DiT_base(a=0)',   torch.argmin(mse_base, dim=1)),
                ('DiT_MT(a=0,+I2)', torch.argmin(mse_mt, dim=1)),
                ('CODA_000',        m.arbitrate(mse_base, z_sim, diff_std, topk=k, alpha=a, use_1=False)),
                ('I1_allp(100)',    m.arbitrate(mse_base, z_sim, diff_std, topk=k, alpha=a, use_1=True, i1_mode='allpairs')),
                ('I1_roff(1r00)',   m.arbitrate(mse_base, z_sim, diff_std, topk=k, alpha=a, use_1=True, i1_mode='runoff')),
                ('I2_MT(010)',      m.arbitrate(mse_mt,   z_sim, diff_std, topk=k, alpha=a, use_1=False)),
                ('I3_ax(001)',      m.arbitrate(mse_base, z_sim, diff_ax,  topk=k, alpha=a, use_1=False)),
                ('I12(110)',        m.arbitrate(mse_mt,   z_sim, diff_std, topk=k, alpha=a, use_1=True, i1_mode='allpairs')),
                ('I13(101)',        m.arbitrate(mse_base, z_sim, diff_ax,  topk=k, alpha=a, use_1=True, i1_mode='allpairs')),
                ('I23(011)',        m.arbitrate(mse_mt,   z_sim, diff_ax,  topk=k, alpha=a, use_1=False)),
                ('I123(111)',       m.arbitrate(mse_mt,   z_sim, diff_ax,  topk=k, alpha=a, use_1=True, i1_mode='allpairs')),
                ('I1r23(1r11)',     m.arbitrate(mse_mt,   z_sim, diff_ax,  topk=k, alpha=a, use_1=True, i1_mode='runoff')),
            ]
            parts = []
            for name, p in specs:
                v = 100.0 * (p == labels).float().mean().item()
                hist.setdefault(name, []).append((nb_iter, v))
                parts.append(f'{name}={v:.2f}')
            self.logger.info(f'Iter {nb_iter}: [IDEAS-ZSL] ' + ' | '.join(parts))

        # Keep standard alpha sweep on active config so existing log parsers work seamlessly
        for a_val in (0.0, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15):
            p_a = m.arbitrate(
                mse_active, z_sim, diff_active, topk=m.arb_topk, alpha=a_val,
                use_1=m.use_1, i1_mode=m.i1_mode,
            )
            acc_a = 100.0 * (p_a == labels).float().mean().item()
            self.logger.info(f'Iter {nb_iter}: [a={a_val:.2f}] ZSL Accuracy: {acc_a:.2f}%')
        m.train()

    def test_gzsl(self, nb_iter):
        """Evaluate active (use_1, use_2, use_3) GZSL config + optional full 8-way inference diagnostic."""
        m = self.mapping_model
        m.eval()
        diag_all = bool(getattr(self.args, 'diag_all', 1))
        need_mt = m.use_2 or diag_all

        mse_l, mse_s_mt_l, mse_u_mt_l, z_l, y_l = [], [], [], [], []
        with torch.no_grad():
            sem = self.current_attuned_semantics()
            for gt_motion, label_idx, _, _, _ in self.gzsl_loader:
                gt_motion = gt_motion.to(self.device, dtype=torch.float32, non_blocking=True)
                label_idx = label_idx.to(self.device, non_blocking=True)
                if need_mt:
                    mse_all, ms_mt, mu_mt, z_sim = m.gzsl_scores_with_multit(
                        gt_motion, self.seen_classes, self.unseen_classes, sem
                    )
                    mse_s_mt_l.append(ms_mt)
                    mse_u_mt_l.append(mu_mt)
                else:
                    mse_all, z_sim = m.gzsl_scores(
                        gt_motion, self.seen_classes, self.unseen_classes, sem
                    )
                mse_l.append(mse_all)
                z_l.append(z_sim)
                y_l.append(label_idx)

            mse_all = torch.cat(mse_l)
            z_sim = torch.cat(z_l)
            labels = torch.cat(y_l)
            seen_t = torch.as_tensor(self.seen_classes, device=labels.device, dtype=torch.long)
            unseen_t = torch.as_tensor(self.unseen_classes, device=labels.device, dtype=torch.long)
            seen_mask = torch.isin(labels, seen_t)

            mse_s_base = mse_all[:, seen_t]
            mse_u_base = mse_all[:, unseen_t]
            mse_s_mt = torch.cat(mse_s_mt_l) if need_mt else None
            mse_u_mt = torch.cat(mse_u_mt_l) if need_mt else None

            cal0 = float(self.args.calibration_factor)
            ms_act = mse_s_mt if m.use_2 else mse_s_base
            mu_act = mse_u_mt if m.use_2 else mse_u_base
            cands = m.gzsl_candidates_exp(
                ms_act, mu_act, z_sim, self.seen_classes, self.unseen_classes,
                use_1=m.use_1, i1_mode=m.i1_mode, use_3=m.use_3,
            )
            preds = torch.where(cands['log_ratio'] > math.log(cal0), cands['pred_unseen'], cands['pred_seen'])
            s, u, h = self._gzsl_shu(preds, labels, seen_mask)
            self.logger.info(
                f"Iter {nb_iter}: Seen Accuracy: {s:.2f}% \t Unseen Accuracy: {u:.2f}% \t Harmonic Mean: {h:.2f}%"
            )
            if h > self.best_accuracy[3]:
                self.best_accuracy[1], self.best_accuracy[2], self.best_accuracy[3] = s, u, h

            if diag_all:
                ghist = getattr(self, '_gzsl_diag_hist', None)
                if ghist is None:
                    ghist = self._gzsl_diag_hist = {}
                g_specs = [
                    ('CODA_000',     mse_s_base, mse_u_base, False, 'allpairs', False),
                    ('I1_allp(100)', mse_s_base, mse_u_base, True,  'allpairs', False),
                    ('I1_roff(1r00)',mse_s_base, mse_u_base, True,  'runoff',   False),
                    ('I2_MT(010)',   mse_s_mt,   mse_u_mt,   False, 'allpairs', False),
                    ('I3_ax(001)',   mse_s_base, mse_u_base, False, 'allpairs', True),
                    ('I12(110)',     mse_s_mt,   mse_u_mt,   True,  'allpairs', False),
                    ('I13(101)',     mse_s_base, mse_u_base, True,  'allpairs', True),
                    ('I23(011)',     mse_s_mt,   mse_u_mt,   False, 'allpairs', True),
                    ('I123(111)',    mse_s_mt,   mse_u_mt,   True,  'allpairs', True),
                ]
                parts = []
                thr = math.log(cal0)
                for name, ms_, mu_, u1, mode1, u3 in g_specs:
                    cd = m.gzsl_candidates_exp(
                        ms_, mu_, z_sim, self.seen_classes, self.unseen_classes,
                        use_1=u1, i1_mode=mode1, use_3=u3,
                    )
                    pr = torch.where(cd['log_ratio'] > thr, cd['pred_unseen'], cd['pred_seen'])
                    sc, uc_, hc = self._gzsl_shu(pr, labels, seen_mask)
                    ghist.setdefault(name, []).append((nb_iter, sc, uc_, hc))
                    parts.append(f"{name}={hc:.2f}({sc:.1f}/{uc_:.1f})")
                self.logger.info(f"Iter {nb_iter}: [IDEAS-GZSL@cal={cal0:.2f}] " + " | ".join(parts))

            best_here = (h, s, u, cal0)
            sweep_rows = {cal0: (s, u, h)}
            for cal in self.GZSL_CAL_SWEEP:
                p = torch.where(cands['log_ratio'] > math.log(cal), cands['pred_unseen'], cands['pred_seen'])
                s_c, u_c, h_c = self._gzsl_shu(p, labels, seen_mask)
                sweep_rows[cal] = (s_c, u_c, h_c)
                if h_c > best_here[0]:
                    best_here = (h_c, s_c, u_c, cal)
            if os.environ.get('CODA_GZSL_SWEEP_CSV') == '1':
                path = os.path.join(self.args.out_dir, 'gzsl_calibration_sweep.csv')
                write_header = not os.path.exists(path)
                with open(path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(('iteration', 'calibration_factor', 'S', 'U', 'H'))
                    for cal, (s_c, u_c, h_c) in sorted(sweep_rows.items()):
                        writer.writerow((nb_iter, cal, s_c, u_c, h_c))
            self.logger.info(
                f"Iter {nb_iter}: [@cal={cal0:.2f}] S={s:.2f}% U={u:.2f}% H={h:.2f}% "
                f"| [best cal={best_here[3]:.2f}] S={best_here[1]:.2f}% U={best_here[2]:.2f}% H={best_here[0]:.2f}%"
            )
            prev = getattr(self, 'best_sweep', None)
            if prev is None or best_here[0] > prev[0]:
                self.best_sweep = best_here
        m.train()

    def print_best_accuracy(self):
        super().print_best_accuracy()
        m = self.mapping_model
        tag4 = f'I4={int(m.use_4)}(w={m.hard_neg_weight})'
        zhist = getattr(self, '_zsl_diag_hist', None)
        if zhist:
            self.logger.info(f'=== IDEAS-1234 ZSL Summary ({tag4}) ===')
            ranked = []
            for name, rows in zhist.items():
                best_it, best_v = max(rows, key=lambda r: r[1])
                last10 = sum(r[1] for r in rows[-10:]) / min(len(rows), 10)
                ranked.append((best_v, last10, best_it, name))
            for best_v, last10, best_it, name in sorted(ranked, reverse=True):
                self.logger.info(
                    f'  {name:<16} Best={best_v:6.2f}% (@iter {best_it}) | Last10={last10:6.2f}%'
                )
        ghist = getattr(self, '_gzsl_diag_hist', None)
        if ghist:
            self.logger.info(f'=== IDEAS-1234 GZSL Summary ({tag4}) ===')
            ranked = []
            for name, rows in ghist.items():
                best_it, bs_s, bs_u, bs_h = max(rows, key=lambda r: r[3])
                last10_h = sum(r[3] for r in rows[-10:]) / min(len(rows), 10)
                ranked.append((bs_h, bs_s, bs_u, last10_h, best_it, name))
            for bs_h, bs_s, bs_u, last10_h, best_it, name in sorted(ranked, reverse=True):
                self.logger.info(
                    f'  {name:<16} Best H={bs_h:6.2f}% (S={bs_s:5.2f}%, U={bs_u:5.2f}% @iter {best_it}) | Last10 H={last10_h:6.2f}%'
                )
