"""Experimental CODA extensions (Ideas 1-4), isolated from baseline model_cr.py.

Implements four independent, zero-shot-safe extensions on top of ConceptArbitratedMappingNet:
  - Idea 1 (use_1): All-Pairs Tournament / 2-Round Runoff Differential Debate inside Top-K
  - Idea 2 (use_2): Top-K Multi-Timestep Flow-Matching Velocity Refinement (around step_ratio)
  - Idea 3 (use_3): Axis-Balanced Zero-Sum Differential Tensor (equal weight per differing axis)
  - Idea 4 (use_4): Concept-Hard Negative Sampling for DiT Contrastive Flow-Matching (Phase 2)
"""
import math
import torch
import torch.nn.functional as F

from model_cr import ConceptArbitratedMappingNet, _preserve_rng_state


class Ideas1234MappingNet(ConceptArbitratedMappingNet):
    """ConceptArbitratedMappingNet with independently toggleable Ideas 1, 2, 3, and 4."""

    def __init__(self, args):
        super().__init__(args)
        self.use_1 = bool(getattr(args, 'use_1', 0))  # Idea 1: All-Pairs / Runoff Top-K debate
        self.i1_mode = str(getattr(args, 'i1_mode', 'allpairs'))
        self.use_2 = bool(getattr(args, 'use_2', 0))  # Idea 2: Multi-timestep Top-K DiT refinement
        mt_raw = str(getattr(args, 'mt_timesteps', '0.25,0.5,0.75'))
        self.mt_timesteps = tuple(float(x) for x in mt_raw.split(',') if x.strip()) or (0.25, 0.5, 0.75)
        self.use_3 = bool(getattr(args, 'use_3', 0))  # Idea 3: Axis-balanced differential tensor
        self.use_4 = bool(getattr(args, 'use_4', 0))  # Idea 4: Concept-hard negatives in Phase 2
        self.hard_neg_weight = float(getattr(args, 'hard_neg_weight', 0.5))

    # ------------------------------------------------------------------ Idea 4
    @torch.no_grad()
    def _seen_concept_sim_matrix(self, seen_classes):
        """Cached (Cs, Cs) IDF-weighted cosine similarity of seen-class concepts (diag = -1e9)."""
        key = tuple(int(c) for c in seen_classes)
        cache = getattr(self, '_seen_csim_cache', None)
        if cache is None:
            cache = self._seen_csim_cache = {}
        if key not in cache:
            dev = self.class_concepts.device
            idx = torch.as_tensor(list(key), device=dev, dtype=torch.long)
            w = self.class_concepts[idx] * self.idf_weight.unsqueeze(0)  # (Cs, P)
            w = F.normalize(w, dim=-1)
            sim = w @ w.t()
            sim.fill_diagonal_(-1e9)
            cache[key] = sim
        return cache[key]

    def forward_phase2(self, skeleton_data, skeleton_data_contraastive, label_idx,
                       label_idx_contrastive, seen_classes, attuned_semantics):
        """Phase 2 DiT flow matching with optional Concept-Hard Negative Sampling (Idea 4)."""
        if not self.use_4 or self.hard_neg_weight <= 0.0:
            return super().forward_phase2(
                skeleton_data, skeleton_data_contraastive, label_idx,
                label_idx_contrastive, seen_classes, attuned_semantics,
            )

        self.concept_encoder.requires_grad_(False)
        if self.concept_head is not None:
            self.concept_head.requires_grad_(False)
        for p in self.velocity_predictor.parameters():
            p.requires_grad = True
        for mod in (self.semantic_encoder, self.motion_encoder, self.motion_decoder, self.semantic_decoder):
            for p in mod.parameters():
                p.requires_grad = False
        if self.kg_gate is not None:
            self.kg_gate.requires_grad_(False)

        ske_emb, sem_emb = self.prepare_embedding(skeleton_data, seen_classes, label_idx, attuned_semantics)
        ske_emb_c, sem_emb_c = self.prepare_embedding(
            skeleton_data_contraastive, seen_classes, label_idx_contrastive, attuned_semantics
        )
        z0_text, _, _ = self.semantic_encoder(sem_emb)
        z1_ske, _, _ = self.motion_encoder(ske_emb)
        z0_text_c, _, _ = self.semantic_encoder(sem_emb_c)
        z1_ske_c, _, _ = self.motion_encoder(ske_emb_c)

        time_steps = self.time_step_sampler.sample_time(z0_text)
        z_time = self.psi(time_steps, z0_text, z1_ske)
        target_velocity = self.Dt_psi(time_steps, z0_text, z1_ske)
        pred_velocity = self.velocity_predictor(z_time, time_steps)
        flow_matching_loss = F.mse_loss(pred_velocity, target_velocity, reduction='mean')

        # Standard random contrastive flow-matching loss
        target_vel_rand = self.Dt_psi(time_steps, z0_text_c, z1_ske_c)
        loss_con_rand = F.mse_loss(pred_velocity, target_vel_rand, reduction='mean')

        # Concept-hard in-batch negative mining (strictly on seen classes, zero extra encoder cost)
        with torch.no_grad():
            sim_seen = self._seen_concept_sim_matrix(seen_classes)  # (Cs, Cs)
            lbl_pool = torch.cat([label_idx, label_idx_contrastive], dim=0)  # (2B,)
            pair_sim = sim_seen[label_idx][:, lbl_pool]  # (B, 2B)
            same_cls = lbl_pool.unsqueeze(0) == label_idx.unsqueeze(1)
            pair_sim = pair_sim.masked_fill(same_cls, -1e9)
            with _preserve_rng_state():
                # Small jitter breaks ties uniformly among samples of the hardest negative class
                jitter = 1e-3 * torch.rand_like(pair_sim)
            hard_j = (pair_sim + jitter).argmax(dim=1)
            valid = pair_sim.max(dim=1).values > -1e8

        if valid.any():
            z0_pool = torch.cat([z0_text, z0_text_c], dim=0)
            z1_pool = torch.cat([z1_ske, z1_ske_c], dim=0)
            z0_hard = z0_pool[hard_j[valid]]
            z1_hard = z1_pool[hard_j[valid]]
            target_vel_hard = self.Dt_psi(time_steps[valid], z0_hard, z1_hard)
            loss_con_hard = F.mse_loss(pred_velocity[valid], target_vel_hard, reduction='mean')
            w = max(0.0, min(1.0, self.hard_neg_weight))
            flow_matching_loss_contrastive = (1.0 - w) * loss_con_rand + w * loss_con_hard
        else:
            flow_matching_loss_contrastive = loss_con_rand

        total_loss = flow_matching_loss - self.args.lambda_cfm * flow_matching_loss_contrastive
        return {
            'loss': total_loss,
            'loss_flow_matching': flow_matching_loss,
            'loss_flow_matching_contrastive': flow_matching_loss_contrastive,
        }

    # ------------------------------------------------------------------ Idea 3
    @torch.no_grad()
    def build_axis_balanced_diff_matrix(self, candidate_classes):
        """Idea 3: Axis-Balanced Zero-Sum Differential Tensor (equal weight per differing axis)."""
        cand_idx = torch.as_tensor(candidate_classes, device=self.class_concepts.device, dtype=torch.long)
        req = self.class_concepts[cand_idx]   # (C, P)
        forb = self.class_forbids[cand_idx]   # (C, P)
        idf = self.idf_weight.view(1, 1, -1)  # (1, 1, P)

        excl_k = req.unsqueeze(1) * (1.0 - req.unsqueeze(0))
        excl_m = req.unsqueeze(0) * (1.0 - req.unsqueeze(1))

        rel = torch.where(
            self.seen_prim_mask > 0,
            torch.ones_like(self.seen_prim_mask),
            torch.full_like(self.seen_prim_mask, 0.15),
        ).view(1, 1, -1)

        boost_k = 1.0 + (self.arb_forbid_boost - 1.0) * forb.unsqueeze(0)
        boost_m = 1.0 + (self.arb_forbid_boost - 1.0) * forb.unsqueeze(1)

        w_k = excl_k * idf * rel * boost_k
        w_m = excl_m * idf * rel * boost_m

        prim_groups = self.concept_head.prim_groups
        num_groups = self.concept_head.num_groups
        acc_k = torch.zeros_like(w_k)
        acc_m = torch.zeros_like(w_m)
        for g in range(num_groups):
            g_mask = (prim_groups == g).view(1, 1, -1).to(w_k.dtype)
            wk_g = w_k * g_mask
            wm_g = w_m * g_mask
            sk_g = wk_g.sum(dim=-1, keepdim=True)
            sm_g = wm_g.sum(dim=-1, keepdim=True)
            acc_k = acc_k + torch.where(sk_g > 1e-6, wk_g / sk_g.clamp(min=1e-6), torch.zeros_like(wk_g))
            acc_m = acc_m + torch.where(sm_g > 1e-6, wm_g / sm_g.clamp(min=1e-6), torch.zeros_like(wm_g))

        sum_k = acc_k.sum(dim=-1, keepdim=True)
        sum_m = acc_m.sum(dim=-1, keepdim=True)
        norm_k = torch.where(sum_k > 1e-6, acc_k / sum_k.clamp(min=1e-6), torch.zeros_like(acc_k))
        norm_m = torch.where(sum_m > 1e-6, acc_m / sum_m.clamp(min=1e-6), torch.zeros_like(acc_m))
        return norm_k - norm_m  # (C, C, P)

    @torch.no_grad()
    def _cached_axis_diff_matrix(self, classes):
        key = tuple(int(c) for c in classes)
        cache = getattr(self, '_axis_diff_cache', None)
        if cache is None:
            cache = self._axis_diff_cache = {}
        if key not in cache:
            cache[key] = self.build_axis_balanced_diff_matrix(list(key))
        return cache[key]

    @torch.no_grad()
    def get_diff_matrix(self, classes, axis_balanced=None):
        if axis_balanced is None:
            axis_balanced = self.use_3
        return self._cached_axis_diff_matrix(classes) if axis_balanced else self._cached_diff_matrix(classes)

    # ------------------------------------------------------------------ Idea 2
    @torch.no_grad()
    def compute_fm_mse_with_multit(self, skeleton_data, candidate_classes, attuned_semantics,
                                   topk_refine=None, timesteps=None, return_mu=False):
        """Compute standard 1-step DiT MSE AND multi-timestep refined MSE on Top-K candidates only.

        Returns mse_base (B, C), mse_mt (B, C) where non-Top-K entries in mse_mt are +inf so
        multi-timestep scale differences never pull rank > K candidates into the Top-K pool.
        """
        ske_256 = self._get_ske_256(skeleton_data)
        B = ske_256.shape[0]
        C = len(candidate_classes)
        ske_rep = ske_256.unsqueeze(1).expand(-1, self.args.max_length + 1, -1)
        z1_ske, mu_ske, _ = self.motion_encoder(ske_rep)
        z0_text, _, _ = self.semantic_encoder(attuned_semantics[candidate_classes])

        t0 = float(self.args.step_ratio)
        timestep = torch.ones(B, device=ske_256.device) * t0
        class_chunk = self.args.eval_class_chunk or C
        mse_error_list = []
        for start in range(0, C, class_chunk):
            z0_chunk = z0_text[start:start + class_chunk]
            n_class = z0_chunk.shape[0]
            z0_batch = z0_chunk.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_class, *z0_chunk.shape[1:])
            z1_batch = z1_ske.unsqueeze(1).expand(-1, n_class, -1, -1).reshape(B * n_class, *z1_ske.shape[1:])
            time_batch = timestep.unsqueeze(1).expand(-1, n_class).reshape(-1)
            z_time = self.psi(time_batch, z0_batch, z1_batch)
            pred_velocity = self.velocity_predictor(z_time, time_batch)
            target_velocity = self.Dt_psi(time_batch, z0_batch, z1_batch)
            mse_error_list.append(
                F.mse_loss(pred_velocity, target_velocity, reduction='none').mean((1, 2)).view(B, n_class)
            )
        mse_base = torch.cat(mse_error_list, dim=1)  # (B, C)

        ts_list = tuple(timesteps) if timesteps is not None else self.mt_timesteps
        K_ref = min(int(topk_refine if topk_refine is not None else max(self.arb_topk, 5)), C)
        top_mse0, top_idx = torch.topk(mse_base, k=K_ref, dim=1, largest=False)  # (B, K_ref)

        # Gather z0_text for Top-K_ref candidates per sample: (B * K_ref, L+1, D)
        z0_top = z0_text[top_idx.reshape(-1)]
        z1_top = z1_ske.unsqueeze(1).expand(-1, K_ref, -1, -1).reshape(B * K_ref, *z1_ske.shape[1:])
        mse_sum = torch.zeros_like(top_mse0)
        for t_val in ts_list:
            if abs(float(t_val) - t0) < 1e-6:
                mse_sum = mse_sum + top_mse0
            else:
                t_vec = torch.full((B * K_ref,), float(t_val), device=ske_256.device, dtype=z1_top.dtype)
                z_t = self.psi(t_vec, z0_top, z1_top)
                pred_v = self.velocity_predictor(z_t, t_vec)
                targ_v = self.Dt_psi(t_vec, z0_top, z1_top)
                mse_t = F.mse_loss(pred_v, targ_v, reduction='none').mean((1, 2)).view(B, K_ref)
                mse_sum = mse_sum + mse_t
        top_mse_mt = mse_sum / float(len(ts_list))

        mse_mt = torch.full_like(mse_base, float('inf'))
        mse_mt.scatter_(1, top_idx, top_mse_mt)

        if return_mu:
            return mse_base, mse_mt, mu_ske[:, -1, :]
        return mse_base, mse_mt

    # ------------------------------------------------------------------ Idea 1
    @torch.no_grad()
    def allpairs_topk_arbitrate(self, mse_fm, z_sim, diff_mat, topk=5, alpha=0.05):
        """Idea 1 (all-pairs tournament): antisymmetric pairwise margin across all (c_i, c_j) in Top-K."""
        if alpha <= 0.0 or topk <= 1:
            return torch.argmin(mse_fm, dim=1)

        B, C = mse_fm.shape
        K = min(int(topk), max(2, C // 2), C)
        top_mse, top_idx = torch.topk(mse_fm, k=K, dim=1, largest=False)  # (B, K)
        e1 = top_mse[:, 0:1].clamp(min=1e-6)  # (B, 1)

        # Antisymmetric pairwise DiT gap: -(e_i - e_j) / e_1 -> (B, K, K)
        rel_pair = -(top_mse.unsqueeze(2) - top_mse.unsqueeze(1)) / e1.unsqueeze(2)
        # Antisymmetric pairwise differential concept score: D[c_i, c_j] . z_sim -> (B, K, K)
        ti = top_idx.unsqueeze(2).expand(B, K, K)
        tj = top_idx.unsqueeze(1).expand(B, K, K)
        d_ij = diff_mat[ti, tj]  # (B, K, K, P)
        delta_ij = (d_ij * z_sim.view(B, 1, 1, -1)).sum(dim=-1)  # (B, K, K)

        margin = rel_pair + alpha * delta_ij  # (B, K, K), M_ij == -M_ji
        best_in_k = margin.mean(dim=-1).argmax(dim=1)
        return top_idx[torch.arange(B, device=mse_fm.device), best_in_k]

    @torch.no_grad()
    def runoff_topk_arbitrate(self, mse_fm, z_sim, diff_mat, topk=5, alpha=0.05):
        """Idea 1 (2-round runoff): beat c_1 first, then direct head-to-head final between top-2 challengers."""
        if alpha <= 0.0 or topk <= 1:
            return torch.argmin(mse_fm, dim=1)

        B, C = mse_fm.shape
        K = min(int(topk), max(2, C // 2), C)
        top_mse, top_idx = torch.topk(mse_fm, k=K, dim=1, largest=False)
        c1_idx = top_idx[:, 0]
        e1 = top_mse[:, 0:1].clamp(min=1e-6)
        rel_gap = (top_mse - e1) / e1

        c1_rep = c1_idx.unsqueeze(1).expand(B, K)
        delta_s = (diff_mat[top_idx, c1_rep] * z_sim.unsqueeze(1)).sum(dim=-1)
        utility = -rel_gap + alpha * delta_s  # (B, K), col 0 == 0

        top2_pos = torch.topk(utility, k=min(2, K), dim=1, largest=True).indices  # (B, 2)
        row = torch.arange(B, device=mse_fm.device)
        a_pos = top2_pos[:, 0]
        b_pos = top2_pos[:, 1]
        c_a = top_idx[row, a_pos]
        c_b = top_idx[row, b_pos]

        # Head-to-head runoff only when two non-c1 challengers both beat c1
        both_challengers = (a_pos != 0) & (b_pos != 0) & (utility[row, b_pos] > 0.0)
        e_a = top_mse[row, a_pos]
        e_b = top_mse[row, b_pos]
        e_min = torch.minimum(e_a, e_b).clamp(min=1e-6)
        delta_ba = (diff_mat[c_b, c_a] * z_sim).sum(dim=-1)
        b_wins = both_challengers & ((-(e_b - e_a) / e_min + alpha * delta_ba) > 0.0)
        return torch.where(b_wins, c_b, c_a)

    @torch.no_grad()
    def arbitrate(self, mse_fm, z_sim, diff_mat, topk=5, alpha=0.05, use_1=None, i1_mode=None):
        if use_1 is None:
            use_1 = self.use_1
        if i1_mode is None:
            i1_mode = self.i1_mode
        if not use_1:
            return self.differential_topk_arbitrate(mse_fm, z_sim, diff_mat, topk=topk, alpha=alpha)
        if i1_mode == 'runoff':
            return self.runoff_topk_arbitrate(mse_fm, z_sim, diff_mat, topk=topk, alpha=alpha)
        return self.allpairs_topk_arbitrate(mse_fm, z_sim, diff_mat, topk=topk, alpha=alpha)

    # ------------------------------------------------------------------ GZSL helper
    @torch.no_grad()
    def gzsl_scores_with_multit(self, skeleton_data, seen_classes, unseen_classes, attuned_semantics):
        """Compute standard mse_all, domain-refined multi-timestep (mse_seen_mt, mse_unseen_mt), and z_sim."""
        dev = self.class_concepts.device
        seen_t = torch.as_tensor(seen_classes, device=dev, dtype=torch.long)
        unseen_t = torch.as_tensor(unseen_classes, device=dev, dtype=torch.long)
        n_total = len(seen_classes) + len(unseen_classes)

        ske_256 = self._get_ske_256(skeleton_data)
        B = ske_256.shape[0]
        ske_rep = ske_256.unsqueeze(1).expand(-1, self.args.max_length + 1, -1)
        z1_ske, mu_ske, _ = self.motion_encoder(ske_rep)
        z0_all, _, _ = self.semantic_encoder(attuned_semantics[list(range(n_total))])

        t0 = float(self.args.step_ratio)
        timestep = torch.ones(B, device=ske_256.device) * t0
        class_chunk = self.args.eval_class_chunk or n_total
        mse_error_list = []
        for start in range(0, n_total, class_chunk):
            z0_chunk = z0_all[start:start + class_chunk]
            n_class = z0_chunk.shape[0]
            z0_batch = z0_chunk.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_class, *z0_chunk.shape[1:])
            z1_batch = z1_ske.unsqueeze(1).expand(-1, n_class, -1, -1).reshape(B * n_class, *z1_ske.shape[1:])
            time_batch = timestep.unsqueeze(1).expand(-1, n_class).reshape(-1)
            z_time = self.psi(time_batch, z0_batch, z1_batch)
            pred_velocity = self.velocity_predictor(z_time, time_batch)
            target_velocity = self.Dt_psi(time_batch, z0_batch, z1_batch)
            mse_error_list.append(
                F.mse_loss(pred_velocity, target_velocity, reduction='none').mean((1, 2)).view(B, n_class)
            )
        mse_all = torch.cat(mse_error_list, dim=1)  # (B, n_total)
        _, _, z_sim = self.infer_concepts(skeleton_data, mu_ske_p=mu_ske[:, -1, :])

        def _refine_domain(mse_dom, dom_t):
            C_d = len(dom_t)
            K_ref = min(max(self.arb_topk, 5), C_d)
            top_mse0, top_local = torch.topk(mse_dom, k=K_ref, dim=1, largest=False)
            top_global = dom_t[top_local]
            z0_top = z0_all[top_global.reshape(-1)]
            z1_top = z1_ske.unsqueeze(1).expand(-1, K_ref, -1, -1).reshape(B * K_ref, *z1_ske.shape[1:])
            mse_sum = torch.zeros_like(top_mse0)
            for t_val in self.mt_timesteps:
                if abs(float(t_val) - t0) < 1e-6:
                    mse_sum = mse_sum + top_mse0
                else:
                    t_vec = torch.full((B * K_ref,), float(t_val), device=ske_256.device, dtype=z1_top.dtype)
                    z_t = self.psi(t_vec, z0_top, z1_top)
                    pred_v = self.velocity_predictor(z_t, t_vec)
                    targ_v = self.Dt_psi(t_vec, z0_top, z1_top)
                    mse_sum = mse_sum + F.mse_loss(pred_v, targ_v, reduction='none').mean((1, 2)).view(B, K_ref)
            out = torch.full_like(mse_dom, float('inf'))
            out.scatter_(1, top_local, mse_sum / float(len(self.mt_timesteps)))
            return out

        mse_seen_mt = _refine_domain(mse_all[:, seen_t], seen_t)
        mse_unseen_mt = _refine_domain(mse_all[:, unseen_t], unseen_t)
        return mse_all, mse_seen_mt, mse_unseen_mt, z_sim

    @torch.no_grad()
    def gzsl_candidates_exp(self, mse_seen, mse_unseen, z_sim, seen_classes, unseen_classes,
                            alpha=None, use_1=None, i1_mode=None, use_3=None):
        if alpha is None:
            alpha = float(getattr(self.args, 'arb_alpha_gzsl', self.arb_alpha))
        dev = self.class_concepts.device
        seen_t = torch.as_tensor(seen_classes, device=dev, dtype=torch.long)
        unseen_t = torch.as_tensor(unseen_classes, device=dev, dtype=torch.long)

        diff_s = self.get_diff_matrix(seen_classes, axis_balanced=use_3)
        diff_u = self.get_diff_matrix(unseen_classes, axis_balanced=use_3)
        pred_seen = seen_t[self.arbitrate(
            mse_seen, z_sim, diff_s, topk=self.arb_topk, alpha=alpha, use_1=use_1, i1_mode=i1_mode
        )]
        pred_unseen = unseen_t[self.arbitrate(
            mse_unseen, z_sim, diff_u, topk=self.arb_topk, alpha=alpha, use_1=use_1, i1_mode=i1_mode
        )]
        min_seen = mse_seen.min(dim=1).values
        min_unseen = mse_unseen.min(dim=1).values
        log_ratio = torch.log(min_seen.clamp(min=1e-12) / min_unseen.clamp(min=1e-12))
        return {'pred_seen': pred_seen, 'pred_unseen': pred_unseen, 'log_ratio': log_ratio}
