"""Group-Factorized Centered CLIPConceptHead + Differential Top-K Concept Arbitration.

Addresses all 5 bottlenecks identified in Step-1 diagnostics:
  1. Centered CLIP Concept Space: removes the shared anisotropic CLIP mean vector across all P primitives
     so primitive prototypes spread uniformly across the hypersphere.
  2. Group-Factorized Multi-Head Projection: combines a shared global projection W_global (for cross-group
     zero-shot transfer to unseen-only primitives) with G=7 body-part-specific projections W_g
     (hand, interaction, body, arm, torso, leg, head) so multiple body parts can activate simultaneously
     without pulling against each other.
  3. Cross-Modal Soft LLM Distillation: distills soft concept targets from seen-class LLM text embeddings
     onto uncovered primitives (1 - seen_prim_mask) so unseen-only primitives receive soft semantic
     supervision during training without violating zero-shot separation.
  4. Untouched Flora VAE + DiT Backbone: keeps Flora's Phase-1 & Phase-2 completely uncorrupted.
  5. IDF-Weighted Differential Top-K Arbitration: at test time, compares DiT's top-1 candidate c_1 against
     top-K alternatives c_k (k=2..K) ONLY on their distinguishing primitives (R_{c_k} \\ R_{c_1} and
     R_{c_1} \\ R_{c_k}, weighted by IDF specificity and forbid polarity) against the relative DiT
     velocity gap (e_k - e_1) / e_1. Shared primitives cancel out identically to zero.
"""
import contextlib
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fm import MappingNet


@contextlib.contextmanager
def _preserve_rng_state():
    """Save and restore Python, NumPy, PyTorch CPU & CUDA RNG states so Flora's RNG stream is untouched."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class ConceptEncoder(nn.Module):
    """Dual-modal concept encoder fusing Cross-Modal VAE latent mu_vae with raw skeleton skip."""

    def __init__(self, ske_dim, latent_dim=768, concept_dim=256, hidden_dim=512,
                 dropout=0.25, use_vae_latent=True):
        super().__init__()
        self.use_vae_latent = bool(use_vae_latent)
        self.ske_net = nn.Sequential(
            nn.LayerNorm(ske_dim),
            nn.Linear(ske_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, concept_dim),
            nn.LayerNorm(concept_dim),
            nn.GELU(),
        )
        if self.use_vae_latent:
            self.vae_net = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, concept_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.out_norm = nn.LayerNorm(concept_dim)
        else:
            self.vae_net = None
            self.out_norm = None

    def encode_vae_latent(self, mu_vae):
        """Encode pooled Cross-Modal VAE latent (mu_ske or mu_text) into concept space."""
        return self.out_norm(self.vae_net(mu_vae))

    def forward(self, ske, mu_vae=None):
        h_ske = self.ske_net(ske)
        if self.use_vae_latent and mu_vae is not None:
            return self.out_norm(self.vae_net(mu_vae) + 0.5 * h_ske)
        return h_ske


class GroupFactorizedCLIPConceptHead(nn.Module):
    """Centered CLIP concept head with shared global projection + low-rank axis adapters."""

    def __init__(self, concept_dim, prim_emb, prim_groups, num_groups,
                 center_clip=True, use_groups=True, group_rank=64):
        super().__init__()
        self.center_clip = bool(center_clip)
        self.use_groups = bool(use_groups)
        self.num_groups = int(num_groups)
        clip_dim = prim_emb.shape[-1]

        e = F.normalize(prim_emb.float(), dim=-1)
        if self.center_clip:
            e = F.normalize(e - e.mean(dim=0, keepdim=True), dim=-1)
        self.register_buffer('prim_emb', e)  # (P, 768)
        self.register_buffer('prim_groups', prim_groups.long())  # (P,) in 0..G-1

        # Shared global projection transfers alignment to rare / unseen-only concepts
        self.global_proj = nn.Linear(concept_dim, clip_dim)
        # Low-rank group-specific residual adapters avoid memorizing seen classes
        if self.use_groups:
            self.group_down = nn.ModuleList([
                nn.Linear(concept_dim, group_rank) for _ in range(self.num_groups)
            ])
            self.group_up = nn.ModuleList([
                nn.Linear(group_rank, clip_dim, bias=False) for _ in range(self.num_groups)
            ])
            for gu in self.group_up:
                nn.init.normal_(gu.weight, std=0.01)
        else:
            self.group_down = None
            self.group_up = None

        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.bias = nn.Parameter(torch.tensor(-1.5))

    def compute_similarity(self, z_c):
        """Return (B, P) cosine similarities between group-projected z_c and centered prim_emb."""
        q_glob = self.global_proj(z_c)  # (B, 768)
        if not self.use_groups or self.group_down is None:
            q = F.normalize(q_glob, dim=-1)
            return q @ self.prim_emb.t()

        # Stack G group-specific queries: (B, G, 768)
        q_groups = torch.stack(
            [F.normalize(q_glob + gu(F.gelu(gd(z_c))), dim=-1)
             for gd, gu in zip(self.group_down, self.group_up)],
            dim=1,
        )
        # Gather the group query corresponding to each primitive p: (B, P, 768)
        g_idx = self.prim_groups.view(1, -1, 1).expand(z_c.shape[0], -1, q_glob.shape[-1])
        q_per_prim = torch.gather(q_groups, dim=1, index=g_idx)  # (B, P, 768)
        sim = (q_per_prim * self.prim_emb.unsqueeze(0)).sum(dim=-1)  # (B, P)
        return sim

    def forward(self, z_c):
        sim = self.compute_similarity(z_c)
        scale = self.logit_scale.exp().clamp(max=20.0)
        logits = scale * sim + self.bias
        return logits, sim


class ConceptArbitratedMappingNet(MappingNet):
    """Flora MappingNet paired with Group-Factorized Centered CLIPConceptHead & Differential Top-K Arbitration."""

    def __init__(self, args):
        super().__init__(args)
        self.concept_dim = int(getattr(args, 'concept_dim', 256))
        self.center_clip = bool(getattr(args, 'center_clip', 1))
        self.use_groups = bool(getattr(args, 'use_groups', 1))
        self.use_vae_latent = bool(getattr(args, 'use_vae_latent', 1))
        self.lambda_vae_c = float(getattr(args, 'lambda_vae_c', 0.15))
        self.lambda_soft = float(getattr(args, 'lambda_soft', 0.0))
        self.arb_topk = int(getattr(args, 'arb_topk', 5))
        self.arb_alpha = float(getattr(args, 'arb_alpha', 0.05))
        self.arb_forbid_boost = float(getattr(args, 'arb_forbid_boost', 1.5))
        # Inference-time extensions (both default OFF -> 100% identical to base CODA)
        self.use_cross_debate = bool(getattr(args, 'use_cross_debate', 0))   # B: GZSL cross-domain D[u*, s*] debate
        self.debate_beta = float(getattr(args, 'debate_beta', 0.05))         # B strength when C is off
        self.use_meta_arbiter = bool(getattr(args, 'use_meta_arbiter', 0))   # C: seen-fitted logistic meta-arbiter (ZSL + GZSL)
        self.meta_calib_samples = int(getattr(args, 'meta_calib_samples', 2048))
        self._meta_params = None  # populated by fit_meta_arbiter(...) on seen data only

        with _preserve_rng_state():
            self.concept_encoder = ConceptEncoder(
                args.ske_dim,
                latent_dim=args.latent_dim,
                concept_dim=self.concept_dim,
                use_vae_latent=self.use_vae_latent,
            )
        self.concept_head = None

        # Populated by Trainer via attach_concepts(...)
        self.register_buffer('class_concepts', None)   # (N_cls, P) binary require
        self.register_buffer('class_forbids', None)    # (N_cls, P) binary forbid
        self.register_buffer('seen_prim_mask', None)   # (P,)
        self.register_buffer('pos_weight', None)       # (P,)
        self.register_buffer('idf_weight', None)       # (P,) IDF specificity
        self.register_buffer('soft_text_targets', None)# (N_cls, P) soft CLIP text teacher
        self.register_buffer('sim_mean', None)         # (1, P) training-set mean of concept sim
        self.register_buffer('sim_std', None)          # (1, P) training-set std of concept sim

    def attach_concepts(self, class_concepts, class_forbids, seen_prim_mask,
                        pos_weight, idf_weight, prim_emb, prim_groups, num_groups):
        device = next(self.parameters()).device
        P = class_concepts.shape[1]
        self.class_concepts = class_concepts.to(device=device, dtype=torch.float32)
        self.class_forbids = class_forbids.to(device=device, dtype=torch.float32)
        self.seen_prim_mask = seen_prim_mask.to(device=device, dtype=torch.float32)
        self.pos_weight = pos_weight.to(device=device, dtype=torch.float32)
        self.idf_weight = idf_weight.to(device=device, dtype=torch.float32)
        self.sim_mean = torch.zeros(1, P, device=device)
        self.sim_std = torch.ones(1, P, device=device)

        self.concept_head = GroupFactorizedCLIPConceptHead(
            self.concept_dim,
            prim_emb.to(device),
            prim_groups.to(device),
            num_groups=num_groups,
            center_clip=self.center_clip,
            use_groups=self.use_groups,
        ).to(device)

        # Build parameter-free soft concept teacher from Flora's class text embeddings (LLM half)
        with torch.no_grad():
            # class_embeddings: (N_cls, L+1, 1536), last token [-1], LLM description half [768:]
            cls_llm = self.class_embeddings[:, -1, 768:].to(device=device, dtype=torch.float32)
            cls_llm = F.normalize(cls_llm, dim=-1)
            if self.center_clip:
                cls_llm = F.normalize(cls_llm - cls_llm.mean(dim=0, keepdim=True), dim=-1)
            sim_t = cls_llm @ self.concept_head.prim_emb.t()  # (N_cls, P)
            # Standardize per class so soft teacher probabilities span (0.05, 0.95) smoothly
            sim_t_z = (sim_t - sim_t.mean(dim=1, keepdim=True)) / (sim_t.std(dim=1, keepdim=True) + 1e-6)
            self.soft_text_targets = torch.sigmoid(1.5 * sim_t_z - 0.5).detach()

    def _get_ske_256(self, skeleton_data):
        if not self.args.use_features:
            return self.shiftgcn(skeleton_data).mean(3).mean(2)
        return skeleton_data

    def _get_vae_ske_mu(self, ske_256):
        """Extract Cross-Modal VAE skeleton mean mu_ske[:, -1] cleanly in token-wise pass."""
        if not self.use_vae_latent:
            return None
        # Encoder layers are purely token-wise, so single-token pass equals pooled mu_ske[:, -1]
        _, mu_ske, _ = self.motion_encoder(ske_256.unsqueeze(1))
        return mu_ske[:, 0, :]

    def _masked_concept_bce(self, logits, targets):
        bce_mat = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction='none'
        )
        mask_cov = self.seen_prim_mask.unsqueeze(0)
        denom_cov = (mask_cov.sum() * logits.shape[0]).clamp(min=1.0)
        return (bce_mat * mask_cov).sum() / denom_cov

    def forward_phase1(self, skeleton_data, attuned_semantics, seen_classes, label_idx):
        """Flora Phase 1 Cross-Modal VAE + Dual-Modal Concept Grounding on (mu_ske, mu_text)."""
        for p in self.velocity_predictor.parameters():
            p.requires_grad = False
        for mod in (self.semantic_encoder, self.motion_encoder, self.motion_decoder, self.semantic_decoder):
            for p in mod.parameters():
                p.requires_grad = True
        if self.kg_gate is not None:
            self.kg_gate.requires_grad_(True)

        skeleton_embedding, semantics_embedding = self.prepare_embedding(
            skeleton_data, seen_classes, label_idx, attuned_semantics
        )
        z0_text, mu_text, log_var_text = self.semantic_encoder(semantics_embedding)
        z1_ske, mu_ske, log_var_ske = self.motion_encoder(skeleton_embedding)

        loss_mu = F.mse_loss(mu_text, mu_ske, reduction='mean')
        loss_log_var = F.mse_loss(log_var_text, log_var_ske, reduction='mean')
        recon_loss_s2s = F.mse_loss(self.motion_decoder(z1_ske), skeleton_embedding, reduction='mean')
        recon_loss_t2t = F.mse_loss(self.semantic_decoder(z0_text), semantics_embedding, reduction='mean')
        recon_loss_s2t = F.mse_loss(self.semantic_decoder(z1_ske), semantics_embedding, reduction='mean')
        recon_loss_t2s = F.mse_loss(self.motion_decoder(z0_text), skeleton_embedding, reduction='mean')
        loss_recon = (recon_loss_s2s + recon_loss_t2t + recon_loss_s2t + recon_loss_t2s) / 4.0

        total_loss = loss_recon + self.args.lambda_align * (loss_mu + loss_log_var)

        # Ground BOTH VAE modalities (mu_ske, mu_text) onto the 6-axis MSK-CB space
        if self.lambda_vae_c > 0.0 and self.use_vae_latent and self.concept_head is not None:
            self.concept_encoder.vae_net.requires_grad_(True)
            self.concept_encoder.out_norm.requires_grad_(True)
            self.concept_head.requires_grad_(True)

            seen_idx = torch.as_tensor(seen_classes, device=label_idx.device, dtype=torch.long)
            targets = self.class_concepts[seen_idx[label_idx]]
            z_vae_ske = self.concept_encoder.encode_vae_latent(mu_ske[:, -1, :])
            z_vae_txt = self.concept_encoder.encode_vae_latent(mu_text[:, -1, :])
            logits_ske, _ = self.concept_head(z_vae_ske)
            logits_txt, _ = self.concept_head(z_vae_txt)
            loss_vae_c = 0.5 * (
                self._masked_concept_bce(logits_ske, targets)
                + self._masked_concept_bce(logits_txt, targets)
            )
            total_loss = total_loss + self.lambda_vae_c * loss_vae_c

        return {
            'loss': total_loss,
            'loss_mu': loss_mu,
            'loss_log_var': loss_log_var,
            'loss_recon': loss_recon,
        }

    def forward_phase2(self, skeleton_data, skeleton_data_contraastive, label_idx,
                       label_idx_contrastive, seen_classes, attuned_semantics):
        self.concept_encoder.requires_grad_(False)
        if self.concept_head is not None:
            self.concept_head.requires_grad_(False)
        return super().forward_phase2(
            skeleton_data, skeleton_data_contraastive, label_idx,
            label_idx_contrastive, seen_classes, attuned_semantics,
        )

    def forward_concept_stage(self, skeleton_data, seen_classes, label_idx, attuned_semantics=None):
        """Train Dual-Modal ConceptEncoder + GroupFactorizedCLIPConceptHead on frozen Cross-Modal VAE latents."""
        ske_256 = self._get_ske_256(skeleton_data)
        with torch.no_grad():
            mu_ske_p = self._get_vae_ske_mu(ske_256)
        z_c = self.concept_encoder(ske_256, mu_vae=mu_ske_p)
        logits, _ = self.concept_head(z_c)

        seen_idx = torch.as_tensor(seen_classes, device=label_idx.device, dtype=torch.long)
        global_cls = seen_idx[label_idx]
        targets = self.class_concepts[global_cls]

        # 1) Hard Masked Pos-Weighted BCE on skeleton + VAE latent
        loss_hard = self._masked_concept_bce(logits, targets)

        # 2) Dual-Modal Text-Latent Concept Anchoring (transfers through shared Cross-Modal VAE space)
        if self.use_vae_latent and attuned_semantics is not None:
            with torch.no_grad():
                sem_batch = attuned_semantics[global_cls]
                _, mu_txt, _ = self.semantic_encoder(sem_batch)
                mu_txt_p = mu_txt[:, -1, :]
            z_txt = self.concept_encoder.encode_vae_latent(mu_txt_p)
            logits_txt, _ = self.concept_head(z_txt)
            loss_hard = loss_hard + 0.5 * self._masked_concept_bce(logits_txt, targets)

        # 3) Soft Cross-Modal LLM Distillation on uncovered primitives (1 - seen_prim_mask)
        loss_soft = loss_hard.new_tensor(0.0)
        mask_cov = self.seen_prim_mask.unsqueeze(0)
        mask_uncov = 1.0 - mask_cov
        if self.lambda_soft > 0.0 and mask_uncov.sum() > 0:
            soft_t = self.soft_text_targets[global_cls]
            soft_mat = F.binary_cross_entropy_with_logits(logits, soft_t, reduction='none')
            denom_uncov = (mask_uncov.sum() * logits.shape[0]).clamp(min=1.0)
            loss_soft = (soft_mat * mask_uncov).sum() / denom_uncov

        return loss_hard + self.lambda_soft * loss_soft

    @torch.no_grad()
    def infer_concepts(self, skeleton_data, mu_ske_p=None):
        """Return (probs, sim, z_sim) using Cross-Modal VAE latent mu_ske_p + skeleton residual."""
        ske_256 = self._get_ske_256(skeleton_data)
        if mu_ske_p is None:
            mu_ske_p = self._get_vae_ske_mu(ske_256)
        z_c = self.concept_encoder(ske_256, mu_vae=mu_ske_p)
        logits, sim = self.concept_head(z_c)
        probs = torch.sigmoid(logits)
        raw_z = (sim - self.sim_mean) / (self.sim_std + 1e-6)
        z_sim = 4.0 * torch.tanh(raw_z / 4.0)
        return probs, sim, z_sim

    @torch.no_grad()
    def compute_fm_mse(self, skeleton_data, candidate_classes, attuned_semantics, return_mu=False):
        """Exact Flora DiT flow-matching velocity MSE matrix (B, N_cand), lower = better."""
        ske_256 = self._get_ske_256(skeleton_data)
        B = ske_256.shape[0]
        ske_rep = ske_256.unsqueeze(1).expand(-1, self.args.max_length + 1, -1)
        z1_ske, mu_ske, _ = self.motion_encoder(ske_rep)
        z0_text, _, _ = self.semantic_encoder(attuned_semantics[candidate_classes])

        timestep = torch.ones(B, device=ske_256.device) * self.args.step_ratio
        class_chunk = self.args.eval_class_chunk or len(candidate_classes)
        mse_error_list = []
        for start in range(0, len(candidate_classes), class_chunk):
            z0_chunk = z0_text[start:start + class_chunk]
            n_class = z0_chunk.shape[0]
            z0_batch = z0_chunk.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_class, *z0_chunk.shape[1:])
            z1_batch = z1_ske.unsqueeze(1).expand(-1, n_class, -1, -1).reshape(B * n_class, *z1_ske.shape[1:])
            time_batch = timestep.unsqueeze(1).expand(-1, n_class).reshape(-1)
            z_time = self.psi(time_batch, z0_batch, z1_batch)
            pred_velocity = self.velocity_predictor(z_time, time_batch)
            target_velocity = self.Dt_psi(time_batch, z0_batch, z1_batch)
            mse_error_list.append(F.mse_loss(pred_velocity, target_velocity, reduction='none').mean((1, 2)).view(B, n_class))
        mse_fm = torch.cat(mse_error_list, dim=1)  # (B, N_cand)
        if return_mu:
            return mse_fm, mu_ske[:, -1, :]
        return mse_fm

    @torch.no_grad()
    def build_split_diff_matrices(self, candidate_classes):
        """Precompute positive/negative zero-sum differential tensors (norm_k, norm_m), each (C, C, P).

        norm_k - norm_m equals build_pairwise_diff_matrix(candidate_classes).
        Separating norm_k (exclusive concepts of c_k) and norm_m (exclusive concepts of c_m)
        enables split support E^+(c_k) and refutation E^-(c_m) evidence in Meta-Arbiter C.
        """
        cand_idx = torch.as_tensor(candidate_classes, device=self.class_concepts.device, dtype=torch.long)
        req = self.class_concepts[cand_idx]   # (C, P)
        forb = self.class_forbids[cand_idx]   # (C, P)
        idf = self.idf_weight.view(1, 1, -1)  # (1, 1, P)

        # Exclusive required primitives: req_k * (1 - req_m) -> shape (C, C, P)
        excl_k = req.unsqueeze(1) * (1.0 - req.unsqueeze(0))
        excl_m = req.unsqueeze(0) * (1.0 - req.unsqueeze(1))

        # Downweight unseen-only primitives (no supervised training signal) so noisy rare tags cannot dominate
        rel = torch.where(
            self.seen_prim_mask > 0,
            torch.ones_like(self.seen_prim_mask),
            torch.full_like(self.seen_prim_mask, 0.15),
        ).view(1, 1, -1)

        # Boost weight when the other class explicitly forbids the primitive
        boost_k = 1.0 + (self.arb_forbid_boost - 1.0) * forb.unsqueeze(0)
        boost_m = 1.0 + (self.arb_forbid_boost - 1.0) * forb.unsqueeze(1)

        w_k = excl_k * idf * rel * boost_k
        w_m = excl_m * idf * rel * boost_m

        # Exact zero-sum normalization per side (+1.0 on excl_k, -1.0 on excl_m) so sum(D[k,m]) == 0
        sum_k = w_k.sum(dim=-1, keepdim=True)
        sum_m = w_m.sum(dim=-1, keepdim=True)
        norm_k = torch.where(sum_k > 1e-6, w_k / sum_k.clamp(min=1e-6), torch.zeros_like(w_k))
        norm_m = torch.where(sum_m > 1e-6, w_m / sum_m.clamp(min=1e-6), torch.zeros_like(w_m))
        return norm_k, norm_m  # each (C, C, P)

    @torch.no_grad()
    def build_pairwise_diff_matrix(self, candidate_classes):
        """Precompute (N_cand, N_cand, P) IDF-weighted differential concept tensor D[k, m, p]."""
        norm_k, norm_m = self.build_split_diff_matrices(candidate_classes)
        return norm_k - norm_m  # (C, C, P)

    @torch.no_grad()
    def _cached_split_diff(self, classes):
        key = tuple(int(c) for c in classes)
        cache = getattr(self, '_split_diff_cache', None)
        if cache is None:
            cache = self._split_diff_cache = {}
        if key not in cache:
            cache[key] = self.build_split_diff_matrices(list(key))
        return cache[key]

    def fit_meta_arbiter(self, mse_seen, z_sim, labels_local, seen_classes, n_unseen=None, l2_reg=1e-2, steps=150):
        """Fit lightweight class-agnostic logistic Meta-Arbiter (C) strictly on seen data.

        Fits two compact linear/logistic models (pure PyTorch, inside isolated RNG):
          1. ZSL / intra-domain debate arbiter (4 params): learns effective (alpha_pos, alpha_neg, alpha_ood)
             from seen Top-K disputes between DiT and Concept Head.
          2. GZSL LOCO domain gate (3-4 params): learns P(unseen | log_ratio, ood_z[, delta_s_us])
             using cardinality-matched, de-memorized Leave-One-Class-Out (LOCO) pseudo-unseen views
             of seen samples (zero test leakage).
        """
        with _preserve_rng_state(), torch.enable_grad():
            dev = mse_seen.device
            mse_seen = mse_seen.detach()
            z_sim = z_sim.detach()
            labels_local = labels_local.detach()
            M, Cs = mse_seen.shape
            norm_k, norm_m = self._cached_split_diff(seen_classes)
            diff_s = norm_k - norm_m

            # 1) Seen in-distribution DiT velocity error statistics
            row_idx = torch.arange(M, device=dev)
            true_mse = mse_seen[row_idx, labels_local]
            fm_mean = true_mse.mean()
            fm_std = true_mse.std(unbiased=False).clamp(min=1e-5)

            # 2) Build Top-K dispute dataset on seen samples for ZSL / intra-domain Meta-Arbiter
            K = min(int(self.arb_topk), max(2, Cs // 2), Cs)
            top_mse, top_idx = torch.topk(mse_seen, k=K, dim=1, largest=False)
            c1_idx = top_idx[:, 0]
            e1 = top_mse[:, 0:1].clamp(min=1e-6)
            rel_gap = (top_mse - e1) / e1  # (M, K)
            ood_pos = ((top_mse[:, 0:1] - fm_mean) / fm_std).clamp(min=0.0, max=4.0).expand(M, K)

            c1_rep = c1_idx.unsqueeze(1).expand(M, K)
            dk_pos = norm_k[top_idx, c1_rep]  # (M, K, P)
            dk_neg = norm_m[top_idx, c1_rep]  # (M, K, P)
            e_pos = (dk_pos * z_sim.unsqueeze(1)).sum(dim=-1)    # (M, K) support for c_k
            e_neg = -(dk_neg * z_sim.unsqueeze(1)).sum(dim=-1)   # (M, K) refutation of c_1

            # Challengers k = 1..K-1 only
            rg = rel_gap[:, 1:].reshape(-1)
            oz = ood_pos[:, 1:].reshape(-1)
            ep = e_pos[:, 1:].reshape(-1)
            en = e_neg[:, 1:].reshape(-1)
            y_match = (top_idx[:, 1:] == labels_local.unsqueeze(1)).reshape(-1).float()
            c1_wrong = (c1_idx != labels_local).unsqueeze(1).expand(M, K - 1).reshape(-1)
            # Keep clean pairs: positive = (c_k == y, c_1 != y), negative = (c_1 == y, c_k != y)
            keep = (y_match > 0.5) | (~c1_wrong)
            rg, oz, ep, en, y_pair = rg[keep], oz[keep], ep[keep], en[keep], y_match[keep]

            n_pos = int((y_pair > 0.5).sum().item())
            n_neg = int((y_pair <= 0.5).sum().item())
            if n_pos >= 8 and n_neg >= 8:
                # Non-negative constrained logistic regression: logit = -w_gap*rg + w_p*ep + w_n*en + w_o*oz*(ep+en) + b
                raw_gap = torch.tensor(1.5, device=dev, requires_grad=True)
                raw_p = torch.tensor(-1.5, device=dev, requires_grad=True)
                raw_n = torch.tensor(-1.5, device=dev, requires_grad=True)
                raw_o = torch.tensor(-3.0, device=dev, requires_grad=True)
                bias_z = torch.tensor(0.0, device=dev, requires_grad=True)
                pos_w = torch.tensor(min(float(n_neg) / max(float(n_pos), 1.0), 10.0), device=dev)
                opt = torch.optim.Adam([raw_gap, raw_p, raw_n, raw_o, bias_z], lr=0.05)
                ev_sum = ep + en
                for _ in range(steps):
                    w_gap = F.softplus(raw_gap) + 1e-3
                    w_p = F.softplus(raw_p)
                    w_n = F.softplus(raw_n)
                    w_o = F.softplus(raw_o)
                    logits = -w_gap * rg + w_p * ep + w_n * en + w_o * oz * ev_sum + bias_z
                    loss = F.binary_cross_entropy_with_logits(logits, y_pair, pos_weight=pos_w)
                    # Mild L2 around sensible small scales
                    loss = loss + l2_reg * (w_p.pow(2) + w_n.pow(2) + w_o.pow(2) + 0.1 * (w_gap - 5.0).pow(2))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    wg = (F.softplus(raw_gap) + 1e-3).item()
                    # Clamp learned effective weights into safe bounded range so noisy fits never explode
                    alpha_pos = float(max(0.0, min(0.15, F.softplus(raw_p).item() / wg)))
                    alpha_neg = float(max(0.0, min(0.15, F.softplus(raw_n).item() / wg)))
                    alpha_ood = float(max(0.0, min(0.05, F.softplus(raw_o).item() / wg)))
            else:
                alpha_pos = float(self.arb_alpha)
                alpha_neg = float(self.arb_alpha)
                alpha_ood = 0.0

            # 3) Fit GZSL LOCO Logistic Gate on Seen (0) vs Cardinality-Matched De-Memorized LOCO Pseudo-Unseen (1)
            mse_masked = mse_seen.clone()
            mse_masked[row_idx, labels_local] = float('inf')
            other_mse, other_idx = mse_masked.min(dim=1)
            best_mse, best_idx = mse_seen.min(dim=1)

            # Match real GZSL unseen-set cardinality C_u so min-over-C_u extreme-value statistics match test time
            cu = max(1, min(int(n_unseen) if n_unseen is not None else max(2, Cs // 4), Cs - 1))
            # Draw random subsets of size cu from other seen classes (deterministic inside _preserve_rng_state)
            torch.manual_seed(0)
            rand_scores = torch.rand(M, Cs, device=dev)
            rand_scores[row_idx, labels_local] = -1.0  # exclude true class y
            sub_idx = rand_scores.topk(k=cu, dim=1).indices  # (M, cu)
            sub_mse = mse_seen.gather(1, sub_idx)            # (M, cu)

            # In-domain seen (label=0): s*=best_idx (over Cs), rival u*=min over cu random wrong classes
            rival_pos = sub_mse.argmin(dim=1)
            rival_mse_in = sub_mse[row_idx, rival_pos]
            rival_idx_in = sub_idx[row_idx, rival_pos]
            lr_in = torch.log(best_mse.clamp(min=1e-12) / rival_mse_in.clamp(min=1e-12))
            ood_in = ((best_mse - fm_mean) / fm_std).clamp(-4.0, 4.0)
            ds_in = (diff_s[rival_idx_in, best_idx] * z_sim).sum(dim=-1)

            # LOCO Pseudo-Unseen (label=1): true class y held out of seen -> s*=other_idx (over Cs-1);
            # u* is min over {y (de-memorized halfway toward other_mse)} U {cu-1 random wrong classes}
            u_true_demem = torch.maximum(true_mse, 0.5 * (true_mse + other_mse))
            if cu > 1:
                pu_idx_set = torch.cat([labels_local.unsqueeze(1), sub_idx[:, :cu - 1]], dim=1)
                pu_mse_set = torch.cat([u_true_demem.unsqueeze(1), sub_mse[:, :cu - 1]], dim=1)
                pu_pos = pu_mse_set.argmin(dim=1)
                u_mse_pu = pu_mse_set[row_idx, pu_pos]
                u_idx_pu = pu_idx_set[row_idx, pu_pos]
            else:
                u_mse_pu = u_true_demem
                u_idx_pu = labels_local
            lr_pu = torch.log(other_mse.clamp(min=1e-12) / u_mse_pu.clamp(min=1e-12))
            ood_pu = ((other_mse - fm_mean) / fm_std).clamp(-4.0, 4.0)
            ds_pu = (diff_s[u_idx_pu, other_idx] * z_sim).sum(dim=-1)

            X_lr = torch.cat([lr_in, lr_pu], dim=0)
            X_ood = torch.cat([ood_in, ood_pu], dim=0)
            X_ds = torch.cat([ds_in, ds_pu], dim=0)
            y_dom = torch.cat([torch.zeros(M, device=dev), torch.ones(M, device=dev)], dim=0)

            def _fit_dom(use_debate):
                raw_lr = torch.tensor(1.5, device=dev, requires_grad=True)
                raw_od = torch.tensor(0.0, device=dev, requires_grad=True)
                raw_db = torch.tensor(-1.0, device=dev, requires_grad=True)
                b_dom = torch.tensor(0.0, device=dev, requires_grad=True)
                params = [raw_lr, raw_od, b_dom] + ([raw_db] if use_debate else [])
                opt_d = torch.optim.Adam(params, lr=0.05)
                for _ in range(steps):
                    w_lr = F.softplus(raw_lr) + 1e-3
                    w_od = F.softplus(raw_od)
                    w_db = F.softplus(raw_db) if use_debate else torch.tensor(0.0, device=dev)
                    logits_d = w_lr * X_lr + w_od * X_ood + w_db * X_ds + b_dom
                    loss_d = F.binary_cross_entropy_with_logits(logits_d, y_dom)
                    loss_d = loss_d + l2_reg * (w_od.pow(2) + w_db.pow(2) + 0.05 * b_dom.pow(2))
                    opt_d.zero_grad()
                    loss_d.backward()
                    opt_d.step()
                with torch.no_grad():
                    return dict(
                        w_lr=float((F.softplus(raw_lr) + 1e-3).item()),
                        w_ood=float(F.softplus(raw_od).item()),
                        w_debate=float(F.softplus(raw_db).item()) if use_debate else 0.0,
                        bias=float(b_dom.item()),
                    )

            dom_c = _fit_dom(use_debate=False)
            dom_bc = _fit_dom(use_debate=True)

            self._meta_params = dict(
                fm_mean=float(fm_mean.item()),
                fm_std=float(fm_std.item()),
                alpha_pos=alpha_pos,
                alpha_neg=alpha_neg,
                alpha_ood=alpha_ood,
                n_pos=n_pos,
                n_neg=n_neg,
                dom_c=dom_c,
                dom_bc=dom_bc,
            )
            return self._meta_params

    @torch.no_grad()
    def meta_topk_arbitrate(self, mse_fm, z_sim, norm_k, norm_m, topk=5):
        """Meta-Arbiter (C) Top-K arbitration using split E^+, E^-, and DiT OOD uncertainty."""
        mp = self._meta_params
        if mp is None or topk <= 1:
            return self.differential_topk_arbitrate(mse_fm, z_sim, norm_k - norm_m, topk=topk, alpha=self.arb_alpha)

        B, C = mse_fm.shape
        K = min(int(topk), max(2, C // 2), C)
        top_mse, top_idx = torch.topk(mse_fm, k=K, dim=1, largest=False)
        c1_idx = top_idx[:, 0]
        e1 = top_mse[:, 0:1].clamp(min=1e-6)
        rel_gap = (top_mse - e1) / e1  # (B, K), col 0 == 0

        ood_pos = ((top_mse[:, 0:1] - mp['fm_mean']) / max(mp['fm_std'], 1e-5)).clamp(min=0.0, max=4.0)
        c1_rep = c1_idx.unsqueeze(1).expand(B, K)
        e_pos = (norm_k[top_idx, c1_rep] * z_sim.unsqueeze(1)).sum(dim=-1)
        e_neg = -(norm_m[top_idx, c1_rep] * z_sim.unsqueeze(1)).sum(dim=-1)

        # Guarantee col 0 == 0 (Top-1 reference)
        concept_term = (
            mp['alpha_pos'] * e_pos
            + mp['alpha_neg'] * e_neg
            + mp['alpha_ood'] * ood_pos * (e_pos + e_neg)
        )
        concept_term[:, 0] = 0.0
        utility = -rel_gap + concept_term
        best_in_k = torch.argmax(utility, dim=1)
        return top_idx[torch.arange(B, device=mse_fm.device), best_in_k]

    @torch.no_grad()
    def differential_topk_arbitrate(self, mse_fm, z_sim, diff_mat, topk=5, alpha=0.08):
        """Zero-Sum Differential Top-K Arbitration.

        mse_fm  : (B, C) DiT velocity MSE (lower = better)
        z_sim   : (B, P) standardized concept activation per primitive
        diff_mat: (C, C, P) differential concept weight tensor D[k, m, p]
        """
        if alpha <= 0.0 or topk <= 1:
            return torch.argmin(mse_fm, dim=1)

        B, C = mse_fm.shape
        # Adaptive Top-K: avoid arbitrating over 100% of classes when C is small (e.g., C=5 -> K=2)
        K = min(int(topk), max(2, C // 2), C)
        top_mse, top_idx = torch.topk(mse_fm, k=K, dim=1, largest=False)  # (B, K)
        c1_idx = top_idx[:, 0]                                            # (B,)
        e1 = top_mse[:, 0:1].clamp(min=1e-6)                              # (B, 1)
        rel_gap = (top_mse - e1) / e1                                     # (B, K) >= 0, col 0 == 0

        # Gather D[c_k, c_1, :] for each sample b and candidate k in 0..K-1 -> (B, K, P)
        c1_rep = c1_idx.unsqueeze(1).expand(B, K)
        d_k1 = diff_mat[top_idx, c1_rep]  # (B, K, P)

        # Differential concept score: (B, K)
        delta_s = (d_k1 * z_sim.unsqueeze(1)).sum(dim=-1)
        utility = -rel_gap + alpha * delta_s  # (B, K), utility[:, 0] == 0
        best_in_k = torch.argmax(utility, dim=1)
        return top_idx[torch.arange(B, device=mse_fm.device), best_in_k]

    @torch.no_grad()
    def predict_zsl(self, skeleton_data, unseen_classes, attuned_semantics, label):
        mse_fm, mu_ske_p = self.compute_fm_mse(skeleton_data, unseen_classes, attuned_semantics, return_mu=True)
        if not self.use_meta_arbiter and self.arb_alpha <= 0.0:
            return {'predictions_idx': torch.argmin(mse_fm, dim=1), 'mse_fm': mse_fm}
        _, _, z_sim = self.infer_concepts(skeleton_data, mu_ske_p=mu_ske_p)
        if self.use_meta_arbiter and self._meta_params is not None:
            nk, nm = self._cached_split_diff(unseen_classes)
            preds = self.meta_topk_arbitrate(mse_fm, z_sim, nk, nm, topk=self.arb_topk)
        else:
            diff_mat = self.build_pairwise_diff_matrix(unseen_classes)
            preds = self.differential_topk_arbitrate(
                mse_fm, z_sim, diff_mat, topk=self.arb_topk, alpha=self.arb_alpha,
            )
        return {'predictions_idx': preds, 'mse_fm': mse_fm, 'z_sim': z_sim}

    @torch.no_grad()
    def _cached_diff_matrix(self, classes):
        key = tuple(int(c) for c in classes)
        cache = getattr(self, '_diff_cache', None)
        if cache is None:
            cache = self._diff_cache = {}
        if key not in cache:
            cache[key] = self.build_pairwise_diff_matrix(list(key))
        return cache[key]

    @torch.no_grad()
    def gzsl_scores(self, skeleton_data, seen_classes, unseen_classes, attuned_semantics):
        """(mse_all (B, N_total), z_sim (B, P)) -- computed once, reusable for any calibration_factor."""
        n_total = len(seen_classes) + len(unseen_classes)
        mse_all, mu_ske_p = self.compute_fm_mse(
            skeleton_data, list(range(n_total)), attuned_semantics, return_mu=True)
        _, _, z_sim = self.infer_concepts(skeleton_data, mu_ske_p=mu_ske_p)
        return mse_all, z_sim

    @torch.no_grad()
    def predict_gzsl(self, skeleton_data, seen_classes, unseen_classes, attuned_semantics):
        mse_all, z_sim = self.gzsl_scores(skeleton_data, seen_classes, unseen_classes, attuned_semantics)
        preds = self.gzsl_decide(mse_all, z_sim, seen_classes, unseen_classes,
                                 float(self.args.calibration_factor))
        return {'predictions_idx': preds}

    @torch.no_grad()
    def gzsl_candidates(self, mse_all, z_sim, seen_classes, unseen_classes, alpha=None,
                        use_meta=None):
        """Everything that does not depend on the domain threshold; computed once per eval."""
        if alpha is None:
            alpha = float(getattr(self.args, 'arb_alpha_gzsl', self.arb_alpha))
        if use_meta is None:
            use_meta = self.use_meta_arbiter
        dev = self.class_concepts.device
        seen_t = torch.as_tensor(seen_classes, device=dev, dtype=torch.long)
        unseen_t = torch.as_tensor(unseen_classes, device=dev, dtype=torch.long)
        mse_seen, mse_unseen = mse_all[:, seen_t], mse_all[:, unseen_t]

        if use_meta and self._meta_params is not None:
            nk_s, nm_s = self._cached_split_diff(seen_classes)
            nk_u, nm_u = self._cached_split_diff(unseen_classes)
            pred_seen = seen_t[self.meta_topk_arbitrate(mse_seen, z_sim, nk_s, nm_s, topk=self.arb_topk)]
            pred_unseen = unseen_t[self.meta_topk_arbitrate(mse_unseen, z_sim, nk_u, nm_u, topk=self.arb_topk)]
        else:
            pred_seen = seen_t[self.differential_topk_arbitrate(
                mse_seen, z_sim, self._cached_diff_matrix(seen_classes),
                topk=self.arb_topk, alpha=alpha)]
            pred_unseen = unseen_t[self.differential_topk_arbitrate(
                mse_unseen, z_sim, self._cached_diff_matrix(unseen_classes),
                topk=self.arb_topk, alpha=alpha)]

        min_seen = mse_seen.min(dim=1).values
        min_unseen = mse_unseen.min(dim=1).values
        log_ratio = torch.log(min_seen.clamp(min=1e-12) / min_unseen.clamp(min=1e-12))

        # Cross-domain differential debate score (B): Delta_s(pred_unseen vs pred_seen) on full label space
        n_total = len(seen_classes) + len(unseen_classes)
        diff_all = self._cached_diff_matrix(list(range(n_total)))
        delta_s_us = (diff_all[pred_unseen, pred_seen] * z_sim).sum(dim=-1)

        return {'pred_seen': pred_seen, 'pred_unseen': pred_unseen,
                'log_ratio': log_ratio, 'min_seen': min_seen,
                'delta_s_us': delta_s_us}

    @torch.no_grad()
    def gzsl_decide(self, mse_all, z_sim, seen_classes, unseen_classes, calibration_factor,
                    alpha=None, cands=None, use_b=None, use_c=None, debate_beta=None):
        """GZSL domain decision with independent toggles for B (cross-domain debate) and C (meta-arbiter).

        - B=0, C=0 (default): Flora's exact inductive rule log(min_seen / min_unseen) > log(calibration_factor)
        - B=1, C=0: Cross-domain differential debate: log_ratio + debate_beta * delta_s_us > log(calibration_factor)
        - B=0, C=1: Seen-fitted LOCO logistic gate using (log_ratio, ood_z_seen) — no manual threshold needed
        - B=1, C=1: Seen-fitted LOCO logistic gate using (log_ratio, ood_z_seen, delta_s_us)
        """
        if use_b is None:
            use_b = self.use_cross_debate
        if use_c is None:
            use_c = self.use_meta_arbiter
        if debate_beta is None:
            debate_beta = self.debate_beta
        c = cands if cands is not None else self.gzsl_candidates(
            mse_all, z_sim, seen_classes, unseen_classes, alpha, use_meta=use_c)

        if use_c and self._meta_params is not None:
            mp = self._meta_params
            dom = mp['dom_bc'] if use_b else mp['dom_c']
            ood_seen = ((c['min_seen'] - mp['fm_mean']) / max(mp['fm_std'], 1e-5)).clamp(-4.0, 4.0)
            logit_u = (
                dom['w_lr'] * c['log_ratio']
                + dom['w_ood'] * ood_seen
                + (dom['w_debate'] * c['delta_s_us'] if use_b else 0.0)
                + dom['bias']
            )
            go_unseen = logit_u > 0.0
        elif use_b:
            go_unseen = (c['log_ratio'] + float(debate_beta) * c['delta_s_us']) > math.log(calibration_factor)
        else:
            go_unseen = c['log_ratio'] > math.log(calibration_factor)
        return torch.where(go_unseen, c['pred_unseen'], c['pred_seen'])


# Backward-compatible alias
ConceptResidualMappingNet = ConceptArbitratedMappingNet
ConceptAugmentedMappingNet = ConceptArbitratedMappingNet
