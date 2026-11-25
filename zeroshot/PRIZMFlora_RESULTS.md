# Flora / PRIZM experiment results

Updated 25 Nov 2026 against [the manuscript](manuscript/main.tex) and completed run logs. **PRIZM** combines Order-aware Rule Expansion (ORE), Polarity-aware Primitive Composition (PPC), and COA-Fuse. The standard Xsub results in the manuscript use seed 1. The earlier three-seed standard ZSL experiments are recorded below alongside the paper-facing results. The 11 Nov snapshot is retained at the end.

Protocol: paper setting (1000 + 200 iterations), ZSL (`best` = best checkpoint on unseen) and GZSL (`best` = checkpoint with highest harmonic mean `H`). Because Flora is not deterministic across GPU types, controlled reruns (`No KG`, ablations) use the same GPU and seed as the PRIZM runs they are compared with; paper baselines are taken directly from Flora.

## 1. Current main method: PRIZM (SeqKG + COA-Fuse)

- **SeqKG (ORE)**: KG v2 (82 primitives) plus 29 order primitives and 14 reverse-order forbids; class pairs with identical rules 7 → 0 (111 primitives total).
- **PPC** uses (1+λ)·mean(require) − λ·mean(order-forbid), with λ = 1. The weights sum to one, so a common offset in the primitive embeddings carries through unchanged. The correction can change the direction and norm.
- **COA-Fuse** applies centering (C), orthogonalization (O), and ambiguity-guided scaling (A). The last step uses text–rule disagreement to scale the base KG weight β = 0.3 by a class-specific factor capped at γ = 3. PPC and COA-Fuse have no learnable parameters.
- **Training and inference** reuse Flora's encoders, losses, optimization schedule, and velocity-MSE decision rule. Frozen CLIP embeddings and class-level rules supply the fixed semantic input to both training phases. Training uses seen skeleton sequences. GZSL also reuses Flora's seen/unseen calibration.
- Code is in [ORE](Flora/nesy4_seqkg.py), [PPC](Flora/nesy4_1_forbid.py), and [COA-Fuse](Flora/nesy4_1_1_fuse.py). See the [method](manuscript/main.tex) and [additional controlled analyses](progress/2026-11-13_flora_nesy_notes.md).

### ZSL, STAR features (mean of seeds 1–3, best)

| Split | Flora paper | none (rerun) | compose v2 | SeqKG + forbid | **SeqKG + COA-Fuse** (mean ± std) | Δ vs paper |
|---|---:|---:|---:|---:|---:|---:|
| 55/5 | 85.8 | 85.14 | 85.28 | 85.16 | 85.24 ± 0.25 | −0.56 |
| 48/12 | 61.5 | 60.87 | 61.68 | 61.55 | **62.39 ± 1.27** | +0.89 |
| 110/10 | 80.7 | 78.42 | 79.70 | 80.14 | **81.10 ± 0.47** | +0.40 |
| 96/24 | 64.1 | 67.20 | 69.13 | 68.65 | 68.16 ± 1.23 | +4.06 |
| mean | | 72.91 | 73.95 | 73.88 | **74.22** | **+1.20** |

Per-seed COA-Fuse (s1 / s2 / s3): 55/5 85.09 / 85.09 / 85.53; 48/12 63.75 / 62.20 / 61.23; 110/10 80.63 / 81.10 / 81.57; 96/24 66.96 / 69.42 / 68.09.

Notes:
- The 96/24 gain over the paper is mostly the rerun itself (`none` is already +3.10). That split is unstable (best − last ≈ 8–12 points).
- COA-Fuse vs compose v2: +0.71 / +1.40 / −0.04 / −0.97 (48/12, 110/10, 55/5, 96/24); mean +0.28, inside seed noise. Only 110/10 is consistent (3/3 seeds).
- Centering alone (C-Fuse) gives 61.86 (48/12) and 80.94 (110/10). The shuffled-KG control (below) shows this is not a KG-independent shift: centering a shuffled KG gives 58.28 / 77.77.
- SeqKG + forbid is on par with compose (mean −0.08) but separates reversed-order class pairs: centered cosine 0.99 → 0.78–0.81.
- In the standard ZSL splits, at most one member of each reversed pair is unseen, so the corresponding labels cannot compete directly. The released PURLS features cover splits where both members are unseen and support a separate inference ablation.

The seed-1 ZSL values shown in the paper are **85.1 / 63.8 / 80.6 / 67.0** on STAR and **85.3 / 64.7 / 81.4 / 66.8** on SynSE (55/5, 48/12, 110/10, 96/24). The larger unseen sets benefit most with STAR in the comparison against published Flora. With SynSE, the clearest gain is on 110/10. The matched No KG run for STAR 96/24 already exceeds published Flora, so that improvement over the published reference does not establish a KG effect on its own.

### ZSL, SynSE features (SeqKG + COA-Fuse, seeds 1–3, best)

| Split | s1 / s2 / s3 | mean ± std | Flora paper (SynSE) | Δ |
|---|---|---:|---:|---:|
| 55/5 | 85.32 / 84.66 / 86.50 | 85.49 ± 0.93 | 86.3 | −0.81 |
| 48/12 | 64.68 / 62.17 / 63.94 | 63.60 ± 1.29 | 65.3 | −1.70 |
| 110/10 | 81.37 / 80.71 / 82.27 | 81.45 ± 0.78 | 79.6 | **+1.85** |
| 96/24 | 66.78 / 66.30 / 65.16 | 66.08 ± 0.85 | 66.4 | −0.32 |
| mean | | | | −0.25 |

`last10` (mean of seeds): 82.87 / 61.65 / 79.00 / 60.56 for 55/5, 48/12, 110/10, 96/24. Seed-1 reference runs in the SynSE folder (none / compose, as found there): Δ best vs none −0.37 / +1.22 / +1.25 / +2.50, vs compose −0.23 / +0.15 / −0.50 / +0.18 (55/5, 48/12, 110/10, 96/24).
In `main.tex` Table 1 (seed 1): **PRIZM†** is 85.3 / 64.7 / 81.4 / 66.8 (4-split mean **74.5%** vs Flora† paper **74.4%**).

### Component ablation (ZSL, STAR features, seed 1, same GPU — from `main.tex`)

| Semantics | 55/5 | 48/12 | 110/10 | 96/24 | Mean |
|---|---:|---:|---:|---:|---:|
| Flora (paper) | 85.8 | 61.5 | 80.7 | 64.1 | 73.0 |
| No KG (Flora, rerun, seed 1) | **85.5** | 62.1 | 77.6 | 67.1 | 73.1 |
| KG v2 compose (82 primitives, no ORE/PPC) | 85.4 | 62.9 | 79.2 | **68.5** | 74.0 |
| + ORE + PPC (raw add) | 84.7 | **64.0** | 79.2 | 67.5 | 73.9 |
| + COA-Fuse (= PRIZM, seed 1) | 85.1 | 63.8 | **80.6** | 67.0 | **74.1** |

### COA-Fuse step-by-step ablation (17 Nov, STAR features, seed 1, same GPU session)

Run in `ablation_b_samegpu/` (`best` / `last10`, %):

| Fusion | 48/12 (best / last10) | 110/10 (best / last10) |
|---|---:|---:|
| No KG | 62.96 / 60.38 | 78.11 / 74.18 |
| ORE + PPC | 63.96 / 61.94 | 79.22 / 76.64 |
| + Center (C-Fuse) | 63.69 / 61.45 | 80.16 / 76.41 |
| + Orth (CO-Fuse) | **64.08** / 61.71 | 80.16 / 76.91 |
| + Ambiguity-guided scaling (COA-Fuse = PRIZM) | 63.75 / **61.95** | **80.63** / **77.24** |

Centering accounts for the largest incremental gain on 110/10. Orthogonalization recovers the accuracy lost after centering on 48/12. The class-specific scaling helps 110/10 and slightly reduces accuracy on 48/12.

### GZSL (PRIZM = SeqKG + COA-Fuse, seed 1, RTX 5090 — from `main.tex`)

Scores are S / U / H (%) at the checkpoint with the largest harmonic mean `H`.

| Method | Feat | 55/5 (S / U / H) | 48/12 (S / U / H) | 110/10 (S / U / H) | 96/24 (S / U / H) | Mean H |
|---|---|---|---|---|---|---:|
| Flora (paper) | STAR | 77.7 / 75.6 / 76.6 | 66.9 / 49.0 / 56.6 | 59.8 / 70.5 / 64.7 | 53.7 / 52.2 / 52.9 | 62.7 |
| **PRIZM** (seed 1) | STAR | 78.0 / 74.4 / 76.2 | 70.8 / 49.7 / 58.4 | 59.6 / 72.4 / 65.4 | 50.5 / 61.6 / **55.5** | **63.9** |
| Flora† (paper) | SynSE | 75.9 / 78.8 / 77.4 | 63.7 / 57.5 / 60.5 | 66.2 / 66.0 / 66.1 | 55.9 / 50.7 / 53.2 | **64.3** |
| **PRIZM†** (seed 1) | SynSE | 78.3 / 74.0 / 76.1 | 68.4 / 52.3 / 59.3 | 62.9 / 72.9 / **67.5** | 53.1 / 53.8 / 53.4 | 64.1 |

Notes:
- With STAR features, PRIZM improves `H` over the Flora paper on 48/12 (+1.8), 110/10 (+0.7), and 96/24 (+2.6, best overall at 55.5%), and is −0.4 on 55/5 (4-split mean `H`: 63.9% vs 62.7%).
- Gains over Flora on NTU-120 come mainly from unseen accuracy `U`, with some reductions in seen accuracy `S`.
- With SynSE features, PRIZM† achieves the best `H` on 110/10 (67.5%, +1.4 over Flora†) and +0.2 on 96/24, while trailing on 55/5 (−1.3) and 48/12 (−1.2); 4-split mean `H` is 64.1% vs 64.3%. As in ZSL, 110/10 is the split where the gain holds for both feature sets.

#### GZSL fusion ablation (H %, best / last-10, STAR features, seed 1, same GPU)

| Semantics | 55/5 | 48/12 | 110/10 | 96/24 | Mean |
|---|---|---|---|---|---:|
| No KG (Flora, rerun) | 75.9 / **72.8** | 55.3 / 54.0 | — | — | — |
| KG, raw add (ORE, uniform compose) | 75.6 / 71.6 | **58.7** / **56.4** | 64.8 / 62.7 | **55.5** / **53.6** | 63.7 / **61.1** |
| COA-Fuse (= PRIZM) | **76.2** / **72.8** | 58.4 / 55.7 | **65.4** / **63.7** | **55.5** / 52.1 | **63.9** / **61.1** |

- On NTU-60 vs the `No KG` rerun, PRIZM improves `H` by +3.1 on 48/12 (58.4 vs 55.3) and is slightly above on 55/5 (76.2 vs 75.9; `main.tex` notes +0.2 from unrounded values).
- Between `raw add` and `COA-Fuse`, the mean difference is +0.2 best `H` and 0.0 last-10 `H` (61.1%). Only 110/10 improves on both best (+0.6) and last-10 (+1.0); on 96/24 best `H` ties (55.5%) while COA-Fuse drops faster in the last 10 evaluations (−1.5). The GZSL gains over Flora therefore come mainly from the KG prior itself, with COA-Fuse adding specifically on 110/10.

### Low-shot ZSL training (SynSE features, seed 1, RTX 5090 — from `main.tex`)

Trained on a fraction of the samples of each seen class, with at least one per class. Evaluation uses the full unseen test set. Entries are top-1 ZSL accuracy (%).

| Training fraction | Method | 55/5 | 48/12 | 110/10 | 96/24 | Mean |
|---|---|---:|---:|---:|---:|---:|
| 1% | Flora | 82.8 | 46.5 | 77.4 | 58.0 | 66.2 |
| 1% | PRIZM | 81.6 | 55.0 | 81.2 | 58.0 | 68.9 |
| 5% | Flora | 86.5 | 54.3 | 78.9 | 65.1 | 71.2 |
| 5% | PRIZM | 85.1 | 63.3 | 81.6 | 66.5 | 74.1 |
| 10% | Flora | 85.6 | 56.1 | 78.1 | 65.9 | 71.4 |
| 10% | PRIZM | 84.8 | 62.6 | 83.4 | 66.8 | 74.4 |
| 50% | Flora | 85.6 | 55.4 | 78.1 | 65.8 | 71.2 |
| 50% | PRIZM | 85.7 | 63.0 | 82.6 | 66.1 | 74.4 |

- The mean is close to the full-data PRIZM mean (74.5%) from the 5% setting onward. Most of the advantage comes from 48/12 and 110/10. The 55/5 No KG rerun reaches 82.6% at 1%, ahead of PRIZM's 81.6%.
- [Low-shot mean and split-wise difference plot](manuscript/fig_lowshot_results.png)

### NTU cross-view and cross-setup (STAR, seed 1)

| Protocol | Split | Flora ZSL | PRIZM ZSL | Flora S / U / H | PRIZM S / U / H |
|---|---|---:|---:|---|---|
| NTU-60 Xview | 55/5 | 85.2 | 85.8 | 82.7 / 76.5 / 79.5 | 81.3 / 76.4 / 78.8 |
| NTU-60 Xview | 48/12 | 64.9 | 65.4 | 75.4 / 50.0 / 60.1 | 76.0 / 50.5 / 60.7 |
| NTU-120 Xset | 110/10 | 76.0 | 79.0 | 62.8 / 65.1 / 63.9 | 62.6 / 71.1 / 66.5 |
| NTU-120 Xset | 96/24 | 63.7 | 67.6 | 55.4 / 56.3 / 55.9 | 56.7 / 60.4 / 58.5 |

PRIZM improves ZSL on all four splits. The larger gains on NTU-120 Xset extend to GZSL, mostly through increased unseen accuracy. [Cross-protocol comparison plot](manuscript/fig_cross_protocol.png)

### PKU-MMD I basic splits (STAR, seed 1)

| Protocol | Split | Flora ZSL | PRIZM ZSL | Flora S / U / H | PRIZM S / U / H |
|---|---|---:|---:|---|---|
| Xsub | 46/5 | 79.1 | 67.07 | 76.0 / 65.9 / 70.6 | 78.78 / 66.67 / 72.22 |
| Xsub | 39/12 | 55.4 | 55.26 | 74.5 / 52.3 / 61.5 | 72.40 / 53.51 / 61.54 |
| Xview | 46/5 | 76.3 | 65.60 | 76.0 / 71.4 / 73.7 | 84.77 / 63.61 / 72.68 |
| Xview | 39/12 | 58.7 | 60.71 | 77.2 / 55.6 / 64.6 | 79.59 / 56.44 / 66.05 |

- The clearest improvement is on Xview 39/12. Both 46/5 splits trail Flora in ZSL. In GZSL, 46/5 Xsub improves H, while 46/5 Xview trades higher S for lower U and H.
- The four basic runs adapt Flora's PKU SMIE–STAR split-1 configuration with `max_length=30`, retaining its calibration factor. This override is scoped to PKU basic and leaves the NTU settings and released PKU random lengths in place. [Completed basic-run logs](Flora/output/nesy/pku/text_l30/)
- Against the earlier basic-run logs, ZSL changed from 34.56 to 55.26 on 39/12 Xsub and from 40.62 to 60.71 on 39/12 Xview. It went from 76.31 to 67.07 on 46/5 Xsub and from 74.46 to 65.60 on 46/5 Xview. The PKU update produced opposite trends for the two splits, so fixing text truncation did not uniformly raise accuracy.

### PURLS challenging splits (Flora's 1s-Shift-GCN, seed 1)

| Dataset | Xsub split | Flora ZSL | PRIZM ZSL | PRIZM − Flora, rounded pp |
|---|---|---:|---:|---:|
| NTU-60 | 40/20 | 31.1 | 31.05 | 0.0 |
| NTU-60 | 30/30 | 35.7 | 34.64 | −1.1 |
| NTU-120 | 80/40 | 40.1 | 38.80 | −1.3 |
| NTU-120 | 60/60 | 29.0 | 30.10 | +1.1 |

Results vary with the class partition. The largest unseen set improves, and the other splits are tied or below Flora at the manuscript's precision. The table reports whole-split accuracy. [Completed PURLS logs](Flora/output/nesy/hard/)

### PPC inference ablation on reversed PURLS pairs

Both variants reuse the released PURLS features, additive fusion with β = 0.3, and seed 1 on the RTX 5090. Positive-only composition uses λ = 0. Signed composition uses λ = 1. Each variant predicts over the full unseen label set at its highest-accuracy whole-split ZSL checkpoint. For every pair, we pool samples from the two ground-truth classes and count correct predictions, predictions of the reversed counterpart in either direction, and predictions of other unseen labels.

| Xsub split | Reversed pair | Samples | ORE correct / reverse / other (%) | ORE + PPC correct / reverse / other (%) |
|---|---|---:|---|---|
| NTU-60 40/20 | wear jacket / take off jacket | 551 | 3.8 / 18.7 / 77.5 | 4.9 / 19.1 / 76.0 |
| NTU-60 40/20 | wear a shoe / take off a shoe | 547 | 3.1 / 4.2 / 92.7 | 2.4 / 3.3 / 94.3 |
| NTU-60 30/30 | wear a shoe / take off a shoe | 547 | 7.5 / 11.0 / 81.5 | 7.1 / 9.0 / 83.9 |

For the shoe pair, fewer predictions go to the reversed counterpart on both NTU-60 splits, while more go to other unseen actions and slightly fewer are correct. Both the correct and reversed-counterpart rates increase slightly for the jacket pair. The pair-level results complement the centered-cosine analysis by tracking the labels the model actually predicts.

[Inference figure](manuscript/fig_purls_confusion.png) · [Reproduction and plotting script](Flora/plot_purls_confusion.py)

### Random splits (SA-DVAE ST-GCN features, 3-split mean, seed 1, RTX 5090 — from `main.tex`)

Average ZSL accuracy and GZSL `H` (%) over the three random seen/unseen splits of SA-DVAE. PKU-MMD I (46/5) uses rules mapped from NTU-120 (49 classes unchanged; *put something inside pocket* and *take out something from pocket* split from *reach into pocket* with a hand-in-front primitive and opposite sequences; ORE separates all 4 reversed pairs).

| Method | NTU-60 55/5 (ZSL / H) | NTU-120 110/10 (ZSL / H) | PKU-MMD I 46/5 (ZSL / H) |
|---|---|---|---|
| Flora (paper) | **88.6** / 80.2 | 71.2 / 63.0 | **71.6** / **59.5** |
| **PRIZM** (seed 1) | **88.6** / **81.4** | **72.9** / **64.8** | 69.0 / 58.3 |
| Δ vs Flora paper | 0.0 / +1.2 | **+1.7** / **+1.8** | −2.6 / −1.2 |

- Per-split PRIZM breakdown for PKU-MMD I is 51.32 / 75.13 / 80.63 for ZSL and 47.69 / 59.46 / 67.64 for H. The updated split 3 uses the pooled embedding of the full KG description at the released `L=20`. [Split-3 rerun logs](Flora/output/nesy/pku_full_primitives/sadave/)
- Split 3 changed from 81.84 to 80.63 in ZSL and from 67.16 to 67.64 in H. The three-split PKU average in the manuscript changed from 69.4 / 58.1 to 69.0 / 58.3 in ZSL / H.
- The three random splits vary widely in difficulty; the clearest gain over Flora again appears on NTU-120 (+1.7 ZSL, +1.8 `H`).

### SMIE–STAR random Xsub splits (Shift-GCN, seed 1)

| Dataset | Flora mean ZSL / H | PRIZM mean ZSL / H |
|---|---|---|
| NTU-60 55/5 | 85.1 / 71.7 | 81.9 / 71.6 |
| PKU-MMD I 46/5 | 76.5 / 68.4 | 69.5 / 61.5 |

| Dataset | Split | PRIZM ZSL | PRIZM S | PRIZM U | PRIZM H |
|---|---:|---:|---:|---:|---:|
| NTU-60 | 1 | 83.77 | 75.19 | 71.47 | 73.28 |
| NTU-60 | 2 | 70.82 | 76.83 | 65.50 | 70.71 |
| NTU-60 | 3 | 91.02 | 68.76 | 73.21 | 70.92 |
| PKU-MMD I | 1 | 53.79 | 61.35 | 46.21 | 52.72 |
| PKU-MMD I | 2 | 77.78 | 75.91 | 57.69 | 65.56 |
| PKU-MMD I | 3 | 76.84 | 69.70 | 62.87 | 66.11 |

- PKU-MMD I uses Flora's `L=5`. The KG encoder takes the full primitive description, keeps its first `L` token embeddings, and retains the full-description pooled vector. This retains information about ordered clauses when their token prefixes coincide. The same procedure applies to SA-DVAE split 3 at `L=20`.
- The PKU-MMD I SMIE–STAR 30-token trial was stopped and the code restored to the released random configuration. The three completed ZSL splits averaged 64.95% (38.64 / 91.88 / 64.34). Only GZSL split 1 completed (H 51.11%). The manuscript and the table above use the official-length runs. [Official-length PKU runs](Flora/output/nesy/pku_appendix/starsmie/) · [30-token trial logs](Flora/output/nesy/pku_appendix/starsmie/text_l30/)
- Both SMIE–STAR tables were removed from the paper, while the qualitative comparison remains in the random-splits paragraph. The PURLS table and the SA-DVAE table are still reported. The PKU gap occurs under both random protocols, whose class partitions and feature sources differ.

### Control: shuffled KG (13 Nov, `nesy0_shuffle.py`, STAR, mean of seeds 1–3, best)

KG rows are permuted across classes (class c gets the rules of class π(c), no fixed points, π depends on the run seed); everything else is unchanged. Real-KG columns are the runs above.

| Fusion | 48/12 shuffled | 48/12 real | real − shuffled | 110/10 shuffled | 110/10 real | real − shuffled |
|---|---:|---:|---:|---:|---:|---:|
| raw add (SeqKG + forbid) | 57.95 | 61.55 | +3.60 | 77.79 | 80.14 | +2.35 |
| Center only (C-Fuse) | 58.28 | 61.86 | +3.58 | 77.77 | 80.94 | +3.17 |
| COA-Fuse | 58.48 | 62.39 | +3.91 | 77.96 | 81.10 | +3.14 |
| none (Flora, no KG) | 60.87 | | | 78.42 | | |

| Seed-1 results in the manuscript | 48/12 real / shuffled | 110/10 real / shuffled |
|---|---|---|
| ORE + PPC | 64.0 / 56.9 | 79.2 / 77.5 |
| C-Fuse | 63.7 / 57.6 | 80.2 / 77.4 |
| COA-Fuse | 63.8 / 56.9 | 80.6 / 77.8 |

Mismatched rules lower accuracy across the tested variants, most clearly on 48/12. The permutation also changes the pairwise KG similarities used in ambiguity-guided scaling. The control tests the class-specific rule assignment as a whole. For COA-Fuse, the three shuffled seeds yield 56.88 / 59.37 / 59.19 on 48/12 and 77.81 / 76.89 / 79.17 on 110/10.

### β sensitivity (13 Nov, C-Fuse = Center only, STAR, mean of seeds 1–3, best)

| β | 48/12 | 110/10 | mean of both | 48/12 − none | 110/10 − none |
|---|---:|---:|---:|---:|---:|
| 0.1 | 61.86 | 79.57 | 70.72 | +0.99 | +1.16 |
| **0.3** (fixed in advance) | 61.86 | 80.94 | **71.40** | +0.99 | +2.52 |
| 0.5 | 60.87 | **81.36** | 71.12 | 0.00 | +2.94 |
| 1.0 | 59.27 | 79.29 | 69.28 | −1.61 | +0.87 |
| none | 60.87 | 78.42 | 69.65 | | |

The sweep shows different tolerances for the KG weight. 110/10 peaks at 0.5 and stays above No KG across the tested range. 48/12 performs best at or below 0.3 and drops below No KG at 1.0. The manuscript reports the seed-1 C-Fuse sweep, with β = 0.3 fixed in advance. Per seed (s1 / s2 / s3), 48/12: β 0.1 63.69 / 61.01 / 60.89, β 0.5 61.96 / 59.80 / 60.86, β 1.0 58.71 / 57.95 / 61.14; 110/10: β 0.1 78.94 / 79.31 / 80.47, β 0.5 81.55 / 81.41 / 81.12, β 1.0 79.81 / 79.48 / 78.58.

### Manuscript figures and interpretation

| Figure | What it supports |
|---|---|
| [Teaser](manuscript/fig_teaser.png) and [primitive diagram](manuscript/fig_primitives.png) | Introduce motion rules and primitive types. The Method also includes the full 82-entry base primitive vocabulary. |
| [PRIZM overview](manuscript/prizm.jpg) | Shows the framework in a separate method figure. The final Method subsection explains the two Flora training phases and inference with fixed KG-augmented semantics. |
| [Cross-view / cross-setup](manuscript/fig_cross_protocol.png) and [low-shot](manuscript/fig_lowshot_results.png) | Summarize the comparison against Flora across capture conditions and training fractions. |
| [Reversed-order cosine](manuscript/fig_reversed_pairs.png) | PPC reduces centered cosine similarity across the seven displayed NTU-120 rule-embedding pairs. The hat pair separates most, and the bag in/out pair retains the most similarity. |
| [Reversed-order inference on PURLS](manuscript/fig_purls_confusion.png) | Compares the correct and reversed-counterpart rates under positive-only and signed composition, with all unseen classes eligible at inference. |
| [Latent t-SNE](manuscript/tsne_48.png) | Illustrates improved local correspondence for the falling and wear-a-shoe anchors. The panels are fitted separately and aligned by skeleton class centroids, so their positions support a qualitative comparison. |
| [Inference examples](manuscript/fig_qualitative_cases.png) | Illustrates selected 48/12 corrections using flow-velocity MSE. The falling and pushing examples show changed candidate rankings. Brushing hair remains close to sneeze/cough. |

The experiment prose emphasizes interpretation and exceptions. The datasets and implementation paragraphs point to the reused Flora setup and retain PRIZM-specific settings. The benchmark tables format best results in **bold** and second-best in *italics*.

### Other 13 Nov analyses (details: `progress/2026-11-13_flora_nesy_notes.md`)

- **KG-only** (`nesy4_1_1_2_kgonly.py`, 48/12 seed 1, centered, no neighbours): 41.08 vs Flora text 61.5 (chance ≈ 8%).
- **Error diagnostic** (`nesy4_1_1_3_diag.py`, seed 1): top2 − top1 14.16 / 13.46, margin predicts errors (error ratio 2.34 / 23.7), but only 46.4% / 34.5% of wrong samples have the KG saying "more different than text" (criterion 50%). A margin-gated KG re-ranking loop is dropped; errors are skeleton-side. On 55/5 (3 seeds) almost all errors are reading ↔ writing and 90–94% of wrong samples have d > 0; on 96/24 (seed 1) 62–63%, with take off a hat/cap at ~20% accuracy (51% predicted as take off glasses). So criterion (c) passes on 55/5 and 96/24 but not on 48/12 and 110/10; 55/5 is a single pair, so this is not enough to revive the loop.
- **Name-free context around primitive sentences** (`nesy4_1_1_4_ctx.py`, seed 1, COA-Fuse 63.75 / 80.63): `action` 64.33 / 79.69, `person` 63.78 / 78.91. No gain; the template shifts all primitives along a common direction, which Center removes.

- **Retrieval → primitive → rule re-ranking** (`nesy4_1_1_5_retrieval.py`, 3 seeds, best): the 50 nearest seen training samples give a primitive profile (mean of their class rules), a fuzzy rule score (mean require − mean forbid) re-ranks the DiT top-3 with γ = 1. Result 46.20 (48/12) and 56.44 (110/10) vs COA-Fuse 62.39 / 81.10; with shuffled rules 42.04 / 52.77. Rule-only accuracy 31.2% at 48/12; no cell of the γ × top grid beats the base (best: γ 0.25, top-2, 54.60 vs base 57.22 at the same eval). The profile copies the rules of the nearest seen class (e.g. walking apart → staggering → falling). Real rules beat shuffled by ~4, so the signal is real but much weaker than DiT. **Negative; not pursued.**
- **Primitive probe** (`nesy0_probe.py`, no Flora training, STAR): a probe trained on seen features (targets = class `require` rows) predicts primitives on unseen test samples with mean AUC 0.771 / 0.831 / 0.772 / 0.841 (linear) and 0.859 / 0.871 / 0.858 / 0.882 (MLP) for 55/5, 48/12, 110/10, 96/24; seen-test reference 0.985–0.997; shuffled-rule probe 0.744 / 0.631 / 0.522 / 0.531 (linear), so the real − shuffled gap is +0.18 to +0.32 except on 55/5 (only 11 evaluable primitives, mostly easy ones). kNN profile 0.775–0.786. **The pooled features do carry transferable primitive information** (the earlier explanation "pooled features hold no primitive information" was wrong). Rule-only ZSL accuracy stays low: probe 72.9 / 29.7 / 43.1 / 25.8, kNN 66.4 / 31.2 / 31.7 / 26.3 (chance 20 / 8.3 / 10 / 4.2), so per-primitive evidence is not enough to separate unseen classes that share most primitives.
- **DiT + probe log-probability re-ranking** (`nesy4_1_1_5_1_probe.py`, seed 1, score = z(−MSE) + γ·[mean log q(require) + mean log(1 − q(forbid))] in the DiT top-k). At the best-base eval (base 63.75 / 80.63): probe 48/12 γ 0.02 / 0.05 / 0.1 top-3 62.17 / 59.53 / 56.58 (every γ below base, monotone towards base as γ → 0); probe 110/10 80.80 / **81.43** / 81.29 (+0.17 / +0.80 / +0.66); kNN 48/12 61.20 / 57.49 / 53.08; kNN 110/10 81.17 / 80.70 / 77.99. Log-probability combination hurts far less than the z-score version and the probe beats kNN, but 48/12 is hurt at every γ (primitive coverage 0.58 vs 0.90 at 110/10). Fails the pre-set criterion (gain on both splits); **closed**. The 110/10 gain is a single seed.

## 2. Negative results (STAR, 48/12 unless noted)

- Every use of the KG on the skeleton side or at decision time failed: logic head, primitive tokens, margin-gated re-ranking (diagnostic), retrieval + rule re-ranking (−16 / −25). Only the semantic-side use works, confirmed by the shuffled-KG control.

- Compose from a joined class sentence (`--kg-compose-src text`): 62.53 vs compose 62.87 (seed 1; seeds 2–3 and 110/10 not run).
- Name-free context around primitive sentences: no gain (see above).

- ESA over per-class KG triples (`nesy7_esa.py`), Δ best vs compose: −5.99 (sim 1), −7.84 (sim 0), −0.82 (sim 0.05 + reg 1). R-GCN (`nesy6_gcn.py`) behaves the same: a learned delta on the KG memorises seen classes.
- Text+IDF+gate ≈ compose after 3 seeds; fixed mix (0.5 text + 0.5 IDF, no gate): 61.37 vs 61.68.
- Forbid of every kind (`--forbid-order-only 0`): unstable (48/12 −1.79, 110/10 +1.58 but last10 −0.98); dropped.
- Earlier (10 Nov): neighbors (hurts), logic head, hard negatives, primitive tokens, plain SeqKG: no gain.

## 3. Still to do

1. Shuffled-KG control on 55/5 and 96/24 if needed; β sensitivity for full COA-Fuse (done for C-Fuse only).
2. `No KG` GZSL reruns on NTU-120 (110/10 and 96/24) and seeds 2–3 for GZSL / low-shot / random splits if multi-seed reporting is needed beyond seed 1.
3. ~~GZSL for SeqKG + COA-Fuse~~: **Done (seed 1, STAR & SynSE)** — see Section 1.

---

# Earlier method (11 Nov snapshot, seed 1 only)

## Method under test

**SeqKG Text+IDF+gate** is the SeqKG Compose extension that fuses:

- text-compose of each class's required primitives;
- IDF-weighted primitive compose; and
- a learned, per-class semantic gate trained in Phase 1.

## ZSL (completed)

### STAR features

| Split | Best ZSL (%) |
|---|---:|
| 55/5 | 84.28 |
| 48/12 | 62.38 |
| 110/10 | 79.92 |
| 96/24 | 68.34 |

### SynSE features

| Split | Best ZSL (%) |
|---|---:|
| 55/5 | 86.06 |
| 48/12 | 64.31 |
| 110/10 | 80.24 |
| 96/24 | 64.19 |

## GZSL (completed)

### STAR features — SeqKG Text+IDF+gate

Scores are taken at the checkpoint with the largest harmonic mean, `H`.

| Split | Seen S (%) | Unseen U (%) | H (%) |
|---|---:|---:|---:|
| 55/5 | 77.76 | 73.98 | 75.82 |
| 48/12 | 70.17 | 48.22 | 57.16 |

### GZSL comparison status

- SeqKG Compose baseline for 55/5: **S 79.19, U 72.37, H 75.63**. The Text+IDF+gate method is therefore **+0.19 H** on this split.
- SeqKG Compose baseline for 48/12: **S 71.70, U 49.71, H 58.72** (best-H checkpoint at iteration 1160). Compared with the Flora paper, this is +4.80 S, +0.71 U, and **+2.12 H**.
- SeqKG Compose baseline for 110/10: **S 58.86, U 72.02, H 64.78** (best-H checkpoint at iteration 1080). The final checkpoint at iteration 1200 is S 54.86, U 67.43, H 60.50.
- Flora paper (STAR features) for 110/10 reports **S 59.80, U 70.50, H 64.70**. SeqKG Compose is therefore -0.94 S, +1.52 U, and **+0.08 H** versus the paper result.
- 110/10 Text+IDF+gate and 96/24 GZSL still require final results.

### GZSL versus Flora paper (STAR features)

| Split | Paper S / U / H | SeqKG Compose S / U / H | Compose ΔH | Text+IDF+gate S / U / H | Gate ΔH |
|---|---|---|---:|---|---:|
| 55/5 | 77.70 / 75.60 / 76.60 | 79.19 / 72.37 / 75.63 | -0.97 | 77.76 / 73.98 / 75.82 | -0.78 |
| 48/12 | 66.90 / 49.00 / 56.60 | 71.70 / 49.71 / 58.72 | +2.12 | 70.17 / 48.22 / 57.16 | +0.56 |
| 110/10 | 59.80 / 70.50 / 64.70 | 58.86 / 72.02 / 64.78 | +0.08 | pending | — |
| 96/24 | 53.70 / 52.20 / 52.90 | pending | — | pending | — |

## Runtime note

For GZSL-110/10, `--eval-class-chunk 16` reduces VRAM from about 31.8 GB (`chunk=0`) to about 8.4 GB and reduces one evaluation from about 11m54s to about 3m18s. GZSL evaluates every 10 iterations by default, so the complete 110/10 run remains evaluation-heavy.

## Reproducible commands

Run only the SeqKG Compose baseline and Text+IDF+gate method for GZSL:

```bash
python nesy4_seqkg.py --setting GZSL --tasks 48 --num-worker 0 --eval-class-chunk 16 --baselines compose --rerun-baselines --kg-compose-src text --kg-compose-idf --kg-learned-gate
```

For SynSE, add `--feat synse` and select the required splits with `--tasks`.
