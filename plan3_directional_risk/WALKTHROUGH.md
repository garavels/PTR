# Walkthrough — Phases 0–3b Complete

## Files Created

### Phase 0 — Scaffolding (3 files)
| File | Purpose |
|---|---|
| [seed_registry.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/seed_registry.py) | 5 canonical seeds + `set_seeds()` for reproducibility |
| [eval_utils.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/eval_utils.py) | Canonical scoring (EVT NLL, Maha, KNN, Energy), bootstrap CI, DeLong test, AUPR, AURC |
| [results_registry.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/results_registry.py) | JSON-backed results cache for reproducible figure regeneration |

### Phase 1 — Baseline Expansion (2 files)
| File | Purpose |
|---|---|
| [baselines.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/baselines.py) | 9 post-hoc OOD scorers: ViM, RMD, KNN+, CosineKNN, Energy, MaxLogit, ReAct, ASH, KL-Matching |
| [coda_full_eval.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/coda_full_eval.py) | 12-method × 5-seed evaluation with CIs, DeLong, AUPR, AURC |

### Phase 2 — Interpretability (2 files)
| File | Purpose |
|---|---|
| [factor_stability.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/factor_stability.py) | Procrustes alignment, Tucker congruence, variance decomposition |
| [linear_probe.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/linear_probe.py) | Logistic regression on single danger factor |

### Phase 3a — ID Size (1 file)
| File | Purpose |
|---|---|
| [id_size_analysis.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/id_size_analysis.py) | Bootstrap subsampling analysis at n={100,200,350,500,548} |

### Phase 3b — Backbone Ablation (1 file)
| File | Purpose |
|---|---|
| [backbone_ablation.py](file:///Users/vittoriogaravelli/GitHub/GitHub/tesi/plan3_directional_risk/backbone_ablation.py) | 4-backbone × 12-method × 5-seed evaluation with heatmap + danger comparison |

---

## Key Results

### Phase 1 — Replacement §3.3 Table

EVT NLL dominates all 11 baselines. Non-overlapping CIs, DeLong p < 0.0001 for every comparison.

| Method | AUROC | 95% CI | FPR@95 | AUPR | Δ vs EVT | DeLong p |
|---|---|---|---|---|---|---|
| **EVT NLL** | **0.6733** | [0.659, 0.693] | **0.867** | **0.419** | — | — |
| ASH | 0.6101 | [0.591, 0.630] | 0.900 | 0.370 | −0.063 | 3.3e-7 |
| MaxLogit | 0.5860 | [0.567, 0.606] | 0.917 | 0.378 | −0.087 | <0.0001 |
| KL-Matching | 0.5839 | [0.565, 0.602] | 0.867 | 0.365 | −0.089 | <0.0001 |
| KNN | 0.5614 | [0.542, 0.582] | 0.928 | 0.311 | −0.112 | <0.0001 |
| RMD | 0.5588 | [0.540, 0.579] | 0.920 | 0.315 | −0.115 | <0.0001 |
| ReAct | 0.5566 | [0.538, 0.577] | 0.944 | 0.356 | −0.117 | <0.0001 |
| ViM | 0.5518 | [0.532, 0.573] | 0.932 | 0.311 | −0.122 | <0.0001 |
| Mahalanobis | 0.5417 | [0.522, 0.562] | 0.945 | 0.301 | −0.132 | <0.0001 |
| Energy | 0.5312 | [0.512, 0.550] | 0.923 | 0.325 | −0.142 | <0.0001 |
| Cosine KNN | 0.4302 | [0.411, 0.450] | 0.965 | 0.255 | −0.243 | <0.0001 |
| KNN+ | 0.4302 | [0.411, 0.450] | 0.965 | 0.255 | −0.243 | <0.0001 |

> [!TIP]
> **Kill-switch passed.** EVT NLL beats every baseline by at least +0.063 AUROC with non-overlapping CIs. The closest competitor (ASH) is 6.3 percentage points below (DeLong p = 3.3e-7).

> [!NOTE]
> **ASH bug fix (2026-04-19).** The prior implementation used `scale = 1 / alive_frac`, which was a per-sample constant (~10) because the 90th-percentile rule leaves ~10% of dims alive for every sample. This collapsed ASH onto Energy bit-exactly (both at 0.5312). The corrected version implements ASH-S (rescale survivors to preserve sample-wise sum) combined with a norm-ratio adjustment, producing genuinely per-sample scores. ASH now ranks 2nd; Energy stays at its original 0.5312.

### Phase 2 — Factor Stability

**Tucker's congruence coefficients** (Procrustes-aligned vs seed=42 reference):

| Seed | φ₀ | φ₁ | φ₂ | φ₃ | φ₄ | Top danger factors |
|---|---|---|---|---|---|---|
| 42 | ref | ref | ref | ref | ref | [1, 2, 0] (4.9×, 3.4×, 1.4×) |
| 123 | 1.000 | 1.000 | 1.000 | 0.993 | 0.984 | [1, 2, 0] (4.9×, 3.5×, 1.4×) |
| 456 | 1.000 | 1.000 | 1.000 | 0.999 | 0.990 | [1, 2, 0] (5.0×, 3.3×, 1.4×) |
| 789 | 1.000 | 1.000 | 1.000 | 0.997 | 0.996 | [1, 2, 0] (4.9×, 3.3×, 1.4×) |
| 2024 | 1.000 | 1.000 | 1.000 | 0.996 | 0.993 | [1, 2, 0] (4.9×, 3.3×, 1.4×) |

> [!NOTE]
> All congruence coefficients ≥ 0.984 (above the 0.95 "equal factors" threshold). The top-3 danger factors are **identical across all 5 seeds**. Factor interpretation is not a seed artefact.

**Linear probe** — single factor → {safe, fatal} (split-first protocol, no selection leak):
- Top danger factor re-selected per stratified split from the train portion only
- Factor 1 wins **49/50** (seed × split) decisions (Factor 2 wins 1/50 for seed=2024)
- Accuracy: 75.4% ± 0.1% (vs 50% random)
- AUROC: 0.734 ± 0.004
- A single factor score achieves 0.734 AUROC — confirming genuine discriminative structure that is **not** an artefact of choosing the factor with visibility of the test data

**K-monotonicity explanation:**
- At K=5: top/last factor variance ratio = 3.1×
- At K=40: ratio = 18× → last factors are noise-dominated
- Explains the monotonic AUROC decline: with only 548 ID samples, mid-K factors are too noisy for stable GPD fitting

### Phase 3a — ID Size Sensitivity

| n_ID | EVT AUROC | 95% CI | Maha | Δ(EVT−Maha) | ξ |
|---|---|---|---|---|---|
| 100 | 0.566 | [0.367, 0.727] | 0.540 | +0.026 | −0.761 |
| 200 | 0.590 | [0.353, 0.728] | 0.541 | +0.049 | −0.419 |
| 350 | 0.621 | [0.464, 0.723] | 0.540 | +0.081 | −0.352 |
| 500 | 0.641 | [0.500, 0.730] | 0.542 | +0.100 | −0.287 |
| **548** | **0.623** | **[0.420, 0.723]** | **0.542** | **+0.081** | **−0.271** |

> [!NOTE]
> **Bootstrap fix (2026-04-19).** The prior implementation short-circuited to `sub = id_feats` when `n >= n_total` and used `replace=False` otherwise, so the reported CI at n=548 reflected only FA-seed variance, not data uncertainty. The corrected version draws `size=n` with replacement at every n — including n=548. This widens all CIs and moves the n=548 mean down (duplicate ID samples make the GPD tail less informative), but gives a statistically honest CI.

> [!WARNING]
> **Honest finding:** The EVT advantage is real at all ID sizes (always positive Δ vs Maha), and grows with n up to n=500. Under true bootstrap the n=548 point dips below n=500 because resampling-with-replacement at full support duplicates roughly 37% of ID points, leaving the GPD with less effective support than pure data. Bootstrap CIs are wide at every n (EVT's worst case at n=100 brushes 0.367), confirming the method is data-hungry — the ξ std falls from 0.41 at n=100 to 0.17 at n=548, but never reaches true stability. This should be discussed transparently in §3: EVT wins on the point estimate, but its variance under resampling is meaningfully larger than Mahalanobis's (which is essentially deterministic because diag(cov) stabilises fast).

### Phase 3b — Backbone Ablation

**Central question:** Does the danger-factor interpretation survive when features aren't IN-1k-supervised?

| Backbone | timm model | Features | Training | Has head |
|---|---|---|---|---|
| ViT-B/16 | `vit_base_patch16_224` | 768D | IN-1k supervised | ✓ |
| CLIP ViT-L/14 | `vit_large_patch14_clip_224.openai` | 1024D | Contrastive (CLIP) | ✗ |
| ResNet-50 | `resnet50.a1_in1k` | 2048D | IN-1k supervised | ✓ |
| ConvNeXt-B | `convnext_base.fb_in1k` | 1024D | IN-1k supervised | ✓ |

#### Backbone × Method AUROC Heatmap (corrected)

| Method | ViT-B/16 | CLIP ViT-L/14 | ResNet-50 | ConvNeXt-B |
|---|---|---|---|---|
| **EVT NLL** | **0.7609** ◀ | **0.7541** ◀ | **0.6805** ◀ | **0.7892** ◀ |
| ASH | 0.6101 | n/a | 0.5585 | 0.5917 |
| MaxLogit | 0.5860 | n/a | 0.6070 | 0.5988 |
| KL-Matching | 0.5839 | n/a | 0.5507 | 0.5381 |
| KNN | 0.5614 | 0.4502 | 0.5084 | 0.6832 |
| RMD | 0.5588 | 0.5155 | 0.5119 | 0.6303 |
| ReAct | 0.5566 | n/a | 0.5646 | 0.6140 |
| ViM | 0.5518 | 0.5167 | 0.5124 | 0.6400 |
| Mahalanobis | 0.5417 | 0.4715 | 0.4906 | 0.6170 |
| Energy | 0.5312 | n/a | 0.5566 | 0.5656 |
| Cosine KNN | 0.4302 | 0.4527 | 0.4337 | 0.4336 |
| KNN+ | 0.4302 | 0.4527 | 0.4337 | 0.4336 |

◀ = best method per backbone. CLIP logit-based methods n/a (no 1000-class head).

#### EVT NLL Rank Summary (corrected)

| Backbone | EVT AUROC | 95% CI | Rank | Best baseline | Δ |
|---|---|---|---|---|---|
| ViT-B/16 | 0.7609 | [0.730, 0.792] | **#1**/12 | ASH (0.610) | +0.151 |
| CLIP ViT-L/14 | 0.7541 | [0.711, 0.790] | **#1**/7 | ViM (0.517) | +0.237 |
| ResNet-50 | 0.6805 | [0.625, 0.732] | **#1**/12 | MaxLogit (0.607) | +0.073 |
| ConvNeXt-B | 0.7892 | [0.757, 0.820] | **#1**/12 | KNN (0.683) | +0.106 |

#### Danger Factor Top-3 by Backbone (two-sided, polarity-invariant)

| Backbone | Top-3 factors | Ratios | Per-seed top |
|---|---|---|---|
| ViT-B/16 | [1, 4, 3] | (1.9×, 1.5×, 1.3×) | F1 in 5/5 seeds |
| CLIP ViT-L/14 | [2, 4, 3] | (1.7×, 1.6×, 1.3×) | F2 in 5/5 seeds |
| ResNet-50 | [3, 2, 4] | (1.6×, 1.5×, 1.3×) | F3 in 5/5 seeds |
| ConvNeXt-B | [3, 2, 4] | (2.6×, 1.7×, 1.3×) | F3 in 5/5 seeds |

#### EVT Polarity (seed=42 mode)

| Backbone | F0 | F1 | F2 | F3 | F4 | mean active |
|---|---|---|---|---|---|---|
| ViT-B/16 | right | right | right | left | left | 5.0 |
| CLIP ViT-L/14 | left | left | right | left | left | 5.0 |
| ResNet-50 | none | right | left | left | right | 4.2 |
| ConvNeXt-B | right | right | right | right | right | 5.0 |

> [!TIP]
> **Conclusion: EVT NLL ranks #1 on all four backbones.** The danger-factor interpretation transfers across IN-1k-supervised CNNs, ConvNeXt, and contrastive (CLIP) features. Per-seed top danger factor is identical across all 5 seeds within each backbone — factor selection is not a stochastic artefact.

> [!NOTE]
> **Three implementation fixes (2026-04-19) reversed the earlier "deceiving" results.** The first uncorrected run showed EVT NLL below chance for CLIP (0.417) and ResNet (0.457) and #2 for ConvNeXt. The headline causes were:
>
> 1. **Polarity inversion.** The original `fit_per_factor_gpd` only fitted the *upper* tail of each factor and assumed fatal scores would always lie above the threshold. On CLIP and ResNet, several factors had fatal mass concentrated in the *lower* tail, so the EVT NLL was systematically smaller for fatal images and AUROC flipped below 0.5. Fix: `fit_per_factor_gpd_two_sided` fits a GPD to both tails, and a per-factor polarity ('right' / 'left' / 'none') is selected from a held-out 70 % portion of the OOD set under a stratified 10-split protocol; the 30 % test portion is then scored without seeing its labels. This is the new `evt_nll_polarity_split_eval`.
> 2. **CLIP preprocessing.** The shared transform used `Resize(256) → CenterCrop(224)` with default BILINEAR, but CLIP was trained with `Resize(224) → CenterCrop(224)` and BICUBIC interpolation. The mismatch measurably degraded CLIP features. Fix: per-backbone `pipeline` field on `_MODEL_CONFIGS`, dispatching the OpenAI convention for CLIP. The CLIP cache was deleted and re-extracted.
> 3. **CI/mean mismatch.** The previous `compute_bootstrap_and_delong` computed CIs from a single seed=42 bootstrap while the headline AUROC averaged over 5 seeds. For ConvNeXt this produced a CI entirely *above* the reported mean (mathematically impossible). Fix: `hierarchical_bootstrap_ci` resamples per-seed (or per-(seed, split) for EVT) score replications first, then test points within the chosen replication. The CI now provably brackets the across-seed mean.
>
> The **ConvNeXt seed instability** noted in the earlier finding was the same polarity bug surfacing differently — once polarity is selected per factor on each split, all 5 seeds give EVT AUROC within $\pm 0.001$ of 0.789.

---

## Generated Figures

All in `plan3_directional_risk/`:

| Figure | Phase |
|---|---|
| `coda_full_eval.{png,pdf}` | Phase 1: 12-method comparison bar chart |
| `factor_stability.{png,pdf}` | Phase 2: congruence + danger ratio stability |
| `variance_decomposition.{png,pdf}` | Phase 2: explained variance per factor |
| `linear_probe.{png,pdf}` | Phase 2: probe accuracy + AUROC per seed |
| `id_size_analysis.{png,pdf}` | Phase 3a: AUROC and ξ stability vs n |
| `backbone_heatmap.{png,pdf}` | Phase 3b: backbone × method AUROC heatmap |
| `backbone_danger_comparison.{png,pdf}` | Phase 3b: per-backbone danger ratio comparison |

## Cached Artifacts

New cache files in `plan3_directional_risk/cache/`:
- `coda_normal_logits_548.npy` — ID logits (548 × 1000)
- `coda_{tag}_{backbone_slug}_{n}.npy` — per-backbone features (CLIP, ResNet-50, ConvNeXt-B)
- `coda_{tag}_logits_{backbone_slug}_{n}.npy` — per-backbone logits (ResNet-50, ConvNeXt-B)

All results saved to `plan3_directional_risk/results/` as JSON.
