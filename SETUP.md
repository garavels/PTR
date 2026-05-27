# Experimental Setup — Plan 3: Directional Tail Risk for Safe OOD Detection

## Research Goal

Standard OOD detectors (Mahalanobis, KNN) emit a single scalar score and cannot distinguish
between a *safe* domain shift (rain, fog) and a *fatal* semantic anomaly (fallen tree, construction
barrier). This project tests whether a **per-factor EVT model** (GPD fit per latent factor) is
direction-aware enough to make that separation, using real driving data.

The core claim: directional tail risk, measured via EVT negative log-likelihood on ICA-decomposed
ViT features, correctly ranks `fatal-OOD >> safe-OOD` while scalar baselines cannot.

---

## Dataset Roles

| Role | Dataset | Split used | Status |
|------|---------|------------|--------|
| **ID** (in-distribution) | nuScenes v1.0-mini | train scenes | archive at `v1.0-mini.tgz`, extracting to `data/nuscenes/` |
| **Safe OOD** | nuScenes-mini + weather corruptions | same scenes, corrupted | generated via `plan3_directional_risk/future_work/generate_corrupted_nuscenes.py` |
| **Fatal OOD** | CODA (corner-case obstacles) | val 1500 | archive at `CODA-val-1500.zip`, extracting to `data/coda/` |

Proxy mapping used in the validated `scale_test.py` experiment:

| Role | Proxy used | Real target |
|------|------------|-------------|
| ID | ImageNet-100 val | nuScenes camera frames |
| Safe OOD | iNaturalist | nuScenes + fog/rain corruptions |
| Fatal OOD | OpenImage-O | CODA-val-1500 |

---

## Dataset Details

### nuScenes v1.0-mini
- **Source:** nuscenes.org (free registration)
- **Archive:** `v1.0-mini.tgz` (3.97 GB)
- **Extraction target:** `data/nuscenes/`
- **Contents:** ~1 000 annotated driving scenes with 6-camera rig + LiDAR, full sensor suite
- **Use here:** camera frames as the clean ID distribution for ViT feature extraction

### CODA-val-1500
- **Source:** CODA-LM benchmark (corner-case obstacle detection in autonomous driving)
- **Archive:** `CODA-val-1500.zip` (477 MB)
- **Extraction target:** `data/coda/`
- **Contents:** 1 500 validation frames with rare/fatal obstacles — fallen trees, construction
  equipment, animals, road debris
- **Use here:** fatal OOD — the anomalies an embodied agent *must* flag

### Weather Corruption Pipeline (safe-OOD)

Implemented in `plan3_directional_risk/future_work/generate_corrupted_nuscenes.py` using
pure numpy + scipy. Two corruption families at two severities each:

| Corruption | Severities | Notes |
|------------|------------|-------|
| Fog        | 2, 3       | physics-inspired transmittance + airlight |
| Rain       | 2, 3       | streak overlay + global desaturation     |

Outputs land at `data/nuscenes_corrupted/{fog_2,fog_3,rain_2,rain_3}/` with manifests in
`plan3_directional_risk/cache/manifests/`. Sensor-noise corruptions (Gaussian / impulse /
uniform) are intentionally excluded — they model broken sensors, not weather, and would
pollute the "safe OOD = weather" claim.

---

## Feature Extraction Pipeline

The statistical model operates on **768-dim ViT-Base-patch16-224 features** extracted from
camera frames (CLS token, pretrained ImageNet weights via `timm`). No fine-tuning is needed
— the pretrained features carry sufficient semantic structure for the EVT claim.

**Script:** `plan3_directional_risk/scale_test.py`

**Cached proxy features** (skip re-extraction for proxy experiments):
```
plan3_directional_risk/cache/
├── id_5000.npy    — 5 000 × 768  ImageNet-100 val features
├── inat_5000.npy  — 5 000 × 768  iNaturalist (safe-OOD proxy)
└── ino_5000.npy   — 5 000 × 768  OpenImage-O (fatal-OOD proxy)
```

For the driving experiment, a new extractor script will process nuScenes camera frames
(6 cameras × N scenes) and CODA frames through the same ViT pipeline, saving to
`plan3_directional_risk/cache/nuscenes_*.npy` and `coda_*.npy`.

---

## Directional EVT Model

1. **Factor Analysis** (sklearn `FactorAnalysis`, K factors) decomposes ID features into
   K independent latent directions. K=5 is empirically optimal.

2. **GPD tail fit** per factor on ID data — fitted with MLE on the upper tail (above 90th
   percentile).

3. **Scoring**: a test sample's EVT score is the mean negative log-likelihood under the K
   fitted GPDs. Higher score = further in the tail = more anomalous.

4. **Danger ratio** per factor: `P(fatal-OOD exceeds threshold) / P(safe-OOD exceeds threshold)`.
   Factor 3 at K=5 has a danger ratio of 151× — it encodes organic/natural vs.
   engineered/geometric structure, the safety-critical axis for embodied AI.

---

## Validated Results (proxy experiment)

| Method | AUROC | FPR@95 |
|--------|-------|--------|
| Mahalanobis | 0.5199 | 0.9824 |
| KNN (k=50) | 0.4894 | 0.9830 |
| **EVT NLL (K=5)** | **0.6615** | **0.9192** |

EVT outperforms Mahalanobis by +0.14 AUROC. The gap is expected to widen with real driving
data (nuScenes vs. CODA) due to sharper semantic contrast.

---

## Repo Structure

```
tesi/
├── plan3_directional_risk/    ← ACTIVE
│   ├── src/                   — shared library (evt_bayes, eval_utils, baselines, ...)
│   ├── ch4_experiments/       — Chapter 4 experiments (proxy, CODA, robustness)
│   ├── appA_openood/          — Appendix A: OpenOOD benchmark
│   ├── appB_aux_figures/      — Appendix B: synthetic + diagnostic figures
│   ├── future_work/           — nuScenes-C corruption pipeline (next phase)
│   ├── figures/               — final figures cited by thesis.tex
│   ├── results/               — JSON result records per experiment
│   └── cache/                 — cached ViT features (gitignored, .npy)
├── thesis/                    — LaTeX thesis (thesis.tex, refs.bib, ...)
├── presentation/              — LaTeX defense slides
├── tests/                     — pytest suite (figures, imports, structure)
└── data/                      — gitignored
    ├── nuscenes/              — nuScenes v1.0-mini (extracted)
    ├── coda/                  — CODA-val-1500 (extracted)
    └── openood/               — OpenOOD imglists + images
```

---

## Next Steps

1. **Wait for extraction** — `v1.0-mini.tgz` and `CODA-val-1500.zip` are currently being
   extracted to `data/nuscenes/` and `data/coda/` respectively.

2. **Inspect dataset structure** — confirm nuScenes scene layout and CODA frame format before
   writing the feature extractor.

3. **Write nuScenes feature extractor** — iterate over camera frames (6 cams × N scenes),
   run ViT-Base CLS extraction, save to `plan3_directional_risk/cache/nuscenes_id.npy`.

4. **Generate safe-OOD frames** — run `plan3_directional_risk/future_work/generate_corrupted_nuscenes.py`.
   This corrupts the 2,424 key camera frames with fog (severity 2, 3) and rain (severity 2, 3),
   writing to `data/nuscenes_corrupted/{fog_2,fog_3,rain_2,rain_3}/`. Runtime ~35 min.
   Manifests are written to `plan3_directional_risk/cache/manifests/`.

5. **Extract CODA features** — same ViT pipeline on CODA validation frames, save to
   `cache/coda_fatal.npy`.

6. **Re-run `scale_test.py`** with the driving feature files. Expect AUROC > 0.75 based on
   the sharper semantic gap between weather-degraded road scenes and corner-case obstacles.

7. **Write the paper** — the synthetic proof + proxy experiment + driving experiment form a
   complete three-tier validation of the directional tail risk claim.
