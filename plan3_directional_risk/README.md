# Plan 3 — Directional Tail-Risk OOD Detection

Code and outputs backing the Plan 3 thesis chapter. The directory layout
mirrors the thesis: every section that has a figure or table has a
matching folder, and the script inside it produces those results.

## Directory layout at a glance

```
plan3_directional_risk/
├── src/                           # shared library, no entry points
│   ├── _paths.py                  # canonical CACHE_DIR, FIGURES_DIR, REPO_ROOT
│   ├── coda_pipeline.py           # CODA loader + FA + EVT-NLL pipeline
│   ├── eval_utils.py              # score functions + AUROC helpers
│   ├── baselines.py               # post-hoc OOD baselines (ASH, ReAct, …)
│   ├── openood_data.py            # OpenOOD imglist loaders
│   ├── seed_registry.py           # canonical seeds + set_seeds()
│   ├── results_registry.py        # JSON-backed results store
│   └── thesis_style.py            # matplotlib palette + rcParams
│
├── ch4_experiments/               # Chapter 4 of the thesis
│   ├── s1_proxy_scale_test/       # §4.1 — scale_test.py, factor_inspect.py
│   ├── s2_coda_overview/          # §4.2 — make_coda_dataset_overview.py
│   ├── s3_coda_main_comparison/   # §4.3 — coda_full_eval.py + 2 figure makers
│   ├── s4_per_factor_structure/   # §4.4 — make_coda_factor_inspect.py
│   ├── s5_heffernan_tawn/         # §4.5 — coda_ht.py
│   ├── s6_calibration/            # §4.6 — coda_calibrated.py
│   └── s7_robustness/             # §4.7 — 5 robustness scripts
│
├── appA_openood/                  # Appendix A — OpenOOD benchmarking
├── appB_aux_figures/              # Appendix B — aux figures + synthetic
├── future_work/                   # not yet a thesis result
│
├── figures/                       # all *.pdf and *.png outputs land here
├── results/                       # timestamped JSON results
└── cache/                         # pretrained-feature .npy caches (gitignored)
```

## How to run

All scripts run from the repo root with the project's `uv` venv:

```bash
.venv/bin/python plan3_directional_risk/<path-to-script>.py [args]
```

Examples:

```bash
.venv/bin/python plan3_directional_risk/ch4_experiments/s3_coda_main_comparison/coda_full_eval.py
.venv/bin/python plan3_directional_risk/ch4_experiments/s7_robustness/backbone_ablation.py
.venv/bin/python plan3_directional_risk/appA_openood/openood_eval_full.py
```

Every script reads cached features from `cache/`, writes figures to
`figures/`, and (when applicable) appends timestamped JSON to `results/`.

## Quick index — thesis section → script → cited figure

| Thesis location | Script(s) | Cited figure |
|---|---|---|
| §4.1 Proxy scale test | `ch4_experiments/s1_proxy_scale_test/scale_test.py`, `…/factor_inspect.py` | `figures/factor3_inspect.pdf`¹ |
| §4.2 CODA dataset & severity split | `ch4_experiments/s2_coda_overview/make_coda_dataset_overview.py` | `figures/coda_dataset_overview.pdf` |
| §4.3 CODA main comparison | `ch4_experiments/s3_coda_main_comparison/coda_full_eval.py`, `…/make_coda_roc.py`, `…/make_coda_score_distributions.py` | `figures/coda_roc.pdf`, `figures/coda_score_distributions.pdf` |
| §4.4 CODA per-factor structure | `ch4_experiments/s4_per_factor_structure/make_coda_factor_inspect.py` | `figures/coda_factor1_inspect_styled.pdf` |
| §4.5 Heffernan–Tawn extension | `ch4_experiments/s5_heffernan_tawn/coda_ht.py` | (HT figures, prose) |
| §4.6 Calibration robustness | `ch4_experiments/s6_calibration/coda_calibrated.py` | (calibration figures, prose) |
| §4.7 Robustness | `ch4_experiments/s7_robustness/{coda_robustness,backbone_ablation,factor_stability,linear_probe,id_size_analysis}.py` | `figures/backbone_heatmap.png` |
| App A.1–A.5 OpenOOD | `appA_openood/{openood_eval,openood_eval_full,openood_k_sweep,openood_k_sweep_polarity,openood_k_sweep_overlay,openood_polarity_transfer}.py` | `figures/openood_k_sweep_overlay.pdf`, `figures/openood_polarity_transfer_K400.pdf` |
| App B.1 Synthetic 2D | `appB_aux_figures/directional_risk.py` | `figures/directional_risk_results.pdf` (prose) |
| App B.5 Backbone ablation | `appB_aux_figures/make_coda_danger_ratios.py` (+ `ch4_experiments/s7_robustness/backbone_ablation.py`) | `figures/backbone_danger_comparison.png` |

¹ The proxy `factor3_inspect.pdf` requires the cached features `id_5000.npy`,
`inat_5000.npy`, `ino_5000.npy` (not committed). The thesis uses
`\IfFileExists` to render gracefully when the figure is absent.

## Per-section detail

### §4.1 — Proxy real-data scale test

Pretrained ViT-Base/16 features. ID = ImageNet-100 val, safe OOD =
iNaturalist, fatal OOD = OpenImage-O. EVT NLL beats Mahalanobis and KNN
at K = 5 factors.

- `scale_test.py` — extracts features, fits FA, computes EVT/Maha/KNN
  AUROC, sweeps K. Produces `figures/scale_test_results.{pdf,png}` and
  `figures/ablation_results.{pdf,png}`. Cache: `id_5000.npy`,
  `inat_5000.npy`, `ino_5000.npy`.
- `factor_inspect.py` — refits FA(K=40), retrieves the highest-danger
  factor, shows safe-tail vs. fatal-tail image grids. Produces
  `figures/factor3_inspect.{pdf,png}` (cited).

### §4.2 — CODA: dataset and severity split

Three-tier split of the 4884-image CODA val+test set: Normal (548),
Safe OOD (3088), Fatal OOD (1248). Bar chart of split sizes plus tier
definitions.

- `make_coda_dataset_overview.py` → `figures/coda_dataset_overview.{pdf,png}` (cited).

### §4.3 — CODA: main comparison

12-method comparison on CODA. EVT NLL beats every post-hoc baseline.

- `coda_full_eval.py` — runs the full 12-method × 5-seed sweep, writes
  JSON to `results/coda_full_eval_<timestamp>.json`.
- `make_coda_roc.py` → `figures/coda_roc.{pdf,png}` (cited).
- `make_coda_score_distributions.py` → `figures/coda_score_distributions.{pdf,png}` (cited).

### §4.4 — CODA: per-factor structure

Visualises the danger factor: 8 lowest-scoring Safe images on top,
8 highest-scoring Fatal images on bottom.

- `make_coda_factor_inspect.py` → `figures/coda_factor1_inspect_styled.{pdf,png}` (cited).
- `coda_factor_inspect.py` — earlier exploratory variant
  (`coda_factor[0/1/2]_inspect.{pdf,png}`); kept for reference.

### §4.5 — Joint-tail extension (Heffernan–Tawn)

Replaces the per-factor independence assumption with conditional
extremes on the K-factor latent space.

- `coda_ht.py` → `figures/ht_*.{pdf,png}`.

### §4.6 — Calibration robustness

Per-factor KS-sweep threshold (A), PWM estimator (B),
|ξ|-magnitude weighting (C). A and B match baseline; C hurts.

- `coda_calibrated.py` → `figures/calibrated_*.{pdf,png}`.

### §4.7 — Robustness

Five independent checks; together they show the EVT result is not a
fluke of seed, sample size, or backbone.

- `coda_robustness.py` — bootstrap 95% CIs, Bartlett isotropy test,
  brightness + Energy baselines.
- `backbone_ablation.py` — ViT-B/16, CLIP ViT-L/14, ResNet-50,
  ConvNeXt-B × 12 methods. EVT ranks #1 on every backbone. Output:
  `figures/backbone_heatmap.{pdf,png}` (cited).
- `factor_stability.py` — 5-seed FA Tucker congruence + danger-factor
  agreement. Output: `figures/factor_stability.*`,
  `figures/variance_decomposition.*`.
- `linear_probe.py` — single-factor logistic probe under the split-first
  no-leak protocol. Output: `figures/linear_probe.*`.
- `id_size_analysis.py` — ID size sensitivity at n ∈ {100, 200, 350,
  500, 548}. Output: `figures/id_size_analysis.*`.

### Appendix A — Generic OOD on OpenOOD

Polarity-aware EVT NLL on the OpenOOD ImageNet-1k benchmark suite
(SSB-hard, NINCO, iNaturalist, Textures, OpenImage-O).

- `openood_eval.py` — initial 12-method sweep across all five OOD
  splits. Output: `figures/openood_heatmap.*`.
- `openood_eval_full.py` — three-protocol final evaluation
  (post-hoc / labelled-OOD-calibrated / direction-aware).
- `openood_k_sweep.py` — per-split K sweep, baseline EVT.
- `openood_k_sweep_polarity.py` — split-first polarity-aware K sweep.
- `openood_k_sweep_overlay.py` — combines all five split sweeps onto
  shared axes. Output: `figures/openood_k_sweep_overlay.*` (cited).
- `openood_polarity_transfer.py` — cross-split transfer test of the
  K=400 polarity choices. Output:
  `figures/openood_polarity_transfer_K400.*` (cited).

OpenOOD features cache as `openood_<split>_<n>.npy` (+ `_logits_` twins).

### Appendix B — Auxiliary tables and figures

- **B.1 Synthetic 2D sanity check** — `directional_risk.py` is the
  Heffernan–Tawn validation on a 2D velocity space. Output:
  `figures/directional_risk_results.*`. Described in App B prose; not
  embedded as a figure.
- **B.2 Calibration variants** — numbers come from `coda_calibrated.py`;
  reported in App B prose.
- **B.3 Factor stability** — table built from `factor_stability.py`.
- **B.4 ID-size sensitivity** — table built from `id_size_analysis.py`.
- **B.5 Backbone ablation** — `backbone_ablation.py` produces the full
  matrix and the cited `figures/backbone_danger_comparison.{pdf,png}`.
  `make_coda_danger_ratios.py` produces `figures/coda_danger_ratios.*`
  (per-factor danger ratios).

There is also a polarity-intuition figure script:

- `make_polarity_intuition.py` → `figures/polarity_intuition.*`.
  Diagnostic illustration of one-sided vs two-sided GPD; used during
  paper writing, not embedded in the current thesis PDF.

## Future work — not yet a thesis result

- `future_work/generate_corrupted_nuscenes.py` — nuScenes-C /
  weather-corruption pipeline. Drives the next experiment described in
  the project CLAUDE.md "Next steps."

## Reproducibility notes

- The 9 cited figures must exist in `figures/` for `thesis.tex` to
  compile cleanly; the proxy `factor3_inspect.pdf` is wrapped in
  `\IfFileExists` and is optional.
- Results JSONs in `results/` are timestamped and append-only;
  re-running a script does not overwrite the snapshot used by the thesis.
- Random seeds are pinned per script via `seed_registry.SEEDS`.
- All path constants (`CACHE_DIR`, `FIGURES_DIR`, `RESULTS_DIR`,
  `REPO_ROOT`, `PLAN3_ROOT`) are defined once in `src/_paths.py` and
  imported by every script — relocating a script does not break paths.
- Feature caches are content-addressed by tag and size (e.g.
  `coda_normal_548.npy`); changing the dataset split changes the
  filename and forces a re-extraction.
