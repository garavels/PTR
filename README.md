# Directional Tail Risk for Safe Out-of-Distribution Detection in Embodied AI

Master's thesis (LaTeX) and accompanying research code by **Vittorio Garavelli**.

> *A Probabilistic Tail Risk Approach for Out-of-Distribution Detection in Embodied AI*

## What this is about

Standard out-of-distribution (OOD) detectors (Mahalanobis, KNN, Energy, …) emit a
single scalar score and are blind to the *direction* of a distribution shift. For an
embodied agent (e.g. a self-driving car) this matters: a **safe** shift (rain, fog)
and a **fatal** semantic anomaly (fallen tree, construction barrier) can produce the
same scalar OOD score.

This project tests a **per-factor Extreme Value Theory (EVT) model** — a Generalized
Pareto Distribution (GPD) fit per latent factor of the feature space — that is
*direction-aware* and correctly ranks `fatal-OOD >> safe-OOD` where scalar baselines
cannot.

**Core claim:** directional tail risk, measured via EVT negative log-likelihood on
factor-decomposed vision-backbone features, separates fatal from safe OOD better than
12 post-hoc scalar baselines, and does so across four backbones (ViT-B/16, CLIP
ViT-L/14, ResNet-50, ConvNeXt-B).

## Headline result (CODA real driving data)

Polarity-aware two-sided GPD, EVT NLL ranks **#1 on every backbone** evaluated:

| Backbone       | EVT AUROC | 95% CI         | Best baseline      | Δ      |
|----------------|-----------|----------------|--------------------|--------|
| ViT-B/16       | **0.761** | [0.730, 0.792] | ASH 0.610          | +0.151 |
| CLIP ViT-L/14  | **0.754** | [0.711, 0.790] | ViM 0.517          | +0.237 |
| ResNet-50      | **0.681** | [0.625, 0.732] | MaxLogit 0.607     | +0.073 |
| ConvNeXt-B     | **0.789** | [0.757, 0.820] | KNN 0.683          | +0.106 |

See [`plan3_directional_risk/WALKTHROUGH.md`](plan3_directional_risk/WALKTHROUGH.md)
for the full results tables (Phases 0–3b), confidence intervals, DeLong tests, and
the implementation-fix notes.

## Repository layout

```
tesi/
├── plan3_directional_risk/      ← ACTIVE research code
│   ├── src/                     — shared library (evt_bayes, eval_utils, baselines,
│   │                              coda_pipeline, seed/results registries, ...)
│   ├── ch4_experiments/         — Chapter 4 experiments, grouped by section:
│   │   ├── s1_proxy_scale_test/      proxy ImageNet/iNat/OpenImage-O experiment
│   │   ├── s2_coda_overview/         CODA dataset overview figure
│   │   ├── s3_coda_main_comparison/  12-method comparison on CODA
│   │   ├── s4_per_factor_structure/  factor danger analysis + inspection
│   │   ├── s5_heffernan_tawn/        Heffernan–Tawn conditional extremes
│   │   ├── s6_calibration/           tail coverage, GPD MCMC diagnostics
│   │   └── s7_robustness/            backbone ablation, factor stability,
│   │                                 linear probe, ID-size sensitivity, ...
│   ├── appA_openood/            — Appendix A: OpenOOD generic benchmark
│   ├── appB_aux_figures/        — Appendix B: synthetic + diagnostic figures
│   ├── future_work/             — nuScenes weather-corruption pipeline (next phase)
│   ├── figures/                 — final figures cited by thesis.tex
│   ├── results/                 — JSON result records per experiment run
│   └── cache/                   — cached backbone features (gitignored, .npy)
├── thesis/                      — LaTeX thesis (thesis.tex, refs.bib, ...)
├── presentation/                — LaTeX defense slides
├── tests/                       — pytest suite (figures, imports, structure, paths)
├── reproduce_main_results.ipynb — end-to-end reproduction from cached features
├── SETUP.md                     — experimental setup, datasets, model details
└── data/                        — datasets (gitignored)
```

## Method, in brief

1. **Factor decomposition** of in-distribution (ID) features into `K` latent factors
   (Factor Analysis; `K=5` is empirically optimal for the proxy experiment).
2. **GPD tail fit** per factor on the ID data (MLE on the upper tail; a polarity-aware
   *two-sided* variant fits both tails and selects per-factor polarity on a held-out
   split to avoid label leakage).
3. **Scoring**: a test sample's EVT score is the mean negative log-likelihood under
   the `K` fitted GPDs — higher = further in the tail = more anomalous.
4. **Danger ratio** per factor `= P(fatal exceeds threshold) / P(safe exceeds threshold)`
   identifies the safety-relevant axes (e.g. organic/natural vs engineered/geometric
   structure).

## Datasets

| Role        | Dataset                         | Notes                              |
|-------------|---------------------------------|------------------------------------|
| ID          | nuScenes v1.0-mini / ImageNet-100 (proxy) | clean camera frames     |
| Safe OOD    | nuScenes + weather corruptions / iNaturalist (proxy) | fog, rain   |
| Fatal OOD   | CODA-val-1500 / OpenImage-O (proxy) | corner-case obstacles          |

Datasets are **not** committed (see `.gitignore`); they live under `data/`. See
[`SETUP.md`](SETUP.md) for sources, archive names, and extraction targets.

## Getting started

```bash
# Python env (the project uses a uv venv at .venv/)
uv venv
uv pip install -r plan3_directional_risk/requirements.txt
# run any script/test through the venv interpreter
.venv/bin/python -m pytest
```

Dependencies: numpy, scipy, matplotlib, torch, torchvision, timm, datasets,
scikit-learn (see [`plan3_directional_risk/requirements.txt`](plan3_directional_risk/requirements.txt)).

### Reproduce the headline numbers

Open [`reproduce_main_results.ipynb`](reproduce_main_results.ipynb). It runs
end-to-end from cached pre-extracted features and works both locally and on Colab.
Set `FULL_MODE = True` for the full thesis settings (5 seeds, `n_samples=1500`,
`K=200`) or leave it `False` for a faster run that still hits the headline values.

### Run an individual experiment

Each experiment script is runnable on its own through the venv, e.g.:

```bash
.venv/bin/python -m plan3_directional_risk.ch4_experiments.s3_coda_main_comparison.coda_full_eval
```

Results are written as JSON to `plan3_directional_risk/results/` and figures to
`plan3_directional_risk/figures/`.

## Tests

```bash
.venv/bin/python -m pytest          # fast structural/import/path tests
.venv/bin/python -m pytest -m slow  # end-to-end figure-generation tests
```

Markers and test paths are configured in [`pytest.ini`](pytest.ini).

## Building the thesis / slides

```bash
cd thesis        && latexmk -pdf thesis.tex
cd presentation  && latexmk -pdf presentation.tex
```

## Status & next steps

The core directional-tail-risk claim is validated on a synthetic proof, a proxy
real-data experiment, and CODA driving data across four backbones. Remaining work:

1. **Driving-domain validation** — nuScenes-mini (ID) + weather corruptions (safe OOD)
   + CODA-val-1500 (fatal OOD) through the polarity-aware EVT pipeline.
2. **Finalize the paper.**

See [`SETUP.md`](SETUP.md) and
[`plan3_directional_risk/WALKTHROUGH.md`](plan3_directional_risk/WALKTHROUGH.md) for
detailed setup, results, and design notes.
