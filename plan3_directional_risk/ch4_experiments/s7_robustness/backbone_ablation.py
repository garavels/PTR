"""
backbone_ablation.py — Backbone ablation study on CODA.

Central question: does the danger-factor interpretation survive when
features aren't IN-1k-supervised?

Backbones tested:
    ViT-B/16       — IN-1k supervised ViT (current default)
    CLIP ViT-L/14  — contrastive (OpenAI CLIP, NOT IN-1k supervised)
    ResNet-50      — IN-1k supervised CNN
    ConvNeXt-B     — IN-1k supervised modern CNN

For each backbone we:
    1. Extract features (768–2048D depending on backbone)
    2. Re-run Phase 1: 12 methods × 5 FA seeds with bootstrap CIs
    3. Compute per-factor danger ratios
    4. Produce a backbone × method AUROC heatmap

CLIP lacks a 1000-class head, so logit-based methods (Energy, MaxLogit,
ReAct, ASH, KL-Matching) are n/a for CLIP — documented honestly.

Usage:
    python plan3_directional_risk/backbone_ablation.py
    python plan3_directional_risk/backbone_ablation.py --n-seeds 1   # quick
    python plan3_directional_risk/backbone_ablation.py --device mps
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import (
    fit_per_factor_gpd_two_sided,
    evt_nll_polarity_split_eval,
    factor_danger_ratios_two_sided,
    hierarchical_bootstrap_ci,
    mahalanobis_diag,
    knn_score,
    fpr_at_tpr,
    compute_aupr,
    compute_aurc,
    delong_test,
)
from plan3_directional_risk.src.baselines import (
    vim_score,
    relative_mahalanobis,
    knn_plus_score,
    cosine_knn_score,
    energy_score,
    max_logit_score,
    react_score,
    ash_score,
    kl_matching_score,
)
from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds
from plan3_directional_risk.src.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR, REPO_ROOT

OUT_DIR = FIGURES_DIR

# CODA category tier assignments (same as coda_full_eval.py)
NORMAL = {1,2,3,4,5,6,7,8,9,10,25,26}
SAFE   = {11,12,13,14,15,16,19,20,23,24}
FATAL  = {17,18,21,22,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43}


# ═══════════════════════════════════════════════════════════════════════════
# Backbone registry
# ═══════════════════════════════════════════════════════════════════════════
#
# (timm_model_id, feature_dim, has_1000_class_head)
# has_1000_class_head: True if the model was trained on IN-1k and has a
# 1000-dim logit output — needed for Energy/MaxLogit/ReAct/ASH/KL-Match.
BACKBONES: dict[str, tuple[str, int, bool]] = {
    "ViT-B/16":      ("vit_base_patch16_224",               768,  True),
    "CLIP ViT-L/14": ("vit_large_patch14_clip_224.openai",  1024, False),
    "ResNet-50":      ("resnet50.a1_in1k",                   2048, True),
    "ConvNeXt-B":     ("convnext_base.fb_in1k",              1024, True),
}

# Slug for cache filenames (no special chars)
def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ═══════════════════════════════════════════════════════════════════════════
# CODA splitting (reused from coda_full_eval.py)
# ═══════════════════════════════════════════════════════════════════════════

def split_coda(coda_dir: Path) -> dict[str, list[Path]]:
    ann_path = coda_dir / "annotations.json"
    img_dir  = coda_dir / "images"
    with open(ann_path) as f:
        data = json.load(f)
    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
    img_cats: dict[int, set[int]] = defaultdict(set)
    for ann in data["annotations"]:
        img_cats[ann["image_id"]].add(ann["category_id"])
    splits: dict[str, list[Path]] = {"normal": [], "safe": [], "fatal": []}
    for img_id, cats in img_cats.items():
        fname = id_to_file.get(img_id)
        if not fname:
            continue
        path = img_dir / fname
        if not path.exists():
            continue
        if cats & FATAL:
            splits["fatal"].append(path)
        elif cats & SAFE:
            splits["safe"].append(path)
        elif cats & NORMAL:
            splits["normal"].append(path)
    return splits


# ═══════════════════════════════════════════════════════════════════════════
# Feature / logit extraction
# ═══════════════════════════════════════════════════════════════════════════

class _ImageDataset(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            return self.transform(Image.open(self.paths[idx]).convert("RGB"))
        except Exception:
            return torch.zeros(3, 224, 224)


# Pre-resolved preprocessing configs.
# `pipeline` chooses the resize convention:
#   "imagenet" — Resize(crop * 256/224) + CenterCrop(crop), bilinear (timm default)
#   "clip"     — Resize(crop, BICUBIC) + CenterCrop(crop)   (OpenAI CLIP convention)
_MODEL_CONFIGS = {
    "vit_base_patch16_224":              {"mean": (0.5, 0.5, 0.5),         "std": (0.5, 0.5, 0.5),         "crop": 224, "pipeline": "imagenet"},
    "vit_large_patch14_clip_224.openai": {"mean": (0.4815, 0.4578, 0.4082),"std": (0.2686, 0.2613, 0.2758),"crop": 224, "pipeline": "clip"},
    "resnet50.a1_in1k":                  {"mean": (0.485, 0.456, 0.406),   "std": (0.229, 0.224, 0.225),   "crop": 224, "pipeline": "imagenet"},
    "convnext_base.fb_in1k":             {"mean": (0.485, 0.456, 0.406),   "std": (0.229, 0.224, 0.225),   "crop": 224, "pipeline": "imagenet"},
}


def _build_transform(model_id: str) -> transforms.Compose:
    """Build the validation transform using the model's native stats."""
    cfg = _MODEL_CONFIGS.get(model_id, {})
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std  = cfg.get("std",  (0.229, 0.224, 0.225))
    crop_size = cfg.get("crop", 224)
    pipeline = cfg.get("pipeline", "imagenet")
    if pipeline == "clip":
        # OpenAI CLIP preprocessing: Resize(224, BICUBIC) → CenterCrop(224)
        # (resizes the shorter edge to 224 with BICUBIC interpolation, then
        # center-crops to 224×224). Using the ImageNet pipeline here measurably
        # degrades CLIP feature quality.
        resize = transforms.Resize(
            crop_size, interpolation=transforms.InterpolationMode.BICUBIC
        )
    else:
        resize = transforms.Resize(int(crop_size * 256 / 224))
    return transforms.Compose([
        resize,
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


@torch.no_grad()
def _extract(model, paths: list[Path], transform, device: str, batch_size: int) -> np.ndarray:
    ds = _ImageDataset(paths, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    parts = []
    for i, batch in enumerate(loader):
        parts.append(model(batch.to(device)).cpu().numpy())
        if (i + 1) % 10 == 0:
            print(f"    {sum(len(p) for p in parts)}/{len(paths)}", end="\r", flush=True)
    print()
    return np.concatenate(parts)


def extract_backbone_features(
    backbone_name: str,
    model_id: str,
    coda_dir: Path,
    device: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Extract or load cached features for one backbone."""
    slug = _slug(backbone_name)
    splits = split_coda(coda_dir)
    transform = _build_transform(model_id)

    feats = {}
    all_cached = True
    for tag in ("normal", "safe", "fatal"):
        n = len(splits[tag])
        cache_path = CACHE_DIR / f"coda_{tag}_{slug}_{n}.npy"
        if cache_path.exists():
            print(f"  Cache hit: {cache_path.name}")
            feats[tag] = np.load(cache_path)
        else:
            all_cached = False

    if not all_cached:
        # Need to load model
        print(f"  Loading {model_id} (features, num_classes=0)…")
        model = timm.create_model(model_id, pretrained=True, num_classes=0)
        model.eval().to(device)

        for tag in ("normal", "safe", "fatal"):
            n = len(splits[tag])
            cache_path = CACHE_DIR / f"coda_{tag}_{slug}_{n}.npy"
            if tag in feats:
                continue  # already cached
            print(f"  Extracting {tag} ({n} images)…")
            f = _extract(model, splits[tag], transform, device, batch_size)
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cache_path, f)
            print(f"  Saved → {cache_path.name}  shape={f.shape}")
            feats[tag] = f

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return feats


def extract_backbone_logits(
    backbone_name: str,
    model_id: str,
    coda_dir: Path,
    device: str,
    batch_size: int,
) -> dict[str, np.ndarray] | None:
    """Extract or load cached logits for one backbone (1000-class head)."""
    slug = _slug(backbone_name)
    splits = split_coda(coda_dir)
    transform = _build_transform(model_id)

    logits = {}
    all_cached = True
    for tag in ("normal", "safe", "fatal"):
        n = len(splits[tag])
        cache_path = CACHE_DIR / f"coda_{tag}_logits_{slug}_{n}.npy"
        if cache_path.exists():
            print(f"  Cache hit: {cache_path.name}")
            logits[tag] = np.load(cache_path)
        else:
            all_cached = False

    if not all_cached:
        print(f"  Loading {model_id} (with head)…")
        model = timm.create_model(model_id, pretrained=True)
        model.eval().to(device)

        for tag in ("normal", "safe", "fatal"):
            n = len(splits[tag])
            cache_path = CACHE_DIR / f"coda_{tag}_logits_{slug}_{n}.npy"
            if tag in logits:
                continue
            print(f"  Extracting {tag} logits ({n} images)…")
            l = _extract(model, splits[tag], transform, device, batch_size)
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cache_path, l)
            print(f"  Saved → {cache_path.name}  shape={l.shape}")
            logits[tag] = l

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return logits


def _load_existing_vitb_cache() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Try to load existing ViT-B/16 cache files (from coda_pipeline.py)."""
    feats, logits = {}, {}
    tag_map = {"normal": None, "safe": None, "fatal": None}

    for tag in tag_map:
        # Features: coda_{tag}_{N}.npy (no backbone slug = original ViT-B)
        candidates = [
            p for p in CACHE_DIR.glob(f"coda_{tag}_*.npy")
            if p.stem.replace(f"coda_{tag}_", "").isdigit()
        ]
        if candidates:
            path = sorted(candidates)[-1]
            feats[tag] = np.load(path)

        # Logits: coda_{tag}_logits_{N}.npy
        logit_candidates = [
            p for p in CACHE_DIR.glob(f"coda_{tag}_logits_*.npy")
            if p.stem.replace(f"coda_{tag}_logits_", "").isdigit()
        ]
        if logit_candidates:
            path = sorted(logit_candidates)[-1]
            logits[tag] = np.load(path)

    if len(feats) == 3:
        return feats, logits if len(logits) == 3 else None
    return {}, None


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation — per backbone
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_one_seed(
    id_feats: np.ndarray,
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    seed: int,
    n_factors: int,
    tail_q: float,
    knn_k: int,
    id_logits: np.ndarray | None = None,
    safe_logits: np.ndarray | None = None,
    fatal_logits: np.ndarray | None = None,
    n_polarity_splits: int = 10,
) -> dict[str, dict]:
    """Run all applicable methods for one seed.

    Returns {method: {auroc, fpr95, aupr, aurc, _safe_scores, _fatal_scores, ...}}.

    Method-specific extras stashed under leading-underscore keys so that
    `aggregate_seeds` ignores them when averaging numeric metrics:
      _safe_scores / _fatal_scores      — full-set score vectors (for DeLong)
      _split_safe_scores / _split_fatal_scores — per-split vectors (EVT only)
      _polarity_per_split / _modal_polarity / _mean_active_factors (EVT only)

    Plus a top-level "_diagnostic" entry with this seed's FA-derived
    per-factor danger ratios and the index of its top danger factor.
    """
    set_seeds(seed)

    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc    = fa.fit_transform(id_feats)
    safe_sc  = fa.transform(safe_feats)
    fatal_sc = fa.transform(fatal_feats)

    mu, sigma = id_feats.mean(0), id_feats.std(0)
    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))

    results: dict[str, dict] = {}

    def _eval(name: str, safe_s: np.ndarray, fatal_s: np.ndarray):
        scores = np.concatenate([safe_s, fatal_s])
        auroc = float(np.clip(roc_auc_score(ood_labels, scores), 0, 1))
        fpr = fpr_at_tpr(scores, ood_labels)
        aupr = compute_aupr(ood_labels, scores)
        aurc = compute_aurc(ood_labels, scores)
        results[name] = {
            "auroc": auroc, "fpr95": fpr, "aupr": aupr, "aurc": aurc,
            "_safe_scores": safe_s, "_fatal_scores": fatal_s,
        }

    # --- Polarity-aware EVT NLL (split-first, no OOD-label leak) ---
    evt = evt_nll_polarity_split_eval(
        id_sc, safe_sc, fatal_sc,
        q=tail_q, n_splits=n_polarity_splits, seed=42,
    )
    results["EVT NLL"] = {
        "auroc": evt["auroc_mean"], "fpr95": evt["fpr95_mean"],
        "aupr":  evt["aupr_mean"],  "aurc":  evt["aurc_mean"],
        # Split-protocol score arrays for hierarchical bootstrap
        "_split_safe_scores":  evt["split_safe_scores"],
        "_split_fatal_scores": evt["split_fatal_scores"],
        # Modal-polarity scores on full set: only used as the EVT reference
        # for paired DeLong tests against full-set baselines
        "_safe_scores":  evt["full_safe_scores"],
        "_fatal_scores": evt["full_fatal_scores"],
        "_polarity_per_split":  evt["polarity_per_split"],
        "_modal_polarity":      evt["modal_polarity"],
        "_mean_active_factors": evt["mean_active_factors"],
    }

    # --- Other feature-based methods (full-set scoring) ---
    _eval("Mahalanobis",
          mahalanobis_diag(safe_feats, mu, sigma),
          mahalanobis_diag(fatal_feats, mu, sigma))
    _eval("KNN",
          knn_score(safe_feats, id_feats, k=knn_k),
          knn_score(fatal_feats, id_feats, k=knn_k))
    _eval("ViM",
          vim_score(safe_feats, id_feats),
          vim_score(fatal_feats, id_feats))
    _eval("RMD",
          relative_mahalanobis(safe_feats, id_feats),
          relative_mahalanobis(fatal_feats, id_feats))
    _eval("KNN+",
          knn_plus_score(safe_feats, id_feats, k=knn_k),
          knn_plus_score(fatal_feats, id_feats, k=knn_k))
    _eval("Cosine KNN",
          cosine_knn_score(safe_feats, id_feats, k=knn_k),
          cosine_knn_score(fatal_feats, id_feats, k=knn_k))

    # --- Logit-based methods ---
    if id_logits is not None and safe_logits is not None and fatal_logits is not None:
        _eval("Energy",
              energy_score(safe_logits),
              energy_score(fatal_logits))
        _eval("MaxLogit",
              max_logit_score(safe_logits),
              max_logit_score(fatal_logits))
        _eval("KL-Matching",
              kl_matching_score(safe_logits, id_logits),
              kl_matching_score(fatal_logits, id_logits))
        _eval("ReAct",
              react_score(safe_logits, safe_feats, id_feats),
              react_score(fatal_logits, fatal_feats, id_feats))
        _eval("ASH",
              ash_score(safe_logits, safe_feats),
              ash_score(fatal_logits, fatal_feats))

    # Per-seed top-factor diagnostic (two-sided, polarity-invariant)
    gpd_two = fit_per_factor_gpd_two_sided(id_sc, q=tail_q)
    danger_two = factor_danger_ratios_two_sided(id_sc, safe_sc, fatal_sc, gpd_two)
    top_factor = int(np.argmax(danger_two))
    results["_diagnostic"] = {
        "top_factor": top_factor,
        "top_factor_danger": float(danger_two[top_factor]),
        "factor_danger_two_sided": danger_two.tolist(),
    }

    return results


def aggregate_seeds(
    all_seed_results: list[dict[str, dict]],
) -> tuple[dict[str, dict], dict]:
    """Compute mean/std for each numeric metric across seeds for each method.

    Returns (aggregated, diagnostics):
      aggregated: {method: {auroc_mean, auroc_std, fpr95_mean, ...}}
      diagnostics: {per_seed_top_factor: [...], per_seed_top_danger: [...],
                    per_seed_factor_danger: [[...], ...]}
    """
    methods = [m for m in all_seed_results[0].keys() if not m.startswith("_")]
    metrics = ["auroc", "fpr95", "aupr", "aurc"]
    aggregated: dict[str, dict] = {}
    for method in methods:
        agg: dict[str, float] = {}
        for metric in metrics:
            vals = [r[method][metric] for r in all_seed_results]
            agg[f"{metric}_mean"] = float(np.mean(vals))
            agg[f"{metric}_std"]  = float(np.std(vals))
        aggregated[method] = agg

    diagnostics = {
        "per_seed_top_factor":     [r["_diagnostic"]["top_factor"]        for r in all_seed_results],
        "per_seed_top_danger":     [r["_diagnostic"]["top_factor_danger"] for r in all_seed_results],
        "per_seed_factor_danger":  [r["_diagnostic"]["factor_danger_two_sided"] for r in all_seed_results],
    }
    return aggregated, diagnostics


def compute_bootstrap_and_delong(
    aggregated: dict[str, dict],
    all_seed_results: list[dict[str, dict]],
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    n_bootstrap: int,
) -> dict[str, dict]:
    """Add hierarchical bootstrap CIs and DeLong p-values.

    The CIs are computed by resampling per-seed (or per-split for EVT)
    score replications BEFORE resampling test points; this is what makes
    the CI bracket the across-seed mean. The previous implementation
    computed the CI at seed=42 only and could end up entirely above or
    below `auroc_mean`, which was mathematically impossible by definition.

    DeLong tests use full-set scores from seed=42 — for EVT NLL, the
    "modal polarity" derived from the split-first protocol is applied to
    the full OOD set. This introduces a tiny optimism bias in the DeLong
    reference (only) but keeps the comparison paired and sample-aligned.
    """
    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))

    # ---- Build per-method score replications across seeds ----
    safe_reps:  dict[str, list[np.ndarray]] = {}
    fatal_reps: dict[str, list[np.ndarray]] = {}

    for seed_res in all_seed_results:
        for method, payload in seed_res.items():
            if method.startswith("_"):
                continue
            if method == "EVT NLL":
                # Polarity-aware EVT contributes one replication PER SPLIT
                for s_arr, f_arr in zip(
                    payload["_split_safe_scores"],
                    payload["_split_fatal_scores"],
                ):
                    safe_reps.setdefault(method, []).append(s_arr)
                    fatal_reps.setdefault(method, []).append(f_arr)
            else:
                safe_reps.setdefault(method, []).append(payload["_safe_scores"])
                fatal_reps.setdefault(method, []).append(payload["_fatal_scores"])

    # ---- Hierarchical bootstrap CIs ----
    for method in aggregated:
        s_list = safe_reps.get(method)
        f_list = fatal_reps.get(method)
        if not s_list:
            continue
        _, lo, hi = hierarchical_bootstrap_ci(
            s_list, f_list, n_bootstrap=n_bootstrap, seed=42,
        )
        aggregated[method]["ci_lo"] = lo
        aggregated[method]["ci_hi"] = hi

    # ---- DeLong tests vs EVT NLL on the full set (seed=42) ----
    seed42 = all_seed_results[0]
    if "EVT NLL" not in seed42:
        return aggregated
    evt_safe  = seed42["EVT NLL"]["_safe_scores"]
    evt_fatal = seed42["EVT NLL"]["_fatal_scores"]
    evt_scores = np.concatenate([evt_safe, evt_fatal])

    for method, payload in seed42.items():
        if method.startswith("_") or method == "EVT NLL":
            continue
        if method not in aggregated:
            continue
        scores = np.concatenate([payload["_safe_scores"], payload["_fatal_scores"]])
        z, pval = delong_test(ood_labels, evt_scores, scores)
        aggregated[method]["delong_z"] = z
        aggregated[method]["delong_p"] = pval

    return aggregated


def compute_danger_ratios(
    id_feats: np.ndarray,
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    n_factors: int,
    tail_q: float,
    seed: int = 42,
) -> tuple[np.ndarray, list[int]]:
    """Return (danger_ratios, top3_factor_indices) using two-sided GPD.

    The two-sided variant counts a factor's "tail rate" as the fraction of
    samples in EITHER tail of the ID distribution, so factors whose fatal
    mass concentrates on the negative side contribute too. This matches
    the polarity-aware EVT NLL scoring.
    """
    set_seeds(seed)
    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc    = fa.fit_transform(id_feats)
    safe_sc  = fa.transform(safe_feats)
    fatal_sc = fa.transform(fatal_feats)
    gpd_two = fit_per_factor_gpd_two_sided(id_sc, q=tail_q)
    danger = factor_danger_ratios_two_sided(id_sc, safe_sc, fatal_sc, gpd_two)
    top3 = [int(i) for i in np.argsort(danger)[::-1][:3]]
    return danger, top3


# ═══════════════════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════════════════

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


# Canonical method ordering
ALL_METHODS = [
    "EVT NLL", "Mahalanobis", "KNN", "ViM", "RMD", "KNN+", "Cosine KNN",
    "Energy", "MaxLogit", "KL-Matching", "ReAct", "ASH",
]
FEATURE_METHODS = ALL_METHODS[:7]
LOGIT_METHODS   = ALL_METHODS[7:]


def plot_heatmap(
    all_results: dict[str, dict[str, dict]],
    n_seeds: int,
):
    """Backbone × method AUROC heatmap."""
    backbone_names = list(all_results.keys())
    n_backbones = len(backbone_names)
    n_methods   = len(ALL_METHODS)

    # Build data matrix: NaN for n/a cells
    data = np.full((n_backbones, n_methods), np.nan)
    annotations = [["" for _ in range(n_methods)] for _ in range(n_backbones)]

    for bi, bname in enumerate(backbone_names):
        agg = all_results[bname]
        # Find best AUROC in this row
        row_aurocs = {m: agg[m]["auroc_mean"] for m in ALL_METHODS if m in agg}
        best_method = max(row_aurocs, key=row_aurocs.get) if row_aurocs else None

        for mi, method in enumerate(ALL_METHODS):
            if method in agg:
                auroc = agg[method]["auroc_mean"]
                data[bi, mi] = auroc
                # Significance star (DeLong vs EVT NLL within this backbone)
                sig = ""
                if method != "EVT NLL" and "delong_p" in agg[method]:
                    p = agg[method]["delong_p"]
                    if p < 0.001:
                        sig = "***"
                    elif p < 0.01:
                        sig = "**"
                    elif p < 0.05:
                        sig = "*"
                txt = f"{auroc:.3f}"
                if sig:
                    txt += f"\n{sig}"
                if method == best_method:
                    txt = f"▸{auroc:.3f}◂"
                    if sig:
                        txt += f"\n{sig}"
                annotations[bi][mi] = txt
            else:
                annotations[bi][mi] = "n/a"

    # Mask NaN for colormap
    masked = np.ma.array(data, mask=np.isnan(data))

    # Custom diverging colormap centred at 0.5
    cmap = plt.cm.RdYlBu_r.copy()
    cmap.set_bad(color="#e0e0e0")  # grey for n/a
    norm = mcolors.TwoSlopeNorm(vmin=0.40, vcenter=0.55, vmax=0.75)

    fig, ax = plt.subplots(figsize=(16, 4.5))
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")

    # Annotations
    for bi in range(n_backbones):
        for mi in range(n_methods):
            txt = annotations[bi][mi]
            if txt == "n/a":
                color = "#888888"
                fontweight = "normal"
            else:
                val = data[bi, mi] if not np.isnan(data[bi, mi]) else 0.5
                color = "white" if val > 0.65 or val < 0.45 else "black"
                fontweight = "bold" if "▸" in txt else "normal"
            ax.text(mi, bi, txt, ha="center", va="center",
                    fontsize=7.5, color=color, fontweight=fontweight)

    ax.set_xticks(range(n_methods))
    ax.set_xticklabels(ALL_METHODS, fontsize=9, rotation=40, ha="right")
    ax.set_yticks(range(n_backbones))
    ax.set_yticklabels(backbone_names, fontsize=10, fontweight="bold")

    # Divider between feature-based and logit-based
    ax.axvline(6.5, color="white", linewidth=2)

    # Feature vs Logit labels at top
    ax.text(3, -0.7, "Feature-based", ha="center", va="bottom",
            fontsize=9, fontstyle="italic", color="#555")
    ax.text(9.5, -0.7, "Logit-based", ha="center", va="bottom",
            fontsize=9, fontstyle="italic", color="#555")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("AUROC (safe vs fatal)", fontsize=10)

    ax.set_title(
        f"Backbone Ablation — CODA  ({n_seeds} FA seeds)\n"
        "▸best◂ per backbone | * = DeLong p<0.05 vs EVT NLL",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save(fig, "backbone_heatmap")


def plot_danger_comparison(
    danger_data: dict[str, tuple[np.ndarray, list[int]]],
    n_factors: int,
):
    """Side-by-side danger ratio bar charts per backbone."""
    n_backbones = len(danger_data)
    fig, axes = plt.subplots(1, n_backbones, figsize=(4.5 * n_backbones, 5), sharey=True)
    if n_backbones == 1:
        axes = [axes]

    for ax, (bname, (danger, top3)) in zip(axes, danger_data.items()):
        K = len(danger)
        order = np.argsort(danger)[::-1]
        vals = danger[order]
        colors = ["crimson" if d > 2 else "seagreen" if d < 0.5 else "silver" for d in vals]
        ax.barh(range(K), vals, color=colors, edgecolor="black", linewidth=0.4)
        ax.axvline(1.0, color="black",    linestyle="--", linewidth=1.0)
        ax.axvline(2.0, color="crimson",  linestyle=":",  linewidth=1.0, alpha=0.6)
        ax.axvline(0.5, color="seagreen", linestyle=":",  linewidth=1.0, alpha=0.6)
        ax.set_yticks(range(K))
        ax.set_yticklabels([f"F{order[i]}" for i in range(K)], fontsize=9)
        ax.set_xlabel("Danger ratio", fontsize=10)
        ax.set_title(f"{bname}\ntop: {top3}", fontsize=10, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.2)

    fig.suptitle(
        "Per-Factor Danger Ratios by Backbone\n"
        "Red = fatal-loaded (>2×)  |  Green = safe-loaded (<0.5×)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save(fig, "backbone_danger_comparison")


# ═══════════════════════════════════════════════════════════════════════════
# Console report
# ═══════════════════════════════════════════════════════════════════════════

def print_backbone_summary(
    all_results: dict[str, dict[str, dict]],
    danger_data: dict[str, tuple[np.ndarray, list[int]]],
):
    """Print narrative summary addressing the central question."""
    print()
    print("=" * 90)
    print("BACKBONE ABLATION — NARRATIVE SUMMARY")
    print("=" * 90)

    # Per-backbone EVT rank and AUROC
    evt_wins = 0
    for bname, agg in all_results.items():
        methods_sorted = sorted(
            agg.keys(),
            key=lambda m: agg[m]["auroc_mean"],
            reverse=True
        )
        evt_rank = methods_sorted.index("EVT NLL") + 1 if "EVT NLL" in methods_sorted else -1
        evt_auroc = agg.get("EVT NLL", {}).get("auroc_mean", 0)
        best_name = methods_sorted[0]
        best_auroc = agg[best_name]["auroc_mean"]
        if evt_rank == 1:
            evt_wins += 1
        print(f"  {bname:18s}  EVT NLL={evt_auroc:.4f} (rank #{evt_rank}/{len(methods_sorted)})  "
              f"Best={best_name} ({best_auroc:.4f})")

    # Danger factor consistency
    print()
    print("  Danger factor top-3 by backbone:")
    for bname, (danger, top3) in danger_data.items():
        ratios = danger[top3].round(1)
        print(f"    {bname:18s}  top-3: {top3}  (ratios: {list(ratios)})")

    # Central question answer
    print()
    n_total = len(all_results)
    if evt_wins == n_total:
        print("  ✓ CONCLUSION: EVT NLL ranks #1 across ALL backbones.")
        print("    The danger-factor interpretation survives feature-space changes,")
        print("    including contrastive (CLIP) features.")
    elif evt_wins >= n_total - 1:
        print(f"  ~ CONCLUSION: EVT NLL ranks #1 in {evt_wins}/{n_total} backbones.")
        print("    The danger-factor advantage transfers broadly but not universally.")
    else:
        print(f"  ✗ CONCLUSION: EVT NLL ranks #1 in only {evt_wins}/{n_total} backbones.")
        print("    The danger-factor interpretation may be BACKBONE-DEPENDENT.")
        print("    Narrow the claim: highlight which paradigms support it.")
    print("=" * 90)
    print()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def k_sweep(args, backbone_names, seeds, device):
    """Per-backbone K sweep for polarity-aware EVT NLL only.

    Skips logits, baselines, and figures — just answers "what K does each
    backbone want?" so we can pick (or document) a defensible K per backbone.
    """
    print(f"\n{'═' * 70}")
    print(f"  K-SWEEP MODE  (K ∈ {args.k_sweep_values})")
    print(f"{'═' * 70}")

    sweep_results: dict[str, dict[int, dict]] = {}

    for bname in backbone_names:
        model_id, feat_dim, _ = BACKBONES[bname]
        print(f"\n[{bname}] Loading features…")
        if bname == "ViT-B/16":
            feats, _ = _load_existing_vitb_cache()
            if not feats:
                feats = extract_backbone_features(bname, model_id, args.coda_dir, device, args.batch_size)
        else:
            feats = extract_backbone_features(bname, model_id, args.coda_dir, device, args.batch_size)
        id_feats, safe_feats, fatal_feats = feats["normal"], feats["safe"], feats["fatal"]

        sweep_results[bname] = {}
        for K in args.k_sweep_values:
            if K > min(id_feats.shape):
                print(f"  K={K} skipped (> min(n_id, feat_dim))")
                continue
            seed_aurocs = []
            for seed in seeds:
                set_seeds(seed)
                fa = FactorAnalysis(n_components=K, random_state=seed, max_iter=500)
                id_sc    = fa.fit_transform(id_feats)
                safe_sc  = fa.transform(safe_feats)
                fatal_sc = fa.transform(fatal_feats)
                evt = evt_nll_polarity_split_eval(
                    id_sc, safe_sc, fatal_sc,
                    q=args.tail_q, n_splits=10, seed=42,
                )
                seed_aurocs.append(evt["auroc_mean"])
            mean = float(np.mean(seed_aurocs))
            std  = float(np.std(seed_aurocs))
            sweep_results[bname][K] = {"auroc_mean": mean, "auroc_std": std,
                                       "per_seed": seed_aurocs}
            print(f"  K={K:3d}  EVT NLL AUROC = {mean:.4f} ± {std:.4f}")

        # Identify best K
        best_K = max(sweep_results[bname], key=lambda k: sweep_results[bname][k]["auroc_mean"])
        print(f"  → Best K for {bname}: {best_K} "
              f"({sweep_results[bname][best_K]['auroc_mean']:.4f})")

    config = {
        "n_seeds": len(seeds), "seeds": seeds,
        "tail_q": args.tail_q,
        "k_values": args.k_sweep_values,
        "backbones": {b: BACKBONES[b][0] for b in backbone_names},
    }
    save_result("backbone_k_sweep", config, {"per_backbone": sweep_results})

    # Compact summary
    print("\n" + "=" * 70)
    print("K-SWEEP SUMMARY (polarity-aware EVT NLL, mean AUROC across seeds)")
    print("=" * 70)
    header = f"  {'Backbone':<18s}" + "".join(f"  K={K:<3d}" for K in args.k_sweep_values)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for bname in backbone_names:
        row = f"  {bname:<18s}"
        for K in args.k_sweep_values:
            v = sweep_results[bname].get(K)
            row += f"  {v['auroc_mean']:.4f}" if v is not None else f"   n/a "
        print(row)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Backbone ablation on CODA")
    parser.add_argument("--n-factors",   type=int,   default=5)
    parser.add_argument("--n-seeds",     type=int,   default=5)
    parser.add_argument("--tail-q",      type=float, default=0.90)
    parser.add_argument("--knn-k",       type=int,   default=50)
    parser.add_argument("--n-bootstrap", type=int,   default=1000)
    parser.add_argument("--batch-size",  type=int,   default=32)
    parser.add_argument("--device",      type=str,   default="cpu")
    parser.add_argument("--coda-dir",    type=Path,  default=REPO_ROOT / "data" / "coda")
    parser.add_argument("--backbones",   nargs="+",  default=None,
                        help="Subset of backbones to run (default: all)")
    parser.add_argument("--k-sweep",         action="store_true",
                        help="Run K-sweep mode (EVT NLL only, no baselines)")
    parser.add_argument("--k-sweep-values",  nargs="+", type=int,
                        default=[5, 10, 20, 40],
                        help="K values to sweep (only with --k-sweep)")
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else \
                 "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    seeds = SEEDS[:args.n_seeds]
    print(f"Seeds: {seeds}")

    # Select backbones
    if args.backbones:
        backbone_names = [b for b in args.backbones if b in BACKBONES]
    else:
        backbone_names = list(BACKBONES.keys())
    print(f"Backbones: {backbone_names}\n")

    if args.k_sweep:
        k_sweep(args, backbone_names, seeds, device)
        print("Done (K-sweep).\n")
        return

    all_backbone_results: dict[str, dict[str, dict]] = {}
    all_backbone_diagnostics: dict[str, dict] = {}
    danger_data: dict[str, tuple[np.ndarray, list[int]]] = {}

    for bname in backbone_names:
        model_id, feat_dim, has_head = BACKBONES[bname]
        slug = _slug(bname)
        print(f"\n{'═' * 70}")
        print(f"  BACKBONE: {bname}  ({model_id}, {feat_dim}D, head={has_head})")
        print(f"{'═' * 70}")

        # ── 1. Feature extraction ──
        print(f"\n[{bname}] Step 1: Feature extraction…")
        if bname == "ViT-B/16":
            feats, logit_dict = _load_existing_vitb_cache()
            if feats:
                print("  Reusing existing ViT-B/16 cache files.")
            else:
                feats = extract_backbone_features(bname, model_id, args.coda_dir, device, args.batch_size)
                logit_dict = None
        else:
            feats = extract_backbone_features(bname, model_id, args.coda_dir, device, args.batch_size)
            logit_dict = None

        id_feats    = feats["normal"]
        safe_feats  = feats["safe"]
        fatal_feats = feats["fatal"]
        print(f"  Features → ID: {id_feats.shape}  Safe: {safe_feats.shape}  Fatal: {fatal_feats.shape}")

        # ── 2. Logit extraction (if has head) ──
        id_logits = safe_logits = fatal_logits = None
        if has_head:
            print(f"\n[{bname}] Step 2: Logit extraction…")
            if bname == "ViT-B/16" and logit_dict and len(logit_dict) == 3:
                id_logits    = logit_dict["normal"]
                safe_logits  = logit_dict["safe"]
                fatal_logits = logit_dict["fatal"]
                print("  Reusing existing ViT-B/16 logit cache.")
            else:
                logit_dict = extract_backbone_logits(bname, model_id, args.coda_dir, device, args.batch_size)
                if logit_dict:
                    id_logits    = logit_dict["normal"]
                    safe_logits  = logit_dict["safe"]
                    fatal_logits = logit_dict["fatal"]
            if id_logits is not None:
                print(f"  Logits → ID: {id_logits.shape}  Safe: {safe_logits.shape}  Fatal: {fatal_logits.shape}")
        else:
            print(f"\n[{bname}] Step 2: Skipping logits (no 1000-class head for {bname}).")

        # ── 3. Phase 1 evaluation across seeds ──
        print(f"\n[{bname}] Step 3: Evaluating {len(seeds)} seeds…")
        seed_results = []
        for i, seed in enumerate(seeds):
            print(f"  Seed {seed} ({i+1}/{len(seeds)})…", end=" ", flush=True)
            r = evaluate_one_seed(
                id_feats, safe_feats, fatal_feats, seed,
                args.n_factors, args.tail_q, args.knn_k,
                id_logits, safe_logits, fatal_logits,
            )
            evt_auroc = r.get("EVT NLL", {}).get("auroc", 0)
            print(f"EVT NLL={evt_auroc:.4f}")
            seed_results.append(r)

        # ── 4. Aggregate ──
        print(f"\n[{bname}] Step 4: Aggregating + hierarchical bootstrap CIs…")
        aggregated, diagnostics = aggregate_seeds(seed_results)
        aggregated = compute_bootstrap_and_delong(
            aggregated, seed_results, safe_feats, fatal_feats, args.n_bootstrap,
        )
        # EVT-only extras (modal polarity + mean active factors at seed=42)
        seed42_evt = seed_results[0].get("EVT NLL", {})
        if seed42_evt and "EVT NLL" in aggregated:
            aggregated["EVT NLL"]["modal_polarity_seed42"] = seed42_evt.get("_modal_polarity")
            aggregated["EVT NLL"]["mean_active_factors_seed42"] = seed42_evt.get("_mean_active_factors")
        all_backbone_results[bname] = aggregated
        all_backbone_diagnostics[bname] = diagnostics

        # ── 5. Danger ratios ──
        print(f"\n[{bname}] Step 5: Danger factor analysis…")
        danger, top3 = compute_danger_ratios(
            id_feats, safe_feats, fatal_feats,
            args.n_factors, args.tail_q,
        )
        danger_data[bname] = (danger, top3)
        print(f"  Top-3 danger factors: {top3}  (ratios: {danger[top3].round(1)})")

        # ── Per-backbone table ──
        print(f"\n  {'Method':<16}  {'AUROC':>8}  {'95% CI':>18}  {'FPR@95':>8}  {'DeLong p':>10}")
        print(f"  {'-'*16}  {'-'*8}  {'-'*18}  {'-'*8}  {'-'*10}")
        for m in sorted(aggregated.keys(), key=lambda m: aggregated[m]["auroc_mean"], reverse=True):
            a = aggregated[m]
            auroc = a["auroc_mean"]
            lo = a.get("ci_lo", auroc - 1.96 * a["auroc_std"])
            hi = a.get("ci_hi", auroc + 1.96 * a["auroc_std"])
            fpr = a["fpr95_mean"]
            dp = f"{a['delong_p']:.2e}" if "delong_p" in a else "   —   "
            marker = " ◀" if m == "EVT NLL" else ""
            print(f"  {m:<16}  {auroc:>8.4f}  [{lo:.4f}, {hi:.4f}]  {fpr:>8.4f}  {dp:>10}{marker}")

        # Per-seed top-factor diagnostic
        tops    = diagnostics["per_seed_top_factor"]
        dangers = diagnostics["per_seed_top_danger"]
        evt_extras = aggregated.get("EVT NLL", {})
        if "modal_polarity_seed42" in evt_extras:
            mp = evt_extras["modal_polarity_seed42"]
            ma = evt_extras.get("mean_active_factors_seed42")
            print(f"\n  EVT polarity (seed=42 mode): " +
                  ", ".join(f"F{k}:{p}" for k, p in enumerate(mp)) +
                  (f"  |  mean active factors: {ma:.1f}" if ma is not None else ""))
        print(f"  Per-seed top factor: " +
              ", ".join(f"s{seeds[i]}→F{tops[i]}({dangers[i]:.1f}×)"
                        for i in range(len(tops))))
        print()

    # ═══════════════════════════════════════════════════════════════════════
    # Cross-backbone outputs
    # ═══════════════════════════════════════════════════════════════════════
    print("\n[GLOBAL] Saving cross-backbone results…")

    # Save JSON
    config = {
        "n_factors": args.n_factors,
        "tail_q": args.tail_q,
        "knn_k": args.knn_k,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "n_bootstrap": args.n_bootstrap,
        "backbones": {b: BACKBONES[b][0] for b in backbone_names},
    }
    # Serialise danger data for JSON
    danger_json = {}
    for bname, (d, t) in danger_data.items():
        danger_json[bname] = {"ratios": d.tolist(), "top3": t}
    save_result("backbone_ablation", config, {
        "per_backbone": all_backbone_results,
        "per_backbone_diagnostics": all_backbone_diagnostics,
        "danger_factors": danger_json,
    })

    # Figures
    print("\n[GLOBAL] Generating figures…")
    plot_heatmap(all_backbone_results, len(seeds))
    plot_danger_comparison(danger_data, args.n_factors)

    # Narrative summary
    print_backbone_summary(all_backbone_results, danger_data)

    print("Done.\n")


if __name__ == "__main__":
    main()
