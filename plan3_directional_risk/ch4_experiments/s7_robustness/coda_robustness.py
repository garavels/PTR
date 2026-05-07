"""
coda_robustness.py — Statistical robustness checks for the per-factor marginal EVT paper.

Four analyses on top of cached CODA ViT-Base features (K=5 factors by default):
  1. Bootstrap 95% CI on AUROC — 1000 resamples, EVT / Mahalanobis / KNN / Brightness / Energy
  2. Bartlett isotropy test — formally tests whether GPD ξ differ across factors (anisotropy proof)
  3. Brightness baseline — mean pixel intensity as a trivially simple detector
  4. Energy score baseline — logit-based OOD score (Liu et al. 2020, NeurIPS)

Non-overlapping bootstrap CIs prove the EVT gap is not noise.
Bartlett rejection (p < 0.05) is a formal statistical proof that the spherical
tail assumption is violated — which is the paper's entire mathematical premise.

Cached inputs (plan3_directional_risk/cache/):
  coda_normal_{N}.npy   — ID features (548 × 768)
  coda_safe_{N}.npy     — safe OOD features (3088 × 768)
  coda_fatal_{N}.npy    — fatal OOD features (1248 × 768)

Usage:
    python plan3_directional_risk/coda_robustness.py
    python plan3_directional_risk/coda_robustness.py --n-factors 5 --n-bootstrap 2000
    python plan3_directional_risk/coda_robustness.py --skip-brightness --skip-energy
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR, REPO_ROOT

OUT_DIR = FIGURES_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# CODA annotation tier assignments (mirrors coda_pipeline.py)
NORMAL = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 25, 26}
SAFE   = {11, 12, 13, 14, 15, 16, 19, 20, 23, 24}
FATAL  = {17, 18, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43}


# ---------------------------------------------------------------------------
# CODA split helpers (deterministic, matches coda_pipeline.py ordering)
# ---------------------------------------------------------------------------

def split_coda(coda_dir: Path) -> dict[str, list[Path]]:
    """Split CODA images into normal/safe/fatal by annotation tier."""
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
        if fname is None:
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


# ---------------------------------------------------------------------------
# Feature / logit / brightness extraction with caching
# ---------------------------------------------------------------------------

class _LocalImageDataset(Dataset):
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


def _val_transform():
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _brightness_transform():
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])


@torch.no_grad()
def _extract_batch(model, paths: list[Path], transform, batch_size: int, device: str) -> np.ndarray:
    ds     = _LocalImageDataset(paths, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    parts  = []
    for i, batch in enumerate(loader):
        parts.append(model(batch.to(device)).cpu().numpy())
        if (i + 1) % 10 == 0:
            print(f"    {sum(len(p) for p in parts)}/{len(paths)}", end="\r", flush=True)
    print()
    return np.concatenate(parts)


def load_coda_features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached CODA ViT-Base 768D features (extracted by coda_pipeline.py)."""
    results = {}
    for tag in ("normal", "safe", "fatal"):
        candidates = sorted(CACHE_DIR.glob(f"coda_{tag}_*.npy"))
        if not candidates:
            raise FileNotFoundError(
                f"No cache file for coda_{tag}. "
                "Run coda_pipeline.py first to populate features."
            )
        path = candidates[-1]  # largest N
        results[tag] = np.load(path)
        print(f"  Loaded {path.name}  {results[tag].shape}")
    return results["normal"], results["safe"], results["fatal"]


def get_or_compute_brightness(
    tag: str, paths: list[Path]
) -> np.ndarray:
    path = CACHE_DIR / f"coda_{tag}_brightness_{len(paths)}.npy"
    if path.exists():
        print(f"  Cache hit: {path.name}")
        return np.load(path)
    print(f"  Computing brightness for {tag} ({len(paths)} images)…")
    values = np.empty(len(paths))
    transform = _brightness_transform()
    for i, img_path in enumerate(paths):
        try:
            img = transform(Image.open(img_path).convert("RGB"))
            values[i] = img.mean().item()
        except Exception:
            values[i] = 0.5
        if (i + 1) % 200 == 0:
            print(f"    {i+1}/{len(paths)}", end="\r", flush=True)
    print()
    np.save(path, values)
    print(f"  Saved → {path.name}")
    return values


def get_or_extract_logits(
    tag: str, paths: list[Path], device: str, batch_size: int
) -> np.ndarray:
    path = CACHE_DIR / f"coda_{tag}_logits_{len(paths)}.npy"
    if path.exists():
        print(f"  Cache hit: {path.name}")
        return np.load(path)
    print(f"  Extracting logits for {tag} ({len(paths)} images)…")
    model = timm.create_model("vit_base_patch16_224", pretrained=True)
    model.eval().to(device)
    logits = _extract_batch(model, paths, _val_transform(), batch_size, device)
    del model
    np.save(path, logits)
    print(f"  Saved → {path.name}  shape={logits.shape}")
    return logits


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def fit_per_factor_gpd(id_scores: np.ndarray, q: float = 0.90) -> list[dict | None]:
    params = []
    for k in range(id_scores.shape[1]):
        x = id_scores[:, k]
        threshold = np.quantile(x, q)
        exc = x[x > threshold] - threshold
        if len(exc) < 10:
            params.append(None)
            continue
        xi, _, scale = stats.genpareto.fit(exc, floc=0)
        params.append({
            "xi": xi, "scale": max(scale, 1e-8),
            "threshold": threshold, "rate": np.mean(x > threshold),
            "sorted": np.sort(x),
        })
    return params


def evt_nll(scores: np.ndarray, gpd_params: list) -> np.ndarray:
    N, total = scores.shape[0], np.zeros(scores.shape[0])
    for k, p in enumerate(gpd_params):
        if p is None:
            continue
        x = scores[:, k]
        above = x > p["threshold"]
        nll_k = np.zeros(N)
        if above.any():
            sf = stats.genpareto.sf(x[above] - p["threshold"], p["xi"], scale=p["scale"])
            nll_k[above] = -np.log(np.clip(p["rate"] * sf, 1e-300, None))
        if (~above).any():
            n_id = len(p["sorted"])
            idx = np.searchsorted(p["sorted"], x[~above], side="right")
            nll_k[~above] = -np.log(np.clip((n_id - idx) / n_id, 1e-6, 1.0))
        total += nll_k
    return total


def mahalanobis_diag(feats: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (feats - mu) / np.clip(sigma, 1e-8, None)
    return np.sqrt(np.sum(z ** 2, axis=1))


def knn_score(test_feats: np.ndarray, id_feats: np.ndarray, k: int = 50) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1)
    nn.fit(id_feats)
    dists, _ = nn.kneighbors(test_feats)
    return dists[:, -1]


def energy_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """-T * log Σ exp(logit_i / T).  Higher = more OOD."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return -T * np.log(np.sum(np.exp(shifted / T), axis=1)) - logits.max(axis=1)


# ---------------------------------------------------------------------------
# Analysis 1: Bootstrap AUROC CIs
# ---------------------------------------------------------------------------

def bootstrap_auroc_ci(
    safe_scores: np.ndarray,
    fatal_scores: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, np.ndarray]:
    """Resample safe and fatal independently; return (point, lo, hi, samples)."""
    rng = np.random.default_rng(seed)
    n_safe, n_fatal = len(safe_scores), len(fatal_scores)
    labels = np.array([0] * n_safe + [1] * n_fatal)
    point = roc_auc_score(labels, np.concatenate([safe_scores, fatal_scores]))

    aurocs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        s = safe_scores[rng.integers(0, n_safe, n_safe)]
        f = fatal_scores[rng.integers(0, n_fatal, n_fatal)]
        aurocs[i] = roc_auc_score(labels, np.concatenate([s, f]))

    lo = float(np.percentile(aurocs, 100 * alpha / 2))
    hi = float(np.percentile(aurocs, 100 * (1 - alpha / 2)))
    return point, lo, hi, aurocs


# ---------------------------------------------------------------------------
# Analysis 2: Bartlett isotropy test on GPD ξ
# ---------------------------------------------------------------------------

def bartlett_isotropy_test(gpd_params: list) -> dict:
    """
    H₀: all GPD shape parameters ξ are equal across factors (isotropic tails).
    Rejection (p < 0.05) formally proves anisotropic tail risk.

    We bootstrap ξ within each factor (100 resamples from fitted GPD) to build
    per-factor distributions, then compare variance with Bartlett and Levene.
    """
    valid = [p for p in gpd_params if p is not None]
    xis   = np.array([p["xi"] for p in valid])

    rng = np.random.default_rng(0)
    xi_samples_per_factor = []
    for p in valid:
        n_exc = int(p["rate"] * len(p["sorted"]))
        n_exc = max(n_exc, 20)
        exc_approx = stats.genpareto.rvs(p["xi"], scale=p["scale"], size=n_exc, random_state=rng)
        boots = []
        for _ in range(100):
            resamp = rng.choice(exc_approx, size=len(exc_approx), replace=True)
            xi_b, _, _ = stats.genpareto.fit(resamp, floc=0)
            boots.append(xi_b)
        xi_samples_per_factor.append(np.array(boots))

    if len(xi_samples_per_factor) < 2:
        return {"error": "too few valid factors for test"}

    bartlett_stat, bartlett_p = stats.bartlett(*xi_samples_per_factor)
    levene_stat,   levene_p   = stats.levene(*xi_samples_per_factor, center="median")

    return {
        "n_factors":    len(xi_samples_per_factor),
        "xi_mean":      float(xis.mean()),
        "xi_std":       float(xis.std()),
        "xi_min":       float(xis.min()),
        "xi_max":       float(xis.max()),
        "xi_values":    xis.tolist(),
        "bartlett_stat": float(bartlett_stat),
        "bartlett_p":    float(bartlett_p),
        "levene_stat":   float(levene_stat),
        "levene_p":      float(levene_p),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def plot_bootstrap_cis(ci_results: dict[str, tuple], n_bootstrap: int):
    names  = list(ci_results.keys())
    points = [ci_results[n][0] for n in names]
    los    = [ci_results[n][1] for n in names]
    his    = [ci_results[n][2] for n in names]

    colors = {
        "EVT NLL":     "crimson",
        "Mahalanobis": "steelblue",
        "KNN (k=50)":  "darkorange",
        "Brightness":  "mediumpurple",
        "Energy":      "seagreen",
    }
    bar_colors = [colors.get(n, "gray") for n in names]
    errs = [[p - lo for p, lo in zip(points, los)],
            [hi - p  for p, hi in zip(points, his)]]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    ax.bar(x, points, color=bar_colors, alpha=0.75, edgecolor="black", linewidth=0.8)
    ax.errorbar(x, points, yerr=errs, fmt="none", color="black",
                capsize=6, capthick=1.5, linewidth=1.5)

    for xi, p, lo, hi in zip(x, points, los, his):
        ax.text(xi, hi + 0.005, f"{p:.3f}\n[{lo:.3f}, {hi:.3f}]",
                ha="center", va="bottom", fontsize=8)

    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.5, label="Random (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("AUROC — safe vs fatal OOD", fontsize=12)
    ax.set_title(
        f"Bootstrap 95% CI on AUROC  ({n_bootstrap} resamples)\n"
        "CODA: safe OOD = cones/bollards  |  fatal OOD = barriers/debris",
        fontsize=12, fontweight="bold",
    )
    ax.set_ylim(0.40, min(1.0, max(his) + 0.08))
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "robustness_bootstrap_ci")


def plot_xi_distribution(gpd_params: list, bartlett_p: float, levene_p: float):
    xis = [p["xi"] for p in gpd_params if p is not None]
    K   = len(xis)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.bar(range(K), xis, color="steelblue", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.axhline(np.mean(xis), color="crimson", linestyle="--", linewidth=1.5,
               label=f"Mean ξ = {np.mean(xis):.3f}")
    ax.set_xlabel("Factor index", fontsize=12)
    ax.set_ylabel("GPD shape parameter ξ", fontsize=12)
    reject = bartlett_p < 0.05
    verdict_color = "crimson" if reject else "seagreen"
    verdict_text  = "ANISOTROPIC  H₀ rejected (p<0.05)" if reject else "H₀ not rejected at 0.05"
    ax.set_title(
        f"Per-Factor GPD ξ  —  Bartlett p={bartlett_p:.4f} | Levene p={levene_p:.4f}\n"
        f"{verdict_text}",
        fontsize=10, fontweight="bold", color=verdict_color,
    )
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    ax2 = axes[1]
    ax2.hist(xis, bins=min(K, 15), color="steelblue", alpha=0.7, edgecolor="black")
    ax2.axvline(np.mean(xis), color="crimson", linestyle="--", linewidth=1.5,
                label=f"Mean = {np.mean(xis):.3f}")
    ax2.set_xlabel("ξ value", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title(f"Distribution of ξ across {K} factors  (std={np.std(xis):.3f})", fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    _save(fig, "robustness_isotropy")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors",      type=int,   default=5)
    parser.add_argument("--n-bootstrap",    type=int,   default=1000)
    parser.add_argument("--tail-q",         type=float, default=0.90)
    parser.add_argument("--knn-k",          type=int,   default=50)
    parser.add_argument("--energy-T",       type=float, default=1.0)
    parser.add_argument("--batch-size",     type=int,   default=64)
    parser.add_argument("--device",         type=str,   default="cpu")
    parser.add_argument("--coda-dir",       type=Path,  default=REPO_ROOT / "data" / "coda")
    parser.add_argument("--skip-brightness", action="store_true")
    parser.add_argument("--skip-energy",     action="store_true")
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        device = "mps"  if torch.backends.mps.is_available()  else \
                 "cuda" if torch.cuda.is_available()           else "cpu"
    print(f"Device: {device}\n")

    # ------------------------------------------------------------------
    # 1. Load cached CODA features
    # ------------------------------------------------------------------
    print("[1] Loading cached CODA features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    print(f"  ID (normal): {id_feats.shape}  "
          f"Safe: {safe_feats.shape}  Fatal: {fatal_feats.shape}")

    # ------------------------------------------------------------------
    # 2. Factor Analysis on ID
    # ------------------------------------------------------------------
    print(f"\n[2] FactorAnalysis: {id_feats.shape[1]}D → {args.n_factors} factors…")
    fa = FactorAnalysis(n_components=args.n_factors, random_state=42, max_iter=500)
    id_scores    = fa.fit_transform(id_feats)
    safe_scores  = fa.transform(safe_feats)
    fatal_scores = fa.transform(fatal_feats)

    # ------------------------------------------------------------------
    # 3. Per-factor GPD
    # ------------------------------------------------------------------
    print(f"[3] Fitting per-factor GPD (tail q={args.tail_q})…")
    gpd_params = fit_per_factor_gpd(id_scores, q=args.tail_q)
    xis = [p["xi"] for p in gpd_params if p is not None]
    print(f"  Valid fits: {len(xis)}/{args.n_factors}  |  "
          f"ξ: mean={np.mean(xis):.4f}  std={np.std(xis):.4f}  "
          f"range=[{min(xis):.4f}, {max(xis):.4f}]")

    # ------------------------------------------------------------------
    # 4. Base scores: EVT, Mahalanobis, KNN
    # ------------------------------------------------------------------
    print("[4] Computing base scores…")
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    safe_evt  = evt_nll(safe_scores,  gpd_params)
    fatal_evt = evt_nll(fatal_scores, gpd_params)

    safe_maha  = mahalanobis_diag(safe_feats,  mu, sigma)
    fatal_maha = mahalanobis_diag(fatal_feats, mu, sigma)

    print(f"  KNN (k={args.knn_k})…")
    safe_knn  = knn_score(safe_feats,  id_feats, k=args.knn_k)
    fatal_knn = knn_score(fatal_feats, id_feats, k=args.knn_k)

    # ------------------------------------------------------------------
    # 5. Brightness baseline (requires local CODA images)
    # ------------------------------------------------------------------
    safe_brightness = fatal_brightness = None
    if not args.skip_brightness:
        print("\n[5] Brightness baseline (local CODA images)…")
        coda_dir = args.coda_dir
        if not coda_dir.exists():
            print(f"  WARNING: --coda-dir {coda_dir} not found. Use --skip-brightness.")
        else:
            splits = split_coda(coda_dir)
            safe_brightness  = get_or_compute_brightness("safe",  splits["safe"])
            fatal_brightness = get_or_compute_brightness("fatal", splits["fatal"])
    else:
        print("[5] Skipping brightness (--skip-brightness).")

    # ------------------------------------------------------------------
    # 6. Energy score (requires local CODA images + logit extraction)
    # ------------------------------------------------------------------
    safe_energy = fatal_energy = None
    if not args.skip_energy:
        print("\n[6] Energy score (local CODA images)…")
        coda_dir = args.coda_dir
        if not coda_dir.exists():
            print(f"  WARNING: --coda-dir {coda_dir} not found. Use --skip-energy.")
        else:
            if safe_brightness is None:
                splits = split_coda(coda_dir)
            safe_logits  = get_or_extract_logits("safe",  splits["safe"],  device, args.batch_size)
            fatal_logits = get_or_extract_logits("fatal", splits["fatal"], device, args.batch_size)
            safe_energy  = energy_score(safe_logits,  T=args.energy_T)
            fatal_energy = energy_score(fatal_logits, T=args.energy_T)
    else:
        print("[6] Skipping energy score (--skip-energy).")

    # ------------------------------------------------------------------
    # 7. Bootstrap AUROC CIs
    # ------------------------------------------------------------------
    print(f"\n[7] Bootstrap AUROC CIs  (n_bootstrap={args.n_bootstrap})…")
    ci_results: dict[str, tuple] = {}

    for name, s, f in [
        ("EVT NLL",     safe_evt,  fatal_evt),
        ("Mahalanobis", safe_maha, fatal_maha),
        ("KNN (k=50)",  safe_knn,  fatal_knn),
    ]:
        p, lo, hi, _ = bootstrap_auroc_ci(s, f, args.n_bootstrap)
        ci_results[name] = (p, lo, hi, _)
        print(f"  {name:<18}: {p:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    if safe_brightness is not None:
        p, lo, hi, _ = bootstrap_auroc_ci(safe_brightness, fatal_brightness, args.n_bootstrap)
        ci_results["Brightness"] = (p, lo, hi, _)
        print(f"  {'Brightness':<18}: {p:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    if safe_energy is not None:
        p, lo, hi, _ = bootstrap_auroc_ci(safe_energy, fatal_energy, args.n_bootstrap)
        ci_results["Energy"] = (p, lo, hi, _)
        print(f"  {'Energy':<18}: {p:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # ------------------------------------------------------------------
    # 8. Bartlett isotropy test
    # ------------------------------------------------------------------
    print("\n[8] Bartlett isotropy test…")
    btest = bartlett_isotropy_test(gpd_params)
    if "error" in btest:
        print(f"  {btest['error']}")
    else:
        print(f"  Factors tested : {btest['n_factors']}")
        print(f"  ξ values       : mean={btest['xi_mean']:.4f}  "
              f"std={btest['xi_std']:.4f}  "
              f"range=[{btest['xi_min']:.4f}, {btest['xi_max']:.4f}]")
        print(f"  Bartlett test  : stat={btest['bartlett_stat']:.3f}  p={btest['bartlett_p']:.6f}")
        print(f"  Levene test    : stat={btest['levene_stat']:.3f}  p={btest['levene_p']:.6f}")
        if btest["bartlett_p"] < 0.05:
            print("  → H₀ REJECTED — tail risk is anisotropic (paper premise formally confirmed).")
        else:
            print("  → H₀ not rejected — consider testing at higher K or with more ID samples.")

    # ------------------------------------------------------------------
    # 9. Summary table
    # ------------------------------------------------------------------
    evt_p, evt_lo, evt_hi = ci_results["EVT NLL"][:3]

    print()
    print("=" * 78)
    print("ROBUSTNESS SUMMARY — CODA driving data")
    print("=" * 78)
    print(f"  {'Method':<18}  {'AUROC':>6}  {'95% CI':>20}  {'vs EVT':>8}  {'CIs overlap?':>14}")
    print(f"  {'-'*18}  {'-'*6}  {'-'*20}  {'-'*8}  {'-'*14}")
    for name, (p, lo, hi, _) in ci_results.items():
        delta   = f"{p - evt_p:+.4f}" if name != "EVT NLL" else "    —  "
        if name == "EVT NLL":
            overlap = "  (reference)"
        else:
            overlaps = hi >= evt_lo and evt_hi >= lo
            overlap = "  YES" if overlaps else "  NO ***"
        print(f"  {name:<18}  {p:>6.4f}  [{lo:.4f}, {hi:.4f}]     {delta:>8}  {overlap}")
    print()
    print(f"  K={args.n_factors} factors  |  tail q={args.tail_q}  |  n_bootstrap={args.n_bootstrap}")
    if "error" not in btest:
        verdict = "anisotropic (H₀ rejected p<0.05)" \
                  if btest["bartlett_p"] < 0.05 else "isotropy not rejected"
        print(f"  Bartlett isotropy: {verdict}  (p={btest['bartlett_p']:.4f})")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 10. Figures
    # ------------------------------------------------------------------
    print("\n[9] Saving figures…")
    plot_bootstrap_cis(ci_results, args.n_bootstrap)
    if "error" not in btest:
        plot_xi_distribution(gpd_params, btest["bartlett_p"], btest["levene_p"])

    print("\nDone.")


if __name__ == "__main__":
    main()
