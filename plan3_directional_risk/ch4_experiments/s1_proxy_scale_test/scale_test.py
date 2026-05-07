"""
Plan 3 — Scale Test: Per-Factor Marginal EVT on Real ViT Latent Features

Tests whether per-factor EVT NLL outperforms scalar baselines (Mahalanobis,
KNN) at discriminating "safe" OOD (iNaturalist) from "fatal" OOD (OpenImage-O),
using pretrained ViT-Base-patch16-224 features (zero training required).

Proxy mapping to the full research plan:
  ID           → ImageNet-100 val      (nuScenes train)
  Safe OOD     → iNaturalist           (nuScenes-Weather: harmless domain shift)
  Fatal OOD    → OpenImage-O           (CODA-10K proxy: hard semantic anomalies)

Outputs:
  scale_test_results.{png,pdf}  — score distributions for all 3 methods
  ablation_results.{png,pdf}    — AUROC vs number of factors
  factor_danger.{png,pdf}       — per-factor danger ratio (OpenImage-O vs iNat)

Usage:
    python plan3_directional_risk/scale_test.py
    python plan3_directional_risk/scale_test.py --max-id 5000 --max-ood 5000 --n-factors 40
    python plan3_directional_risk/scale_test.py --device mps --batch-size 128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import timm
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import load_dataset
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
OUT_DIR = FIGURES_DIR


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

class _SimpleImageDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.ds = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        try:
            return self.transform(self.ds[idx]["image"].convert("RGB"))
        except Exception:
            return torch.zeros(3, 224, 224)  # corrupted image fallback


def _val_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _load_subset(repo: str, split: str, n: int) -> Dataset:
    ds = load_dataset(repo, split=split, verification_mode="no_checks")
    if n < len(ds):
        ds = ds.select(range(n))
    return _SimpleImageDataset(ds, _val_transform())


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def build_backbone(device: str):
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    return model.eval().to(device)


@torch.no_grad()
def extract_features(model, dataset: Dataset, batch_size: int, device: str) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    parts = []
    for i, batch in enumerate(loader):
        parts.append(model(batch.to(device)).cpu().numpy())
        if (i + 1) % 5 == 0:
            print(f"    {sum(len(p) for p in parts)}/{len(dataset)} images")
    return np.concatenate(parts)


def get_or_extract(
    tag: str, repo: str, split: str, n: int,
    model, device: str, batch_size: int,
) -> np.ndarray:
    path = CACHE_DIR / f"{tag}_{n}.npy"
    if path.exists():
        print(f"  Cache hit: {path.name}")
        return np.load(path)
    print(f"  Extracting {tag} from {repo} ({split}, n={n})…")
    feats = extract_features(model, _load_subset(repo, split, n), batch_size, device)
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(path, feats)
    print(f"  Saved → {path.name}  shape={feats.shape}")
    return feats


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def fit_per_factor_gpd(id_scores: np.ndarray, q: float = 0.90) -> list[dict | None]:
    """Fit a GPD to the upper tail of each factor independently."""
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
    """Sum of per-factor NLL: GPD above threshold, empirical ECDF below."""
    N = scores.shape[0]
    total = np.zeros(N)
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
            ecdf_surv = np.clip((n_id - idx) / n_id, 1e-6, 1.0)
            nll_k[~above] = -np.log(ecdf_surv)
        total += nll_k
    return total


def mahalanobis_diag(feats: np.ndarray, id_mean: np.ndarray, id_std: np.ndarray) -> np.ndarray:
    z = (feats - id_mean) / np.clip(id_std, 1e-8, None)
    return np.sqrt(np.sum(z ** 2, axis=1))


def knn_score(test_feats: np.ndarray, id_feats: np.ndarray, k: int = 50) -> np.ndarray:
    """Distance to the k-th nearest neighbour in the ID feature set."""
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto", n_jobs=-1)
    nn.fit(id_feats)
    dists, _ = nn.kneighbors(test_feats)
    return dists[:, -1]


def fpr_at_tpr(scores: np.ndarray, labels: np.ndarray, tpr_target: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(tpr, tpr_target)
    return float(fpr[min(idx, len(fpr) - 1)])


# ---------------------------------------------------------------------------
# Analysis routines
# ---------------------------------------------------------------------------

def run_ablation(
    id_feats: np.ndarray,
    inat_feats: np.ndarray,
    ino_feats: np.ndarray,
    k_values: list[int],
    tail_q: float,
) -> dict[int, dict]:
    """AUROC for EVT NLL and Mahalanobis across different factor counts K."""
    id_mean, id_std = id_feats.mean(0), id_feats.std(0)
    ood_labels = np.array([0] * len(inat_feats) + [1] * len(ino_feats))
    maha_inat = mahalanobis_diag(inat_feats, id_mean, id_std)
    maha_ino  = mahalanobis_diag(ino_feats,  id_mean, id_std)
    auroc_maha = roc_auc_score(ood_labels, np.concatenate([maha_inat, maha_ino]))

    results = {}
    for k in k_values:
        print(f"  K={k:3d}…", end=" ", flush=True)
        fa = FactorAnalysis(n_components=k, random_state=42, max_iter=500)
        id_sc   = fa.fit_transform(id_feats)
        inat_sc = fa.transform(inat_feats)
        ino_sc  = fa.transform(ino_feats)
        params  = fit_per_factor_gpd(id_sc, q=tail_q)
        auroc_evt = roc_auc_score(
            ood_labels,
            np.concatenate([evt_nll(inat_sc, params), evt_nll(ino_sc, params)]),
        )
        print(f"EVT AUROC={auroc_evt:.4f}  Δ={auroc_evt - auroc_maha:+.4f}")
        results[k] = {"evt": auroc_evt, "maha": auroc_maha}
    return results


def factor_danger_analysis(
    id_scores: np.ndarray,
    inat_scores: np.ndarray,
    ino_scores: np.ndarray,
    gpd_params: list,
) -> np.ndarray:
    """
    For each factor k, compute the "danger ratio":
      (fraction of OpenImage-O samples exceeding the ID tail threshold) /
      (fraction of iNaturalist samples exceeding the ID tail threshold)

    Ratio > 1 → factor is loaded toward fatal OOD.
    Ratio < 1 → factor is loaded toward safe OOD.
    """
    K = id_scores.shape[1]
    danger = np.zeros(K)
    for k, p in enumerate(gpd_params):
        if p is None:
            danger[k] = 1.0
            continue
        t = p["threshold"]
        rate_inat = np.mean(inat_scores[:, k] > t)
        rate_ino  = np.mean(ino_scores[:, k] > t)
        danger[k] = rate_ino / max(rate_inat, 1e-6)
    return danger


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def plot_score_distributions(
    id_evt, inat_evt, ino_evt,
    id_maha, inat_maha, ino_maha,
    id_knn, inat_knn, ino_knn,
    auroc_evt, fpr_evt, auroc_maha, fpr_maha, auroc_knn, fpr_knn,
    n_factors: int, tail_q: float,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bins = 60

    panels = [
        (axes[0], id_evt,  inat_evt,  ino_evt,
         f"EVT NLL  (AUROC={auroc_evt:.3f}, FPR95={fpr_evt:.3f})", "EVT NLL score"),
        (axes[1], id_knn,  inat_knn,  ino_knn,
         f"KNN (k=50)  (AUROC={auroc_knn:.3f}, FPR95={fpr_knn:.3f})", "KNN distance"),
        (axes[2], id_maha, inat_maha, ino_maha,
         f"Mahalanobis  (AUROC={auroc_maha:.3f}, FPR95={fpr_maha:.3f})", "Diagonal Mahalanobis"),
    ]
    for ax, sid, ssafe, sfatal, title, xlabel in panels:
        ax.hist(sid,    bins=bins, density=True, alpha=0.35, color="steelblue", label="ID (ImageNet-100)")
        ax.hist(ssafe,  bins=bins, density=True, alpha=0.65, color="green",     label="Safe OOD (iNaturalist)")
        ax.hist(sfatal, bins=bins, density=True, alpha=0.65, color="red",       label="Fatal OOD (OpenImage-O)")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)

    plt.suptitle(
        f"Per-Factor Marginal EVT — Score Distributions\n"
        f"K={n_factors} factors,  tail q={tail_q}",
        fontsize=11,
    )
    plt.tight_layout()
    _save(fig, "scale_test_results")


def plot_ablation(ablation: dict[int, dict]):
    k_vals    = sorted(ablation)
    auroc_evt = [ablation[k]["evt"]  for k in k_vals]
    auroc_mah = [ablation[k]["maha"] for k in k_vals]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_vals, auroc_evt, "o-", color="crimson",    linewidth=2, markersize=7, label="EVT NLL (per-factor GPD)")
    ax.axhline(auroc_mah[0], color="steelblue", linestyle="--", linewidth=1.5, label="Mahalanobis (baseline)")
    ax.fill_between(k_vals, auroc_mah[0], auroc_evt, alpha=0.12, color="crimson")
    ax.set_xlabel("Number of latent factors K", fontsize=12)
    ax.set_ylabel("AUROC — safe vs fatal OOD", fontsize=12)
    ax.set_title("Factor Ablation: AUROC vs K\n(iNaturalist=safe, OpenImage-O=fatal)", fontsize=12, fontweight="bold")
    ax.xaxis.set_major_locator(mticker.FixedLocator(k_vals))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "ablation_results")


def plot_factor_danger(danger: np.ndarray):
    K = len(danger)
    order = np.argsort(danger)[::-1]  # descending
    sorted_danger = danger[order]

    colors = ["crimson" if d > 2.0 else "seagreen" if d < 0.5 else "silver"
              for d in sorted_danger]

    fig, ax = plt.subplots(figsize=(12, max(5, K // 3)))
    bars = ax.barh(range(K), sorted_danger, color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Neutral (ratio = 1)")
    ax.axvline(2.0, color="crimson", linestyle=":", linewidth=1.2, alpha=0.7, label="Danger threshold (2×)")
    ax.axvline(0.5, color="seagreen", linestyle=":", linewidth=1.2, alpha=0.7, label="Safe threshold (0.5×)")
    ax.set_yticks(range(K))
    ax.set_yticklabels([f"Factor {order[i]}" for i in range(K)], fontsize=8)
    ax.set_xlabel("Danger ratio: P(OpenImage-O in tail) / P(iNaturalist in tail)", fontsize=11)
    ax.set_title(
        "Per-Factor Danger Ratio\n"
        "Red = fatal-loaded direction  |  Green = safe-loaded direction",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    _save(fig, "factor_danger")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-id",    type=int,   default=5000)
    parser.add_argument("--max-ood",   type=int,   default=5000)
    parser.add_argument("--n-factors", type=int,   default=40)
    parser.add_argument("--batch-size",type=int,   default=64)
    parser.add_argument("--device",    type=str,   default="cpu")
    parser.add_argument("--tail-q",    type=float, default=0.90)
    parser.add_argument("--knn-k",     type=int,   default=50)
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
    print(f"Device: {device}\n")

    # ------------------------------------------------------------------
    # 1. Feature extraction (cached after first run)
    # ------------------------------------------------------------------
    print("[1] Loading ViT-Base backbone…")
    model = build_backbone(device)

    print("[2] Extracting features…")
    id_feats   = get_or_extract("id",   "clane9/imagenet-100",           "validation", args.max_id,  model, device, args.batch_size)
    inat_feats = get_or_extract("inat", "torch-uncertainty/inaturalist", "train",      args.max_ood, model, device, args.batch_size)
    ino_feats  = get_or_extract("ino",  "torch-uncertainty/Openimage-O", "train",      args.max_ood, model, device, args.batch_size)

    # ------------------------------------------------------------------
    # 2. Factor Analysis on ID
    # ------------------------------------------------------------------
    print(f"\n[3] FactorAnalysis: {id_feats.shape[1]}D → {args.n_factors} factors…")
    fa = FactorAnalysis(n_components=args.n_factors, random_state=42, max_iter=500)
    id_scores   = fa.fit_transform(id_feats)
    inat_scores = fa.transform(inat_feats)
    ino_scores  = fa.transform(ino_feats)

    # ------------------------------------------------------------------
    # 3. Per-factor GPD
    # ------------------------------------------------------------------
    print(f"[4] Fitting per-factor GPD (tail q={args.tail_q})…")
    gpd_params = fit_per_factor_gpd(id_scores, q=args.tail_q)
    valid_fits = sum(p is not None for p in gpd_params)
    xis = [p["xi"] for p in gpd_params if p is not None]
    print(f"  Valid fits: {valid_fits}/{args.n_factors}")
    print(f"  Shape ξ: mean={np.mean(xis):.4f}  std={np.std(xis):.4f}")

    # ------------------------------------------------------------------
    # 4. Scoring — EVT, Mahalanobis, KNN
    # ------------------------------------------------------------------
    print("[5] Scoring…")
    id_mean, id_std = id_feats.mean(0), id_feats.std(0)

    id_evt   = evt_nll(id_scores,   gpd_params)
    inat_evt = evt_nll(inat_scores, gpd_params)
    ino_evt  = evt_nll(ino_scores,  gpd_params)

    id_maha   = mahalanobis_diag(id_feats,   id_mean, id_std)
    inat_maha = mahalanobis_diag(inat_feats, id_mean, id_std)
    ino_maha  = mahalanobis_diag(ino_feats,  id_mean, id_std)

    print(f"  KNN (k={args.knn_k}) fitting on {len(id_feats)} ID samples…")
    id_knn   = knn_score(id_feats,   id_feats, k=args.knn_k)
    inat_knn = knn_score(inat_feats, id_feats, k=args.knn_k)
    ino_knn  = knn_score(ino_feats,  id_feats, k=args.knn_k)

    # ------------------------------------------------------------------
    # 5. Evaluation
    # ------------------------------------------------------------------
    print("[6] Evaluating…")
    ood_labels = np.array([0] * len(inat_feats) + [1] * len(ino_feats))

    auroc_evt  = roc_auc_score(ood_labels, np.concatenate([inat_evt,  ino_evt]))
    auroc_maha = roc_auc_score(ood_labels, np.concatenate([inat_maha, ino_maha]))
    auroc_knn  = roc_auc_score(ood_labels, np.concatenate([inat_knn,  ino_knn]))
    fpr_evt    = fpr_at_tpr(np.concatenate([inat_evt,  ino_evt]),  ood_labels)
    fpr_maha   = fpr_at_tpr(np.concatenate([inat_maha, ino_maha]), ood_labels)
    fpr_knn    = fpr_at_tpr(np.concatenate([inat_knn,  ino_knn]),  ood_labels)

    print()
    print("=" * 68)
    print("RESULTS  — safe (iNaturalist=0) vs fatal (OpenImage-O=1)")
    print("=" * 68)
    print(f"  {'Metric':<30} {'Mahalanobis':>12} {'KNN (k=50)':>12} {'EVT NLL':>10}")
    print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*10}")
    print(f"  {'AUROC (↑)':30} {auroc_maha:>12.4f} {auroc_knn:>12.4f} {auroc_evt:>10.4f}")
    print(f"  {'FPR @ TPR=0.95 (↓)':30} {fpr_maha:>12.4f} {fpr_knn:>12.4f} {fpr_evt:>10.4f}")
    print()
    best = max(auroc_evt, auroc_maha, auroc_knn)
    print(f"  EVT vs Mahalanobis: {auroc_evt - auroc_maha:+.4f}")
    print(f"  EVT vs KNN:         {auroc_evt - auroc_knn:+.4f}")
    if auroc_evt == best:
        print("  EVT NLL is the best-performing method.")
    else:
        best_name = "KNN" if auroc_knn == best else "Mahalanobis"
        print(f"  {best_name} outperforms EVT — inspect factor structure.")
    print()

    # ------------------------------------------------------------------
    # 6. Factor ablation
    # ------------------------------------------------------------------
    print("[7] Factor ablation…")
    ablation_k = [5, 10, 20, 40, 80]
    # Ensure the main K is included
    if args.n_factors not in ablation_k:
        ablation_k.append(args.n_factors)
        ablation_k.sort()
    ablation = run_ablation(id_feats, inat_feats, ino_feats, ablation_k, args.tail_q)

    # ------------------------------------------------------------------
    # 7. Factor danger analysis
    # ------------------------------------------------------------------
    print("[8] Factor danger analysis…")
    danger = factor_danger_analysis(id_scores, inat_scores, ino_scores, gpd_params)
    top5 = np.argsort(danger)[::-1][:5]
    bot5 = np.argsort(danger)[:5]
    print(f"  Most fatal-loaded factors:  {list(top5)}  (danger ratios: {danger[top5].round(2)})")
    print(f"  Most safe-loaded factors:   {list(bot5)}  (danger ratios: {danger[bot5].round(2)})")
    print()

    # ------------------------------------------------------------------
    # 8. Figures
    # ------------------------------------------------------------------
    print("[9] Saving figures…")
    plot_score_distributions(
        id_evt, inat_evt, ino_evt,
        id_maha, inat_maha, ino_maha,
        id_knn, inat_knn, ino_knn,
        auroc_evt, fpr_evt, auroc_maha, fpr_maha, auroc_knn, fpr_knn,
        args.n_factors, args.tail_q,
    )
    plot_ablation(ablation)
    plot_factor_danger(danger)


if __name__ == "__main__":
    main()
