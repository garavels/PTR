"""
Plan 3 — CODA Pipeline: Per-Factor Marginal EVT on Real Driving Data

Uses the full CODA dataset (val + test, ~4884 images) split by annotation
category into three semantic tiers:

  Normal (ID)   — everyday traffic objects (car, bus, pedestrian, signs...)
  Safe OOD      — unusual but manageable (traffic cones, bollards, construction...)
  Fatal OOD     — physical obstacles that block or endanger (barrier, debris,
                   dog, concrete block, garbage, tire, stone...)

The geographic confound is eliminated: all images are from CODA, same cameras,
same domain. The only variable is what category of object is present.

Outputs (all in plan3_directional_risk/):
  coda_results.{png,pdf}      — score distributions (EVT, KNN, Mahalanobis)
  coda_ablation.{png,pdf}     — AUROC vs number of factors K
  coda_factor_danger.{png,pdf}— per-factor danger ratio bar chart

Usage:
    python plan3_directional_risk/coda_pipeline.py
    python plan3_directional_risk/coda_pipeline.py --coda-dir data/coda --n-factors 5
    python plan3_directional_risk/coda_pipeline.py --device mps --batch-size 64
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO_ROOT = Path(__file__).parent.parent
OUT_DIR   = Path(__file__).parent
CACHE_DIR = OUT_DIR / "cache"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# Category tier assignments
NORMAL = {1,2,3,4,5,6,7,8,9,10,25,26}
SAFE   = {11,12,13,14,15,16,19,20,23,24}
FATAL  = {17,18,21,22,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43}


# ---------------------------------------------------------------------------
# Dataset split
# ---------------------------------------------------------------------------

def split_coda(coda_dir: Path) -> dict[str, list[Path]]:
    """
    Read CODA annotations.json and split image paths into normal/safe/fatal.
    Priority: fatal > safe > normal (if an image has any fatal annotation it
    goes into fatal regardless of other labels present).
    """
    ann_path = coda_dir / "annotations.json"
    img_dir  = coda_dir / "images"

    with open(ann_path) as f:
        data = json.load(f)

    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}

    img_cats: dict[int, set[int]] = defaultdict(set)
    for ann in data["annotations"]:
        img_cats[ann["image_id"]].add(ann["category_id"])

    splits: dict[str, list[Path]] = {"normal": [], "safe": [], "fatal": []}
    skipped = 0
    for img_id, cats in img_cats.items():
        fname = id_to_file.get(img_id)
        if fname is None:
            skipped += 1
            continue
        path = img_dir / fname
        if not path.exists():
            skipped += 1
            continue
        if cats & FATAL:
            splits["fatal"].append(path)
        elif cats & SAFE:
            splits["safe"].append(path)
        elif cats & NORMAL:
            splits["normal"].append(path)
        else:
            skipped += 1

    print(f"  Split sizes:  normal={len(splits['normal'])}  "
          f"safe={len(splits['safe'])}  fatal={len(splits['fatal'])}  "
          f"skipped={skipped}")
    return splits


# ---------------------------------------------------------------------------
# Feature extraction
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
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_backbone(device: str):
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    return model.eval().to(device)


@torch.no_grad()
def extract_features(model, paths: list[Path], batch_size: int, device: str) -> np.ndarray:
    ds     = _LocalImageDataset(paths, _val_transform())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    parts  = []
    for i, batch in enumerate(loader):
        parts.append(model(batch.to(device)).cpu().numpy())
        if (i + 1) % 5 == 0:
            print(f"    {sum(len(p) for p in parts)}/{len(paths)} images")
    return np.concatenate(parts)


def get_or_extract(
    tag: str, paths: list[Path], model, device: str, batch_size: int
) -> np.ndarray:
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"coda_{tag}_{len(paths)}.npy"
    if path.exists():
        print(f"  Cache hit: {path.name}")
        return np.load(path)
    print(f"  Extracting {tag} ({len(paths)} images)…")
    feats = extract_features(model, paths, batch_size, device)
    np.save(path, feats)
    print(f"  Saved → {path.name}  shape={feats.shape}")
    return feats


# ---------------------------------------------------------------------------
# Scoring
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
            idx  = np.searchsorted(p["sorted"], x[~above], side="right")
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


def fpr_at_tpr(scores: np.ndarray, labels: np.ndarray, tpr_target: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(tpr, tpr_target)
    return float(fpr[min(idx, len(fpr) - 1)])


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

def run_ablation(
    id_feats: np.ndarray, safe_feats: np.ndarray, fatal_feats: np.ndarray,
    k_values: list[int], tail_q: float,
) -> dict[int, dict]:
    mu, sigma  = id_feats.mean(0), id_feats.std(0)
    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))
    maha_scores = np.concatenate([
        mahalanobis_diag(safe_feats,  mu, sigma),
        mahalanobis_diag(fatal_feats, mu, sigma),
    ])
    auroc_maha = roc_auc_score(ood_labels, maha_scores)

    results = {}
    for k in k_values:
        print(f"  K={k:3d}…", end=" ", flush=True)
        fa      = FactorAnalysis(n_components=k, random_state=42, max_iter=500)
        id_sc   = fa.fit_transform(id_feats)
        params  = fit_per_factor_gpd(id_sc, q=tail_q)
        scores  = np.concatenate([
            evt_nll(fa.transform(safe_feats),  params),
            evt_nll(fa.transform(fatal_feats), params),
        ])
        auroc_evt = roc_auc_score(ood_labels, scores)
        print(f"EVT AUROC={auroc_evt:.4f}  Δ={auroc_evt - auroc_maha:+.4f}")
        results[k] = {"evt": auroc_evt, "maha": auroc_maha}
    return results


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def plot_distributions(scores: dict, aurocs: dict, fprs: dict, n_factors: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bins = 50
    methods = [
        ("evt",  "EVT NLL",          "EVT NLL score"),
        ("knn",  "KNN (k=50)",        "KNN distance"),
        ("maha", "Mahalanobis (diag)","Mahalanobis distance"),
    ]
    for ax, (key, title, xlabel) in zip(axes, methods):
        ax.hist(scores[f"id_{key}"],    bins=bins, density=True, alpha=0.35, color="steelblue", label="ID (CODA normal)")
        ax.hist(scores[f"safe_{key}"],  bins=bins, density=True, alpha=0.65, color="green",     label="Safe OOD (cones/bollards)")
        ax.hist(scores[f"fatal_{key}"], bins=bins, density=True, alpha=0.65, color="red",       label="Fatal OOD (barriers/debris)")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(f"{title}\nAUROC={aurocs[key]:.3f}  FPR95={fprs[key]:.3f}",
                     fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
    plt.suptitle(f"CODA — Per-Factor Marginal EVT  (K={n_factors} factors, all-CODA split)", fontsize=11)
    plt.tight_layout()
    _save(fig, "coda_results")


def plot_ablation(ablation: dict):
    k_vals    = sorted(ablation)
    auroc_evt = [ablation[k]["evt"]  for k in k_vals]
    auroc_mah = ablation[k_vals[0]]["maha"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_vals, auroc_evt, "o-", color="crimson", linewidth=2, markersize=7, label="EVT NLL")
    ax.axhline(auroc_mah, color="steelblue", linestyle="--", linewidth=1.5, label="Mahalanobis")
    ax.fill_between(k_vals, auroc_mah, auroc_evt, alpha=0.12, color="crimson")
    ax.set_xlabel("Number of latent factors K", fontsize=12)
    ax.set_ylabel("AUROC — safe vs fatal OOD", fontsize=12)
    ax.set_title("Factor Ablation on CODA\n(safe=cones/bollards, fatal=barriers/debris)", fontsize=12, fontweight="bold")
    ax.xaxis.set_major_locator(mticker.FixedLocator(k_vals))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "coda_ablation")


def plot_factor_danger(danger: np.ndarray):
    K     = len(danger)
    order = np.argsort(danger)[::-1]
    sd    = danger[order]
    colors = ["crimson" if d > 2 else "seagreen" if d < 0.5 else "silver" for d in sd]
    fig, ax = plt.subplots(figsize=(12, max(5, K // 3)))
    ax.barh(range(K), sd, color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(1.0, color="black",    linestyle="--", linewidth=1.2, label="Neutral (1×)")
    ax.axvline(2.0, color="crimson",  linestyle=":",  linewidth=1.2, alpha=0.7, label="Danger threshold (2×)")
    ax.axvline(0.5, color="seagreen", linestyle=":",  linewidth=1.2, alpha=0.7, label="Safe threshold (0.5×)")
    ax.set_yticks(range(K))
    ax.set_yticklabels([f"Factor {order[i]}" for i in range(K)], fontsize=8)
    ax.set_xlabel("Danger ratio: P(fatal in tail) / P(safe in tail)", fontsize=11)
    ax.set_title("Per-Factor Danger Ratio — CODA\nRed = fatal-loaded  |  Green = safe-loaded",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    _save(fig, "coda_factor_danger")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coda-dir",  type=Path,  default=REPO_ROOT / "data" / "coda")
    parser.add_argument("--n-factors", type=int,   default=5)
    parser.add_argument("--batch-size",type=int,   default=64)
    parser.add_argument("--device",    type=str,   default="cpu")
    parser.add_argument("--tail-q",    type=float, default=0.90)
    parser.add_argument("--knn-k",     type=int,   default=50)
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        device = "mps" if torch.backends.mps.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # ------------------------------------------------------------------
    # 1. Split CODA by annotation tier
    # ------------------------------------------------------------------
    print("[1] Splitting CODA by annotation tier…")
    splits = split_coda(args.coda_dir)
    normal_paths = splits["normal"]
    safe_paths   = splits["safe"]
    fatal_paths  = splits["fatal"]

    if len(normal_paths) < 50:
        print("  WARNING: very few normal images — factor model may be weak")

    # ------------------------------------------------------------------
    # 2. Feature extraction
    # ------------------------------------------------------------------
    print("\n[2] Loading ViT-Base backbone…")
    model = build_backbone(device)

    print("[3] Extracting features…")
    id_feats    = get_or_extract("normal", normal_paths, model, device, args.batch_size)
    safe_feats  = get_or_extract("safe",   safe_paths,   model, device, args.batch_size)
    fatal_feats = get_or_extract("fatal",  fatal_paths,  model, device, args.batch_size)

    # ------------------------------------------------------------------
    # 3. Factor Analysis on ID
    # ------------------------------------------------------------------
    print(f"\n[4] FactorAnalysis: {id_feats.shape[1]}D → {args.n_factors} factors…")
    fa = FactorAnalysis(n_components=args.n_factors, random_state=42, max_iter=500)
    id_scores    = fa.fit_transform(id_feats)
    safe_scores  = fa.transform(safe_feats)
    fatal_scores = fa.transform(fatal_feats)

    # ------------------------------------------------------------------
    # 4. Per-factor GPD
    # ------------------------------------------------------------------
    print(f"[5] Fitting per-factor GPD (tail q={args.tail_q})…")
    gpd_params = fit_per_factor_gpd(id_scores, q=args.tail_q)
    xis = [p["xi"] for p in gpd_params if p is not None]
    print(f"  Valid fits: {len(xis)}/{args.n_factors}")
    print(f"  Shape ξ: mean={np.mean(xis):.4f}  std={np.std(xis):.4f}")

    # ------------------------------------------------------------------
    # 5. Scoring
    # ------------------------------------------------------------------
    print("[6] Scoring…")
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    scores = {
        "id_evt":    evt_nll(id_scores,    gpd_params),
        "safe_evt":  evt_nll(safe_scores,  gpd_params),
        "fatal_evt": evt_nll(fatal_scores, gpd_params),
        "id_maha":    mahalanobis_diag(id_feats,    mu, sigma),
        "safe_maha":  mahalanobis_diag(safe_feats,  mu, sigma),
        "fatal_maha": mahalanobis_diag(fatal_feats, mu, sigma),
    }
    print(f"  KNN (k={args.knn_k})…")
    scores["id_knn"]    = knn_score(id_feats,    id_feats, k=args.knn_k)
    scores["safe_knn"]  = knn_score(safe_feats,  id_feats, k=args.knn_k)
    scores["fatal_knn"] = knn_score(fatal_feats, id_feats, k=args.knn_k)

    # ------------------------------------------------------------------
    # 6. Evaluation
    # ------------------------------------------------------------------
    print("[7] Evaluating…")
    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))

    aurocs, fprs = {}, {}
    for key in ("evt", "maha", "knn"):
        ood_scores = np.concatenate([scores[f"safe_{key}"], scores[f"fatal_{key}"]])
        aurocs[key] = roc_auc_score(ood_labels, ood_scores)
        fprs[key]   = fpr_at_tpr(ood_scores, ood_labels)

    print()
    print("=" * 68)
    print("RESULTS  — safe (CODA normal obstacles) vs fatal (CODA barriers/debris)")
    print("=" * 68)
    print(f"  {'Metric':<30} {'Mahalanobis':>12} {'KNN (k=50)':>12} {'EVT NLL':>10}")
    print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*10}")
    print(f"  {'AUROC (↑)':30} {aurocs['maha']:>12.4f} {aurocs['knn']:>12.4f} {aurocs['evt']:>10.4f}")
    print(f"  {'FPR @ TPR=0.95 (↓)':30} {fprs['maha']:>12.4f} {fprs['knn']:>12.4f} {fprs['evt']:>10.4f}")
    print()
    print(f"  EVT vs Mahalanobis: {aurocs['evt'] - aurocs['maha']:+.4f}")
    print(f"  EVT vs KNN:         {aurocs['evt'] - aurocs['knn']:+.4f}")
    best = max(aurocs.values())
    if aurocs["evt"] == best:
        print("  EVT NLL is the best-performing method.")
    else:
        winner = max(aurocs, key=aurocs.get)
        print(f"  {winner.upper()} outperforms EVT — inspect factor structure.")
    print()

    # ------------------------------------------------------------------
    # 7. Factor ablation
    # ------------------------------------------------------------------
    print("[8] Factor ablation…")
    k_values = sorted({5, 10, 20, 40, args.n_factors})
    ablation = run_ablation(id_feats, safe_feats, fatal_feats, k_values, args.tail_q)

    # ------------------------------------------------------------------
    # 8. Factor danger
    # ------------------------------------------------------------------
    print("[9] Factor danger analysis…")
    danger = np.zeros(args.n_factors)
    for k, p in enumerate(gpd_params):
        if p is None:
            continue
        t = p["threshold"]
        rate_safe  = np.mean(safe_scores[:,  k] > t)
        rate_fatal = np.mean(fatal_scores[:, k] > t)
        danger[k]  = rate_fatal / max(rate_safe, 1e-6)
    top3 = np.argsort(danger)[::-1][:3]
    print(f"  Most fatal-loaded factors: {list(top3)}  "
          f"(danger ratios: {danger[top3].round(1)})")
    print()

    # ------------------------------------------------------------------
    # 9. Figures
    # ------------------------------------------------------------------
    print("[10] Saving figures…")
    plot_distributions(scores, aurocs, fprs, args.n_factors)
    plot_ablation(ablation)
    plot_factor_danger(danger)


if __name__ == "__main__":
    main()
