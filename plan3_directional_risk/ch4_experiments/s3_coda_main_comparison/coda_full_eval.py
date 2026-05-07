"""
coda_full_eval.py — Phase 1: Comprehensive CODA evaluation.

Replaces the 3-method §3.3 table with 12+ methods across 5 FA seeds.
Reports AUROC, FPR@95, AUPR, AURC with bootstrap CIs and DeLong p-values.

Methods evaluated:
    Feature-based:  EVT NLL, Mahalanobis, KNN, ViM, RMD, KNN+, Cosine KNN
    Logit-based:    Energy, MaxLogit, KL-Matching
    Hybrid:         ReAct, ASH

Usage:
    python plan3_directional_risk/coda_full_eval.py
    python plan3_directional_risk/coda_full_eval.py --skip-logit  # features only
    python plan3_directional_risk/coda_full_eval.py --n-seeds 1   # quick test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.decomposition import FactorAnalysis
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import (
    load_coda_features,
    fit_per_factor_gpd,
    evt_nll,
    mahalanobis_diag,
    knn_score,
    fpr_at_tpr,
    compute_aupr,
    compute_aurc,
    bootstrap_auroc_ci,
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
from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR, REPO_ROOT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = FIGURES_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# CODA category tier assignments
NORMAL = {1,2,3,4,5,6,7,8,9,10,25,26}
SAFE   = {11,12,13,14,15,16,19,20,23,24}
FATAL  = {17,18,21,22,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43}


# ---------------------------------------------------------------------------
# Logit extraction (needed for Energy/MaxLogit/ReAct/ASH/KL)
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


@torch.no_grad()
def extract_logits(
    paths: list[Path], device: str, batch_size: int
) -> np.ndarray:
    model = timm.create_model("vit_base_patch16_224", pretrained=True)
    model.eval().to(device)
    ds = _LocalImageDataset(paths, _val_transform())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    parts = []
    for i, batch in enumerate(loader):
        parts.append(model(batch.to(device)).cpu().numpy())
        if (i + 1) % 10 == 0:
            print(f"    {sum(len(p) for p in parts)}/{len(paths)}", end="\r", flush=True)
    print()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(parts)


def get_or_extract_logits(
    tag: str, n: int, coda_dir: Path, device: str, batch_size: int
) -> np.ndarray:
    path = CACHE_DIR / f"coda_{tag}_logits_{n}.npy"
    if path.exists():
        print(f"  Cache hit: {path.name}")
        return np.load(path)
    print(f"  Extracting logits for {tag}...")
    splits = split_coda(coda_dir)
    logits = extract_logits(splits[tag], device, batch_size)
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(path, logits)
    print(f"  Saved → {path.name}  shape={logits.shape}")
    return logits


# ---------------------------------------------------------------------------
# Evaluate all methods for one seed
# ---------------------------------------------------------------------------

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
    n_bootstrap: int = 1000,
) -> dict[str, dict]:
    """Run all methods and return {method_name: {auroc, fpr95, aupr, aurc}}."""
    set_seeds(seed)

    # Factor Analysis
    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc    = fa.fit_transform(id_feats)
    safe_sc  = fa.transform(safe_feats)
    fatal_sc = fa.transform(fatal_feats)

    # GPD fitting
    gpd_params = fit_per_factor_gpd(id_sc, q=tail_q)

    # ID statistics
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    # Labels
    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))

    results = {}

    def _eval(name: str, safe_s: np.ndarray, fatal_s: np.ndarray):
        scores = np.concatenate([safe_s, fatal_s])
        auroc = float(np.clip(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(ood_labels, scores),
            0, 1
        ))
        fpr = fpr_at_tpr(scores, ood_labels)
        aupr = compute_aupr(ood_labels, scores)
        aurc = compute_aurc(ood_labels, scores)
        results[name] = {
            "auroc": auroc, "fpr95": fpr, "aupr": aupr, "aurc": aurc,
        }

    # --- Feature-based methods ---
    _eval("EVT NLL",
          evt_nll(safe_sc, gpd_params),
          evt_nll(fatal_sc, gpd_params))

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

    return results


# ---------------------------------------------------------------------------
# Bootstrap CIs + DeLong across seeds
# ---------------------------------------------------------------------------

def aggregate_results(
    all_seed_results: list[dict[str, dict]],
    id_feats: np.ndarray,
    safe_feats: np.ndarray,
    fatal_feats: np.ndarray,
    n_factors: int,
    tail_q: float,
    knn_k: int,
    safe_logits: np.ndarray | None,
    fatal_logits: np.ndarray | None,
    n_bootstrap: int,
) -> dict:
    """Aggregate multi-seed results with CIs and DeLong tests."""
    methods = list(all_seed_results[0].keys())
    metrics = ["auroc", "fpr95", "aupr", "aurc"]

    # Per-method mean/std across seeds
    aggregated = {}
    for method in methods:
        agg = {}
        for metric in metrics:
            vals = [r[method][metric] for r in all_seed_results]
            agg[f"{metric}_mean"] = float(np.mean(vals))
            agg[f"{metric}_std"]  = float(np.std(vals))
            agg[f"{metric}_values"] = vals
        aggregated[method] = agg

    # Bootstrap CIs on seed=42 EVT NLL scores
    set_seeds(42)
    fa = FactorAnalysis(n_components=n_factors, random_state=42, max_iter=500)
    id_sc    = fa.fit_transform(id_feats)
    safe_sc  = fa.transform(safe_feats)
    fatal_sc = fa.transform(fatal_feats)
    gpd_params = fit_per_factor_gpd(id_sc, q=tail_q)
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    evt_safe  = evt_nll(safe_sc, gpd_params)
    evt_fatal = evt_nll(fatal_sc, gpd_params)
    ood_labels = np.array([0] * len(safe_feats) + [1] * len(fatal_feats))
    evt_scores = np.concatenate([evt_safe, evt_fatal])

    # Bootstrap CI for EVT
    p, lo, hi, _ = bootstrap_auroc_ci(evt_safe, evt_fatal, n_bootstrap)
    aggregated["EVT NLL"]["ci_lo"] = lo
    aggregated["EVT NLL"]["ci_hi"] = hi

    # DeLong p-values vs EVT for each other method
    method_scores = {
        "Mahalanobis": np.concatenate([
            mahalanobis_diag(safe_feats, mu, sigma),
            mahalanobis_diag(fatal_feats, mu, sigma)]),
        "KNN": np.concatenate([
            knn_score(safe_feats, id_feats, k=knn_k),
            knn_score(fatal_feats, id_feats, k=knn_k)]),
        "ViM": np.concatenate([
            vim_score(safe_feats, id_feats),
            vim_score(fatal_feats, id_feats)]),
        "RMD": np.concatenate([
            relative_mahalanobis(safe_feats, id_feats),
            relative_mahalanobis(fatal_feats, id_feats)]),
        "KNN+": np.concatenate([
            knn_plus_score(safe_feats, id_feats, k=knn_k),
            knn_plus_score(fatal_feats, id_feats, k=knn_k)]),
        "Cosine KNN": np.concatenate([
            cosine_knn_score(safe_feats, id_feats, k=knn_k),
            cosine_knn_score(fatal_feats, id_feats, k=knn_k)]),
    }

    if safe_logits is not None and fatal_logits is not None:
        id_logits = np.load(CACHE_DIR / f"coda_normal_logits_548.npy") \
            if (CACHE_DIR / "coda_normal_logits_548.npy").exists() else None
        if id_logits is not None:
            method_scores["Energy"] = np.concatenate([
                energy_score(safe_logits), energy_score(fatal_logits)])
            method_scores["MaxLogit"] = np.concatenate([
                max_logit_score(safe_logits), max_logit_score(fatal_logits)])
            method_scores["KL-Matching"] = np.concatenate([
                kl_matching_score(safe_logits, id_logits),
                kl_matching_score(fatal_logits, id_logits)])
            method_scores["ReAct"] = np.concatenate([
                react_score(safe_logits, safe_feats, id_feats),
                react_score(fatal_logits, fatal_feats, id_feats)])
            method_scores["ASH"] = np.concatenate([
                ash_score(safe_logits, safe_feats),
                ash_score(fatal_logits, fatal_feats)])

    for name, scores in method_scores.items():
        if name not in aggregated:
            continue
        # Bootstrap CI
        safe_s = scores[:len(safe_feats)]
        fatal_s = scores[len(safe_feats):]
        p_m, lo_m, hi_m, _ = bootstrap_auroc_ci(safe_s, fatal_s, n_bootstrap)
        aggregated[name]["ci_lo"] = lo_m
        aggregated[name]["ci_hi"] = hi_m
        # DeLong vs EVT
        z, pval = delong_test(ood_labels, evt_scores, scores)
        aggregated[name]["delong_z"] = z
        aggregated[name]["delong_p"] = pval

    return aggregated


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    print(f"  → {OUT_DIR}/{stem}.{{png,pdf}}")
    plt.close(fig)


def plot_full_comparison(aggregated: dict, n_seeds: int, n_bootstrap: int):
    """Bar chart: AUROC with CI for all methods, sorted descending."""
    methods = sorted(aggregated.keys(),
                     key=lambda m: aggregated[m]["auroc_mean"], reverse=True)
    points = [aggregated[m]["auroc_mean"] for m in methods]
    stds   = [aggregated[m]["auroc_std"]  for m in methods]
    ci_los = [aggregated[m].get("ci_lo", points[i] - 1.96*stds[i])
              for i, m in enumerate(methods)]
    ci_his = [aggregated[m].get("ci_hi", points[i] + 1.96*stds[i])
              for i, m in enumerate(methods)]

    errs = [[p - lo for p, lo in zip(points, ci_los)],
            [hi - p for p, hi in zip(points, ci_his)]]

    # Color EVT NLL differently
    colors = ["crimson" if m == "EVT NLL" else "steelblue" for m in methods]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(methods))
    ax.bar(x, points, color=colors, alpha=0.75, edgecolor="black", linewidth=0.6)
    ax.errorbar(x, points, yerr=errs, fmt="none", color="black",
                capsize=5, capthick=1.2, linewidth=1.2)

    for xi, m in enumerate(methods):
        a = aggregated[m]
        lo = a.get("ci_lo", points[xi] - 1.96*stds[xi])
        hi = a.get("ci_hi", points[xi] + 1.96*stds[xi])
        label = f"{points[xi]:.3f}\n[{lo:.3f},{hi:.3f}]"
        if "delong_p" in a:
            p_val = a["delong_p"]
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            if sig:
                label += f"\n{sig}"
        ax.text(xi, hi + 0.005, label, ha="center", va="bottom", fontsize=6.5)

    ax.axhline(0.5, color="black", linestyle=":", linewidth=0.8, alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9, rotation=35, ha="right")
    ax.set_ylabel("AUROC — safe vs fatal OOD", fontsize=11)
    ax.set_title(
        f"CODA Full Evaluation: {len(methods)} Methods × {n_seeds} Seeds\n"
        f"(bootstrap 95% CI, {n_bootstrap} resamples; * = DeLong p<0.05 vs EVT NLL)",
        fontsize=11, fontweight="bold",
    )
    ax.set_ylim(max(0.35, min(ci_los) - 0.05), min(1.0, max(ci_his) + 0.08))
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "coda_full_eval")


def print_full_table(aggregated: dict, n_seeds: int):
    """Print the replacement §3.3 table for the draft."""
    methods = sorted(aggregated.keys(),
                     key=lambda m: aggregated[m]["auroc_mean"], reverse=True)

    evt_auroc = aggregated.get("EVT NLL", {}).get("auroc_mean", 0)

    print()
    print("=" * 110)
    print("REPLACEMENT §3.3 TABLE — CODA Full Evaluation")
    print("=" * 110)
    header = f"  {'Method':<16}  {'AUROC':>10}  {'95% CI':>18}  {'FPR@95':>10}  {'AUPR':>8}  {'AURC':>8}  {'Δ EVT':>8}  {'DeLong p':>10}"
    print(header)
    print(f"  {'-'*16}  {'-'*10}  {'-'*18}  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*10}")

    for m in methods:
        a = aggregated[m]
        auroc = a["auroc_mean"]
        std   = a["auroc_std"]
        lo    = a.get("ci_lo", auroc - 1.96*std)
        hi    = a.get("ci_hi", auroc + 1.96*std)
        fpr   = a["fpr95_mean"]
        aupr  = a["aupr_mean"]
        aurc  = a["aurc_mean"]
        delta = f"{auroc - evt_auroc:+.4f}" if m != "EVT NLL" else "    —  "
        dp    = f"{a['delong_p']:.4f}" if "delong_p" in a else "    —  "
        bold  = " ◀" if m == "EVT NLL" else ""
        print(f"  {m:<16}  {auroc:>10.4f}  [{lo:.4f}, {hi:.4f}]  {fpr:>10.4f}  {aupr:>8.4f}  {aurc:>8.4f}  {delta:>8}  {dp:>10}{bold}")

    print("=" * 110)
    print(f"  {n_seeds} FA seeds  |  K=5 factors  |  tail q=0.90")
    print()

    # Kill-switch check
    evt_lo = aggregated.get("EVT NLL", {}).get("ci_lo", 0)
    for m in methods:
        if m == "EVT NLL":
            continue
        m_hi = aggregated[m].get("ci_hi", aggregated[m]["auroc_mean"] + 2*aggregated[m]["auroc_std"])
        if m_hi > evt_lo:
            overlap = "OVERLAPPING"
        else:
            overlap = "NON-OVERLAPPING — EVT wins"
        # Only flag concern if the baseline's mean AUROC is higher
        if aggregated[m]["auroc_mean"] > evt_auroc:
            print(f"  ⚠ KILL-SWITCH: {m} (AUROC={aggregated[m]['auroc_mean']:.4f}) > EVT NLL. CIs: {overlap}")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors",   type=int,   default=5)
    parser.add_argument("--n-seeds",     type=int,   default=5)
    parser.add_argument("--tail-q",      type=float, default=0.90)
    parser.add_argument("--knn-k",       type=int,   default=50)
    parser.add_argument("--n-bootstrap", type=int,   default=1000)
    parser.add_argument("--batch-size",  type=int,   default=64)
    parser.add_argument("--device",      type=str,   default="cpu")
    parser.add_argument("--coda-dir",    type=Path,  default=REPO_ROOT / "data" / "coda")
    parser.add_argument("--skip-logit",  action="store_true",
                        help="Skip logit-based methods (Energy, MaxLogit, etc.)")
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        device = "mps" if torch.backends.mps.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Seeds: {SEEDS[:args.n_seeds]}\n")

    # ------------------------------------------------------------------
    # 1. Load features
    # ------------------------------------------------------------------
    print("[1] Loading cached CODA features…")
    id_feats, safe_feats, fatal_feats = load_coda_features()
    print(f"  ID: {id_feats.shape}  Safe: {safe_feats.shape}  Fatal: {fatal_feats.shape}")

    # ------------------------------------------------------------------
    # 2. Load or extract logits
    # ------------------------------------------------------------------
    id_logits = safe_logits = fatal_logits = None
    if not args.skip_logit:
        print("\n[2] Loading/extracting logits…")
        n_id    = id_feats.shape[0]
        n_safe  = safe_feats.shape[0]
        n_fatal = fatal_feats.shape[0]

        # Check if we need to extract normal logits
        id_logit_path = CACHE_DIR / f"coda_normal_logits_{n_id}.npy"
        if not id_logit_path.exists():
            print(f"  Normal logits not cached — extracting from {args.coda_dir}…")
            id_logits = get_or_extract_logits("normal", n_id, args.coda_dir, device, args.batch_size)
        else:
            id_logits = np.load(id_logit_path)
            print(f"  Cache hit: {id_logit_path.name}")

        safe_logits  = get_or_extract_logits("safe",  n_safe,  args.coda_dir, device, args.batch_size)
        fatal_logits = get_or_extract_logits("fatal", n_fatal, args.coda_dir, device, args.batch_size)
        print(f"  ID logits: {id_logits.shape}  Safe: {safe_logits.shape}  Fatal: {fatal_logits.shape}")
    else:
        print("\n[2] Skipping logit-based methods (--skip-logit).")

    # ------------------------------------------------------------------
    # 3. Run evaluation across seeds
    # ------------------------------------------------------------------
    seeds = SEEDS[:args.n_seeds]
    all_results = []

    for i, seed in enumerate(seeds):
        print(f"\n[3.{i+1}] Evaluating seed={seed} ({i+1}/{len(seeds)})…")
        r = evaluate_one_seed(
            id_feats, safe_feats, fatal_feats, seed,
            args.n_factors, args.tail_q, args.knn_k,
            id_logits, safe_logits, fatal_logits,
            args.n_bootstrap,
        )
        all_results.append(r)
        # Quick summary
        for m, v in sorted(r.items(), key=lambda x: x[1]["auroc"], reverse=True):
            print(f"    {m:<16} AUROC={v['auroc']:.4f}  FPR95={v['fpr95']:.4f}")

    # ------------------------------------------------------------------
    # 4. Aggregate + statistics
    # ------------------------------------------------------------------
    print(f"\n[4] Aggregating {len(seeds)} seeds + bootstrap CIs…")
    aggregated = aggregate_results(
        all_results, id_feats, safe_feats, fatal_feats,
        args.n_factors, args.tail_q, args.knn_k,
        safe_logits, fatal_logits, args.n_bootstrap,
    )

    # ------------------------------------------------------------------
    # 5. Print table + kill-switch check
    # ------------------------------------------------------------------
    print_full_table(aggregated, len(seeds))

    # ------------------------------------------------------------------
    # 6. Save results
    # ------------------------------------------------------------------
    print("[5] Saving results…")
    config = {
        "n_factors": args.n_factors,
        "tail_q": args.tail_q,
        "knn_k": args.knn_k,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "n_bootstrap": args.n_bootstrap,
        "skip_logit": args.skip_logit,
    }
    save_result("coda_full_eval", config, aggregated)

    # ------------------------------------------------------------------
    # 7. Figures
    # ------------------------------------------------------------------
    print("[6] Saving figures…")
    plot_full_comparison(aggregated, len(seeds), args.n_bootstrap)

    print("\nDone.")


if __name__ == "__main__":
    main()
