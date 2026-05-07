"""
openood_eval.py — Generic OOD benchmarking on the OpenOOD ImageNet-1K suite.

Mirrors the structure of coda_full_eval.py but evaluates ImageNet-1k val (ID)
against OpenOOD's five canonical OOD splits (SSB-hard + NINCO near-OOD;
iNaturalist + Textures + OpenImage-O far-OOD).

The polarity step from the directional pipeline is intentionally dropped —
OpenOOD has no safe-vs-fatal labelling, so we evaluate the method in its
undirected form (`evt_nll_two_sided`). Results are protocol-comparable to
the published OpenOOD leaderboard.

Usage:
    python plan3_directional_risk/openood_eval.py
    python plan3_directional_risk/openood_eval.py --n-seeds 1   # quick test
    python plan3_directional_risk/openood_eval.py --skip-logit  # features only
    python plan3_directional_risk/openood_eval.py --write-tex   # emit tables/openood_results.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plan3_directional_risk.src.eval_utils import (
    fit_per_factor_gpd_two_sided,
    evt_nll_two_sided,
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
from plan3_directional_risk.src.openood_data import (
    OPENOOD_SPLITS,
    get_or_extract_features,
    get_or_extract_logits,
)
from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds
from plan3_directional_risk.src.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import FIGURES_DIR, REPO_ROOT

OUT_DIR = FIGURES_DIR
THESIS_DIR = REPO_ROOT / "thesis"

OOD_SPLITS = [s for s, m in OPENOOD_SPLITS.items() if m["role"] == "ood"]


# ---------------------------------------------------------------------------
# Per-seed evaluation on one (ID, OOD) pair
# ---------------------------------------------------------------------------

def evaluate_split(
    id_feats: np.ndarray,
    ood_feats: np.ndarray,
    id_logits: np.ndarray | None,
    ood_logits: np.ndarray | None,
    seed: int,
    n_factors: int,
    tail_q: float,
    knn_k: int,
) -> dict[str, dict]:
    """Evaluate all 12 methods on one (ID, OOD) split for one FA seed."""
    set_seeds(seed)

    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc  = fa.fit_transform(id_feats)
    ood_sc = fa.transform(ood_feats)

    gpd_two = fit_per_factor_gpd_two_sided(id_sc, q=tail_q)
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    labels = np.array([0] * len(id_feats) + [1] * len(ood_feats))
    out: dict[str, dict] = {}

    def _eval(name: str, id_s: np.ndarray, ood_s: np.ndarray):
        scores = np.concatenate([id_s, ood_s])
        out[name] = {
            "auroc": float(np.clip(roc_auc_score(labels, scores), 0, 1)),
            "fpr95": float(fpr_at_tpr(scores, labels)),
            "aupr":  float(compute_aupr(labels, scores)),
            "aurc":  float(compute_aurc(labels, scores)),
        }

    _eval("EVT NLL",
          evt_nll_two_sided(id_sc, gpd_two),
          evt_nll_two_sided(ood_sc, gpd_two))

    _eval("Mahalanobis",
          mahalanobis_diag(id_feats, mu, sigma),
          mahalanobis_diag(ood_feats, mu, sigma))

    _eval("KNN",
          knn_score(id_feats, id_feats, k=knn_k),
          knn_score(ood_feats, id_feats, k=knn_k))

    _eval("ViM",
          vim_score(id_feats, id_feats),
          vim_score(ood_feats, id_feats))

    _eval("RMD",
          relative_mahalanobis(id_feats, id_feats),
          relative_mahalanobis(ood_feats, id_feats))

    _eval("KNN+",
          knn_plus_score(id_feats, id_feats, k=knn_k),
          knn_plus_score(ood_feats, id_feats, k=knn_k))

    _eval("Cosine KNN",
          cosine_knn_score(id_feats, id_feats, k=knn_k),
          cosine_knn_score(ood_feats, id_feats, k=knn_k))

    if id_logits is not None and ood_logits is not None:
        _eval("Energy",
              energy_score(id_logits),
              energy_score(ood_logits))
        _eval("MaxLogit",
              max_logit_score(id_logits),
              max_logit_score(ood_logits))
        _eval("KL-Matching",
              kl_matching_score(id_logits, id_logits),
              kl_matching_score(ood_logits, id_logits))
        _eval("ReAct",
              react_score(id_logits, id_feats, id_feats),
              react_score(ood_logits, ood_feats, id_feats))
        _eval("ASH",
              ash_score(id_logits, id_feats),
              ash_score(ood_logits, ood_feats))

    return out


# ---------------------------------------------------------------------------
# Aggregation across seeds + DeLong vs. best non-EVT method
# ---------------------------------------------------------------------------

def aggregate_one_split(
    per_seed: list[dict[str, dict]],
    id_feats: np.ndarray,
    ood_feats: np.ndarray,
    id_logits: np.ndarray | None,
    ood_logits: np.ndarray | None,
    n_factors: int,
    tail_q: float,
    knn_k: int,
    n_bootstrap: int,
) -> dict:
    methods = list(per_seed[0].keys())
    metrics = ["auroc", "fpr95", "aupr", "aurc"]
    agg: dict[str, dict] = {}
    for m in methods:
        agg[m] = {}
        for k in metrics:
            vals = [r[m][k] for r in per_seed]
            agg[m][f"{k}_mean"] = float(np.mean(vals))
            agg[m][f"{k}_std"]  = float(np.std(vals))
            agg[m][f"{k}_values"] = vals

    # Bootstrap CIs on seed=42 score vectors (matches coda_full_eval.py)
    set_seeds(42)
    fa = FactorAnalysis(n_components=n_factors, random_state=42, max_iter=500)
    id_sc  = fa.fit_transform(id_feats)
    ood_sc = fa.transform(ood_feats)
    gpd_two = fit_per_factor_gpd_two_sided(id_sc, q=tail_q)
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    method_scores = {
        "EVT NLL":     (evt_nll_two_sided(id_sc, gpd_two),
                        evt_nll_two_sided(ood_sc, gpd_two)),
        "Mahalanobis": (mahalanobis_diag(id_feats, mu, sigma),
                        mahalanobis_diag(ood_feats, mu, sigma)),
        "KNN":         (knn_score(id_feats, id_feats, k=knn_k),
                        knn_score(ood_feats, id_feats, k=knn_k)),
        "ViM":         (vim_score(id_feats, id_feats),
                        vim_score(ood_feats, id_feats)),
        "RMD":         (relative_mahalanobis(id_feats, id_feats),
                        relative_mahalanobis(ood_feats, id_feats)),
        "KNN+":        (knn_plus_score(id_feats, id_feats, k=knn_k),
                        knn_plus_score(ood_feats, id_feats, k=knn_k)),
        "Cosine KNN":  (cosine_knn_score(id_feats, id_feats, k=knn_k),
                        cosine_knn_score(ood_feats, id_feats, k=knn_k)),
    }
    if id_logits is not None and ood_logits is not None:
        method_scores.update({
            "Energy":      (energy_score(id_logits),
                            energy_score(ood_logits)),
            "MaxLogit":    (max_logit_score(id_logits),
                            max_logit_score(ood_logits)),
            "KL-Matching": (kl_matching_score(id_logits, id_logits),
                            kl_matching_score(ood_logits, id_logits)),
            "ReAct":       (react_score(id_logits, id_feats, id_feats),
                            react_score(ood_logits, ood_feats, id_feats)),
            "ASH":         (ash_score(id_logits, id_feats),
                            ash_score(ood_logits, ood_feats)),
        })

    labels = np.array([0] * len(id_feats) + [1] * len(ood_feats))
    evt_id, evt_ood = method_scores["EVT NLL"]
    evt_concat = np.concatenate([evt_id, evt_ood])

    for name, (id_s, ood_s) in method_scores.items():
        if name not in agg:
            continue
        _, lo, hi, _ = bootstrap_auroc_ci(id_s, ood_s, n_bootstrap)
        agg[name]["ci_lo"] = lo
        agg[name]["ci_hi"] = hi
        if name != "EVT NLL":
            z, p = delong_test(labels, evt_concat, np.concatenate([id_s, ood_s]))
            agg[name]["delong_z"] = z
            agg[name]["delong_p"] = p

    return agg


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_split_table(split: str, agg: dict, n_seeds: int):
    methods = sorted(agg, key=lambda m: agg[m]["auroc_mean"], reverse=True)
    evt_auroc = agg["EVT NLL"]["auroc_mean"]

    tier = OPENOOD_SPLITS[split]["tier"]
    print()
    print("=" * 100)
    print(f"OpenOOD split: {split:<14}  tier={tier:<4}  n_seeds={n_seeds}")
    print("=" * 100)
    print(f"  {'Method':<14}  {'AUROC':>8}  {'95% CI':>18}  {'FPR@95':>8}  {'AUPR':>8}  {'Δ EVT':>8}  {'DeLong p':>10}")
    print(f"  {'-'*14}  {'-'*8}  {'-'*18}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*10}")
    for m in methods:
        a = agg[m]
        lo = a.get("ci_lo", float("nan"))
        hi = a.get("ci_hi", float("nan"))
        delta = "    —  " if m == "EVT NLL" else f"{a['auroc_mean'] - evt_auroc:+.4f}"
        dp = "    —  " if m == "EVT NLL" else f"{a.get('delong_p', float('nan')):.4f}"
        bold = " ◀" if m == "EVT NLL" else ""
        print(f"  {m:<14}  {a['auroc_mean']:>8.4f}  [{lo:.4f}, {hi:.4f}]  "
              f"{a['fpr95_mean']:>8.4f}  {a['aupr_mean']:>8.4f}  {delta:>8}  {dp:>10}{bold}")
    print()


def write_tex_table(per_split_agg: dict[str, dict], out_path: Path) -> None:
    """Emit a LaTeX fragment with one block per OOD split.

    The thesis appendix consumes this via \\input{openood_results}.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    methods_order = [
        "EVT NLL", "ViM", "RMD", "KNN+", "Cosine KNN",
        "KNN", "Mahalanobis", "Energy", "MaxLogit", "KL-Matching",
        "ReAct", "ASH",
    ]
    lines: list[str] = []
    lines.append("% Auto-generated by plan3_directional_risk/openood_eval.py --write-tex")
    for split, agg in per_split_agg.items():
        tier = OPENOOD_SPLITS[split]["tier"]
        escaped = split.replace("_", r"\_")
        lines.append(f"\n\\subsection*{{{escaped} ({tier}-OOD)}}")
        lines.append("\\begin{tabular}{lccc}")
        lines.append("\\toprule")
        lines.append("Method & AUROC [95\\% CI] & FPR@95 & DeLong $p$ vs.\\ EVT \\\\")
        lines.append("\\midrule")
        present = [m for m in methods_order if m in agg]
        present.sort(key=lambda m: agg[m]["auroc_mean"], reverse=True)
        for m in present:
            a = agg[m]
            lo = a.get("ci_lo", float("nan"))
            hi = a.get("ci_hi", float("nan"))
            ci = f"{a['auroc_mean']:.3f} [{lo:.3f}, {hi:.3f}]"
            fpr = f"{a['fpr95_mean']:.3f}"
            if m == "EVT NLL":
                row = f"\\textbf{{{m}}} & \\textbf{{{ci}}} & \\textbf{{{fpr}}} & --"
            else:
                p = a.get("delong_p", float("nan"))
                row = f"{m} & {ci} & {fpr} & {p:.3g}"
            lines.append(row + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n")
    print(f"  Wrote LaTeX fragment → {out_path}")


def plot_heatmap(per_split_agg: dict[str, dict]) -> None:
    """AUROC heatmap, methods × OOD splits."""
    methods_order = [
        "EVT NLL", "ViM", "RMD", "KNN+", "Cosine KNN", "KNN", "Mahalanobis",
        "Energy", "MaxLogit", "KL-Matching", "ReAct", "ASH",
    ]
    methods_present = [m for m in methods_order
                       if any(m in a for a in per_split_agg.values())]
    splits = list(per_split_agg.keys())

    M = np.full((len(methods_present), len(splits)), np.nan)
    for j, s in enumerate(splits):
        for i, m in enumerate(methods_present):
            if m in per_split_agg[s]:
                M[i, j] = per_split_agg[s][m]["auroc_mean"]

    fig, ax = plt.subplots(figsize=(1.2 * len(splits) + 2, 0.45 * len(methods_present) + 1))
    im = ax.imshow(M, aspect="auto", cmap="RdYlBu_r",
                   vmin=np.nanmin(M), vmax=np.nanmax(M))
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels(splits, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(methods_present)))
    ax.set_yticklabels(methods_present, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center",
                        fontsize=7,
                        color="black" if 0.45 < M[i, j] < 0.85 else "white")
    fig.colorbar(im, ax=ax, label="AUROC")
    ax.set_title("OpenOOD ImageNet-1k — AUROC, ViT-B/16 backbone", fontsize=10)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"openood_heatmap.{ext}",
                    dpi=150 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {OUT_DIR}/openood_heatmap.{{png,pdf}}")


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
    parser.add_argument("--skip-logit",  action="store_true")
    parser.add_argument("--write-tex",   action="store_true",
                        help="Also emit thesis/openood_results.tex for \\input{}.")
    parser.add_argument("--splits", nargs="+", default=OOD_SPLITS,
                        help=f"OOD splits to evaluate (default: all of {OOD_SPLITS}).")
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        device = "mps" if torch.backends.mps.is_available() else \
                 "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Seeds: {SEEDS[:args.n_seeds]}")
    print(f"OOD splits: {args.splits}\n")

    # ------------------------------------------------------------------
    # 1. Load ID features and (optionally) logits
    # ------------------------------------------------------------------
    print("[1] Loading/extracting ID features (ImageNet-1k val)…")
    id_feats = get_or_extract_features("imagenet", device, args.batch_size)
    id_logits = None
    if not args.skip_logit:
        id_logits = get_or_extract_logits("imagenet", device, args.batch_size)
    print(f"  ID feats: {id_feats.shape}"
          + (f"  logits: {id_logits.shape}" if id_logits is not None else ""))

    # ------------------------------------------------------------------
    # 2. Per-OOD-split evaluation
    # ------------------------------------------------------------------
    per_split_agg: dict[str, dict] = {}
    for s_i, split in enumerate(args.splits):
        if OPENOOD_SPLITS.get(split, {}).get("role") != "ood":
            print(f"  Skipping non-OOD split '{split}'")
            continue
        print(f"\n[2.{s_i+1}] Loading/extracting OOD features for '{split}'…")
        ood_feats = get_or_extract_features(split, device, args.batch_size)
        ood_logits = None
        if not args.skip_logit:
            ood_logits = get_or_extract_logits(split, device, args.batch_size)

        print(f"  OOD feats: {ood_feats.shape}"
              + (f"  logits: {ood_logits.shape}" if ood_logits is not None else ""))

        seeds = SEEDS[:args.n_seeds]
        per_seed = []
        for j, seed in enumerate(seeds):
            print(f"  seed {seed} ({j+1}/{len(seeds)})…", end=" ", flush=True)
            r = evaluate_split(
                id_feats, ood_feats, id_logits, ood_logits,
                seed, args.n_factors, args.tail_q, args.knn_k,
            )
            per_seed.append(r)
            evt_a = r["EVT NLL"]["auroc"]
            print(f"EVT AUROC={evt_a:.4f}")

        agg = aggregate_one_split(
            per_seed, id_feats, ood_feats, id_logits, ood_logits,
            args.n_factors, args.tail_q, args.knn_k, args.n_bootstrap,
        )
        per_split_agg[split] = agg
        print_split_table(split, agg, len(seeds))

    if not per_split_agg:
        print("No OOD splits were evaluated; check --splits and the imglist files.")
        return

    # ------------------------------------------------------------------
    # 3. Save + render
    # ------------------------------------------------------------------
    print("[3] Saving results…")
    config = {
        "n_factors": args.n_factors,
        "tail_q": args.tail_q,
        "knn_k": args.knn_k,
        "n_seeds": args.n_seeds,
        "seeds": SEEDS[:args.n_seeds],
        "n_bootstrap": args.n_bootstrap,
        "skip_logit": args.skip_logit,
        "splits": list(per_split_agg.keys()),
    }
    save_result("openood_eval", config, per_split_agg)

    print("[4] Plotting heatmap…")
    plot_heatmap(per_split_agg)

    if args.write_tex:
        write_tex_table(per_split_agg, THESIS_DIR / "openood_results.tex")

    print("\nDone.")


if __name__ == "__main__":
    main()
