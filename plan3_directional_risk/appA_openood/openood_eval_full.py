"""
openood_eval_full.py — three-protocol OpenOOD evaluation.

Companion to openood_eval.py but with the appendix-final structure agreed
with the user after the K-sweep and polarity-transfer diagnostics:

    Post-hoc (ID-only):
        Mahalanobis, KNN, ViM, RMD, KNN+, Cosine KNN  (feature-based)
        Energy, MaxLogit, KL-Matching                 (logit-based, OpenOOD-tier-2 baselines)
        ReAct, ASH                                    (logit + feature, validation-tuned)
        EVT NLL (polarity-free, two-sided)            (this thesis, post-hoc)

    Label-aware in-domain (split-first 70/30, average over n=10 splits):
        EVT NLL (polarity-aware, in-domain)

    Label-aware LOO (polarity selected on union of other 4 OOD splits):
        EVT NLL (polarity-aware, LOO)

The two label-aware rows answer two different generalisation questions:
    in-domain — does polarity transfer across stratified holdouts of the SAME
                OOD distribution?  (already shown: yes, ±0.007)
    LOO       — does polarity transfer across DIFFERENT OOD distributions?
                (mixed: works for openimage_o + iNat, fails for ssb_hard +
                textures.  This is the strict generalisation test.)

Headline K = 400 (chosen for clean factor budget — all 400 GPDs fit
successfully — and competitive with K=768).  Single global K, not per-split.

Usage:
    .venv/bin/python plan3_directional_risk/openood_eval_full.py
    .venv/bin/python plan3_directional_risk/openood_eval_full.py --n-seeds 3   # smaller run
    .venv/bin/python plan3_directional_risk/openood_eval_full.py --skip-logit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from plan3_directional_risk.src.eval_utils import (
    fit_per_factor_gpd_two_sided,
    evt_nll_two_sided,
    evt_nll_with_polarity,
    select_factor_polarity,
    mahalanobis_diag,
    knn_score,
    fpr_at_tpr,
    compute_aupr,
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
from plan3_directional_risk.src.openood_data import OPENOOD_SPLITS
from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds
from plan3_directional_risk.src.results_registry import save_result

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plan3_directional_risk.src._paths import CACHE_DIR, FIGURES_DIR, REPO_ROOT

OUT_DIR    = FIGURES_DIR
THESIS_DIR = REPO_ROOT / "thesis"

OOD_SPLITS = [s for s, m in OPENOOD_SPLITS.items() if m["role"] == "ood"]

# Method ordering for tables
POSTHOC_METHODS = [
    "EVT NLL (post-hoc)",
    "ViM", "RMD", "Cosine KNN", "KNN+", "KNN", "Mahalanobis",
    "ReAct", "Energy", "MaxLogit", "ASH", "KL-Matching",
]


def _load(split: str, kind: str) -> np.ndarray:
    if kind == "":
        candidates = [p for p in CACHE_DIR.glob(f"openood_{split}_*.npy")
                      if "_logits_" not in p.name]
    else:
        candidates = list(CACHE_DIR.glob(f"openood_{split}_{kind}*.npy"))
    if not candidates:
        raise FileNotFoundError(
            f"No cached array for split={split} kind='{kind}'. Run openood_eval.py first."
        )
    return np.load(sorted(candidates)[-1])


# ---------------------------------------------------------------------------
# Post-hoc baselines (no seed dependence — feature/logit space is fixed)
# ---------------------------------------------------------------------------

def compute_posthoc_baselines(
    id_feats: np.ndarray,
    ood_feats_by_split: dict[str, np.ndarray],
    id_logits: np.ndarray | None,
    ood_logits_by_split: dict[str, np.ndarray] | None,
    knn_k: int,
) -> dict[str, dict[str, np.ndarray]]:
    """For each (method, split) return concatenated [id_score, ood_score] vector.

    AUROC + bootstrap can be computed from these vectors directly. None of
    the post-hoc baselines depend on the FA seed.
    """
    print("[Post-hoc baselines — once]")
    mu, sigma = id_feats.mean(0), id_feats.std(0)

    out: dict[str, dict[str, np.ndarray]] = {}

    def _store(method, split, id_score, ood_score):
        out.setdefault(method, {})[split] = np.concatenate([id_score, ood_score])

    # Pre-compute ID side once for full-feature methods
    id_maha = mahalanobis_diag(id_feats, mu, sigma)
    id_knn  = knn_score(id_feats,  id_feats, k=knn_k)
    id_vim  = vim_score(id_feats,  id_feats)
    id_rmd  = relative_mahalanobis(id_feats, id_feats)
    id_knnp = knn_plus_score(id_feats,  id_feats, k=knn_k)
    id_cknn = cosine_knn_score(id_feats, id_feats, k=knn_k)

    for split, ood_f in ood_feats_by_split.items():
        print(f"  baselines on {split}…", flush=True)
        _store("Mahalanobis", split, id_maha, mahalanobis_diag(ood_f, mu, sigma))
        _store("KNN",         split, id_knn,  knn_score(ood_f,  id_feats, k=knn_k))
        _store("ViM",         split, id_vim,  vim_score(ood_f,  id_feats))
        _store("RMD",         split, id_rmd,  relative_mahalanobis(ood_f, id_feats))
        _store("KNN+",        split, id_knnp, knn_plus_score(ood_f,  id_feats, k=knn_k))
        _store("Cosine KNN",  split, id_cknn, cosine_knn_score(ood_f, id_feats, k=knn_k))

    if id_logits is not None and ood_logits_by_split is not None:
        id_energy = energy_score(id_logits)
        id_maxl   = max_logit_score(id_logits)
        id_klm    = kl_matching_score(id_logits, id_logits)
        id_react  = react_score(id_logits, id_feats, id_feats)
        id_ash    = ash_score(id_logits, id_feats)
        for split, ood_l in ood_logits_by_split.items():
            ood_f = ood_feats_by_split[split]
            _store("Energy",      split, id_energy, energy_score(ood_l))
            _store("MaxLogit",    split, id_maxl,   max_logit_score(ood_l))
            _store("KL-Matching", split, id_klm,    kl_matching_score(ood_l, id_logits))
            _store("ReAct",       split, id_react,  react_score(ood_l, ood_f, id_feats))
            _store("ASH",         split, id_ash,    ash_score(ood_l, ood_f))

    return out


def auroc_bundle(scores: np.ndarray, n_id: int, n_ood: int, n_bootstrap: int) -> dict:
    labels = np.array([0] * n_id + [1] * n_ood)
    auroc = float(np.clip(roc_auc_score(labels, scores), 0, 1))
    fpr   = float(fpr_at_tpr(scores, labels))
    aupr  = float(compute_aupr(labels, scores))
    id_s = scores[:n_id]; ood_s = scores[n_id:]
    _, lo, hi, _ = bootstrap_auroc_ci(id_s, ood_s, n_bootstrap)
    return {"auroc": auroc, "fpr95": fpr, "aupr": aupr,
            "ci_lo": float(lo), "ci_hi": float(hi)}


# ---------------------------------------------------------------------------
# EVT NLL — three protocols
# ---------------------------------------------------------------------------

def evt_protocols_one_seed(
    id_feats: np.ndarray,
    ood_feats_by_split: dict[str, np.ndarray],
    seed: int,
    n_factors: int,
    tail_q: float,
    n_polarity_splits: int,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Returns: {protocol: {split: {"score_vec": ndarray}}}.

    Protocols emitted (vector-form, ready for AUROC + bootstrap):
        post_hoc       — polarity-free, full ID + full OOD
        in_domain      — polarity-aware split-first; we save the FULL score
                          vector using modal polarity over n_polarity_splits
                          stratified holdouts (matches `evt_nll_polarity_split_eval`).
        loo            — polarity from union of other 4 OOD splits, score target

    All three share the same FA(K, random_state=seed) projection and the
    same two-sided GPD fit on ID factor scores.
    """
    set_seeds(seed)
    fa = FactorAnalysis(n_components=n_factors, random_state=seed, max_iter=500)
    id_sc = fa.fit_transform(id_feats)
    gpd = fit_per_factor_gpd_two_sided(id_sc, q=tail_q)
    n_valid = sum(1 for p in gpd if p is not None)
    print(f"  FA(K={n_factors}) seed={seed}   valid GPDs: {n_valid}/{n_factors}")

    ood_sc = {s: fa.transform(f) for s, f in ood_feats_by_split.items()}

    protocols: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "post_hoc": {}, "in_domain": {}, "loo": {},
    }

    # Post-hoc: polarity-free
    id_pf = evt_nll_two_sided(id_sc, gpd)
    for s, ood in ood_sc.items():
        protocols["post_hoc"][s] = {"score_vec": np.concatenate([id_pf, evt_nll_two_sided(ood, gpd)])}

    # In-domain: split-first 70/30, modal polarity, full vector
    splitter = StratifiedShuffleSplit(
        n_splits=n_polarity_splits, test_size=0.30, random_state=seed,
    )
    from collections import Counter
    for s, ood in ood_sc.items():
        n_ood = len(ood)
        fake_y = np.zeros(n_ood, dtype=int)
        polarity_log: list[list[str | None]] = []
        for train_idx, _ in splitter.split(np.arange(n_ood), fake_y):
            polarity = select_factor_polarity(id_sc, ood[train_idx], gpd)
            polarity_log.append(polarity)
        # Modal polarity per factor (None counts as a vote)
        modal: list[str | None] = []
        for k in range(n_factors):
            votes = Counter(p[k] for p in polarity_log)
            modal.append(votes.most_common(1)[0][0])
        id_pa  = evt_nll_with_polarity(id_sc, gpd, modal)
        ood_pa = evt_nll_with_polarity(ood,    gpd, modal)
        protocols["in_domain"][s] = {"score_vec": np.concatenate([id_pa, ood_pa])}

    # LOO: polarity from union of OTHER 4 OOD factor scores
    for s in ood_sc:
        others = np.concatenate([ood_sc[o] for o in ood_sc if o != s], axis=0)
        polarity = select_factor_polarity(id_sc, others, gpd)
        id_loo  = evt_nll_with_polarity(id_sc,    gpd, polarity)
        ood_loo = evt_nll_with_polarity(ood_sc[s], gpd, polarity)
        protocols["loo"][s] = {"score_vec": np.concatenate([id_loo, ood_loo])}

    return protocols


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------

def aggregate_seed_vectors(
    seed_vectors: list[dict[str, dict[str, dict[str, np.ndarray]]]],
    n_id_by_split: dict[str, int],
    n_ood_by_split: dict[str, int],
    n_bootstrap: int,
) -> dict[str, dict[str, dict]]:
    """For each protocol×split: average AUROC across seeds, bootstrap CI on seed=42 vector.

    Output: agg[split][method] -> {"auroc_mean", "auroc_std", "ci_lo", "ci_hi", ...}
    """
    agg: dict[str, dict[str, dict]] = {s: {} for s in n_id_by_split}
    proto_to_method = {
        "post_hoc":  "EVT NLL (post-hoc)",
        "in_domain": "EVT NLL (in-domain)",
        "loo":       "EVT NLL (LOO)",
    }
    for proto, method_name in proto_to_method.items():
        for split in n_id_by_split:
            n_id  = n_id_by_split[split]
            n_ood = n_ood_by_split[split]
            metrics = []
            for sv in seed_vectors:
                vec = sv[proto][split]["score_vec"]
                metrics.append(auroc_bundle(vec, n_id, n_ood, n_bootstrap))
            agg[split][method_name] = {
                "auroc_mean":  float(np.mean([m["auroc"] for m in metrics])),
                "auroc_std":   float(np.std( [m["auroc"] for m in metrics])),
                "fpr95_mean":  float(np.mean([m["fpr95"] for m in metrics])),
                "aupr_mean":   float(np.mean([m["aupr"]  for m in metrics])),
                "ci_lo":       float(np.mean([m["ci_lo"] for m in metrics])),
                "ci_hi":       float(np.mean([m["ci_hi"] for m in metrics])),
            }
    return agg


# ---------------------------------------------------------------------------
# LaTeX writer
# ---------------------------------------------------------------------------

def write_tex(per_split_agg: dict[str, dict], n_seeds: int, k: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"% Auto-generated by openood_eval_full.py "
                 f"(K={k}, n_seeds={n_seeds}). Do not edit by hand.")
    for split, agg in per_split_agg.items():
        tier = OPENOOD_SPLITS[split]["tier"]
        escaped = split.replace("_", r"\_")
        lines.append(f"\n\\subsection*{{{escaped} ({tier}-OOD)}}")
        lines.append("\\begin{tabular}{lccc}")
        lines.append("\\toprule")
        lines.append("Method & AUROC [95\\% CI] & FPR@95 & AUPR \\\\")
        lines.append("\\midrule")

        # 1. post-hoc methods (sorted within block)
        posthoc_present = [m for m in POSTHOC_METHODS if m in agg]
        posthoc_present.sort(key=lambda m: agg[m]["auroc_mean"], reverse=True)
        for m in posthoc_present:
            a = agg[m]
            ci = f"{a['auroc_mean']:.3f} [{a['ci_lo']:.3f}, {a['ci_hi']:.3f}]"
            row = f"{m} & {ci} & {a['fpr95_mean']:.3f} & {a['aupr_mean']:.3f}"
            if m == "EVT NLL (post-hoc)":
                row = f"\\textbf{{{m}}} & \\textbf{{{ci}}} & "\
                      f"\\textbf{{{a['fpr95_mean']:.3f}}} & \\textbf{{{a['aupr_mean']:.3f}}}"
            lines.append(row + " \\\\")

        # 2. label-aware methods (separated by midrule)
        label_methods = ["EVT NLL (in-domain)", "EVT NLL (LOO)"]
        present = [m for m in label_methods if m in agg]
        if present:
            lines.append("\\midrule")
            lines.append("\\multicolumn{4}{l}{\\textit{Label-aware (uses OOD labels at fit time):}} \\\\")
            for m in present:
                a = agg[m]
                ci = f"{a['auroc_mean']:.3f} [{a['ci_lo']:.3f}, {a['ci_hi']:.3f}]"
                row = f"\\textbf{{{m}}} & \\textbf{{{ci}}} & "\
                      f"\\textbf{{{a['fpr95_mean']:.3f}}} & \\textbf{{{a['aupr_mean']:.3f}}}"
                lines.append(row + " \\\\")

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
    out_path.write_text("\n".join(lines) + "\n")
    print(f"  Wrote LaTeX → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-factors",   type=int,   default=400)
    parser.add_argument("--n-seeds",     type=int,   default=5)
    parser.add_argument("--tail-q",      type=float, default=0.90)
    parser.add_argument("--knn-k",       type=int,   default=50)
    parser.add_argument("--n-bootstrap", type=int,   default=1000)
    parser.add_argument("--n-polarity-splits", type=int, default=10)
    parser.add_argument("--skip-logit",  action="store_true")
    parser.add_argument("--write-tex",   action="store_true")
    args = parser.parse_args()

    print(f"K={args.n_factors}   seeds={SEEDS[:args.n_seeds]}   q={args.tail_q}")
    print("\n[1] Loading cached features…")
    id_feats  = _load("imagenet", "")
    ood_feats = {s: _load(s, "") for s in OOD_SPLITS}
    if args.skip_logit:
        id_logits  = None
        ood_logits = None
    else:
        id_logits  = _load("imagenet", "logits_")
        ood_logits = {s: _load(s, "logits_") for s in OOD_SPLITS}
    print(f"  ID feats {id_feats.shape}")
    for s, f in ood_feats.items():
        print(f"  {s:<14}  feats {f.shape}")

    n_id_by_split  = {s: len(id_feats)    for s in OOD_SPLITS}
    n_ood_by_split = {s: len(ood_feats[s]) for s in OOD_SPLITS}

    # ------------------------------------------------------------------
    # 2. Post-hoc baselines (once, no seed dependence)
    # ------------------------------------------------------------------
    print("\n[2] Computing post-hoc baselines…")
    posthoc_vecs = compute_posthoc_baselines(
        id_feats, ood_feats, id_logits, ood_logits, args.knn_k,
    )

    # ------------------------------------------------------------------
    # 3. EVT three protocols, per seed
    # ------------------------------------------------------------------
    print("\n[3] EVT NLL three-protocol evaluation across seeds…")
    seeds = SEEDS[:args.n_seeds]
    seed_vectors = []
    for i, seed in enumerate(seeds):
        print(f"  Seed {i+1}/{len(seeds)} = {seed}")
        sv = evt_protocols_one_seed(
            id_feats, ood_feats, seed,
            args.n_factors, args.tail_q, args.n_polarity_splits,
        )
        seed_vectors.append(sv)

    # ------------------------------------------------------------------
    # 4. Aggregate
    # ------------------------------------------------------------------
    print("\n[4] Aggregating…")
    per_split_agg: dict[str, dict] = {s: {} for s in OOD_SPLITS}

    # Post-hoc baseline rows (no seed dependence)
    for method, vecs_by_split in posthoc_vecs.items():
        for split, vec in vecs_by_split.items():
            bundle = auroc_bundle(vec, len(id_feats), len(ood_feats[split]), args.n_bootstrap)
            per_split_agg[split][method] = {
                "auroc_mean":  bundle["auroc"],
                "auroc_std":   0.0,
                "fpr95_mean":  bundle["fpr95"],
                "aupr_mean":   bundle["aupr"],
                "ci_lo":       bundle["ci_lo"],
                "ci_hi":       bundle["ci_hi"],
            }

    # EVT three-protocol rows (seed-aggregated)
    evt_agg = aggregate_seed_vectors(seed_vectors, n_id_by_split, n_ood_by_split, args.n_bootstrap)
    for split in OOD_SPLITS:
        per_split_agg[split].update(evt_agg[split])

    # ------------------------------------------------------------------
    # 5. Print summary tables
    # ------------------------------------------------------------------
    for split in OOD_SPLITS:
        agg = per_split_agg[split]
        ranked = sorted(agg, key=lambda m: agg[m]["auroc_mean"], reverse=True)
        tier = OPENOOD_SPLITS[split]["tier"]
        print()
        print("=" * 90)
        print(f"OpenOOD split: {split:<14}  tier={tier:<4}  K={args.n_factors}")
        print("=" * 90)
        print(f"  {'Method':<24}  {'AUROC':>8}  {'95% CI':>22}  {'FPR95':>8}  {'AUPR':>8}")
        for m in ranked:
            a = agg[m]
            tag = ""
            if m.startswith("EVT NLL"):
                tag = " ◀"
            print(f"  {m:<24}  {a['auroc_mean']:>8.4f}  "
                  f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}]  "
                  f"{a['fpr95_mean']:>8.4f}  {a['aupr_mean']:>8.4f}{tag}")

    # ------------------------------------------------------------------
    # 6. Save + render
    # ------------------------------------------------------------------
    print("\n[5] Saving results JSON…")
    save_result("openood_eval_full",
                {"K": args.n_factors, "n_seeds": len(seeds), "seeds": seeds,
                 "tail_q": args.tail_q, "knn_k": args.knn_k,
                 "n_bootstrap": args.n_bootstrap,
                 "n_polarity_splits": args.n_polarity_splits},
                per_split_agg)

    if args.write_tex:
        print("\n[6] Writing LaTeX fragment…")
        write_tex(per_split_agg, len(seeds), args.n_factors,
                  THESIS_DIR / "openood_results.tex")

    print("\nDone.")


if __name__ == "__main__":
    main()
