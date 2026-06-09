"""
openood_significance.py — Suggestion 7: are the OpenOOD gains significant?

The headline OpenOOD table reports that ReAct + Bayes beats ReAct + Energy by
+0.013 (ResNet-50) and +0.020 (ConvNeXt-B) mean AUROC, and trails by -0.039 on
ViT-B/16. The reviewer asks whether these small differences are statistically
meaningful.

These are differences of the mean AUROC over the five OpenOOD test splits, so
the natural paired unit is the split. For each backbone this script forms the
five per-split differences (Bayes averaged over the three FA seeds, minus the
deterministic Energy baseline), then reports:

    - the mean difference (= the headline Delta),
    - a 95% t confidence interval on that mean across the five splits,
    - a paired t-test and a Wilcoxon signed-rank test.

With only five splits the test is underpowered; the point of the analysis is
to show that the per-split differences swing by +/- 0.05-0.10, so the small
mean gains sit well inside split-to-split noise (near parity), rather than to
claim a significant effect.

Reads the cached `phase0_openood_multiseed` result; no scoring is recomputed.

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s7_robustness/openood_significance.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.results_registry import (  # noqa: E402
    load_result,
    save_result,
)

SPLITS = ["ssb_hard", "ninco", "inaturalist", "textures", "openimage_o"]
BACKBONES = {"vit": "ViT-B/16", "r50": "ResNet-50", "convnext": "ConvNeXt-B"}


def _per_split_diff(backbone_res: dict) -> tuple[np.ndarray, np.ndarray]:
    """(energy, bayes) per-split AUROC arrays, Bayes averaged over FA seeds."""
    energy = np.array(
        [backbone_res["react_energy"]["per_split"][s] for s in SPLITS]
    )
    seeds = backbone_res["react_bayes_pol"]["per_seed"]
    bayes = np.array(
        [np.mean([s["aurocs"][split] for s in seeds]) for split in SPLITS]
    )
    return energy, bayes


def analyse(results: dict) -> dict:
    out = {}
    for tag, name in BACKBONES.items():
        energy, bayes = _per_split_diff(results[tag])
        diff = bayes - energy
        mean_diff = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        ci = stats.t.interval(0.95, len(diff) - 1, loc=mean_diff, scale=se)
        _, p_t = stats.ttest_rel(bayes, energy)
        _, p_w = stats.wilcoxon(bayes, energy)
        out[tag] = {
            "backbone": name,
            "energy_mean": float(energy.mean()),
            "bayes_mean": float(bayes.mean()),
            "delta": mean_diff,
            "per_split_delta": {s: float(d) for s, d in zip(SPLITS, diff)},
            "ci95": [float(ci[0]), float(ci[1])],
            "paired_t_p": float(p_t),
            "wilcoxon_p": float(p_w),
            "significant_at_0.05": bool(p_t < 0.05),
        }
    return out


def main() -> None:
    src = load_result("phase0_openood_multiseed")
    if src is None:
        raise SystemExit("No phase0_openood_multiseed result found in results/.")

    results = src["results"] if "results" in src else src["metrics"]
    metrics = analyse(results)

    for tag in BACKBONES:
        m = metrics[tag]
        print(
            f"{m['backbone']:12s} delta={m['delta']:+.4f} "
            f"95% CI [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]  "
            f"paired-t p={m['paired_t_p']:.3f}  Wilcoxon p={m['wilcoxon_p']:.3f}"
        )

    save_result(
        "openood_significance",
        {
            "source": f"phase0_openood_multiseed_{src['timestamp']}",
            "splits": SPLITS,
            "test": "paired over 5 OOD splits; Bayes averaged over 3 FA seeds",
        },
        metrics,
    )


if __name__ == "__main__":
    main()
