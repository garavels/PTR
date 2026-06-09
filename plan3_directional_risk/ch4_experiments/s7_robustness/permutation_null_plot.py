"""
permutation_null_plot.py — plot the permutation null distribution.

The reviewer suggested adding a plot of the permutation null distribution to
accompany the one-sided p-value. The full 1,000 permutation AUROCs are already
cached in the `extra.perm_aurocs` field of the permutation result, so this
script only reads that file and renders the histogram --- nothing is recomputed.

Output (in plan3_directional_risk/figures/):
    permutation_null.{pdf,png}

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s7_robustness/permutation_null_plot.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.results_registry import load_result  # noqa: E402
from plan3_directional_risk.src.thesis_style import (  # noqa: E402
    apply, style_ax, C_FATAL, C_SAFE, C_THRESH,
)
from plan3_directional_risk.src._paths import FIGURES_DIR  # noqa: E402

apply()

KEY = "EVT NLL (polarity-aware, Bayes)"


def main() -> None:
    res = load_result("permutation_invariance_bayes_pol")
    if res is None:
        raise SystemExit("No permutation_invariance_bayes_pol result found.")

    perm = np.asarray(res["extra"]["perm_aurocs"], dtype=float)
    m = res["metrics"][KEY]
    observed = float(m["observed"])
    p_value = float(m["p_value_one_sided"])
    null_mean = float(m["perm_mean"])

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.hist(perm, bins=40, color=C_SAFE, alpha=0.75, edgecolor="white", lw=0.4,
            label=f"permutation null ($n={perm.size}$)")
    ax.axvline(0.5, color=C_THRESH, ls=":", lw=1.4, label="chance ($0.5$)")
    ax.axvline(null_mean, color="0.35", ls="--", lw=1.3,
               label=f"null mean ($={null_mean:.2f}$)")
    ax.axvline(observed, color=C_FATAL, lw=2.2,
               label=f"observed ($={observed:.3f}$)")
    ax.set_xlabel("safe-vs-fatal AUROC under shuffled labels")
    ax.set_ylabel("permutations")
    ax.set_title(f"Permutation null distribution (CODA, $K=5$)\n"
                 f"one-sided $p={p_value:.3f}$")
    style_ax(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"permutation_null.{ext}", dpi=200)
    plt.close(fig)

    print(f"observed={observed:.4f}  null_mean={null_mean:.4f}  "
          f"null_std={perm.std():.4f}  p={p_value:.3f}  "
          f"(frac >= observed = {np.mean(perm >= observed):.4f})")
    print(f"wrote {FIGURES_DIR / 'permutation_null.pdf'}")


if __name__ == "__main__":
    main()
