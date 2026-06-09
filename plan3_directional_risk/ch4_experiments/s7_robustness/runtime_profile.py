"""
runtime_profile.py — Suggestion 8: report the computational cost.

The reviewer notes that fitting K Bayesian GPDs per backbone (K=200 on OpenOOD)
could be expensive and asks for wall-clock, hardware, and memory. This script
times the two cost-bearing stages of the scoring head on the cached CODA
ViT-B/16 features:

    1. Factor Analysis fit on the ID features (cost grows with K and D), and
    2. the per-factor two-sided Bayesian POT fit (cost grows with K and the
       number of MCMC draws; per-factor cost is backbone-independent because
       each fit operates on a 1-D factor-score vector).

Two configurations are profiled: the CODA setting (K=5, 1500 draws) and the
OpenOOD setting (K=200, 800 draws). Feature extraction with the frozen backbone
is a one-time cost and is excluded; all experiments score cached features.

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s7_robustness/runtime_profile.py
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import load_coda_features  # noqa: E402
from plan3_directional_risk.src.evt_bayes import (  # noqa: E402
    fit_per_factor_gpd_bayes_two_sided,
)
from plan3_directional_risk.src.results_registry import save_result  # noqa: E402

CONFIGS = [
    {"name": "coda", "K": 5, "n_samples": 1500, "n_burnin": 1000},
    {"name": "openood", "K": 200, "n_samples": 800, "n_burnin": 400},
]


def _hardware() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import subprocess

        info["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        mem = int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        )
        info["ram_gb"] = round(mem / 1024**3, 1)
    except Exception:
        pass
    return info


def profile(id_feats: np.ndarray, cfg: dict) -> dict:
    K, ns, nb = cfg["K"], cfg["n_samples"], cfg["n_burnin"]

    t0 = time.perf_counter()
    fa = FactorAnalysis(n_components=K, random_state=42, max_iter=500)
    id_sc = fa.fit_transform(id_feats)
    t_fa = time.perf_counter() - t0

    t0 = time.perf_counter()
    fit_per_factor_gpd_bayes_two_sided(
        id_sc, q=0.90, n_samples=ns, n_burnin=nb, seed=42
    )
    t_bayes = time.perf_counter() - t0

    return {
        "K": K,
        "n_samples": ns,
        "n_burnin": nb,
        "fa_fit_s": round(t_fa, 3),
        "bayes_fit_total_s": round(t_bayes, 3),
        "bayes_fit_per_factor_ms": round(1000 * t_bayes / K, 1),
        "pipeline_total_s": round(t_fa + t_bayes, 3),
    }


def main() -> None:
    id_feats, _, _ = load_coda_features()
    hw = _hardware()
    print("hardware:", hw)
    print(f"ID features: {id_feats.shape}")

    metrics = {}
    for cfg in CONFIGS:
        m = profile(id_feats, cfg)
        metrics[cfg["name"]] = m
        print(
            f"{cfg['name']:8s} K={m['K']:>3d}  FA {m['fa_fit_s']:.2f}s  "
            f"Bayes {m['bayes_fit_total_s']:.2f}s "
            f"({m['bayes_fit_per_factor_ms']:.1f} ms/factor)  "
            f"total {m['pipeline_total_s']:.2f}s"
        )

    save_result(
        "runtime_profile",
        {"hardware": hw, "id_feature_shape": list(id_feats.shape)},
        metrics,
    )


if __name__ == "__main__":
    main()
