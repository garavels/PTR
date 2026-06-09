"""
gpd_mcmc_diagnostics.py — Comments 5 & 6: tail-fit and MCMC diagnostics.

Addresses two reviewer requests on the CODA ViT-B/16, K=5, q=0.90 setup:

  (5) Tail-model diagnostics. For each factor, a mean-residual-life (MRL)
      plot and a parameter-stability plot over thresholds q in [0.80, 0.96],
      plus a per-factor goodness-of-fit table (n_exc, xi, sigma, KS p-value).
      Honest reading: at ~55 exceedances these are noisy; we look for rough
      linearity (MRL) and rough flatness (stability), not a clean fit.

  (6) Bayesian computation. Per factor, run 4 dispersed Metropolis chains and
      report acceptance rate, split-R-hat and bulk-ESS for (xi, sigma), plus
      trace plots for representative factors. Factors are fit by independent
      chains (seed offset per factor), so their posterior draws are
      independent by construction.

R-hat and ESS are hand-rolled (split-R-hat and Geyer initial-monotone-sequence
ESS, Vehtari et al. 2021) and self-validated on an AR(1) process at import-free
runtime, since arviz is not in the environment.

Outputs (in plan3_directional_risk/figures/):
    gpd_threshold_diagnostics.{pdf,png}   — MRL + xi-stability, 5 factors
    mcmc_trace.{pdf,png}                   — xi/sigma traces, 2 factors

Usage:
    .venv/bin/python plan3_directional_risk/ch4_experiments/s6_calibration/gpd_mcmc_diagnostics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.decomposition import FactorAnalysis

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from plan3_directional_risk.src.eval_utils import load_coda_features  # noqa: E402
from plan3_directional_risk.src.evt_bayes import (  # noqa: E402
    MCMCConfig,
    _adaptive_metropolis,
    _log_posterior,
    _mle_init,
)
from plan3_directional_risk.src.results_registry import save_result  # noqa: E402
from plan3_directional_risk.src.thesis_style import (  # noqa: E402
    apply, style_ax, C_FATAL, C_SAFE, C_ID, C_THRESH,
)
from plan3_directional_risk.src._paths import FIGURES_DIR  # noqa: E402

SEED = 42
K = 5
Q = 0.90
N_CHAINS = 4
N_SAMPLES = 2000
N_BURNIN = 1000
STABILITY_QS = np.round(np.linspace(0.80, 0.96, 9), 3)


# =============================================================================
# Tail diagnostics (comment 5)
# =============================================================================

def mean_residual_life(x: np.ndarray, n_grid: int = 40, min_exc: int = 12):
    """Mean excess e(u)=E[X-u | X>u] over a threshold grid, with ±1.96 SE."""
    lo, hi = np.quantile(x, 0.50), np.quantile(x, 0.96)
    us = np.linspace(lo, hi, n_grid)
    u_out, e_out, se_out = [], [], []
    for u in us:
        exc = x[x > u] - u
        if len(exc) < min_exc:
            break
        u_out.append(u)
        e_out.append(exc.mean())
        se_out.append(1.96 * exc.std(ddof=1) / np.sqrt(len(exc)))
    return np.array(u_out), np.array(e_out), np.array(se_out)


def param_stability(x: np.ndarray, qs: np.ndarray, n_boot: int = 200, seed: int = 0):
    """Fit GPD at each threshold quantile; return xi and modified scale with bootstrap SE."""
    rng = np.random.default_rng(seed)
    xis, mscales, xi_se = [], [], []
    for q in qs:
        u = np.quantile(x, q)
        exc = x[x > u] - u
        xi, _, scale = stats.genpareto.fit(exc, floc=0)
        xis.append(xi)
        mscales.append(scale - xi * u)            # threshold-invariant modified scale
        boots = []
        for _ in range(n_boot):
            rs = exc[rng.integers(0, len(exc), len(exc))]
            try:
                xb, _, _ = stats.genpareto.fit(rs, floc=0)
                boots.append(xb)
            except Exception:
                pass
        xi_se.append(np.std(boots) if boots else np.nan)
    return np.array(xis), np.array(mscales), np.array(xi_se)


def ks_gof(x: np.ndarray, q: float) -> dict:
    """KS goodness-of-fit of upper-tail excesses against the fitted GPD."""
    u = np.quantile(x, q)
    exc = x[x > u] - u
    xi, _, scale = stats.genpareto.fit(exc, floc=0)
    ks_stat, ks_p = stats.kstest(exc, lambda z: stats.genpareto.cdf(z, xi, scale=scale))
    return {
        "n_exc": int(len(exc)), "xi": float(xi), "scale": float(scale),
        "ks_stat": float(ks_stat), "ks_p": float(ks_p),
    }


# =============================================================================
# MCMC diagnostics (comment 6)
# =============================================================================

def _autocov(x: np.ndarray) -> np.ndarray:
    """Biased autocovariance (divide by N) via FFT, lags 0..N-1."""
    n = len(x)
    x = x - x.mean()
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, n=m)
    ac = np.fft.irfft(f * np.conj(f), n=m)[:n]
    return ac / n


def split_rhat(chains: np.ndarray) -> float:
    """Split-R-hat (Gelman et al.): each chain halved, then between/within."""
    m, n = chains.shape
    if n < 4:
        return float("nan")
    half = n // 2
    s = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    mm, nn = s.shape
    means, varz = s.mean(axis=1), s.var(axis=1, ddof=1)
    W = varz.mean()
    B = nn * means.var(ddof=1)
    var_plus = (nn - 1) / nn * W + B / nn
    return float(np.sqrt(var_plus / W)) if W > 0 else float("nan")


def ess(chains: np.ndarray) -> float:
    """Bulk effective sample size, Geyer initial monotone sequence (Vehtari 2021)."""
    m, n = chains.shape
    if n < 8:
        return float(m * n)
    acovs = np.array([_autocov(c) for c in chains])
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean()
    B = n * means.var(ddof=1) if m > 1 else 0.0
    var_plus = (n - 1) / n * W + B / n
    if var_plus <= 0:
        return float(m * n)
    mean_acov = acovs.mean(axis=0)
    rho = 1.0 - (W - mean_acov) / var_plus
    rho[0] = 1.0

    tau, prev, t = 1.0, np.inf, 1
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p <= 0:
            break
        p = min(p, prev)          # enforce monotone decreasing
        tau += 2.0 * p
        prev, t = p, t + 2
    return float(min(m * n / tau, m * n)) if tau > 0 else float(m * n)


def _validate_diagnostics() -> None:
    """Self-check R-hat and ESS on a known AR(1): tau=(1+phi)/(1-phi)."""
    rng = np.random.default_rng(0)
    phi, n, m = 0.8, 4000, 4
    chains = np.empty((m, n))
    for c in range(m):
        x = 0.0
        for i in range(n):
            x = phi * x + rng.standard_normal()
            chains[c, i] = x
    expected = m * n * (1 - phi) / (1 + phi)          # ~1778
    got = ess(chains)
    assert 0.6 * expected < got < 1.5 * expected, f"ESS self-check failed: {got:.0f} vs {expected:.0f}"
    assert split_rhat(chains) < 1.05, "R-hat self-check failed on stationary AR(1)"


def _dispersed_inits(excesses: np.ndarray, n_chains: int) -> list[np.ndarray]:
    """Overdispersed but valid (finite-posterior) starting points around the MLE."""
    g0, s0 = _mle_init(excesses)
    raw = [
        (g0, s0),
        (g0 + 0.15, s0 * 1.4),
        (g0 - 0.15, s0 * 1.4),
        (g0 + 0.05, s0 * 0.8),
    ][:n_chains]
    inits = []
    for g, s in raw:
        g = float(np.clip(g, -0.45, 4.5))
        # bump sigma until the posterior is finite (xi<0 has bounded support)
        for _ in range(20):
            if np.isfinite(_log_posterior(np.array([g, s]), excesses)):
                break
            s *= 1.3
        inits.append(np.array([g, max(s, 1e-3)]))
    return inits


def run_chains(excesses: np.ndarray, factor: int):
    """Run N_CHAINS Metropolis chains; return xi/sigma chain arrays + mean accept."""
    xi_chains, sigma_chains, accepts = [], [], []
    for c, init in enumerate(_dispersed_inits(excesses, N_CHAINS)):
        cfg = MCMCConfig(n_samples=N_SAMPLES, n_burnin=N_BURNIN, seed=SEED + 100 * factor + c)
        samples, acc = _adaptive_metropolis(
            lambda th: _log_posterior(th, excesses), init, cfg
        )
        xi_chains.append(samples[:, 0])
        sigma_chains.append(samples[:, 1])
        accepts.append(acc)
    return np.array(xi_chains), np.array(sigma_chains), float(np.mean(accepts))


# =============================================================================
# Figures
# =============================================================================

def figure_tail_diagnostics(id_sc: np.ndarray, top_danger: int) -> None:
    fig, axes = plt.subplots(2, K, figsize=(14, 5.4), constrained_layout=True)
    for k in range(K):
        x = id_sc[:, k]
        accent = C_FATAL if k == top_danger else C_SAFE

        u, e, se = mean_residual_life(x)
        ax = axes[0, k]
        ax.plot(u, e, color=accent, lw=1.6)
        ax.fill_between(u, e - se, e + se, color=accent, alpha=0.18, linewidth=0)
        ax.axvline(np.quantile(x, Q), color=C_THRESH, ls=":", lw=1.0)
        ax.set_title(f"Factor {k}" + ("  (top danger)" if k == top_danger else ""), fontsize=9)
        if k == 0:
            ax.set_ylabel("mean excess $e(u)$", fontsize=9)
        style_ax(ax)

        xis, _, xi_se = param_stability(x, STABILITY_QS, seed=SEED + k)
        ax = axes[1, k]
        ax.plot(STABILITY_QS, xis, color=accent, marker="o", ms=3, lw=1.4)
        ax.fill_between(STABILITY_QS, xis - 1.96 * xi_se, xis + 1.96 * xi_se,
                        color=accent, alpha=0.18, linewidth=0)
        ax.axvline(Q, color=C_THRESH, ls=":", lw=1.0)
        ax.axhline(0.0, color=C_ID, ls="-", lw=0.6, alpha=0.6)
        ax.set_xlabel("threshold quantile $q$", fontsize=9)
        if k == 0:
            ax.set_ylabel(r"shape $\hat\xi(q)$", fontsize=9)
        style_ax(ax)

    fig.suptitle("GPD threshold diagnostics — CODA ViT-B/16, $K=5$ "
                 "(top: mean-residual-life; bottom: shape stability)", fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"gpd_threshold_diagnostics.{ext}",
                    dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {FIGURES_DIR}/gpd_threshold_diagnostics.{{pdf,png}}")


def figure_traces(traces: dict, factors: list[int]) -> None:
    fig, axes = plt.subplots(len(factors), 2, figsize=(11, 2.5 * len(factors)),
                             constrained_layout=True)
    palette = [C_FATAL, C_SAFE, C_ID, "#7E6BA8"]
    for r, k in enumerate(factors):
        xi_ch, sig_ch = traces[k]["xi"], traces[k]["sigma"]
        for c in range(xi_ch.shape[0]):
            axes[r, 0].plot(xi_ch[c], color=palette[c % len(palette)], lw=0.5, alpha=0.8)
            axes[r, 1].plot(sig_ch[c], color=palette[c % len(palette)], lw=0.5, alpha=0.8)
        axes[r, 0].set_ylabel(f"Factor {k}", fontsize=9)
        if r == 0:
            axes[r, 0].set_title(r"shape $\xi$", fontsize=9)
            axes[r, 1].set_title(r"scale $\sigma$", fontsize=9)
        for ax in (axes[r, 0], axes[r, 1]):
            style_ax(ax)
    axes[-1, 0].set_xlabel("post-burn-in iteration", fontsize=9)
    axes[-1, 1].set_xlabel("post-burn-in iteration", fontsize=9)
    fig.suptitle(f"MCMC traces ({N_CHAINS} chains) — CODA ViT-B/16", fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"mcmc_trace.{ext}",
                    dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {FIGURES_DIR}/mcmc_trace.{{pdf,png}}")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print("[0] Validating R-hat / ESS estimators on AR(1)…")
    _validate_diagnostics()
    print("    OK.")

    apply()
    print("[1] Loading CODA features, fitting FA(K=5, seed=42)…")
    id_feats, _, _ = load_coda_features()
    fa = FactorAnalysis(n_components=K, random_state=SEED, max_iter=500)
    id_sc = fa.fit_transform(id_feats)

    print("[2] Tail GoF per factor (q=0.90):")
    gof = [ks_gof(id_sc[:, k], Q) for k in range(K)]
    for k, g in enumerate(gof):
        print(f"    F{k}: n_exc={g['n_exc']:>3}  xi={g['xi']:+.3f}  "
              f"sigma={g['scale']:.3f}  KS p={g['ks_p']:.3f}")

    print("[3] MCMC: 4 dispersed chains per factor…")
    mcmc, traces = [], {}
    for k in range(K):
        x = id_sc[:, k]
        exc = x[x > np.quantile(x, Q)] - np.quantile(x, Q)
        xi_ch, sig_ch, acc = run_chains(exc, k)
        traces[k] = {"xi": xi_ch, "sigma": sig_ch}
        row = {
            "factor": k, "accept": acc,
            "rhat_xi": split_rhat(xi_ch), "rhat_sigma": split_rhat(sig_ch),
            "ess_xi": ess(xi_ch), "ess_sigma": ess(sig_ch),
        }
        mcmc.append(row)
        print(f"    F{k}: accept={acc:.2f}  Rhat(xi)={row['rhat_xi']:.3f}  "
              f"Rhat(sig)={row['rhat_sigma']:.3f}  "
              f"ESS(xi)={row['ess_xi']:.0f}  ESS(sig)={row['ess_sigma']:.0f}")

    top_danger = 1  # Factor 1 is the top one-sided danger factor (Chapter 5)
    print("[4] Figures…")
    figure_tail_diagnostics(id_sc, top_danger)
    figure_traces(traces, factors=[top_danger, 0])

    save_result("gpd_mcmc_diagnostics", {
        "backbone": "vit_b_16", "K": K, "q": Q, "seed": SEED,
        "n_chains": N_CHAINS, "n_samples": N_SAMPLES, "n_burnin": N_BURNIN,
    }, {"gof": gof, "mcmc": mcmc})
    print("\nDone.")


if __name__ == "__main__":
    main()
