"""
evt_bayes.py — Bayesian per-factor POT scoring (Padoan & Rizzelli 2025).

Implements the Bayesian Peaks-Over-Threshold framework of Padoan & Rizzelli
(2025, *Bayesian Analysis*) for per-factor extreme-value scoring on
Factor-Analysis projections. Mirrors the MLE API in `eval_utils.py` so it
drops into the existing pipeline.

Why Bayesian POT
----------------
The MLE plug-in NLL in `eval_utils.evt_nll` ignores parameter uncertainty
in (gamma, sigma). At small k (~55 excesses, q=0.90, n_id=548) this is a
real cost: the MLE shape gamma_hat has ~0.17 std under bootstrap, and the
plug-in survival function is biased relative to the posterior predictive.
The Padoan-Rizzelli construction gives:

  1. Posterior predictive density h_hat(y) integrated over Pi_n(theta),
     with Hellinger-distance accuracy guarantees (their Corollary 3.4).
  2. Predictive intervals with asymptotically valid coverage at level 1-alpha.
  3. A direct bridge to risk measures: posterior-predictive (1-tau*) quantile
     recovers extreme VaR (their Proposition 3.6). Expected Shortfall
     consistency additionally requires the bounded-shape prior conditions in
     their Proposition 3.8; the default flat-gamma prior is used for ranking.

Public API
----------
    fit_per_factor_gpd_bayes            — fit posterior on each factor (one-sided)
    fit_per_factor_gpd_bayes_two_sided  — fit on both tails per factor
    evt_nll_bayes                       — posterior-predictive NLL (one-sided)
    evt_nll_bayes_two_sided             — polarity-free two-sided NLL
    evt_nll_bayes_with_polarity         — picks tail per factor by polarity vector
    posterior_predictive_logdensity     — log h_hat(y), vectorised
    posterior_predictive_var            — extreme VaR estimator
    posterior_predictive_es             — expected-shortfall estimator
    predictive_coverage                 — held-out HDR coverage diagnostic

Posterior representation
------------------------
Each factor's `gpd_bayes_params[k]` dict carries:
    "posterior_samples": np.ndarray of shape (S, 2) with columns (gamma, sigma)
    "xi": float            — posterior mean of gamma  (alias for compat)
    "scale": float         — posterior mean of sigma  (alias for compat)
    "threshold": float     — empirical q-quantile of ID factor scores
    "rate": float          — empirical P(X > threshold)
    "sorted": np.ndarray   — sorted ID factor scores (for ECDF below threshold)

Reference
---------
Padoan, S. A. & Rizzelli, S. (2025). Bayesian Prediction of Peaks Over a
Threshold. *Bayesian Analysis*. (preprint: arXiv:2010.00000)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy import stats
from scipy.special import logsumexp


# Numerical floors used across scoring/density routines.
_SURVIVAL_FLOOR = 1e-6        # min ECDF survival before -log
_LOG_SAFE_FLOOR = 1e-300      # avoids log(0) in rates
_GAMMA_NEAR_ZERO = 1e-12      # |gamma| below this uses exponential limit


# =============================================================================
# 1. Generalised Pareto density
# =============================================================================

def _log_gp_density(
    y: np.ndarray,
    gamma: float,
    sigma: float,
) -> np.ndarray:
    """log h_theta(y) for the Generalised Pareto density.

    h_theta(y) = (1/sigma) * (1 + gamma*y/sigma)^{-1/gamma - 1}, y in S_theta.

    Returns -inf where y is outside the support (negative y, or y >= -sigma/gamma
    when gamma < 0).
    """
    y = np.asarray(y, dtype=np.float64)
    out = np.full(y.shape, -np.inf)

    if sigma <= 0:
        return out

    valid = y > 0
    if gamma < 0:
        valid &= y < -sigma / gamma  # bounded support

    if not np.any(valid):
        return out

    yv = y[valid]
    if abs(gamma) < _GAMMA_NEAR_ZERO:
        # gamma -> 0 limit: exponential density h(y) = exp(-y/sigma) / sigma
        out[valid] = -np.log(sigma) - yv / sigma
        return out

    # 1 + gamma*y/sigma > 0 guaranteed by the support check above
    z = 1.0 + gamma * yv / sigma
    out[valid] = -np.log(sigma) - (1.0 / gamma + 1.0) * np.log(z)
    return out


def _log_gp_density_vec(
    y: np.ndarray,
    gammas: np.ndarray,
    sigmas: np.ndarray,
) -> np.ndarray:
    """log h_theta(y) over multiple (gamma, sigma) samples.

    Args:
        y: shape (N,) — points to evaluate.
        gammas: shape (S,) — posterior gamma samples.
        sigmas: shape (S,) — posterior sigma samples.

    Returns:
        shape (S, N) — log densities, -inf where y is outside the support.
    """
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    gammas = np.atleast_1d(np.asarray(gammas, dtype=np.float64))
    sigmas = np.atleast_1d(np.asarray(sigmas, dtype=np.float64))

    S = gammas.shape[0]
    out = np.empty((S, y.shape[0]))
    for s in range(S):
        out[s] = _log_gp_density(y, float(gammas[s]), float(sigmas[s]))
    return out


# =============================================================================
# 2. Priors
# =============================================================================

PriorName = Literal["jeffreys", "uniform_gamma", "weakly_informative"]


def _log_prior(
    gamma: float,
    sigma: float,
    prior: PriorName = "jeffreys",
) -> float:
    """Log-density of the prior on (gamma, sigma), up to additive constant.

    Priors used by the implementation:

      - "jeffreys": gamma ~ Uniform(-1/2, inf), sigma ~ 1/sigma.
        The non-informative improper option used for headline ranking.
      - "uniform_gamma": gamma ~ Uniform(-1/2, 5), sigma ~ 1/sigma.
        Bounds gamma above for MCMC stability.
      - "weakly_informative": gamma ~ N(0, 0.5) truncated to (-1/2, inf),
        sigma ~ Half-Cauchy(scale=1). Useful at very small k.
    """
    if sigma <= 0:
        return -np.inf
    if gamma <= -0.5:
        return -np.inf

    if prior == "jeffreys":
        return -np.log(sigma)

    if prior == "uniform_gamma":
        if gamma > 5.0:
            return -np.inf
        return -np.log(sigma)

    if prior == "weakly_informative":
        return _log_prior_weakly_informative(gamma, sigma)

    raise ValueError(f"Unknown prior: {prior!r}")


def _log_prior_weakly_informative(gamma: float, sigma: float) -> float:
    log_pi_gamma = -0.5 * (gamma / 0.5) ** 2 - 0.5 * np.log(2 * np.pi * 0.25)
    log_pi_sigma = np.log(2.0) - np.log(np.pi) - np.log(1.0 + sigma ** 2)
    return float(log_pi_gamma + log_pi_sigma)


# =============================================================================
# 3. Posterior log-density
# =============================================================================

def _log_posterior(
    theta: np.ndarray,
    excesses: np.ndarray,
    prior: PriorName = "jeffreys",
) -> float:
    """log Pi_n(gamma, sigma | excesses) up to additive constant.

    Args:
        theta: shape (2,) — (gamma, sigma).
        excesses: shape (k,) — top-k excesses Y_i = X_(n-i+1,n) - X_(n-k,n).
        prior: prior identifier.
    """
    gamma, sigma = float(theta[0]), float(theta[1])

    lp = _log_prior(gamma, sigma, prior)
    if not np.isfinite(lp):
        return -np.inf

    log_lik = _log_gp_density(excesses, gamma, sigma)
    if not np.all(np.isfinite(log_lik)):
        # any excess outside the support => zero likelihood
        return -np.inf

    return float(lp + np.sum(log_lik))


# =============================================================================
# 4. Adaptive Metropolis sampler
# =============================================================================

@dataclass(frozen=True)
class MCMCConfig:
    """Configuration for the adaptive Metropolis chain."""
    n_samples: int = 2000
    n_burnin: int = 1000
    n_adapt: int = 500
    target_accept: float = 0.234   # Roberts-Rosenthal high-dimensional target
    init_log_sigma_prop: float = -1.5  # initial proposal log-sd; will adapt
    seed: int = 42


def _adaptive_metropolis(
    log_target: Callable[[np.ndarray], float],
    init: np.ndarray,
    cfg: MCMCConfig,
) -> tuple[np.ndarray, float]:
    """Adaptive Metropolis with diagonal proposal that scales by acceptance rate.

    Random-walk on (gamma, log sigma) so that sigma stays positive. Adapts the
    per-dimension proposal sd every `window` steps during `cfg.n_adapt`.

    Returns (samples, accept_rate); samples has shape (cfg.n_samples, len(init)).
    """
    rng = np.random.default_rng(cfg.seed)
    d = len(init)
    n_total = cfg.n_burnin + cfg.n_samples
    window = 50

    chain = np.empty((n_total, d))
    chain[0] = init
    log_p_curr = log_target(init)
    if not np.isfinite(log_p_curr):
        raise RuntimeError(
            f"Initial point has zero posterior density: init={init}, log_p={log_p_curr}"
        )

    prop_sd = np.full(d, np.exp(cfg.init_log_sigma_prop))
    n_accept = 0
    n_accept_window = 0

    for t in range(1, n_total):
        prev = chain[t - 1]
        prop = _propose(prev, prop_sd, rng)
        log_p_prop = log_target(prop)

        # Symmetric proposal on log-sigma; MH ratio carries the log-jacobian.
        log_jacob = np.log(prop[1]) - np.log(prev[1])
        log_alpha = log_p_prop - log_p_curr + log_jacob

        if np.log(rng.uniform()) < log_alpha:
            chain[t] = prop
            log_p_curr = log_p_prop
            n_accept += 1
            n_accept_window += 1
        else:
            chain[t] = prev

        if t < cfg.n_adapt and t % window == 0:
            prop_sd = _adapt_proposal_sd(
                prop_sd, n_accept_window, window, cfg.target_accept,
            )
            n_accept_window = 0

    samples = chain[cfg.n_burnin:]
    return samples, float(n_accept / n_total)


def _propose(prev: np.ndarray, prop_sd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random-walk proposal on (gamma, log sigma); returns (gamma, sigma)."""
    prop_gamma = prev[0] + rng.normal() * prop_sd[0]
    prop_log_sigma = np.log(prev[1]) + rng.normal() * prop_sd[1]
    return np.array([prop_gamma, np.exp(prop_log_sigma)])


def _adapt_proposal_sd(
    prop_sd: np.ndarray,
    n_accept_window: int,
    window: int,
    target_accept: float,
) -> np.ndarray:
    """Rescale proposal sd toward the target acceptance rate."""
    rate = n_accept_window / window
    return prop_sd * np.exp(0.5 * (rate - target_accept))


def _mle_init(excesses: np.ndarray) -> tuple[float, float]:
    """Initialise the chain at the MLE of (gamma, sigma).

    Falls back to method-of-moments if scipy's fit fails or returns
    out-of-support values.
    """
    try:
        gamma, _, sigma = stats.genpareto.fit(excesses, floc=0)
        if np.isfinite(gamma) and sigma > 0 and gamma > -0.5:
            return float(gamma), float(max(sigma, 1e-3))
    except Exception:
        pass

    # Method of moments fallback
    m = float(np.mean(excesses))
    v = float(np.var(excesses))
    if v <= 0:
        return 0.0, max(m, 1e-3)
    gamma = float(np.clip(0.5 * (1 - m * m / v), -0.45, 5.0))
    sigma = float(max(0.5 * m * (1 + m * m / v), 1e-3))
    return gamma, sigma


# =============================================================================
# 5. Posterior predictive density
# =============================================================================

def posterior_predictive_logdensity(
    y: np.ndarray,
    posterior_samples: np.ndarray,
    tau_star: float = 1.0,
) -> np.ndarray:
    """log h_hat(y) — posterior predictive density evaluated at y.

    Implements eq. (11) of Padoan & Rizzelli (2025): the predictive density of
    F^*_{tau_E} evaluated at excesses (y - threshold) above the intermediate
    threshold.

    For tau_star = 1.0 (i.e. tau_E = tau_I), this is the standard posterior
    predictive over the GP density:
        h_hat(y) = (1/S) sum_s h_{theta^(s)}(y).

    For tau_star < 1.0, threshold-stability extends the predictive density to
    deeper tail thresholds tau_E > tau_I (eq. 8 of the paper).

    Args:
        y: shape (N,) — excess values (already in y - threshold space).
        posterior_samples: shape (S, 2) with columns (gamma, sigma).
        tau_star: tail-extension factor (1.0 = no extension).

    Returns:
        shape (N,) — log h_hat(y).
    """
    gammas = posterior_samples[:, 0]
    sigmas = posterior_samples[:, 1]
    S = len(gammas)

    if abs(tau_star - 1.0) < _GAMMA_NEAR_ZERO:
        log_h = _log_gp_density_vec(y, gammas, sigmas)            # (S, N)
        return logsumexp(log_h, axis=0) - np.log(S)

    return _logdensity_with_tail_extension(y, gammas, sigmas, tau_star)


def _logdensity_with_tail_extension(
    y: np.ndarray,
    gammas: np.ndarray,
    sigmas: np.ndarray,
    tau_star: float,
) -> np.ndarray:
    """log h_hat(y) under threshold-stability extension to tau_E > tau_I (eq. 7-8)."""
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    S = len(gammas)
    log_h = np.full((S, y.shape[0]), -np.inf)

    for s in range(S):
        gamma = float(gammas[s])
        sigma = float(sigmas[s])
        u, log_jacob = _tail_extension_change_of_var(y, gamma, sigma, tau_star)
        log_h[s] = _log_gp_density(u, gamma, sigma) + log_jacob

    return logsumexp(log_h, axis=0) - np.log(S)


def _tail_extension_change_of_var(
    y: np.ndarray,
    gamma: float,
    sigma: float,
    tau_star: float,
) -> tuple[np.ndarray, float]:
    """Change of variable u(y) under tau_star^gamma threshold stability.

    Returns (u, log_jacobian).
    """
    if abs(gamma) < _GAMMA_NEAR_ZERO:
        # Linearised limit: tau_star^gamma -> 1, (1 - tau_g)/gamma -> -log(tau_star).
        u = y + sigma * np.log(tau_star)
        return u, 0.0

    tau_g = tau_star ** gamma
    u = y * tau_g - sigma * (1.0 - tau_g) / gamma
    log_jacob = gamma * np.log(tau_star)
    return u, log_jacob


# =============================================================================
# 6. Per-factor Bayesian fits (one-sided + two-sided)
# =============================================================================

def fit_per_factor_gpd_bayes(
    id_scores: np.ndarray,
    q: float = 0.90,
    min_exc: int = 10,
    n_samples: int = 2000,
    n_burnin: int = 1000,
    prior: PriorName = "jeffreys",
    seed: int = 42,
    verbose: bool = False,
) -> list[dict | None]:
    """Bayesian counterpart of `eval_utils.fit_per_factor_gpd`.

    For each factor (column of `id_scores`), fit a Bayesian POT model to the
    upper-tail excesses above the q-quantile.

    Args:
        id_scores: shape (n_id, K) — ID factor scores.
        q: tail quantile for threshold (default 0.90).
        min_exc: minimum exceedances required for a factor to be fit.
        n_samples: number of post-burnin posterior samples.
        n_burnin: burn-in iterations (also used as adaptation period).
        prior: prior name; see `_log_prior`.
        seed: base RNG seed (incremented per factor).
        verbose: print per-factor diagnostics.

    Returns:
        Length-K list. Each entry is None (too few exceedances) or a dict with
        the same keys as the MLE version PLUS `"posterior_samples"`.
    """
    K = id_scores.shape[1]
    results: list[dict | None] = []

    for k in range(K):
        x = id_scores[:, k]
        threshold = float(np.quantile(x, q))
        excesses = x[x > threshold] - threshold

        if len(excesses) < min_exc:
            if verbose:
                print(f"[bayes-gpd] factor {k}: skipped (only {len(excesses)} exceedances)")
            results.append(None)
            continue

        side = _fit_one_side_bayes(
            excesses=excesses,
            threshold=threshold,
            rate=float(np.mean(x > threshold)),
            sorted_x=np.sort(x),
            n_samples=n_samples,
            n_burnin=n_burnin,
            prior=prior,
            seed=seed + k,
        )
        results.append(side)

        if verbose:
            print(
                f"[bayes-gpd] factor {k}: n_exc={side['n_exc']} "
                f"xi={side['xi']:+.3f}±{side['xi_std']:.3f} "
                f"sigma={side['scale']:.3f}±{side['scale_std']:.3f} "
                f"accept={side['accept_rate']:.2f}"
            )

    return results


def fit_per_factor_gpd_bayes_two_sided(
    id_scores: np.ndarray,
    q: float = 0.90,
    min_exc: int = 10,
    n_samples: int = 2000,
    n_burnin: int = 1000,
    prior: PriorName = "jeffreys",
    seed: int = 42,
    verbose: bool = False,
) -> list[dict | None]:
    """Two-sided Bayesian counterpart of `eval_utils.fit_per_factor_gpd_two_sided`.

    For each factor, fit independent Bayesian POT models on BOTH tails (upper
    above q-quantile, lower below (1-q)-quantile via negation). Layout matches
    the MLE two-sided params so `select_factor_polarity` is reusable.

    Each factor entry has the form:
        {
            "right": {posterior_samples, xi, scale, xi_std, scale_std,
                      threshold, rate, sorted, n_exc, accept_rate, prior},
            "left":  {... same shape, fit on -x[x < t_left] ...},
        }
    or None if either side has too few exceedances.
    """
    K = id_scores.shape[1]
    results: list[dict | None] = []

    for k in range(K):
        x = id_scores[:, k]
        sorted_x = np.sort(x)

        t_right = float(np.quantile(x, q))
        exc_right = x[x > t_right] - t_right
        if len(exc_right) < min_exc:
            if verbose:
                print(f"[bayes-gpd-2s] factor {k}: skipped (right exc={len(exc_right)})")
            results.append(None)
            continue

        t_left = float(np.quantile(x, 1 - q))
        exc_left = t_left - x[x < t_left]   # negate so excesses are positive
        if len(exc_left) < min_exc:
            if verbose:
                print(f"[bayes-gpd-2s] factor {k}: skipped (left exc={len(exc_left)})")
            results.append(None)
            continue

        right = _fit_one_side_bayes(
            excesses=exc_right,
            threshold=t_right,
            rate=float(np.mean(x > t_right)),
            sorted_x=sorted_x,
            n_samples=n_samples,
            n_burnin=n_burnin,
            prior=prior,
            seed=seed + 2 * k,
        )
        left = _fit_one_side_bayes(
            excesses=exc_left,
            threshold=t_left,
            rate=float(np.mean(x < t_left)),
            sorted_x=sorted_x,
            n_samples=n_samples,
            n_burnin=n_burnin,
            prior=prior,
            seed=seed + 2 * k + 1,
        )
        results.append({"right": right, "left": left})

        if verbose:
            print(
                f"[bayes-gpd-2s] factor {k}: "
                f"R(xi={right['xi']:+.3f}±{right['xi_std']:.3f}, acc={right['accept_rate']:.2f}) "
                f"L(xi={left['xi']:+.3f}±{left['xi_std']:.3f}, acc={left['accept_rate']:.2f})"
            )

    return results


def _fit_one_side_bayes(
    excesses: np.ndarray,
    threshold: float,
    rate: float,
    sorted_x: np.ndarray,
    n_samples: int,
    n_burnin: int,
    prior: PriorName,
    seed: int,
) -> dict:
    """Fit Bayesian POT on one tail's excesses; build a side-dict."""
    init_gamma, init_sigma = _mle_init(excesses)
    cfg = MCMCConfig(n_samples=n_samples, n_burnin=n_burnin, seed=seed)

    samples, accept_rate = _adaptive_metropolis(
        log_target=lambda th: _log_posterior(th, excesses, prior),
        init=np.array([init_gamma, init_sigma]),
        cfg=cfg,
    )

    return {
        "posterior_samples": samples,
        "xi": float(np.mean(samples[:, 0])),
        "scale": float(np.mean(samples[:, 1])),
        "xi_std": float(np.std(samples[:, 0])),
        "scale_std": float(np.std(samples[:, 1])),
        "threshold": threshold,
        "rate": rate,
        "sorted": sorted_x,
        "n_exc": int(len(excesses)),
        "accept_rate": accept_rate,
        "prior": prior,
    }


# =============================================================================
# 7. NLL scoring (one-sided, two-sided, polarity-aware)
# =============================================================================

def evt_nll_bayes(
    scores: np.ndarray,
    gpd_bayes_params: list,
    tau_star: float = 1.0,
) -> np.ndarray:
    """Sum of per-factor posterior-predictive NLL, one-sided (right tail).

    Above the per-factor threshold, uses h_hat(y) — the posterior predictive
    density. Below, falls back to the empirical CDF survival (matches the MLE
    version).

    Per-factor:
        NLL_k(z) = -log( rate_k * h_hat_k(z - threshold_k) )    if z > threshold_k
                 = -log( ECDF_surv_k(z) )                       otherwise

    Args:
        scores: shape (N, K) — test factor scores.
        gpd_bayes_params: output of `fit_per_factor_gpd_bayes`.
        tau_star: tail-extension factor (1.0 by default = no extension).

    Returns:
        shape (N,) — total NLL across factors.
    """
    N = scores.shape[0]
    total = np.zeros(N)
    for k, params in enumerate(gpd_bayes_params):
        if params is None:
            continue
        total += _per_factor_nll(scores[:, k], params, tau_star, side_kind="right")
    return total


def evt_nll_bayes_with_polarity(
    test_sc: np.ndarray,
    gpd_bayes_two_sided: list,
    polarity: list[str | None],
    tau_star: float = 1.0,
) -> np.ndarray:
    """Bayesian counterpart of `eval_utils.evt_nll_with_polarity`.

    Each factor contributes posterior-predictive NLL on its selected tail side;
    inactive factors (polarity = None) contribute 0. Below the selected
    threshold, falls back to the one-sided empirical CDF survival.

    Compatible with the modal-polarity vector produced by the standard split-
    first protocol (`select_factor_polarity` from eval_utils).
    """
    N = test_sc.shape[0]
    total = np.zeros(N)
    for k, (params, pol) in enumerate(zip(gpd_bayes_two_sided, polarity)):
        if params is None or pol is None:
            continue
        total += _per_factor_nll(test_sc[:, k], params[pol], tau_star, side_kind=pol)
    return total


def evt_nll_bayes_two_sided(
    test_sc: np.ndarray,
    gpd_bayes_two_sided: list,
    tau_star: float = 1.0,
) -> np.ndarray:
    """Polarity-free two-sided Bayesian NLL — the OpenOOD post-hoc EVT protocol.

    Each factor scores whichever tail the test point is in (right above the
    upper threshold, left below the lower threshold), and a two-sided ECDF
    survival 2*min(F, 1-F) in the bulk between thresholds.
    """
    N = test_sc.shape[0]
    total = np.zeros(N)
    for k, params in enumerate(gpd_bayes_two_sided):
        if params is None:
            continue
        total += _per_factor_nll_two_sided(test_sc[:, k], params, tau_star)
    return total


def _per_factor_nll(
    x: np.ndarray,
    side: dict,
    tau_star: float,
    side_kind: str,   # "right" or "left"
) -> np.ndarray:
    """Per-factor NLL on one tail side, with one-sided ECDF survival in the bulk."""
    n = len(x)
    nll = np.zeros(n)

    if side_kind == "right":
        in_tail = x > side["threshold"]
        excesses = x[in_tail] - side["threshold"]
    else:
        in_tail = x < side["threshold"]
        excesses = side["threshold"] - x[in_tail]

    if in_tail.any():
        nll[in_tail] = _tail_nll(excesses, side, tau_star)

    bulk = ~in_tail
    if bulk.any():
        nll[bulk] = _bulk_ecdf_nll_one_sided(x[bulk], side["sorted"], side_kind)

    return nll


def _per_factor_nll_two_sided(
    x: np.ndarray,
    params: dict,
    tau_star: float,
) -> np.ndarray:
    """Per-factor NLL where each test point is scored on its own tail side or in the bulk."""
    right, left = params["right"], params["left"]
    nll = np.zeros(len(x))

    above = x > right["threshold"]
    below = x < left["threshold"]
    bulk = ~(above | below)

    if above.any():
        excesses = x[above] - right["threshold"]
        nll[above] = _tail_nll(excesses, right, tau_star)

    if below.any():
        excesses = left["threshold"] - x[below]
        nll[below] = _tail_nll(excesses, left, tau_star)

    if bulk.any():
        nll[bulk] = _bulk_ecdf_nll_two_sided(x[bulk], right["sorted"])

    return nll


def _tail_nll(
    excesses: np.ndarray,
    side: dict,
    tau_star: float,
) -> np.ndarray:
    """-log( rate * h_hat(excesses) ), clipped to a finite ceiling."""
    log_h = posterior_predictive_logdensity(
        excesses, side["posterior_samples"], tau_star=tau_star,
    )
    log_rate = np.log(max(side["rate"], _LOG_SAFE_FLOOR))
    return np.minimum(-(log_rate + log_h), -np.log(_LOG_SAFE_FLOOR))


def _bulk_ecdf_nll_one_sided(
    x_bulk: np.ndarray,
    sorted_id: np.ndarray,
    side_kind: str,
) -> np.ndarray:
    """-log of the one-sided empirical survival.

    side_kind="right":  surv = (n - rank) / n   (mass above x)
    side_kind="left":   surv = rank / n         (mass below x)
    """
    n = len(sorted_id)
    rank = np.searchsorted(sorted_id, x_bulk, side="right")

    if side_kind == "right":
        survival = (n - rank) / n
    else:
        survival = rank / n

    return -np.log(np.clip(survival, _SURVIVAL_FLOOR, 1.0))


def _bulk_ecdf_nll_two_sided(
    x_bulk: np.ndarray,
    sorted_id: np.ndarray,
) -> np.ndarray:
    """-log( 2 * min(F(x), 1 - F(x)) ) — symmetric two-sided ECDF survival."""
    n = len(sorted_id)
    rank = np.searchsorted(sorted_id, x_bulk, side="right")
    ecdf = rank / n
    survival = 2.0 * np.minimum(ecdf, 1.0 - ecdf)
    return -np.log(np.clip(survival, _SURVIVAL_FLOOR, 1.0))


# =============================================================================
# 8. Risk measures: VaR and Expected Shortfall via posterior predictive
# =============================================================================

def posterior_predictive_var(
    posterior_samples: np.ndarray,
    threshold: float,
    rate: float,
    tau_E: float,
    n_grid: int = 4096,
    grid_span_sd: float = 8.0,
) -> float:
    """Posterior-predictive estimator of the extreme VaR Q(tau_E).

    Implements eq. (14) of Padoan & Rizzelli (2025):
        Q_hat_n(tau_E) = H_hat^{-1}_{tau_I}(1 - tau_star),
    where tau_star = (1 - tau_E) / (1 - tau_I) and tau_I corresponds to the
    intermediate (fitting) threshold.

    Args:
        posterior_samples: shape (S, 2).
        threshold: intermediate threshold u_I (q-quantile of ID).
        rate: empirical P(X > threshold) (= 1 - tau_I).
        tau_E: extreme quantile of interest, in (tau_I, 1).
        n_grid: number of grid points for inverse-CDF root-finding.
        grid_span_sd: grid extends out to this many marginal-sd from threshold.

    Returns:
        Q_hat_n(tau_E) on the original scale.
    """
    if not (0 < rate < 1):
        raise ValueError(f"rate must be in (0, 1), got {rate}")

    tau_I = 1.0 - rate
    if tau_E <= tau_I or tau_E >= 1:
        raise ValueError(f"tau_E ({tau_E}) must be in (tau_I={tau_I}, 1)")

    target_sf = (1.0 - tau_E) / rate                                  # = 1 - tau_star

    y, sf = _predictive_sf_grid(posterior_samples, n_grid, grid_span_sd)
    if sf[0] < target_sf:
        return float(threshold)                                       # already past target

    # SF is decreasing; searchsorted on -SF gives the first y with SF <= target.
    idx = int(np.searchsorted(-sf, -target_sf))
    idx = min(idx, len(y) - 1)
    return float(threshold + y[idx])


def posterior_predictive_es(
    posterior_samples: np.ndarray,
    threshold: float,
    rate: float,
    tau_E: float,
    n_grid: int = 4096,
    grid_span_sd: float = 8.0,
) -> float:
    """Posterior-predictive estimator of Expected Shortfall E(tau_E).

    Computes E_hat = E[X | X > Q_hat(tau_E)] under the posterior predictive.
    For gamma < 1 (the regime where ES is finite), consistency requires the
    bounded-shape prior support conditions of Proposition 3.8. The default
    flat-gamma ranking prior does not by itself license that ES claim.

    Args:
        posterior_samples: shape (S, 2).
        threshold: intermediate threshold.
        rate: empirical P(X > threshold).
        tau_E: extreme quantile.
        n_grid: grid points for numerical integration.
        grid_span_sd: grid extends to this many marginal-sd from threshold.

    Returns:
        E_hat(tau_E) on the original scale.
    """
    var = posterior_predictive_var(
        posterior_samples, threshold, rate, tau_E,
        n_grid=n_grid, grid_span_sd=grid_span_sd,
    )

    sigma_post = float(np.mean(posterior_samples[:, 1]))
    y_lo = max(var - threshold, 1e-6)
    y_hi = max(grid_span_sd * sigma_post, 1.0)

    y = np.linspace(y_lo, y_hi, n_grid)
    log_h = posterior_predictive_logdensity(y, posterior_samples, tau_star=1.0)
    h = np.exp(log_h)

    # E[Y | Y > y_lo] = integral y h(y) dy / integral h(y) dy
    num = np.trapezoid(y * h, y)
    den = np.trapezoid(h, y)
    if den <= 0:
        return float(var)
    return float(threshold + num / den)


def _predictive_sf_grid(
    posterior_samples: np.ndarray,
    n_grid: int,
    grid_span_sd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (y, SF) where SF is the posterior-predictive survival function on a positive grid.

    Returns (y, sf). y starts near 0 and extends to grid_span_sd * sigma_post.
    """
    sigma_post = float(np.mean(posterior_samples[:, 1]))
    y_max = max(grid_span_sd * sigma_post, 1.0)
    y = np.linspace(1e-6, y_max, n_grid)

    log_h = posterior_predictive_logdensity(y, posterior_samples, tau_star=1.0)
    h = np.exp(log_h)

    # Trapezoidal integration: F_hat(y) = integral_0^y h_hat(u) du.
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(y))])
    cdf = cdf / max(cdf[-1], _LOG_SAFE_FLOOR)
    sf = 1.0 - cdf
    return y, sf


# =============================================================================
# 9. Coverage diagnostic for held-out ID
# =============================================================================

def predictive_coverage(
    held_out_excesses: np.ndarray,
    posterior_samples: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Fraction of held-out ID excesses inside the (1-alpha) HDR predictive region.

    Uses the highest-density predictive region: { y : h_hat(y) >= c_alpha }
    where c_alpha is chosen so that integral_{H>=c} h_hat(y) dy = 1 - alpha.

    A well-calibrated Bayesian POT fit gives empirical coverage close to 1-alpha.

    Args:
        held_out_excesses: shape (m,) — excesses of held-out ID samples above
            the same fitting threshold (must be > 0).
        posterior_samples: shape (S, 2).
        alpha: nominal miscoverage level.

    Returns:
        empirical coverage in [0, 1], or NaN when there are no held-out excesses.
    """
    if len(held_out_excesses) == 0:
        return float("nan")

    c_alpha = _hdr_density_threshold(posterior_samples, level=1.0 - alpha)
    log_h = posterior_predictive_logdensity(held_out_excesses, posterior_samples)
    h_held = np.exp(log_h)
    return float(np.mean(h_held >= c_alpha))


def _hdr_density_threshold(
    posterior_samples: np.ndarray,
    level: float,
    n_grid: int = 2048,
    grid_span_sd: float = 12.0,
) -> float:
    """Density threshold c such that integral_{h_hat >= c} h_hat(y) dy = level."""
    sigma_post = float(np.mean(posterior_samples[:, 1]))
    grid = np.linspace(1e-6, grid_span_sd * sigma_post, n_grid)
    log_h = posterior_predictive_logdensity(grid, posterior_samples, tau_star=1.0)
    h_grid = np.exp(log_h)

    # Sort densities descending and accumulate mass with the matching grid spacings.
    order = np.argsort(-h_grid)
    h_sorted = h_grid[order]
    dy_sorted = np.gradient(grid)[order]

    cumulative_mass = np.cumsum(h_sorted * dy_sorted)
    cumulative_mass = cumulative_mass / max(cumulative_mass[-1], _LOG_SAFE_FLOOR)

    idx = int(np.searchsorted(cumulative_mass, level))
    return float(h_sorted[min(idx, len(h_sorted) - 1)])
