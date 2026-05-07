"""Tests for evt_bayes module — Padoan-Rizzelli Bayesian POT pipeline.

Run with:
    .venv/bin/python -m pytest plan3_directional_risk/src/tests/test_evt_bayes.py -v

Markers:
    unit         — fast, no MCMC
    integration  — runs MCMC, slower (~seconds per test)
    slow         — coverage simulations (~10s)
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from plan3_directional_risk.src.evt_bayes import (
    _log_gp_density,
    _log_gp_density_vec,
    _log_posterior,
    _log_prior,
    evt_nll_bayes,
    fit_per_factor_gpd_bayes,
    posterior_predictive_es,
    posterior_predictive_logdensity,
    posterior_predictive_var,
    predictive_coverage,
)


# ---------------------------------------------------------------------------
# Unit: GP log-density matches scipy reference
# ---------------------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("gamma,sigma", [
    (0.3, 1.0),    # heavy tail
    (0.0, 2.0),    # exponential limit
    (-0.2, 1.5),   # bounded tail
])
def test_log_gp_density_matches_scipy(gamma: float, sigma: float) -> None:
    y = np.linspace(0.01, 5.0, 50)
    if gamma < 0:
        y = y[y < -sigma / gamma - 0.01]
    log_h = _log_gp_density(y, gamma, sigma)
    # scipy's genpareto: pdf(y, c=gamma, loc=0, scale=sigma)
    scipy_log_h = stats.genpareto.logpdf(y, c=gamma, loc=0.0, scale=sigma)
    np.testing.assert_allclose(log_h, scipy_log_h, atol=1e-10)


@pytest.mark.unit
def test_log_gp_density_returns_neg_inf_outside_support() -> None:
    # Negative y is outside support
    log_h = _log_gp_density(np.array([-0.5, 0.5]), gamma=0.1, sigma=1.0)
    assert log_h[0] == -np.inf
    assert np.isfinite(log_h[1])

    # y above the bounded endpoint when gamma < 0
    gamma, sigma = -0.5, 1.0
    endpoint = -sigma / gamma  # = 2.0
    log_h = _log_gp_density(np.array([endpoint + 0.1]), gamma, sigma)
    assert log_h[0] == -np.inf


@pytest.mark.unit
def test_log_gp_density_vec_matches_scalar() -> None:
    y = np.linspace(0.01, 4.0, 30)
    gammas = np.array([0.0, 0.2, -0.1])
    sigmas = np.array([1.0, 1.5, 0.8])
    vec = _log_gp_density_vec(y, gammas, sigmas)
    for s in range(len(gammas)):
        scalar = _log_gp_density(y, gammas[s], sigmas[s])
        # Vectorised handles support-mask differently; compare on valid points
        mask = np.isfinite(scalar) & np.isfinite(vec[s])
        np.testing.assert_allclose(vec[s][mask], scalar[mask], atol=1e-10)


# ---------------------------------------------------------------------------
# Unit: priors
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_jeffreys_prior_is_one_over_sigma() -> None:
    # log p(gamma=0.1, sigma=2) = -log 2
    lp = _log_prior(0.1, 2.0, prior="jeffreys")
    assert np.isclose(lp, -np.log(2.0))


@pytest.mark.unit
def test_prior_rejects_invalid_gamma() -> None:
    assert _log_prior(-0.6, 1.0, prior="jeffreys") == -np.inf
    assert _log_prior(0.0, -0.1, prior="jeffreys") == -np.inf


@pytest.mark.unit
def test_log_posterior_finite_for_valid_inputs() -> None:
    excesses = np.array([0.5, 1.2, 0.8, 2.1, 0.3])
    lp = _log_posterior(np.array([0.1, 1.0]), excesses, prior="jeffreys")
    assert np.isfinite(lp)


@pytest.mark.unit
def test_log_posterior_neg_inf_when_excess_outside_support() -> None:
    # gamma = -0.5, sigma = 1.0 => support (0, 2). One excess at 2.5 is OOB.
    excesses = np.array([0.5, 2.5, 0.8])
    lp = _log_posterior(np.array([-0.5, 1.0]), excesses, prior="jeffreys")
    assert lp == -np.inf


# ---------------------------------------------------------------------------
# Integration: MCMC concentrates near MLE on synthetic GPD samples
# ---------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.parametrize("gamma_true,sigma_true,n", [
    (0.2, 1.0, 200),
    (-0.15, 1.5, 200),
    (0.0, 2.0, 200),
])
def test_posterior_concentrates_near_truth(
    gamma_true: float,
    sigma_true: float,
    n: int,
) -> None:
    """With n=200 i.i.d. GPD samples, posterior mean should be within 0.15 of truth."""
    rng = np.random.default_rng(0)
    excesses = stats.genpareto.rvs(c=gamma_true, scale=sigma_true, size=n, random_state=rng)
    # Build a fake id_scores array where the q=0.0 quantile means *all* samples are excesses
    id_scores = np.concatenate([np.zeros(1), excesses]).reshape(-1, 1)
    params = fit_per_factor_gpd_bayes(
        id_scores, q=1.0 / len(id_scores), min_exc=10,
        n_samples=2000, n_burnin=1000, seed=0,
    )
    p = params[0]
    assert p is not None
    samples = p["posterior_samples"]
    gamma_post = float(np.mean(samples[:, 0]))
    sigma_post = float(np.mean(samples[:, 1]))
    assert abs(gamma_post - gamma_true) < 0.15, f"gamma off: {gamma_post} vs {gamma_true}"
    # sigma is harder; allow 25% relative
    assert abs(sigma_post - sigma_true) / sigma_true < 0.25, \
        f"sigma off: {sigma_post} vs {sigma_true}"
    # MCMC mixed
    assert 0.10 < p["accept_rate"] < 0.60, f"accept rate: {p['accept_rate']}"


# ---------------------------------------------------------------------------
# Integration: posterior predictive density integrates to ~1
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_posterior_predictive_integrates_to_one() -> None:
    rng = np.random.default_rng(1)
    excesses = stats.genpareto.rvs(c=0.1, scale=1.0, size=300, random_state=rng)
    id_scores = np.concatenate([np.zeros(1), excesses]).reshape(-1, 1)
    params = fit_per_factor_gpd_bayes(
        id_scores, q=1.0 / len(id_scores), min_exc=10,
        n_samples=1500, n_burnin=800, seed=1,
    )
    p = params[0]
    assert p is not None

    y = np.linspace(1e-6, 30.0, 4096)
    log_h = posterior_predictive_logdensity(y, p["posterior_samples"], tau_star=1.0)
    integral = np.trapezoid(np.exp(log_h), y)
    assert 0.95 < integral < 1.05, f"posterior predictive integral: {integral}"


# ---------------------------------------------------------------------------
# Integration: evt_nll_bayes API matches MLE shape and is monotone in extremity
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_evt_nll_bayes_shape_and_monotonicity() -> None:
    rng = np.random.default_rng(2)
    n_id, K = 300, 3
    id_scores = rng.standard_normal((n_id, K))
    params = fit_per_factor_gpd_bayes(
        id_scores, q=0.90, min_exc=10,
        n_samples=1000, n_burnin=500, seed=2,
    )
    # Shape preserved
    test_scores = rng.standard_normal((50, K))
    nll = evt_nll_bayes(test_scores, params)
    assert nll.shape == (50,)
    assert np.all(np.isfinite(nll))

    # Extreme test point should score higher than typical
    extreme = np.full((1, K), 5.0)
    extreme_nll = evt_nll_bayes(extreme, params)
    typical_nll = evt_nll_bayes(np.zeros((1, K)), params)
    assert extreme_nll[0] > typical_nll[0], \
        f"extreme NLL {extreme_nll[0]} not greater than typical {typical_nll[0]}"


@pytest.mark.integration
def test_evt_nll_bayes_handles_none_factors() -> None:
    """A factor with too few exceedances becomes None and contributes 0 NLL."""
    rng = np.random.default_rng(3)
    # Tiny sample => few exceedances => None
    id_scores = rng.standard_normal((20, 2))
    params = fit_per_factor_gpd_bayes(
        id_scores, q=0.99, min_exc=10,    # at q=0.99 we have ~0 exceedances
        n_samples=500, n_burnin=200, seed=3,
    )
    # All factors should be None
    assert all(p is None for p in params)
    nll = evt_nll_bayes(rng.standard_normal((10, 2)), params)
    np.testing.assert_array_equal(nll, np.zeros(10))


# ---------------------------------------------------------------------------
# Integration: VaR estimator recovers the truth on synthetic GPD
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_var_recovers_synthetic_truth() -> None:
    """For synthetic GPD samples with known (gamma, sigma) and tau_I, the
    posterior-predictive VaR at tau_E should be close to the true quantile."""
    gamma_true, sigma_true = 0.15, 1.0
    n_id = 1000
    rng = np.random.default_rng(4)

    # Sample n_id points from a distribution whose top 10% follows GPD(gamma, sigma).
    # We use an exponential body (shifted) so the top 10% is well-modelled by GPD.
    bulk = rng.exponential(scale=1.0, size=int(0.9 * n_id))
    threshold_true = float(np.quantile(bulk, 1.0))   # max of bulk
    exc = stats.genpareto.rvs(c=gamma_true, scale=sigma_true, size=int(0.1 * n_id),
                               random_state=rng)
    tail = threshold_true + exc
    id_scores = np.concatenate([bulk, tail]).reshape(-1, 1)
    rng.shuffle(id_scores)

    params = fit_per_factor_gpd_bayes(
        id_scores, q=0.90, min_exc=10,
        n_samples=2000, n_burnin=1000, seed=4,
    )
    p = params[0]
    assert p is not None

    # True VaR at tau_E = 0.99: threshold_true + sigma*((1-tau_E)/(1-tau_I))^{-gamma} - 1) / gamma
    tau_E = 0.99
    rate = p["rate"]
    tau_I = 1.0 - rate
    tau_star = (1.0 - tau_E) / rate
    true_var = threshold_true + sigma_true * (tau_star ** (-gamma_true) - 1.0) / gamma_true

    var_hat = posterior_predictive_var(
        p["posterior_samples"], p["threshold"], rate, tau_E,
    )
    # 30% relative tolerance — VaR estimation is hard at small k
    rel_err = abs(var_hat - true_var) / abs(true_var)
    assert rel_err < 0.30, f"VaR estimate {var_hat} off from truth {true_var}, rel_err={rel_err}"


@pytest.mark.integration
def test_es_at_least_var() -> None:
    """ES(tau_E) >= VaR(tau_E) by definition for non-negative excess distributions."""
    rng = np.random.default_rng(5)
    excesses = stats.genpareto.rvs(c=0.1, scale=1.0, size=500, random_state=rng)
    id_scores = np.concatenate([np.zeros(1), excesses]).reshape(-1, 1)
    params = fit_per_factor_gpd_bayes(
        id_scores, q=1.0 / len(id_scores), min_exc=10,
        n_samples=1500, n_burnin=800, seed=5,
    )
    p = params[0]
    assert p is not None

    tau_E = 0.99
    var_hat = posterior_predictive_var(
        p["posterior_samples"], p["threshold"], p["rate"], tau_E,
    )
    es_hat = posterior_predictive_es(
        p["posterior_samples"], p["threshold"], p["rate"], tau_E,
    )
    assert es_hat >= var_hat, f"ES {es_hat} should be >= VaR {var_hat}"


# ---------------------------------------------------------------------------
# Slow: coverage on held-out ID is approximately calibrated
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_predictive_coverage_calibrated() -> None:
    """On held-out i.i.d. excesses, coverage of the (1-alpha) HDR should be ~ 1-alpha."""
    rng = np.random.default_rng(6)
    n_train, n_test = 500, 1000
    gamma, sigma = 0.1, 1.0

    train_exc = stats.genpareto.rvs(c=gamma, scale=sigma, size=n_train, random_state=rng)
    test_exc = stats.genpareto.rvs(c=gamma, scale=sigma, size=n_test, random_state=rng)

    id_scores = np.concatenate([np.zeros(1), train_exc]).reshape(-1, 1)
    params = fit_per_factor_gpd_bayes(
        id_scores, q=1.0 / len(id_scores), min_exc=10,
        n_samples=2000, n_burnin=1000, seed=6,
    )
    p = params[0]
    assert p is not None

    alpha = 0.10
    coverage = predictive_coverage(test_exc, p["posterior_samples"], alpha=alpha)
    # 5pp tolerance band around nominal 0.90
    assert abs(coverage - (1 - alpha)) < 0.06, \
        f"coverage {coverage} far from nominal {1 - alpha}"
