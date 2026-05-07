"""Pytest configuration: register custom markers to silence warnings."""

from __future__ import annotations


def pytest_configure(config) -> None:  # noqa: D401
    """Register markers used in this package."""
    config.addinivalue_line("markers", "unit: fast, no MCMC")
    config.addinivalue_line("markers", "integration: runs MCMC, ~seconds")
    config.addinivalue_line("markers", "slow: simulations, ~10s")
