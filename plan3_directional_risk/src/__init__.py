"""plan3_directional_risk.src — core utilities for EVT-based OOD detection.

Exports:
    eval_utils.* — MLE-plug-in EVT NLL pipeline, Mahalanobis, KNN, energy,
                   AUROC bootstrapping, DeLong test, FA fitting helpers.
    evt_bayes.*  — Bayesian POT (Padoan-Rizzelli 2025): posterior-predictive
                   NLL, predictive intervals, posterior-predictive VaR/ES.
"""

from . import eval_utils, evt_bayes  # noqa: F401

__all__ = ["eval_utils", "evt_bayes"]
