"""
seed_registry.py — Single source of truth for random seeds.

Every script that needs random state imports from here.
Five seeds for multi-seed experiments; set_seeds() configures
numpy, torch, and CUDA in one call.

Usage:
    from plan3_directional_risk.src.seed_registry import SEEDS, set_seeds
    for seed in SEEDS:
        set_seeds(seed)
        # ... run experiment ...
"""

from __future__ import annotations

import numpy as np

SEEDS: list[int] = [42, 123, 456, 789, 2024]
DEFAULT_SEED: int = 42


def set_seeds(seed: int = DEFAULT_SEED) -> None:
    """Set all random states for full reproducibility."""
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Deterministic mode for convolutions (slower but reproducible)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch not required for all scripts
