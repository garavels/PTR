"""
results_registry.py — JSON-backed experiment results cache.

Every experiment saves its config + metrics to a JSON file.
Figures can re-render from cached results without re-computing.

Usage:
    from plan3_directional_risk.results_registry import save_result, load_result

    save_result("coda_full_eval", {"seed": 42, "K": 5}, {"auroc": 0.67, ...})
    result = load_result("coda_full_eval")  # latest
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).parent / "results"


def _serialise(obj: Any) -> Any:
    """Make numpy/torch types JSON-safe."""
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialise(v) for v in obj]
    return obj


def save_result(
    experiment: str,
    config: dict,
    metrics: dict,
    extra: dict | None = None,
) -> Path:
    """Persist one experiment run. Returns path to the JSON file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    payload = {
        "experiment": experiment,
        "timestamp": ts,
        "config": _serialise(config),
        "metrics": _serialise(metrics),
    }
    if extra:
        payload["extra"] = _serialise(extra)
    path = RESULTS_DIR / f"{experiment}_{ts}.json"
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_result(experiment: str) -> dict | None:
    """Load the most recent result for a given experiment name."""
    if not RESULTS_DIR.exists():
        return None
    candidates = sorted(RESULTS_DIR.glob(f"{experiment}_*.json"))
    if not candidates:
        return None
    with open(candidates[-1]) as f:
        return json.load(f)


def load_all_results(experiment: str) -> list[dict]:
    """Load all results for a given experiment name, oldest first."""
    if not RESULTS_DIR.exists():
        return []
    results = []
    for path in sorted(RESULTS_DIR.glob(f"{experiment}_*.json")):
        with open(path) as f:
            results.append(json.load(f))
    return results
