"""JSON-safe reporting, target checks, and serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/PyTorch/Path objects into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return to_json_safe(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        return to_json_safe(obj.detach().cpu().numpy())
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def save_json_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary report cleanly as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(to_json_safe(report), handle, indent=2)
    return out_path


def check_research_targets(
    relative_pr_auc_gain_pct: float | None,
    composed_epsilon: float | None,
    target_delta: float | None,
    mia_success_rate: float | None,
    max_fdr_variance: float | None,
) -> dict[str, Any]:
    """Evaluate Stage 3 benchmark metrics against DP-TFM project targets."""
    return {
        "pr_auc_gain_gt_10pct": (
            bool(relative_pr_auc_gain_pct > 10.0) if relative_pr_auc_gain_pct is not None else None
        ),
        "rdp_epsilon_le_1": (
            bool(composed_epsilon <= 1.0) if composed_epsilon is not None else None
        ),
        "rdp_delta_lt_1e_5": (
            bool(target_delta < 1e-5) if target_delta is not None else None
        ),
        "mia_success_le_52pct": (
            bool(mia_success_rate <= 0.52) if mia_success_rate is not None else None
        ),
        "fdr_variance_le_5pct": (
            bool(max_fdr_variance <= 0.05) if max_fdr_variance is not None else None
        ),
    }
