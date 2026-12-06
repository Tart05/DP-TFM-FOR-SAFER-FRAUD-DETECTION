"""Subgroup False Discovery Rate (FDR) parity and fairness auditing."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compute_subgroup_fdr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_values: Sequence[str] | np.ndarray,
    min_group_size: int = 10,
) -> dict[str, Any]:
    """Compute per-stratum FDR, FPR, recall, and cross-group FDR variance/range."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    groups = np.asarray(group_values, dtype=object).astype(str)

    if not (len(yt) == len(yp) == len(groups)):
        raise ValueError("y_true, y_pred, and group_values must have identical length.")

    unique_groups, counts = np.unique(groups, return_counts=True)
    eligible = [g for g, c in zip(unique_groups, counts) if int(c) >= min_group_size]
    if not eligible:
        eligible = list(unique_groups)

    strata: dict[str, dict[str, float | int]] = {}
    fdrs: list[float] = []

    for g in eligible:
        mask = groups == g
        yt_g = yt[mask]
        yp_g = yp[mask]
        tp = int(np.sum((yt_g == 1) & (yp_g == 1)))
        fp = int(np.sum((yt_g == 0) & (yp_g == 1)))
        tn = int(np.sum((yt_g == 0) & (yp_g == 0)))
        fn = int(np.sum((yt_g == 1) & (yp_g == 0)))

        pred_pos = tp + fp
        neg_total = fp + tn
        pos_total = tp + fn

        fdr = float(fp / pred_pos) if pred_pos > 0 else 0.0
        fpr = float(fp / neg_total) if neg_total > 0 else 0.0
        recall = float(tp / pos_total) if pos_total > 0 else 0.0
        precision = float(tp / pred_pos) if pred_pos > 0 else 0.0

        strata[str(g)] = {
            "count": int(np.sum(mask)),
            "positives": pos_total,
            "predicted_positives": pred_pos,
            "tp": tp,
            "fp": fp,
            "fdr": fdr,
            "fpr": fpr,
            "recall": recall,
            "precision": precision,
        }
        fdrs.append(fdr)

    if fdrs:
        fdr_range = float(np.max(fdrs) - np.min(fdrs))
        fdr_std = float(np.std(fdrs))
    else:
        fdr_range = 0.0
        fdr_std = 0.0

    return {
        "strata": strata,
        "fdr_range": fdr_range,
        "fdr_std": fdr_std,
        "within_5pct_variance": bool(fdr_range <= 0.05),
    }


def audit_subgroup_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subgroups: dict[str, np.ndarray | list[str]],
    attributes: Sequence[str] = (
        "city_pop_tier",
        "velocity_tier",
        "gender",
        "age_group",
        "state",
    ),
    min_group_size: int = 10,
    min_samples: int = 30,
    min_predicted: int = 30,
) -> dict[str, Any]:
    """Audit FDR parity across demographic, velocity, income/population, and geo proxies."""
    per_attribute: dict[str, Any] = {}
    ranges: list[float] = []
    stds: list[float] = []
    skipped_strata = 0
    skipped_by_attribute: dict[str, int] = {}

    for attr in attributes:
        if attr not in subgroups:
            continue
        group_vals = np.asarray(subgroups[attr], dtype=object).astype(str)
        res = compute_subgroup_fdr(
            y_true=y_true,
            y_pred=y_pred,
            group_values=group_vals,
            min_group_size=min_group_size,
        )
        per_attribute[attr] = res

        eligible_fdrs = [
            float(stats["fdr"])
            for stats in res["strata"].values()
            if int(stats["count"]) >= min_samples and int(stats["predicted_positives"]) >= min_predicted
        ]
        total_strata = len(np.unique(group_vals))
        attr_skipped = total_strata - len(eligible_fdrs)
        skipped_by_attribute[attr] = attr_skipped
        skipped_strata += attr_skipped

        if eligible_fdrs:
            ranges.append(float(np.max(eligible_fdrs) - np.min(eligible_fdrs)))
            stds.append(float(np.std(eligible_fdrs)))

    max_range = float(np.max(ranges)) if ranges else 0.0
    max_std = float(np.max(stds)) if stds else 0.0
    return {
        "attributes": per_attribute,
        "max_fdr_range": max_range,
        "max_fdr_std": max_std,
        "within_5pct_variance": bool(max_range <= 0.05),
        "min_samples": int(min_samples),
        "min_predicted": int(min_predicted),
        "skipped_strata": int(skipped_strata),
        "skipped_strata_by_attribute": skipped_by_attribute,
    }
