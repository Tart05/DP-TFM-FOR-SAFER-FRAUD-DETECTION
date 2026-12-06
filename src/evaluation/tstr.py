"""TSTR & minority-augmentation fraud classification evaluation using scikit-learn."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset import SparkovSequenceDataset
from src.data.preprocessing import ID_TO_TYPOLOGY


def extract_sequence_features(
    continuous: np.ndarray,
    categorical: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Convert `(N, L, D)` sequences into fixed tabular feature vectors for classifiers.

    Computes masked mean, std, min, max, last valid step, and last-minus-mean delta
    over continuous features, plus valid length ratio and categorical diversity/last IDs.
    """
    cont = np.asarray(continuous, dtype=np.float32)
    cat = np.asarray(categorical, dtype=np.int64)
    mask = np.asarray(attention_mask, dtype=np.float32) > 0.5

    n, seq_len, d_cont = cont.shape
    if n == 0:
        d_cat = cat.shape[2] if cat.ndim == 3 else 0
        return np.zeros((0, d_cont * 6 + 1 + d_cat * 2), dtype=np.float32)

    valid_counts = mask.sum(axis=1).astype(np.float32)
    safe_counts = np.maximum(valid_counts, 1.0)[:, None]
    mask_3d = mask[:, :, None]

    # Masked mean and std.
    masked_cont = np.where(mask_3d, cont, 0.0)
    mean_feat = masked_cont.sum(axis=1) / safe_counts
    diff_sq = np.where(mask_3d, (cont - mean_feat[:, None, :]) ** 2, 0.0)
    std_feat = np.sqrt(diff_sq.sum(axis=1) / safe_counts)

    # Masked min and max.
    pos_inf = np.where(mask_3d, cont, np.inf)
    neg_inf = np.where(mask_3d, cont, -np.inf)
    min_feat = pos_inf.min(axis=1)
    max_feat = neg_inf.max(axis=1)
    no_valid = (valid_counts == 0)[:, None]
    min_feat = np.where(no_valid, 0.0, min_feat)
    max_feat = np.where(no_valid, 0.0, max_feat)

    # Last valid step and burst delta (last - mean).
    last_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        valid_pos = np.flatnonzero(mask[i])
        last_idx[i] = int(valid_pos[-1]) if len(valid_pos) > 0 else 0
    row_idx = np.arange(n, dtype=np.int64)
    last_feat = cont[row_idx, last_idx, :]
    last_feat = np.where(no_valid, 0.0, last_feat)
    delta_feat = last_feat - mean_feat

    len_ratio = (valid_counts / float(max(1, seq_len)))[:, None]

    parts = [mean_feat, std_feat, min_feat, max_feat, last_feat, delta_feat, len_ratio]

    if cat.ndim == 3 and cat.shape[2] > 0:
        d_cat = cat.shape[2]
        last_cat = cat[row_idx, last_idx, :].astype(np.float32)
        unique_ratio = np.zeros((n, d_cat), dtype=np.float32)
        for i in range(n):
            valid_pos = np.flatnonzero(mask[i])
            if len(valid_pos) > 0:
                sub_cat = cat[i, valid_pos, :]
                for j in range(d_cat):
                    unique_ratio[i, j] = float(len(np.unique(sub_cat[:, j]))) / float(len(valid_pos))
        parts.extend([last_cat, unique_ratio])

    features = np.concatenate(parts, axis=1).astype(np.float32)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def dataset_to_arrays(dataset: SparkovSequenceDataset | dict[str, Any]) -> dict[str, Any]:
    """Extract numpy arrays from either a `SparkovSequenceDataset` or raw dict."""
    if isinstance(dataset, SparkovSequenceDataset):
        cont = dataset.continuous.detach().cpu().numpy()
        cat = dataset.categorical.detach().cpu().numpy()
        mask = dataset.attention_mask.detach().cpu().numpy()
        labels = dataset.window_label.detach().cpu().numpy()
        typologies = dataset.window_typology.detach().cpu().numpy()
        subgroups = {k: np.asarray(v, dtype=object) for k, v in dataset.subgroups.items()}
    else:
        cont = np.asarray(dataset["continuous"])
        cat = np.asarray(dataset["categorical"])
        mask = np.asarray(dataset["attention_mask"])
        if "window_label" in dataset:
            labels = np.asarray(dataset["window_label"], dtype=np.int64)
        elif "typology_ids" in dataset:
            labels = (np.asarray(dataset["typology_ids"], dtype=np.int64) > 0).astype(np.int64)
        else:
            raise KeyError("Expected 'window_label' or 'typology_ids' in dataset dict.")
        if "window_typology" in dataset:
            typologies = np.asarray(dataset["window_typology"], dtype=np.int64)
        elif "typology_ids" in dataset:
            typologies = np.asarray(dataset["typology_ids"], dtype=np.int64)
        else:
            typologies = labels.copy()
        subgroups = {
            k: np.asarray(v, dtype=object) for k, v in dataset.get("subgroups", {}).items()
        }

    return {
        "continuous": cont,
        "categorical": cat,
        "attention_mask": mask,
        "labels": labels,
        "typologies": typologies,
        "subgroups": subgroups,
    }


def generate_baseline_synthetic_sequences(
    train_arrays: dict[str, Any],
    num_fraud_samples: int,
    seed: int = 42,
    jitter_scale: float = 0.05,
) -> dict[str, Any]:
    """Generate baseline SMOTE-style minority sequence interpolations from real training fraud."""
    rng = np.random.default_rng(seed)
    cont = train_arrays["continuous"]
    cat = train_arrays["categorical"]
    mask = train_arrays["attention_mask"]
    labels = train_arrays["labels"]
    typologies = train_arrays["typologies"]

    fraud_idx = np.flatnonzero(labels == 1)
    if len(fraud_idx) == 0 or num_fraud_samples <= 0:
        return {
            "continuous": cont[:0],
            "categorical": cat[:0],
            "attention_mask": mask[:0],
            "window_label": np.zeros((0,), dtype=np.int64),
            "window_typology": np.zeros((0,), dtype=np.int64),
        }

    idx_a = rng.choice(fraud_idx, size=num_fraud_samples, replace=True)
    idx_b = rng.choice(fraud_idx, size=num_fraud_samples, replace=True)
    alpha = rng.uniform(0.0, 1.0, size=(num_fraud_samples, 1, 1)).astype(np.float32)

    synth_mask = np.maximum(mask[idx_a], mask[idx_b])
    synth_cont = alpha * cont[idx_a] + (1.0 - alpha) * cont[idx_b]
    if jitter_scale > 0.0:
        feat_std = np.maximum(cont[fraud_idx].std(axis=(0, 1)), 1e-3).astype(np.float32)
        noise = rng.normal(0.0, jitter_scale, size=synth_cont.shape).astype(np.float32) * feat_std
        synth_cont = synth_cont + noise
    synth_cont = synth_cont * synth_mask[:, :, None]

    # Pick categorical tokens from whichever parent has alpha >= 0.5.
    choose_a = (alpha >= 0.5).astype(np.int64)
    synth_cat = np.where(choose_a, cat[idx_a], cat[idx_b]) * synth_mask[:, :, None].astype(np.int64)

    return {
        "continuous": synth_cont,
        "categorical": synth_cat,
        "attention_mask": synth_mask,
        "window_label": np.ones((num_fraud_samples,), dtype=np.int64),
        "window_typology": typologies[idx_a],
    }


def build_classifier(name: str, seed: int = 42) -> Any:
    """Instantiate a scikit-learn baseline fraud classifier by config name."""
    key = name.lower()
    if key == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            ),
        )
    if key == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
    if key == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_depth=6,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unsupported classifier '{name}'.")


def tune_decision_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    default_threshold: float = 0.5,
) -> float:
    """Select decision threshold maximizing F1 on validation probabilities (no test leakage)."""
    if len(np.unique(y_val)) < 2:
        return float(default_threshold)
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_prob)
    if len(thresholds) == 0:
        return float(default_threshold)
    f1_vals = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_vals))
    return float(thresholds[best_idx])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    target_recall: float = 0.80,
) -> dict[str, float]:
    """Compute PR-AUC (headline), ROC-AUC, F1, and precision@target_recall."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if np.any(y_true == 1) else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.5
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    prec_at_rec = 0.0
    if np.any(y_true == 1):
        precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
        eligible = precisions[recalls >= target_recall]
        if len(eligible) > 0:
            prec_at_rec = float(np.max(eligible))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "precision_at_recall": prec_at_rec,
        "threshold": float(threshold),
    }


def compute_rare_typology_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    typologies: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute per-typology PR-AUC vs. legitimate windows on held-out test data."""
    results: dict[str, dict[str, float]] = {}
    legit_mask = typologies == 0
    for tid, name in ID_TO_TYPOLOGY.items():
        if tid == 0:
            continue
        pos_mask = typologies == tid
        n_pos = int(np.sum(pos_mask))
        if n_pos == 0 or not np.any(legit_mask):
            continue
        sub_mask = legit_mask | pos_mask
        sub_y = (typologies[sub_mask] == tid).astype(np.int64)
        sub_p = y_prob[sub_mask]
        results[name] = {
            "count": n_pos,
            "pr_auc": float(average_precision_score(sub_y, sub_p)),
            "roc_auc": float(roc_auc_score(sub_y, sub_p)) if len(np.unique(sub_y)) == 2 else 0.5,
        }
    return results


def _predict_positive_proba(clf: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(x)
        if probs.shape[1] == 1:
            return np.zeros(len(x), dtype=np.float64)
        return probs[:, 1]
    scores = clf.decision_function(x)
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))


def evaluate_tstr_regimes(
    train_dataset: SparkovSequenceDataset | dict[str, Any],
    test_dataset: SparkovSequenceDataset | dict[str, Any],
    dp_tfm_synthetic: dict[str, Any],
    val_dataset: SparkovSequenceDataset | dict[str, Any] | None = None,
    classifiers: Sequence[str] = ("logistic_regression", "hist_gradient_boosting"),
    regimes: Sequence[str] = (
        "real_only",
        "real_plus_baseline_synthetic",
        "real_plus_dp_tfm",
        "synthetic_only",
    ),
    target_recall: float = 0.80,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark downstream fraud classifiers across Real-only, Baseline-aug, DP-TFM-aug, and TSTR."""
    train_arr = dataset_to_arrays(train_dataset)
    test_arr = dataset_to_arrays(test_dataset)
    synth_arr = dataset_to_arrays(dp_tfm_synthetic)

    x_train_real = extract_sequence_features(
        train_arr["continuous"], train_arr["categorical"], train_arr["attention_mask"]
    )
    y_train_real = train_arr["labels"]

    x_test = extract_sequence_features(
        test_arr["continuous"], test_arr["categorical"], test_arr["attention_mask"]
    )
    y_test = test_arr["labels"]
    test_typologies = test_arr["typologies"]

    x_val = None
    y_val = None
    if val_dataset is not None:
        val_arr = dataset_to_arrays(val_dataset)
        x_val = extract_sequence_features(
            val_arr["continuous"], val_arr["categorical"], val_arr["attention_mask"]
        )
        y_val = val_arr["labels"]

    x_dp_tfm = extract_sequence_features(
        synth_arr["continuous"], synth_arr["categorical"], synth_arr["attention_mask"]
    )
    y_dp_tfm = synth_arr["labels"]

    # Match baseline synthetic fraud count to DP-TFM fraud count (or at least available fraud).
    n_dp_fraud = int(np.sum(y_dp_tfm == 1))
    n_base_fraud = max(n_dp_fraud, min(len(y_train_real), max(10, int(np.sum(y_train_real == 1)))))
    base_synth = generate_baseline_synthetic_sequences(
        train_arr, num_fraud_samples=n_base_fraud, seed=seed
    )
    x_base_synth = extract_sequence_features(
        base_synth["continuous"], base_synth["categorical"], base_synth["attention_mask"]
    )
    y_base_synth = base_synth["window_label"]

    regime_data: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "real_only": (x_train_real, y_train_real),
        "real_plus_baseline_synthetic": (
            np.concatenate([x_train_real, x_base_synth], axis=0),
            np.concatenate([y_train_real, y_base_synth], axis=0),
        ),
        "real_plus_dp_tfm": (
            np.concatenate([x_train_real, x_dp_tfm], axis=0),
            np.concatenate([y_train_real, y_dp_tfm], axis=0),
        ),
        "synthetic_only": (x_dp_tfm, y_dp_tfm),
    }

    report: dict[str, Any] = {"classifiers": {}, "predictions": {}}
    for clf_name in classifiers:
        clf_results: dict[str, Any] = {}
        clf_preds: dict[str, dict[str, np.ndarray]] = {}

        for regime in regimes:
            canonical_regime = (
                "real_plus_dp_tfm" if regime == "real_plus_synthetic" else regime
            )
            if canonical_regime not in regime_data:
                raise ValueError(f"Unknown evaluation regime '{regime}'.")
            x_tr, y_tr = regime_data[canonical_regime]
            if len(np.unique(y_tr)) < 2:
                clf_results[canonical_regime] = {
                    "skipped": True,
                    "reason": "Training split for this regime contains fewer than 2 classes.",
                }
                continue

            clf = build_classifier(clf_name, seed=seed)
            clf.fit(x_tr, y_tr)

            threshold = 0.5
            if x_val is not None and y_val is not None:
                val_prob = _predict_positive_proba(clf, x_val)
                threshold = tune_decision_threshold(y_val, val_prob)

            test_prob = _predict_positive_proba(clf, x_test)
            metrics = compute_classification_metrics(
                y_test, test_prob, threshold=threshold, target_recall=target_recall
            )
            metrics["rare_typologies"] = compute_rare_typology_metrics(
                y_test, test_prob, test_typologies
            )
            clf_results[canonical_regime] = metrics
            clf_preds[canonical_regime] = {
                "y_prob": test_prob,
                "y_pred": (test_prob >= threshold).astype(np.int64),
            }

        # Compute relative PR-AUC gain of Real+DP-TFM over Real-only.
        if (
            "real_only" in clf_results
            and "real_plus_dp_tfm" in clf_results
            and not clf_results["real_only"].get("skipped")
            and not clf_results["real_plus_dp_tfm"].get("skipped")
        ):
            base_pr = clf_results["real_only"]["pr_auc"]
            dp_pr = clf_results["real_plus_dp_tfm"]["pr_auc"]
            rel_gain_pct = ((dp_pr - base_pr) / max(base_pr, 1e-12)) * 100.0
            clf_results["relative_pr_auc_gain_pct"] = float(rel_gain_pct)

            # Per-typology relative PR-AUC gains.
            typo_gains: dict[str, float] = {}
            base_typos = clf_results["real_only"].get("rare_typologies", {})
            dp_typos = clf_results["real_plus_dp_tfm"].get("rare_typologies", {})
            for tname, base_stats in base_typos.items():
                if tname in dp_typos:
                    b_val = base_stats["pr_auc"]
                    d_val = dp_typos[tname]["pr_auc"]
                    typo_gains[tname] = float(((d_val - b_val) / max(b_val, 1e-12)) * 100.0)
            clf_results["rare_typology_pr_auc_gain_pct"] = typo_gains

        report["classifiers"][clf_name] = clf_results
        report["predictions"][clf_name] = clf_preds

    return report
