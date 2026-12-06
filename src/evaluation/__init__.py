"""Downstream fraud classification baselines, TSTR evaluation, privacy/fidelity, fairness, and unlearning."""

from src.evaluation.fairness import audit_subgroup_fairness, compute_subgroup_fdr
from src.evaluation.privacy_fidelity import (
    audit_rdp_budget,
    compute_mia_signals,
    compute_temporal_wasserstein,
    evaluate_membership_inference,
)
from src.evaluation.tstr import (
    build_classifier,
    compute_classification_metrics,
    compute_rare_typology_metrics,
    dataset_to_arrays,
    evaluate_tstr_regimes,
    extract_sequence_features,
    generate_baseline_synthetic_sequences,
    tune_decision_threshold,
)
from src.evaluation.unlearning import scrub_customer_trajectory

__all__ = [
    "audit_rdp_budget",
    "audit_subgroup_fairness",
    "build_classifier",
    "compute_classification_metrics",
    "compute_mia_signals",
    "compute_rare_typology_metrics",
    "compute_subgroup_fdr",
    "compute_temporal_wasserstein",
    "dataset_to_arrays",
    "evaluate_membership_inference",
    "evaluate_tstr_regimes",
    "extract_sequence_features",
    "generate_baseline_synthetic_sequences",
    "scrub_customer_trajectory",
    "tune_decision_threshold",
]
