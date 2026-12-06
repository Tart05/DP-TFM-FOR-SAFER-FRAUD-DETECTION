"""Unit tests for Stage 3 TSTR utility, MIA/Wasserstein privacy/fidelity, fairness, and unlearning."""

from __future__ import annotations

import numpy as np
import torch

from src.data.dataset import SparkovSequenceDataset
from src.evaluation.fairness import audit_subgroup_fairness, compute_subgroup_fdr
from src.evaluation.privacy_fidelity import (
    audit_rdp_budget,
    compute_temporal_wasserstein,
    evaluate_membership_inference,
)
from src.evaluation.tstr import (
    compute_classification_metrics,
    evaluate_tstr_regimes,
    extract_sequence_features,
)
from src.evaluation.unlearning import scrub_customer_trajectory
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher, TemporalVelocityNet


def _make_separable_dataset(
    n_samples: int = 80,
    seq_len: int = 10,
    d_cont: int = 18,
    seed: int = 42,
) -> SparkovSequenceDataset:
    rng = np.random.default_rng(seed)
    cont = rng.normal(0.0, 0.4, size=(n_samples, seq_len, d_cont)).astype(np.float32)
    cat = rng.integers(0, 8, size=(n_samples, seq_len, 4), dtype=np.int64)
    mask = np.ones((n_samples, seq_len), dtype=np.float32)

    step_labels = np.zeros((n_samples, seq_len), dtype=np.int64)
    step_typologies = np.zeros((n_samples, seq_len), dtype=np.int64)

    # Inject clear fraud signature on ~20% of sequences across two typologies.
    n_fraud = max(6, n_samples // 5)
    for i in range(n_fraud):
        cont[i, -1, 0] += 3.0  # log_amt spike
        cont[i, -1, 1] -= 1.5  # rapid dt burst
        step_labels[i, -1] = 1
        step_typologies[i, -1] = 1 if i % 2 == 0 else 2

    window_label = (step_labels.sum(axis=1) > 0).astype(np.int64)
    window_typology = np.where(window_label == 1, step_typologies[:, -1], 0).astype(np.int64)

    cards = np.repeat(np.arange(1000, 1000 + max(4, n_samples // 8), dtype=np.int64), 10)[:n_samples]
    if len(cards) < n_samples:
        cards = np.pad(cards, (0, n_samples - len(cards)), mode="edge")

    windows = {
        "continuous": cont,
        "categorical": cat,
        "attention_mask": mask,
        "step_labels": step_labels,
        "step_typologies": step_typologies,
        "timestamps": np.tile(np.arange(seq_len, dtype=np.int64) * 60 + 1_500_000_000, (n_samples, 1)),
        "window_label": window_label,
        "last_step_label": step_labels[:, -1],
        "window_typology": window_typology,
        "cc_num": cards,
        "subgroups": {
            "gender": np.array(["F" if i % 2 == 0 else "M" for i in range(n_samples)], dtype=object),
            "city_pop_tier": np.array(
                [["rural", "suburban", "urban"][i % 3] for i in range(n_samples)], dtype=object
            ),
            "velocity_tier": np.array(
                [["low", "medium", "high"][i % 3] for i in range(n_samples)], dtype=object
            ),
            "age_group": np.array(["25-44" if i % 2 == 0 else "45-64" for i in range(n_samples)], dtype=object),
            "state": np.array(["NY" if i % 2 == 0 else "CA" for i in range(n_samples)], dtype=object),
        },
    }
    return SparkovSequenceDataset(windows)


def test_tstr_metrics_and_regimes() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    y_prob = np.array([0.05, 0.1, 0.2, 0.3, 0.85, 0.95], dtype=np.float64)
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5, target_recall=0.80)
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["f1"] == 1.0
    assert m["precision_at_recall"] == 1.0

    train_ds = _make_separable_dataset(n_samples=60, seed=1)
    val_ds = _make_separable_dataset(n_samples=40, seed=2)
    test_ds = _make_separable_dataset(n_samples=50, seed=3)

    # Synthetic pool with legit + fraud sequences matching separable pattern.
    synth_ds = _make_separable_dataset(n_samples=40, seed=4)
    dp_tfm_synth = {
        "continuous": synth_ds.continuous,
        "categorical": synth_ds.categorical,
        "attention_mask": synth_ds.attention_mask,
        "typology_ids": synth_ds.window_typology,
    }

    feats = extract_sequence_features(
        train_ds.continuous.numpy(),
        train_ds.categorical.numpy(),
        train_ds.attention_mask.numpy(),
    )
    assert feats.shape == (60, 18 * 6 + 1 + 4 * 2)

    tstr = evaluate_tstr_regimes(
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        dp_tfm_synthetic=dp_tfm_synth,
        classifiers=["logistic_regression"],
        regimes=(
            "real_only",
            "real_plus_baseline_synthetic",
            "real_plus_dp_tfm",
            "synthetic_only",
        ),
        seed=42,
    )
    clf_res = tstr["classifiers"]["logistic_regression"]
    for reg in ("real_only", "real_plus_baseline_synthetic", "real_plus_dp_tfm", "synthetic_only"):
        assert 0.0 <= clf_res[reg]["pr_auc"] <= 1.0
        assert 0.0 <= clf_res[reg]["roc_auc"] <= 1.0
    assert "relative_pr_auc_gain_pct" in clf_res


def test_temporal_wasserstein_mia_and_rdp_audit() -> None:
    ds_a = _make_separable_dataset(n_samples=40, seed=10)
    ds_b = _make_separable_dataset(n_samples=40, seed=11)
    feature_names = [
        "log_amt",
        "log_dt",
        "tx_count_1h_log",
        "tx_count_24h_log",
        "amt_sum_1h_log",
        "amt_sum_24h_log",
        "amt_ratio_log",
    ] + [f"f_{i}" for i in range(11)]

    w_same = compute_temporal_wasserstein(
        ds_a.continuous.numpy(),
        ds_a.attention_mask.numpy(),
        ds_a.continuous.numpy(),
        ds_a.attention_mask.numpy(),
        feature_names=feature_names,
    )
    assert w_same["mean_temporal_wasserstein"] == 0.0

    w_shifted = compute_temporal_wasserstein(
        ds_a.continuous.numpy(),
        ds_a.attention_mask.numpy(),
        ds_b.continuous.numpy() + 2.0,
        ds_b.attention_mask.numpy(),
        feature_names=feature_names,
    )
    assert w_shifted["mean_temporal_wasserstein"] > 1.0

    ae = LatentAutoencoder(
        continuous_dim=18,
        vocab_sizes=[15, 30, 10, 12],
        cat_embed_dim=8,
        hidden_dim=32,
        latent_dim=16,
        num_layers=1,
    )
    fm = TemporalFlowMatcher(
        TemporalVelocityNet(
            latent_dim=16, hidden_dim=32, num_layers=1, num_heads=4, time_embed_dim=16
        )
    )
    mia = evaluate_membership_inference(
        ae_model=ae,
        flow_matcher=fm,
        member_dataset=ds_a,
        nonmember_dataset=ds_b,
        synth_latents=torch.randn(10, 10, 16),
        max_probes=20,
        seed=42,
    )
    assert 0.0 <= mia["mia_success_rate"] <= 1.0
    assert 0.0 <= mia["mia_roc_auc"] <= 1.0

    rdp = audit_rdp_budget(
        {
            "dp_enabled": True,
            "privacy": {"accountant": "rdp", "composed_epsilon": 0.78, "target_delta": 5e-6},
        }
    )
    assert rdp["epsilon_le_1"] is True
    assert rdp["delta_lt_1e_5"] is True


def test_subgroup_fdr_fairness_audit() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1] * 5, dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 1] * 5, dtype=np.int64)
    groups = np.array(["rural", "rural", "rural", "rural", "urban", "urban", "urban", "urban"] * 5)

    res = compute_subgroup_fdr(y_true, y_pred, groups, min_group_size=5)
    # rural: 1 FP, 2 TP -> FDR = 1/3; urban: 0 FP, 2 TP -> FDR = 0.0
    assert np.isclose(res["strata"]["rural"]["fdr"], 1.0 / 3.0)
    assert np.isclose(res["strata"]["urban"]["fdr"], 0.0)
    assert np.isclose(res["fdr_range"], 1.0 / 3.0)
    assert res["within_5pct_variance"] is False

    # Balanced predictions across groups -> 0% FDR variance.
    y_pred_fair = y_true.copy()
    audit = audit_subgroup_fairness(
        y_true,
        y_pred_fair,
        subgroups={"city_pop_tier": groups, "gender": groups},
        attributes=("city_pop_tier", "gender"),
        min_group_size=5,
    )
    assert audit["max_fdr_range"] == 0.0
    assert audit["within_5pct_variance"] is True


def test_customer_trajectory_unlearning_scrub() -> None:
    ds = _make_separable_dataset(n_samples=40, seed=99)
    ae = LatentAutoencoder(
        continuous_dim=18,
        vocab_sizes=[15, 30, 10, 12],
        cat_embed_dim=8,
        hidden_dim=32,
        latent_dim=16,
        num_layers=1,
    )
    fm = TemporalFlowMatcher(
        TemporalVelocityNet(
            latent_dim=16, hidden_dim=32, num_layers=1, num_heads=4, time_embed_dim=16
        )
    )

    target_cc = int(ds.cc_num[0].item())
    ae_scrubbed, fm_scrubbed, report = scrub_customer_trajectory(
        ae_model=ae,
        flow_matcher=fm,
        train_dataset=ds,
        target_cc_num=target_cc,
        retain_sample_size=24,
        scrub_steps=3,
        lr=1e-3,
        damping=1e-2,
        seed=42,
    )
    assert report["target_cc_num"] == target_cc
    assert report["num_forget_windows"] > 0
    assert report["fraction_of_train_scrubbed"] < 1.0
    assert report["scrub_wall_time_seconds"] >= 0.0
    # Unlearning updates parameters in forget-ascent direction without full retrain.
    assert report["deltas"]["forget_ae_loss_delta"] > 0.0
    assert any(
        not torch.equal(p0.cpu(), p1.cpu())
        for p0, p1 in zip(ae.parameters(), ae_scrubbed.parameters())
    )
    assert any(
        not torch.equal(p0.cpu(), p1.cpu())
        for p0, p1 in zip(fm.parameters(), fm_scrubbed.parameters())
    )
