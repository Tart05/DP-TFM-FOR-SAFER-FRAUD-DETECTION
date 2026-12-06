"""Privacy (MIA & Rényi DP) and temporal Wasserstein fidelity evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset import SparkovSequenceDataset
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher
from src.training.trainer import compute_ae_step_loss

DEFAULT_TEMPORAL_FEATURES: tuple[str, ...] = (
    "log_amt",
    "log_dt",
    "tx_count_1h_log",
    "tx_count_24h_log",
    "amt_sum_24h_log",
    "amt_ratio_log",
)


def compute_temporal_wasserstein(
    real_continuous: np.ndarray,
    real_mask: np.ndarray,
    synth_continuous: np.ndarray,
    synth_mask: np.ndarray,
    feature_names: Sequence[str],
    target_features: Sequence[str] = DEFAULT_TEMPORAL_FEATURES,
) -> dict[str, Any]:
    """Compute 1D Wasserstein distances on masked step marginals and temporal step deltas."""
    r_cont = np.asarray(real_continuous, dtype=np.float64)
    r_mask = np.asarray(real_mask, dtype=np.float64) > 0.5
    s_cont = np.asarray(synth_continuous, dtype=np.float64)
    s_mask = np.asarray(synth_mask, dtype=np.float64) > 0.5

    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    step_distances: dict[str, float] = {}
    diff_distances: dict[str, float] = {}

    r_pair_mask = r_mask[:, 1:] & r_mask[:, :-1]
    s_pair_mask = s_mask[:, 1:] & s_mask[:, :-1]

    for feat in target_features:
        if feat not in name_to_idx:
            continue
        idx = name_to_idx[feat]

        r_vals = r_cont[:, :, idx][r_mask]
        s_vals = s_cont[:, :, idx][s_mask]
        if len(r_vals) > 0 and len(s_vals) > 0:
            step_distances[feat] = float(wasserstein_distance(r_vals, s_vals))

        r_diffs = (r_cont[:, 1:, idx] - r_cont[:, :-1, idx])[r_pair_mask]
        s_diffs = (s_cont[:, 1:, idx] - s_cont[:, :-1, idx])[s_pair_mask]
        if len(r_diffs) > 0 and len(s_diffs) > 0:
            diff_distances[feat] = float(wasserstein_distance(r_diffs, s_diffs))

    mean_step = float(np.mean(list(step_distances.values()))) if step_distances else 0.0
    mean_diff = float(np.mean(list(diff_distances.values()))) if diff_distances else 0.0
    combined = 0.5 * (mean_step + mean_diff)

    return {
        "step_wasserstein": step_distances,
        "temporal_diff_wasserstein": diff_distances,
        "mean_step_wasserstein": mean_step,
        "mean_diff_wasserstein": mean_diff,
        "mean_temporal_wasserstein": float(combined),
    }


@torch.no_grad()
def compute_mia_signals(
    ae_model: LatentAutoencoder,
    flow_matcher: TemporalFlowMatcher,
    dataset: SparkovSequenceDataset,
    indices: np.ndarray,
    synth_latents: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> np.ndarray:
    """Compute per-sequence membership signals: `[ae_recon_mse, fm_vel_mse, nn_latent_dist]`."""
    dev = torch.device(device)
    ae_model = ae_model.to(dev).eval()
    flow_matcher = flow_matcher.to(dev).eval()

    idx_tensor = torch.as_tensor(indices, dtype=torch.long)
    cont = dataset.continuous[idx_tensor].to(dev)
    cat = dataset.categorical[idx_tensor].to(dev)
    mask = dataset.attention_mask[idx_tensor].to(dev)
    typology = dataset.window_typology[idx_tensor].to(dev)

    bsz = cont.shape[0]
    valid_per_sample = mask.sum(dim=1).clamp(min=1.0)

    z, cont_hat, _ = ae_model(cont, cat, attention_mask=mask)
    ae_mse = (((cont_hat - cont) ** 2).mean(dim=-1) * mask).sum(dim=1) / valid_per_sample

    # Deterministic mid-trajectory velocity error probe across three flow times.
    gen = torch.Generator(device=dev).manual_seed(seed)
    z_0 = torch.randn(z.shape, dtype=z.dtype, device=dev, generator=gen) * mask.unsqueeze(-1)
    one_minus_sigma = 1.0 - flow_matcher.sigma_min
    target_v = (z - one_minus_sigma * z_0) * mask.unsqueeze(-1)

    vel_err_accum = torch.zeros((bsz,), dtype=z.dtype, device=dev)
    probe_times = (0.25, 0.50, 0.75)
    for t_val in probe_times:
        t_tensor = torch.full((bsz,), t_val, dtype=z.dtype, device=dev)
        z_t = (1.0 - one_minus_sigma * t_val) * z_0 + t_val * z
        pred_v = flow_matcher(z_t, t_tensor, typology, attention_mask=mask)
        step_err = ((pred_v - target_v) ** 2).mean(dim=-1) * mask
        vel_err_accum = vel_err_accum + (step_err.sum(dim=1) / valid_per_sample)
    fm_mse = vel_err_accum / float(len(probe_times))

    # Nearest-neighbor latent distance to synthetic pool.
    pooled_real = (z * mask.unsqueeze(-1)).sum(dim=1) / valid_per_sample.unsqueeze(-1)
    if synth_latents is not None and synth_latents.shape[0] > 0:
        s_lat = synth_latents.to(dev)
        pooled_synth = s_lat.mean(dim=1)
        dists = torch.cdist(pooled_real, pooled_synth, p=2)
        nn_dist = dists.min(dim=1).values
    else:
        nn_dist = torch.norm(pooled_real, dim=1)

    return torch.stack([ae_mse, fm_mse, nn_dist], dim=1).cpu().numpy()


def evaluate_membership_inference(
    ae_model: LatentAutoencoder,
    flow_matcher: TemporalFlowMatcher,
    member_dataset: SparkovSequenceDataset,
    nonmember_dataset: SparkovSequenceDataset,
    synth_latents: torch.Tensor | None = None,
    max_probes: int = 500,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Run a balanced 50/50 empirical Membership Inference Attack (MIA) benchmark."""
    rng = np.random.default_rng(seed)
    n_probe = min(len(member_dataset), len(nonmember_dataset), int(max_probes))
    if n_probe < 4:
        raise ValueError("Need at least 4 samples in both member and non-member datasets for MIA.")

    mem_idx = rng.choice(len(member_dataset), size=n_probe, replace=False)
    non_idx = rng.choice(len(nonmember_dataset), size=n_probe, replace=False)

    mem_feats = compute_mia_signals(
        ae_model, flow_matcher, member_dataset, mem_idx, synth_latents=synth_latents, device=device, seed=seed
    )
    non_feats = compute_mia_signals(
        ae_model, flow_matcher, nonmember_dataset, non_idx, synth_latents=synth_latents, device=device, seed=seed
    )

    x_all = np.concatenate([mem_feats, non_feats], axis=0)
    y_all = np.concatenate([np.ones(n_probe, dtype=np.int64), np.zeros(n_probe, dtype=np.int64)])

    x_tr, x_te, y_tr, y_te = train_test_split(
        x_all, y_all, test_size=0.5, random_state=seed, stratify=y_all
    )

    attack_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    attack_clf.fit(x_tr, y_tr)
    y_pred = attack_clf.predict(x_te)
    y_prob = attack_clf.predict_proba(x_te)[:, 1]

    mia_acc = float(accuracy_score(y_te, y_pred))
    mia_auc = float(roc_auc_score(y_te, y_prob))
    return {
        "num_probes_per_class": int(n_probe),
        "mia_success_rate": mia_acc,
        "mia_roc_auc": mia_auc,
        "within_target_52pct": bool(mia_acc <= 0.52),
        "mean_member_ae_mse": float(mem_feats[:, 0].mean()),
        "mean_nonmember_ae_mse": float(non_feats[:, 0].mean()),
        "mean_member_fm_mse": float(mem_feats[:, 1].mean()),
        "mean_nonmember_fm_mse": float(non_feats[:, 1].mean()),
    }


def audit_rdp_budget(training_summary: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize and validate Rényi DP privacy metrics from Stage 2 training output."""
    if not training_summary or not training_summary.get("dp_enabled"):
        return {
            "dp_enabled": False,
            "composed_epsilon": None,
            "target_delta": None,
            "epsilon_le_1": None,
            "delta_lt_1e_5": None,
        }

    priv = training_summary.get("privacy", {})
    eps = priv.get("composed_epsilon")
    delta = priv.get("target_delta")
    return {
        "dp_enabled": True,
        "accountant": priv.get("accountant", "rdp"),
        "stage_epsilons": priv.get("stage_epsilons", {}),
        "composed_epsilon": float(eps) if eps is not None else None,
        "target_delta": float(delta) if delta is not None else None,
        "epsilon_le_1": bool(eps <= 1.0) if eps is not None else None,
        "delta_lt_1e_5": bool(delta < 1e-5) if delta is not None else None,
    }
