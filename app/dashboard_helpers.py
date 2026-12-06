"""Pure data-loading, formatting, CFG preview, and unlearning helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import SparkovSequenceDataset, load_processed_artifacts
from src.data.preprocessing import ID_TO_TYPOLOGY, TYPOLOGY_TO_ID
from src.evaluation.privacy_fidelity import compute_temporal_wasserstein
from src.evaluation.unlearning import scrub_customer_trajectory
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher, TemporalVelocityNet
from src.training.trainer import generate_synthetic_sequences
from src.utils.config import load_config, resolve_device, resolve_num_workers


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_dashboard_artifacts(
    config_path: str | Path = "config.yaml",
    processed_dir_override: str | Path | None = None,
    output_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Load config, processed datasets, reports, and Stage 2 checkpoints gracefully."""
    cfg_path = Path(config_path)
    config = load_config(cfg_path) if cfg_path.exists() else {}

    proj_cfg = config.get("project", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    processed_dir = Path(processed_dir_override or data_cfg.get("processed_dir", "data/processed"))
    output_dir = Path(output_dir_override or proj_cfg.get("output_dir", "outputs"))

    metadata = _read_json_if_exists(processed_dir / "metadata.json")
    training_summary = _read_json_if_exists(output_dir / "training_summary.json")
    evaluation_report = _read_json_if_exists(output_dir / "evaluation_report.json")

    datasets: dict[str, SparkovSequenceDataset] = {}
    if (processed_dir / "metadata.json").exists() and (processed_dir / "preprocessor.pkl").exists():
        try:
            datasets, _, loaded_meta = load_processed_artifacts(processed_dir)
            metadata = loaded_meta
        except Exception:
            datasets = {}

    synthetic_samples: dict[str, Any] | None = None
    synth_path = output_dir / "synthetic_samples.pt"
    if synth_path.exists():
        try:
            synthetic_samples = torch.load(synth_path, map_location="cpu", weights_only=False)
        except Exception:
            synthetic_samples = None

    checkpoint_error = None
    ae_model: LatentAutoencoder | None = None
    flow_matcher: TemporalFlowMatcher | None = None
    checkpoint_error: str | None = None
    ae_ckpt = output_dir / "autoencoder.pt"
    fm_ckpt = output_dir / "flow_matcher.pt"

    if metadata is not None and ae_ckpt.exists() and fm_ckpt.exists():
        try:
            device = resolve_device(str(proj_cfg.get("device", "auto")))
            continuous_dim = len(metadata["continuous_cols"])
            vocab_sizes = [int(metadata["vocab_sizes"][c]) for c in metadata["categorical_cols"]]
            seq_len = int(metadata.get("sequence_length", data_cfg.get("sequence_length", 32)))

            ae = LatentAutoencoder(
                continuous_dim=continuous_dim,
                vocab_sizes=vocab_sizes,
                cat_embed_dim=int(model_cfg.get("cat_embed_dim", 16)),
                hidden_dim=int(model_cfg.get("hidden_dim", 128)),
                latent_dim=int(model_cfg.get("latent_dim", 64)),
                num_layers=int(model_cfg.get("ae_num_layers", 2)),
            )
            vnet = TemporalVelocityNet(
                latent_dim=int(model_cfg.get("latent_dim", 64)),
                hidden_dim=int(model_cfg.get("hidden_dim", 128)),
                num_layers=int(model_cfg.get("num_layers", 4)),
                num_heads=int(model_cfg.get("num_heads", 4)),
                time_embed_dim=int(model_cfg.get("time_embed_dim", 32)),
                num_typologies=int(model_cfg.get("num_typologies", 5)),
                max_seq_len=max(seq_len, 128),
            )
            fm = TemporalFlowMatcher(
                velocity_net=vnet,
                sigma_min=float(model_cfg.get("sigma_min", 1e-4)),
                cfg_dropout_prob=float(model_cfg.get("cfg_dropout_prob", 0.10)),
            )
            ae.load_state_dict(torch.load(ae_ckpt, map_location=device, weights_only=True))
            fm.load_state_dict(torch.load(fm_ckpt, map_location=device, weights_only=True))
            ae_model = ae.to(device).eval()
            flow_matcher = fm.to(device).eval()
        except Exception as exc:
            checkpoint_error = f"{type(exc).__name__}: {exc}"
            ae_model = None
            flow_matcher = None

    safe_workers = resolve_num_workers(train_cfg.get("num_workers", 0))
    return {
        "config": config,
        "processed_dir": str(processed_dir),
        "output_dir": str(output_dir),
        "metadata": metadata,
        "datasets": datasets,
        "training_summary": training_summary,
        "evaluation_report": evaluation_report,
        "synthetic_samples": synthetic_samples,
        "ae_model": ae_model,
        "flow_matcher": flow_matcher,
        "checkpoint_error": checkpoint_error,
        "availability": {
            "processed_data": bool(metadata is not None and "train" in datasets),
            "training_summary": training_summary is not None,
            "evaluation_report": evaluation_report is not None,
            "synthetic_samples": synthetic_samples is not None,
            "checkpoints": ae_model is not None and flow_matcher is not None,
        },
        "runtime_checks": {
            "num_workers": safe_workers,
            "temporal_split": bool(data_cfg.get("temporal_split", True)),
            "normalization": str(model_cfg.get("normalization", "layer_norm")),
            "dropout": float(model_cfg.get("dropout", 0.0)),
        },
    }


def build_target_badge_rows(
    evaluation_report: dict[str, Any] | None,
    training_summary: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Build structured target-vs-observed status rows for the executive dashboard."""
    priv = (
        evaluation_report.get("rdp_budget", {})
        if evaluation_report
        else (training_summary.get("privacy", {}) if training_summary else {})
    )
    eps = priv.get("composed_epsilon")
    delta = priv.get("target_delta")

    mia = evaluation_report.get("mia_audit", {}) if evaluation_report else {}
    mia_rate = mia.get("mia_success_rate")

    primary_clf = evaluation_report.get("primary_classifier") if evaluation_report else None
    rel_gain = None
    if evaluation_report and primary_clf:
        rel_gain = (
            evaluation_report.get("tstr_utility", {})
            .get(primary_clf, {})
            .get("relative_pr_auc_gain_pct")
        )

    fdr_range = None
    if evaluation_report:
        fairness = evaluation_report.get("fairness_audit", {})
        dp_fair = fairness.get("real_plus_dp_tfm", {})
        # Prefer city_pop_tier / velocity_tier if present, alongside overall max.
        fdr_range = dp_fair.get("max_fdr_range")

    def _status(cond: bool | None) -> str:
        if cond is None:
            return "Pending"
        return "Met" if cond else "Needs Tuning"

    return [
        {
            "Dimension": "Privacy (RDP Epsilon)",
            "Target": "<= 1.0",
            "Observed": f"{eps:.4f}" if eps is not None else "N/A",
            "Status": _status(eps <= 1.0 if eps is not None else None),
        },
        {
            "Dimension": "Privacy (Delta)",
            "Target": "< 1e-5",
            "Observed": f"{delta:.1e}" if delta is not None else "N/A",
            "Status": _status(delta < 1e-5 if delta is not None else None),
        },
        {
            "Dimension": "Empirical MIA Success",
            "Target": "<= 52.0%",
            "Observed": f"{mia_rate * 100:.2f}%" if mia_rate is not None else "N/A",
            "Status": _status(mia_rate <= 0.52 if mia_rate is not None else None),
        },
        {
            "Dimension": "Utility (PR-AUC Gain)",
            "Target": "> +10.0%",
            "Observed": f"{rel_gain:+.2f}%" if rel_gain is not None else "N/A",
            "Status": _status(rel_gain > 10.0 if rel_gain is not None else None),
        },
        {
            "Dimension": "Fairness (Max FDR Range)",
            "Target": "<= 5.0%",
            "Observed": f"{fdr_range * 100:.2f}%" if fdr_range is not None else "N/A",
            "Status": _status(fdr_range <= 0.05 if fdr_range is not None else None),
        },
    ]


def build_tstr_comparison_frame(
    evaluation_report: dict[str, Any],
    classifier_name: str,
) -> pd.DataFrame:
    """Create a comparison DataFrame across training regimes for a given classifier."""
    clf_data = evaluation_report.get("tstr_utility", {}).get(classifier_name, {})
    rows = []
    for regime in (
        "real_only",
        "real_plus_baseline_synthetic",
        "real_plus_dp_tfm",
        "synthetic_only",
    ):
        stats = clf_data.get(regime)
        if not stats or stats.get("skipped"):
            continue
        rows.append(
            {
                "Regime": regime,
                "PR-AUC": float(stats.get("pr_auc", 0.0)),
                "ROC-AUC": float(stats.get("roc_auc", 0.0)),
                "F1": float(stats.get("f1", 0.0)),
                "Precision@Recall": float(stats.get("precision_at_recall", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_typology_comparison_frame(
    evaluation_report: dict[str, Any],
    classifier_name: str,
) -> pd.DataFrame:
    """Create a per-typology PR-AUC table comparing Real-only vs Real+DP-TFM."""
    clf_data = evaluation_report.get("tstr_utility", {}).get(classifier_name, {})
    real_typos = clf_data.get("real_only", {}).get("rare_typologies", {})
    base_typos = clf_data.get("real_plus_baseline_synthetic", {}).get("rare_typologies", {})
    dp_typos = clf_data.get("real_plus_dp_tfm", {}).get("rare_typologies", {})
    gains = clf_data.get("rare_typology_pr_auc_gain_pct", {})

    rows = []
    for tid, tname in ID_TO_TYPOLOGY.items():
        if tid == 0:
            continue
        if tname not in real_typos and tname not in dp_typos:
            continue
        rows.append(
            {
                "Typology": tname,
                "Test Count": int(real_typos.get(tname, dp_typos.get(tname, {})).get("count", 0)),
                "Real-only PR-AUC": float(real_typos.get(tname, {}).get("pr_auc", 0.0)),
                "Baseline-aug PR-AUC": float(base_typos.get(tname, {}).get("pr_auc", 0.0)),
                "DP-TFM-aug PR-AUC": float(dp_typos.get(tname, {}).get("pr_auc", 0.0)),
                "Relative Gain (%)": float(gains.get(tname, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_fairness_comparison_frame(
    evaluation_report: dict[str, Any],
    attribute: str,
) -> pd.DataFrame:
    """Build a subgroup FDR/FPR/Recall table comparing Real-only vs Real+DP-TFM."""
    fairness = evaluation_report.get("fairness_audit", {})
    real_strata = fairness.get("real_only", {}).get("attributes", {}).get(attribute, {}).get("strata", {})
    dp_strata = fairness.get("real_plus_dp_tfm", {}).get("attributes", {}).get(attribute, {}).get("strata", {})

    all_keys = sorted(set(real_strata.keys()) | set(dp_strata.keys()))
    rows = []
    for key in all_keys:
        r_s = real_strata.get(key, {})
        d_s = dp_strata.get(key, {})
        rows.append(
            {
                "Stratum": key,
                "Count": int(d_s.get("count", r_s.get("count", 0))),
                "Positives": int(d_s.get("positives", r_s.get("positives", 0))),
                "Real-only FDR": float(r_s.get("fdr", 0.0)),
                "DP-TFM FDR": float(d_s.get("fdr", 0.0)),
                "Real-only FPR": float(r_s.get("fpr", 0.0)),
                "DP-TFM FPR": float(d_s.get("fpr", 0.0)),
                "DP-TFM Recall": float(d_s.get("recall", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def run_cfg_trajectory_preview(
    ae_model: LatentAutoencoder | None,
    flow_matcher: TemporalFlowMatcher | None,
    real_dataset: SparkovSequenceDataset | None,
    synthetic_fallback: dict[str, Any] | None,
    feature_names: list[str],
    typology_name: str = "velocity_burst",
    guidance_scale: float = 2.0,
    num_samples: int = 16,
    ode_solver: str = "euler",
    ode_steps: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate live CFG-guided synthetic trajectories and compare temporal dynamics against real."""
    typology_id = int(TYPOLOGY_TO_ID.get(typology_name, 0))
    seq_len = int(real_dataset.continuous.shape[1]) if real_dataset is not None else 32

    if ae_model is not None and flow_matcher is not None:
        dev = next(flow_matcher.parameters()).device
        synth = generate_synthetic_sequences(
            ae_model=ae_model,
            flow_matcher=flow_matcher,
            num_samples=int(num_samples),
            seq_len=seq_len,
            typology_ids=typology_id,
            guidance_scale=float(guidance_scale),
            ode_solver=ode_solver,
            ode_steps=int(ode_steps),
            device=dev,
            seed=int(seed),
        )
        source_mode = "live_cfg_generation"
    elif synthetic_fallback is not None:
        t_ids = synthetic_fallback["typology_ids"].numpy()
        match = np.flatnonzero(t_ids == typology_id)
        if len(match) == 0:
            match = np.arange(len(t_ids))
        chosen = match[: int(num_samples)]
        synth = {
            "continuous": synthetic_fallback["continuous"][chosen],
            "categorical": synthetic_fallback["categorical"][chosen],
            "attention_mask": synthetic_fallback["attention_mask"][chosen],
            "typology_ids": synthetic_fallback["typology_ids"][chosen],
        }
        source_mode = "cached_synthetic_samples"
    else:
        return {"available": False, "reason": "No Stage 2 checkpoints or cached synthetic samples found."}

    synth_cont = synth["continuous"].numpy()
    synth_mask = synth["attention_mask"].numpy()

    if real_dataset is not None and len(real_dataset) > 0:
        real_typos = real_dataset.window_typology.numpy()
        real_match = np.flatnonzero(real_typos == typology_id)
        if len(real_match) < 2:
            real_match = np.arange(min(len(real_dataset), 200))
        else:
            real_match = real_match[:200]

        real_cont = real_dataset.continuous[real_match].numpy()
        real_mask = real_dataset.attention_mask[real_match].numpy()

        wasserstein = compute_temporal_wasserstein(
            real_continuous=real_cont,
            real_mask=real_mask,
            synth_continuous=synth_cont,
            synth_mask=synth_mask,
            feature_names=feature_names,
        )
    else:
        real_cont = None
        real_mask = None
        wasserstein = None

    return {
        "available": True,
        "source_mode": source_mode,
        "typology_name": typology_name,
        "guidance_scale": float(guidance_scale),
        "synth_continuous": synth_cont,
        "synth_mask": synth_mask,
        "real_continuous": real_cont,
        "real_mask": real_mask,
        "wasserstein": wasserstein,
    }


def list_customer_cards(dataset: SparkovSequenceDataset | None, limit: int = 30) -> list[dict[str, int]]:
    """List top customer cards by window count for the interactive unlearning selector."""
    if dataset is None or len(dataset) == 0:
        return []
    cc_arr = dataset.cc_num.detach().cpu().numpy()
    labels = dataset.window_label.detach().cpu().numpy()
    unique_cards, counts = np.unique(cc_arr, return_counts=True)
    order = np.argsort(-counts)[:limit]
    items = []
    for idx in order:
        card = int(unique_cards[idx])
        fraud_wins = int(np.sum(labels[cc_arr == card]))
        items.append(
            {
                "cc_num": card,
                "windows": int(counts[idx]),
                "fraud_windows": fraud_wins,
            }
        )
    return items


def run_interactive_unlearning_demo(
    ae_model: LatentAutoencoder,
    flow_matcher: TemporalFlowMatcher,
    train_dataset: SparkovSequenceDataset,
    target_cc_num: int,
    scrub_steps: int = 3,
    lr: float = 5e-4,
) -> dict[str, Any]:
    """Execute Fisher-damped customer-trajectory scrubbing for the Streamlit UI."""
    device = next(flow_matcher.parameters()).device
    _, _, report = scrub_customer_trajectory(
        ae_model=ae_model,
        flow_matcher=flow_matcher,
        train_dataset=train_dataset,
        target_cc_num=int(target_cc_num),
        retain_sample_size=128,
        scrub_steps=int(scrub_steps),
        lr=float(lr),
        device=device,
        seed=42,
    )
    return report
