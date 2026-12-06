"""CLI runner for Stage 3 TSTR evaluation, privacy/fidelity, fairness audit, and unlearning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import load_processed_artifacts
from src.evaluation.fairness import audit_subgroup_fairness
from src.evaluation.privacy_fidelity import (
    audit_rdp_budget,
    compute_temporal_wasserstein,
    evaluate_membership_inference,
)
from src.evaluation.tstr import evaluate_tstr_regimes
from src.evaluation.unlearning import scrub_customer_trajectory
from src.models.autoencoder import LatentAutoencoder
from src.models.flow_matching import TemporalFlowMatcher, TemporalVelocityNet
from src.utils.config import load_config, resolve_device, set_seed
from src.utils.reporting import check_research_targets, save_json_report, to_json_safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 3 TSTR, privacy/fidelity, fairness, and unlearning evaluation."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast Stage 3 evaluation on existing sample artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory containing Stage 2 checkpoints and where evaluation_report.json is saved.",
    )
    parser.add_argument(
        "--target-cc-num",
        type=int,
        default=None,
        help="Specific customer cc_num to scrub during unlearning evaluation.",
    )
    return parser.parse_args()


def _load_stage2_models(
    out_dir: Path,
    metadata: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> tuple[LatentAutoencoder, TemporalFlowMatcher]:
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})

    continuous_dim = len(metadata["continuous_cols"])
    vocab_sizes = [int(metadata["vocab_sizes"][col]) for col in metadata["categorical_cols"]]
    seq_len = int(metadata.get("sequence_length", data_cfg.get("sequence_length", 32)))

    ae_model = LatentAutoencoder(
        continuous_dim=continuous_dim,
        vocab_sizes=vocab_sizes,
        cat_embed_dim=int(model_cfg.get("cat_embed_dim", 16)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        latent_dim=int(model_cfg.get("latent_dim", 64)),
        num_layers=int(model_cfg.get("ae_num_layers", 2)),
    )
    velocity_net = TemporalVelocityNet(
        latent_dim=int(model_cfg.get("latent_dim", 64)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_layers=int(model_cfg.get("num_layers", 4)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 32)),
        num_typologies=int(model_cfg.get("num_typologies", 5)),
        max_seq_len=max(seq_len, 128),
    )
    flow_matcher = TemporalFlowMatcher(
        velocity_net=velocity_net,
        sigma_min=float(model_cfg.get("sigma_min", 1e-4)),
        cfg_dropout_prob=float(model_cfg.get("cfg_dropout_prob", 0.10)),
    )

    ae_ckpt = out_dir / "autoencoder.pt"
    fm_ckpt = out_dir / "flow_matcher.pt"
    if not ae_ckpt.exists() or not fm_ckpt.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 checkpoints in {out_dir}. Run scripts/train_dp_tfm.py first."
        )

    ae_model.load_state_dict(torch.load(ae_ckpt, map_location=device, weights_only=True))
    flow_matcher.load_state_dict(torch.load(fm_ckpt, map_location=device, weights_only=True))
    return ae_model.to(device).eval(), flow_matcher.to(device).eval()


def run_evaluation_pipeline(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    smoke_test: bool = False,
    target_cc_num: int | None = None,
) -> dict[str, Any]:
    proj_cfg = config.get("project", {})
    data_cfg = config.get("data", {})
    eval_cfg = config.get("evaluation", {})

    seed = int(proj_cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(proj_cfg.get("device", "auto")))

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    out_dir = Path(output_dir or proj_cfg.get("output_dir", "outputs"))

    datasets, _, metadata = load_processed_artifacts(processed_dir)
    ae_model, flow_matcher = _load_stage2_models(out_dir, metadata, config, device)

    synth_path = out_dir / "synthetic_samples.pt"
    if not synth_path.exists():
        raise FileNotFoundError(f"Synthetic samples not found at {synth_path}")
    synthetic_samples = torch.load(synth_path, map_location="cpu", weights_only=False)

    summary_path = out_dir / "training_summary.json"
    training_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    )

    classifiers = (
        ["logistic_regression", "hist_gradient_boosting"]
        if smoke_test
        else list(eval_cfg.get("baseline_classifiers", ["logistic_regression", "random_forest", "hist_gradient_boosting"]))
    )

    tstr_raw = evaluate_tstr_regimes(
        train_dataset=datasets["train"],
        val_dataset=datasets.get("val"),
        test_dataset=datasets["test"],
        dp_tfm_synthetic=synthetic_samples,
        classifiers=classifiers,
        regimes=(
            "real_only",
            "real_plus_baseline_synthetic",
            "real_plus_dp_tfm",
            "synthetic_only",
        ),
        target_recall=float(eval_cfg.get("target_recall", 0.80)),
        seed=seed,
    )

    # Fairness audit on primary classifier predictions (Real-only vs Real+DP-TFM).
    primary_clf = classifiers[0]
    test_y = datasets["test"].window_label.numpy()
    test_subgroups = datasets["test"].subgroups
    fairness_report: dict[str, Any] = {}
    for regime_key in ("real_only", "real_plus_dp_tfm"):
        if regime_key in tstr_raw["predictions"].get(primary_clf, {}):
            y_pred = tstr_raw["predictions"][primary_clf][regime_key]["y_pred"]
            fairness_report[regime_key] = audit_subgroup_fairness(
                y_true=test_y,
                y_pred=y_pred,
                subgroups=test_subgroups,
                min_group_size=5 if smoke_test else 10,
            )

    # Temporal Wasserstein fidelity (real test vs DP-TFM synthetic).
    wasserstein_report = compute_temporal_wasserstein(
        real_continuous=datasets["test"].continuous.numpy(),
        real_mask=datasets["test"].attention_mask.numpy(),
        synth_continuous=synthetic_samples["continuous"].numpy(),
        synth_mask=synthetic_samples["attention_mask"].numpy(),
        feature_names=metadata["continuous_cols"],
    )

    # Empirical MIA benchmark (train members vs held-out test non-members).
    mia_report = evaluate_membership_inference(
        ae_model=ae_model,
        flow_matcher=flow_matcher,
        member_dataset=datasets["train"],
        nonmember_dataset=datasets["test"],
        synth_latents=synthetic_samples.get("latents"),
        max_probes=150 if smoke_test else 500,
        device=device,
        seed=seed,
    )

    rdp_report = audit_rdp_budget(training_summary)

    # Customer-trajectory scrubbing / unlearning without full retrain.
    _, _, unlearning_report = scrub_customer_trajectory(
        ae_model=ae_model,
        flow_matcher=flow_matcher,
        train_dataset=datasets["train"],
        target_cc_num=target_cc_num,
        retain_sample_size=128 if smoke_test else 256,
        scrub_steps=3,
        device=device,
        seed=seed,
    )

    rel_gain = tstr_raw["classifiers"].get(primary_clf, {}).get("relative_pr_auc_gain_pct")
    max_fdr_var = fairness_report.get("real_plus_dp_tfm", {}).get("max_fdr_range")

    report = {
        "smoke_test": bool(smoke_test),
        "primary_classifier": primary_clf,
        "tstr_utility": tstr_raw["classifiers"],
        "rdp_budget": rdp_report,
        "mia_audit": mia_report,
        "temporal_fidelity": wasserstein_report,
        "fairness_audit": fairness_report,
        "customer_unlearning": unlearning_report,
        "target_checks": check_research_targets(
            relative_pr_auc_gain_pct=rel_gain,
            composed_epsilon=rdp_report.get("composed_epsilon"),
            target_delta=rdp_report.get("target_delta"),
            mia_success_rate=mia_report.get("mia_success_rate"),
            max_fdr_variance=max_fdr_var,
        ),
    }

    save_json_report(report, out_dir / "evaluation_report.json")
    return to_json_safe(report)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    report = run_evaluation_pipeline(
        config=config,
        output_dir=args.output_dir,
        smoke_test=args.smoke_test,
        target_cc_num=args.target_cc_num,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
