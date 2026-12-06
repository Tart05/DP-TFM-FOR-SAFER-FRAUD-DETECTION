"""Unit tests and Streamlit AppTest smoke checks for Stage 4 interactive dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.dashboard_helpers import (
    build_fairness_comparison_frame,
    build_target_badge_rows,
    build_tstr_comparison_frame,
    build_typology_comparison_frame,
    list_customer_cards,
    load_dashboard_artifacts,
    run_cfg_trajectory_preview,
    run_interactive_unlearning_demo,
)


def test_graceful_missing_artifacts_handling(tmp_path: Path) -> None:
    empty_proc = tmp_path / "missing_processed"
    empty_out = tmp_path / "missing_outputs"
    bundle = load_dashboard_artifacts(
        config_path="config.yaml",
        processed_dir_override=empty_proc,
        output_dir_override=empty_out,
    )
    assert bundle["availability"]["processed_data"] is False
    assert bundle["availability"]["training_summary"] is False
    assert bundle["availability"]["evaluation_report"] is False
    assert bundle["availability"]["checkpoints"] is False
    assert bundle["runtime_checks"]["num_workers"] == 0
    assert bundle["runtime_checks"]["temporal_split"] is True

    badges = build_target_badge_rows(None, None)
    assert len(badges) == 5
    assert all(row["Status"] == "Pending" for row in badges)
    assert list_customer_cards(None) == []


def test_dashboard_helpers_on_smoke_artifacts() -> None:
    bundle = load_dashboard_artifacts("config.yaml")
    assert bundle["availability"]["processed_data"] is True
    assert bundle["availability"]["evaluation_report"] is True
    assert bundle["availability"]["checkpoints"] is True

    badges = build_target_badge_rows(bundle["evaluation_report"], bundle["training_summary"])
    assert len(badges) == 5
    assert badges[0]["Observed"] != "N/A"

    primary_clf = bundle["evaluation_report"]["primary_classifier"]
    df_tstr = build_tstr_comparison_frame(bundle["evaluation_report"], primary_clf)
    assert not df_tstr.empty
    assert "real_only" in df_tstr["Regime"].tolist()
    assert "real_plus_dp_tfm" in df_tstr["Regime"].tolist()

    df_typo = build_typology_comparison_frame(bundle["evaluation_report"], primary_clf)
    assert not df_typo.empty

    df_fair = build_fairness_comparison_frame(bundle["evaluation_report"], "city_pop_tier")
    assert not df_fair.empty

    preview = run_cfg_trajectory_preview(
        ae_model=bundle["ae_model"],
        flow_matcher=bundle["flow_matcher"],
        real_dataset=bundle["datasets"]["test"],
        synthetic_fallback=bundle["synthetic_samples"],
        feature_names=bundle["metadata"]["continuous_cols"],
        typology_name="velocity_burst",
        guidance_scale=2.5,
        num_samples=4,
        ode_solver="euler",
        ode_steps=4,
    )
    assert preview["available"] is True
    assert preview["source_mode"] == "live_cfg_generation"
    assert preview["synth_continuous"].shape[0] == 4
    assert preview["wasserstein"] is not None

    cards = list_customer_cards(bundle["datasets"]["train"], limit=5)
    assert len(cards) > 0
    unlearn = run_interactive_unlearning_demo(
        ae_model=bundle["ae_model"],
        flow_matcher=bundle["flow_matcher"],
        train_dataset=bundle["datasets"]["train"],
        target_cc_num=cards[0]["cc_num"],
        scrub_steps=1,
    )
    assert unlearn["target_cc_num"] == cards[0]["cc_num"]
    assert unlearn["num_forget_windows"] > 0


def test_streamlit_app_renders_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "DP-TFM" in at.title[0].value
