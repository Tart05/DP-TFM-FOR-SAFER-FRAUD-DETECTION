"""Interactive Streamlit Pitch & Research Dashboard for DP-TFM Fraud Detection."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Ensure matplotlib has a writable config directory on sandboxed Windows environments.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "mpl_dp_tfm_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


@st.cache_resource(show_spinner="Loading DP-TFM artifacts...")
def get_cached_artifacts(config_path: str) -> dict:
    return load_dashboard_artifacts(config_path=config_path)


def _render_sidebar(bundle: dict) -> None:
    st.sidebar.header("Pipeline & Environment")
    avail = bundle["availability"]
    checks = bundle["runtime_checks"]

    st.sidebar.markdown("**Artifact Availability**")
    st.sidebar.write(f"- Processed data: {'Ready' if avail['processed_data'] else 'Missing'}")
    st.sidebar.write(f"- Training summary: {'Ready' if avail['training_summary'] else 'Missing'}")
    st.sidebar.write(f"- Evaluation report: {'Ready' if avail['evaluation_report'] else 'Missing'}")
    ckpt_status = "Ready" if avail["checkpoints"] else ("Failed" if bundle.get("checkpoint_error") else "Missing")
    st.sidebar.write(f"- Model checkpoints: {ckpt_status}")
    if bundle.get("checkpoint_error"):
        st.sidebar.error(f"Checkpoint load error: {bundle['checkpoint_error']}")

    st.sidebar.markdown("**Safety & DP Constraints**")
    st.sidebar.write(f"- `temporal_split`: `{checks['temporal_split']}`")
    st.sidebar.write(f"- `num_workers`: `{checks['num_workers']}`")
    st.sidebar.write(f"- `normalization`: `{checks['normalization']}`")
    st.sidebar.write(f"- `dropout`: `{checks['dropout']}`")

    with st.sidebar.expander("CLI Quick Commands"):
        st.code(
            ".\\.venv\\Scripts\\python.exe scripts/preprocess.py --sample\n"
            ".\\.venv\\Scripts\\python.exe scripts/train_dp_tfm.py --smoke-test\n"
            ".\\.venv\\Scripts\\python.exe scripts/evaluate_dp_tfm.py --smoke-test",
            language="powershell",
        )


def _render_overview_tab(bundle: dict) -> None:
    st.subheader("Differentially Private Temporal Flow Matching (DP-TFM)")
    st.markdown(
        """**Core Architecture (`LayerNorm`, `dropout=0.0`, Windows `num_workers=0`):**
1. **Chronological Customer Histories (`src/data/`)**: Sparkov transactions grouped by `cc_num`, strictly ordered by `unix_time` with causal inter-arrival deltas (`dt`), rolling 1h/24h velocity bursts, and demographic/geographic fairness proxies.
2. **Latent Autoencoder (`src/models/autoencoder.py`)**: Maps mixed continuous + categorical sequences into a smooth continuous latent space with masked reconstruction.
3. **Optimal-Transport Flow Matching + CFG (`src/models/flow_matching.py`)**: AdaLN-conditioned Temporal Transformer predicting deterministic velocity fields, steered by fraud typology (`legit`, `velocity_burst`, `amount_spike`, `geo_anomaly`, `other_fraud`) with tunable guidance weight `w`.
4. **Opacus DP-SGD & Rényi DP (`src/privacy/`)**: Per-sample gradient clipping and Gaussian noise calibrated to epsilon <= 1.0, delta < 1e-5.
5. **Evaluation & Governance (`src/evaluation/`)**: TSTR utility (PR-AUC), empirical MIA, temporal Wasserstein fidelity, subgroup FDR parity, and Fisher-damped customer-trajectory unlearning."""
    )

    eval_report = bundle["evaluation_report"]
    train_summary = bundle["training_summary"]
    metadata = bundle["metadata"]

    st.markdown("### Project Targets & Live Status")
    badge_rows = build_target_badge_rows(eval_report, train_summary)
    cols = st.columns(len(badge_rows))
    for col, row in zip(cols, badge_rows):
        col.metric(label=row["Dimension"], value=row["Observed"], delta=f"{row['Status']} ({row['Target']})")
    st.dataframe(pd.DataFrame(badge_rows), use_container_width=True, hide_index=True)

    st.markdown("### DP-SGD Training Curves")
    if train_summary:
        fm_hist = train_summary.get("flow_matching_history", {})
        ae_hist = train_summary.get("autoencoder_history", {})
        if fm_hist.get("train_loss") or ae_hist.get("train_loss"):
            fig, ax = plt.subplots(figsize=(10, 3.4))
            if fm_hist.get("train_loss"):
                ax.plot(fm_hist["train_loss"], marker="o", label="FM Train Loss")
            if fm_hist.get("val_loss"):
                ax.plot(fm_hist["val_loss"], marker="s", label="FM Val Loss")
            if ae_hist.get("train_loss"):
                ax.plot(ae_hist["train_loss"], linestyle="--", marker="^", label="AE Train Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title("Autoencoder & Flow Matching Loss")
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Training summary contains no loss curves yet.")
    else:
        st.info("Run `scripts/train_dp_tfm.py --smoke-test` to inspect training curves.")

    st.markdown("### Processed Dataset Splits")
    if metadata and "splits" in metadata:
        split_rows = []
        for sname, sdata in metadata["splits"].items():
            split_rows.append(
                {
                    "Split": sname,
                    "Transactions": sdata.get("num_transactions", 0),
                    "Cards": sdata.get("num_cards", 0),
                    "Windows": sdata.get("num_windows", 0),
                    "Window Fraud Rate": f"{sdata.get('window_any_fraud_rate', 0.0) * 100:.2f}%",
                    "Unix Time Range": f"{sdata.get('min_unix_time')} .. {sdata.get('max_unix_time')}",
                }
            )
        st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Run `scripts/preprocess.py --sample` to generate `data/processed/metadata.json`.")


def _render_tstr_tab(bundle: dict) -> None:
    st.subheader("TSTR & Rare-Fraud Typology Utility")
    eval_report = bundle["evaluation_report"]
    if not eval_report or not eval_report.get("tstr_utility"):
        st.warning("Evaluation report not found. Run `scripts/evaluate_dp_tfm.py --smoke-test` first.")
        return

    tstr = eval_report["tstr_utility"]
    classifiers = list(tstr.keys())
    selected_clf = st.selectbox("Downstream Scikit-learn Classifier", classifiers, index=0)

    clf_data = tstr[selected_clf]
    rel_gain = clf_data.get("relative_pr_auc_gain_pct")
    real_pr = clf_data.get("real_only", {}).get("pr_auc")
    dp_pr = clf_data.get("real_plus_dp_tfm", {}).get("pr_auc")

    m1, m2, m3 = st.columns(3)
    m1.metric("Real-Only PR-AUC", f"{real_pr:.4f}" if real_pr is not None else "N/A")
    m2.metric("Real + DP-TFM PR-AUC", f"{dp_pr:.4f}" if dp_pr is not None else "N/A")
    m3.metric(
        "Relative PR-AUC Gain",
        f"{rel_gain:+.2f}%" if rel_gain is not None else "N/A",
        delta="Target > +10%",
    )

    df_regimes = build_tstr_comparison_frame(eval_report, selected_clf)
    st.markdown("#### Multi-Regime Benchmark")
    if not df_regimes.empty:
        fig, ax = plt.subplots(figsize=(10, 3.4))
        x = np.arange(len(df_regimes))
        width = 0.25
        ax.bar(x - width, df_regimes["PR-AUC"], width, label="PR-AUC")
        ax.bar(x, df_regimes["F1"], width, label="F1")
        ax.bar(x + width, df_regimes["Precision@Recall"], width, label="Prec@Recall")
        ax.set_xticks(x)
        ax.set_xticklabels(df_regimes["Regime"], rotation=15, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{selected_clf} — Regime Comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.dataframe(df_regimes, use_container_width=True, hide_index=True)

    st.markdown("#### Rare Fraud Typology Breakdown")
    df_typo = build_typology_comparison_frame(eval_report, selected_clf)
    if not df_typo.empty:
        st.dataframe(df_typo, use_container_width=True, hide_index=True)
    else:
        st.info("No rare-typology breakdown available in the current evaluation report.")


def _render_cfg_tab(bundle: dict) -> None:
    st.subheader("Classifier-Free Guidance (CFG) & Sequence Explorer")
    metadata = bundle["metadata"]
    if not metadata:
        st.warning("Processed metadata missing. Run `scripts/preprocess.py --sample` first.")
        return

    feature_names = list(metadata.get("continuous_cols", []))
    default_w = float(bundle["config"].get("model", {}).get("cfg_guidance_scale", 2.0))

    c1, c2, c3, c4, c5 = st.columns(5)
    typology_name = c1.selectbox(
        "Target Typology",
        ["velocity_burst", "amount_spike", "geo_anomaly", "other_fraud", "legit"],
        index=0,
    )
    guidance_scale = c2.slider("CFG Scale (w)", min_value=0.0, max_value=5.0, value=default_w, step=0.25)
    ode_solver = c3.selectbox("ODE Solver", ["euler", "midpoint", "rk4"], index=0)
    ode_steps = c4.slider("ODE Steps", min_value=5, max_value=50, value=15, step=5)
    num_samples = c5.slider("Samples", min_value=4, max_value=32, value=12, step=4)

    candidate_feats = [f for f in ("log_amt", "log_dt", "tx_count_1h_log", "tx_count_24h_log", "amt_sum_24h_log", "amt_ratio_log") if f in feature_names]
    selected_feat = st.selectbox("Sequence Feature to Inspect", candidate_feats or feature_names, index=0)

    preview = run_cfg_trajectory_preview(
        ae_model=bundle["ae_model"],
        flow_matcher=bundle["flow_matcher"],
        real_dataset=bundle["datasets"].get("test"),
        synthetic_fallback=bundle["synthetic_samples"],
        feature_names=feature_names,
        typology_name=typology_name,
        guidance_scale=guidance_scale,
        num_samples=num_samples,
        ode_solver=ode_solver,
        ode_steps=ode_steps,
    )

    if not preview["available"]:
        st.warning(preview["reason"])
        return

    st.caption(
        f"Source: `{preview['source_mode']}` | Typology: `{typology_name}` | Guidance `w = {guidance_scale:.2f}`"
    )

    feat_idx = feature_names.index(selected_feat)
    s_cont = preview["synth_continuous"]
    s_mask = preview["synth_mask"] > 0.5
    r_cont = preview["real_continuous"]
    r_mask = preview["real_mask"] > 0.5 if preview["real_mask"] is not None else None

    col_left, col_right = st.columns(2)
    with col_left:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        steps = np.arange(s_cont.shape[1])
        s_mean = np.mean(s_cont[:, :, feat_idx], axis=0)
        s_std = np.std(s_cont[:, :, feat_idx], axis=0)
        ax.plot(steps, s_mean, label="DP-TFM Synthetic Mean", color="#1f77b4", linewidth=2)
        ax.fill_between(steps, s_mean - s_std, s_mean + s_std, color="#1f77b4", alpha=0.2)

        if r_cont is not None and r_mask is not None:
            r_vals = np.where(r_mask, r_cont[:, :, feat_idx], np.nan)
            r_mean = np.nanmean(r_vals, axis=0)
            ax.plot(steps, r_mean, label="Real Sparkov Mean", color="#d62728", linestyle="--", linewidth=2)

        ax.set_xlabel("Sequence Step (chronological)")
        ax.set_ylabel(selected_feat)
        ax.set_title(f"Trajectory Dynamics — {selected_feat}")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        s_flat = s_cont[:, :, feat_idx][s_mask]
        ax.hist(s_flat, bins=25, density=True, alpha=0.55, label="DP-TFM Synthetic")
        if r_cont is not None and r_mask is not None:
            r_flat = r_cont[:, :, feat_idx][r_mask]
            ax.hist(r_flat, bins=25, density=True, alpha=0.45, label="Real Sparkov")
        ax.set_xlabel(selected_feat)
        ax.set_ylabel("Density")
        ax.set_title(f"Marginal Distribution — {selected_feat}")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    w_stats = preview.get("wasserstein")
    if w_stats:
        st.markdown("#### Live Temporal Wasserstein Fidelity")
        w1, w2, w3 = st.columns(3)
        w1.metric("Mean Step Wasserstein", f"{w_stats['mean_step_wasserstein']:.4f}")
        w2.metric("Mean Diff Wasserstein", f"{w_stats['mean_diff_wasserstein']:.4f}")
        w3.metric("Combined Temporal Wasserstein", f"{w_stats['mean_temporal_wasserstein']:.4f}")


def _render_privacy_fairness_unlearning_tab(bundle: dict) -> None:
    st.subheader("Privacy Budget, Subgroup Fairness (FDR) & Customer Unlearning")
    eval_report = bundle["evaluation_report"]

    col_priv, col_mia = st.columns(2)
    with col_priv:
        st.markdown("#### Rényi Differential Privacy (RDP)")
        if eval_report and "rdp_budget" in eval_report:
            rdp = eval_report["rdp_budget"]
            st.json(rdp)
        elif bundle["training_summary"]:
            st.json(bundle["training_summary"].get("privacy", {}))
        else:
            st.info("No RDP accounting summary available yet.")

    with col_mia:
        st.markdown("#### Empirical Membership Inference (MIA)")
        if eval_report and "mia_audit" in eval_report:
            st.json(eval_report["mia_audit"])
        else:
            st.info("Run `scripts/evaluate_dp_tfm.py --smoke-test` to inspect MIA results.")

    st.markdown("### Subgroup False Discovery Rate (FDR) Parity")
    if eval_report and "fairness_audit" in eval_report:
        fairness = eval_report["fairness_audit"]
        avail_attrs = list(fairness.get("real_plus_dp_tfm", {}).get("attributes", {}).keys())
        if avail_attrs:
            attr = st.selectbox("Audit Subgroup Attribute", avail_attrs, index=0)
            df_fair = build_fairness_comparison_frame(eval_report, attr)

            real_range = fairness.get("real_only", {}).get("attributes", {}).get(attr, {}).get("fdr_range", 0.0)
            dp_range = fairness.get("real_plus_dp_tfm", {}).get("attributes", {}).get(attr, {}).get("fdr_range", 0.0)
            f1, f2 = st.columns(2)
            f1.metric(f"{attr} FDR Range (Real-only)", f"{real_range * 100:.2f}%")
            f2.metric(f"{attr} FDR Range (Real + DP-TFM)", f"{dp_range * 100:.2f}%", delta=f"{(dp_range - real_range) * 100:+.2f}%")

            dp_fair = fairness.get("real_plus_dp_tfm", {})
            if "skipped_strata" in dp_fair:
                min_samples = dp_fair.get("min_samples", 30)
                st.caption(
                    f"Headline max FDR range skips strata with < {min_samples} samples "
                    f"({dp_fair['skipped_strata']} strata skipped across attributes)."
                )

            if not df_fair.empty:
                fig, ax = plt.subplots(figsize=(10, 3.5))
                x = np.arange(len(df_fair))
                w = 0.35
                ax.bar(x - w / 2, df_fair["Real-only FDR"], w, label="Real-only FDR")
                ax.bar(x + w / 2, df_fair["DP-TFM FDR"], w, label="DP-TFM FDR")
                ax.set_xticks(x)
                ax.set_xticklabels(df_fair["Stratum"], rotation=25, ha="right")
                ax.set_ylabel("False Discovery Rate")
                ax.set_title(f"Subgroup FDR by {attr}")
                ax.legend()
                ax.grid(axis="y", alpha=0.25)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            st.dataframe(df_fair, use_container_width=True, hide_index=True)
    else:
        st.info("Run `scripts/evaluate_dp_tfm.py --smoke-test` to inspect fairness audits.")

    st.markdown("### Customer-Trajectory Unlearning (Zero-Retrain Scrubbing)")
    train_ds = bundle["datasets"].get("train")
    if bundle["ae_model"] is not None and bundle["flow_matcher"] is not None and train_ds is not None:
        cards = list_customer_cards(train_ds, limit=25)
        card_options = {
            f"{c['cc_num']} ({c['windows']} windows, {c['fraud_windows']} fraud)": c["cc_num"]
            for c in cards
        }
        u1, u2 = st.columns([2, 1])
        chosen_label = u1.selectbox("Target Customer (`cc_num`)", list(card_options.keys()), index=0)
        scrub_steps = u2.slider("Fisher Scrub Steps", min_value=1, max_value=10, value=3, step=1)

        if st.button("Scrub Customer Trajectory", type="primary"):
            with st.spinner("Running Fisher-damped customer scrubbing..."):
                unlearn_res = run_interactive_unlearning_demo(
                    ae_model=bundle["ae_model"],
                    flow_matcher=bundle["flow_matcher"],
                    train_dataset=train_ds,
                    target_cc_num=card_options[chosen_label],
                    scrub_steps=scrub_steps,
                )
            st.session_state["last_unlearn_res"] = unlearn_res

        active_res = st.session_state.get("last_unlearn_res") or (
            eval_report.get("customer_unlearning") if eval_report else None
        )
        if active_res:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Target Card", str(active_res["target_cc_num"]))
            k2.metric("Forget Windows", f"{active_res['num_forget_windows']} / {active_res['total_train_windows']}")
            k3.metric("Forget AE Loss Delta", f"{active_res['deltas']['forget_ae_loss_delta']:+.4f}")
            k4.metric("Scrub Time", f"{active_res['scrub_wall_time_seconds']:.2f}s")
            st.json(active_res)
    elif eval_report and "customer_unlearning" in eval_report:
        st.json(eval_report["customer_unlearning"])
    else:
        st.info("Processed training data and Stage 2 checkpoints are required for interactive scrubbing.")


def main() -> None:
    config_path = str(PROJECT_ROOT / "config.yaml")
    bundle = get_cached_artifacts(config_path)
    title = bundle["config"].get("dashboard", {}).get(
        "title", "DP-TFM Fraud Detection Research Dashboard"
    )

    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    st.caption(
        "Privacy-preserving, typology-steerable temporal transaction synthesis for safer & fairer fraud detection."
    )

    _render_sidebar(bundle)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview",
            "TSTR & Typology Utility",
            "CFG & Sequence Explorer",
            "Privacy, Fairness & Unlearning",
        ]
    )
    with tab1:
        _render_overview_tab(bundle)
    with tab2:
        _render_tstr_tab(bundle)
    with tab3:
        _render_cfg_tab(bundle)
    with tab4:
        _render_privacy_fairness_unlearning_tab(bundle)


if __name__ == "__main__":
    main()
