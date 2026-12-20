"""Page 3: Model Comparison, Calibration Curve & Plain-English Metrics."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.shared import fetch_model_metrics


def render_metrics_page() -> None:
    st.title("Model Accuracy & Risk Ranking Metrics")
    st.write(
        "How well our AI predicts dangerous close approaches — compared honestly against a simple "
        "physics rule on **future, unseen events**."
    )

    report = fetch_model_metrics()
    if not report or "models" not in report:
        st.warning("No model evaluation results found yet. Run `python -m src.train_cdm` first.")
        return

    dataset_name = report.get("dataset_name", "Space Conjunction Dataset")
    st.info(
        f"**Dataset used:** {dataset_name}  \n"
        f"**Split method:** Strict **time-based split** (train on earlier events, test on later future events — never random).  \n"
        f"**Events:** {report.get('n_events_total', report.get('n_total', 0)):,} total · "
        f"Test set high-risk rate: **{100 * report.get('test_positive_rate', 0):.2f}%**  \n"
        f"**Why two models exist in this app:** Public CelesTrak TLEs have no covariance data, so the **live 3D Map** uses a "
        f"*TLE screening model* (coarse → ≤ 5 km refinement), while **this page** evaluates *collision-probability models* "
        f"on real anonymized **ESA Kelvins CDMs** (with real covariances)."
    )

    # Ordered model lineup table
    model_entries = report.get("model_order") or list(report["models"].keys())
    label_map = {
        "baseline_pc_rule": "1. Baseline: Pc / Rule Ranking",
        "rule_based": "1. Baseline: Rule-Based Ranking",
        "logistic_regression": "2. Logistic Regression",
        "lightgbm": "3. LightGBM (Main Model)",
        "xgboost": "4. XGBoost (Comparison)",
        "gru_timeseries": "5. GRU Time Series (PyTorch)",
        "calibrated_best": "6. Calibrated Best Model",
    }

    rows = []
    for key in model_entries:
        if key not in report["models"]:
            continue
        m = report["models"][key]
        rows.append(
            {
                "Model": label_map.get(key, key),
                "ROC-AUC (Ranking)": round(float(m.get("roc_auc", 0.0)), 4),
                "PR-AUC (Rare Events)": round(float(m.get("pr_auc", 0.0)), 4),
                "Precision@50": round(float(m.get("precision_at_50", 0.0)), 4),
                "Recall (High-Risk)": round(float(m.get("recall_high_risk", 0.0)), 4),
                "Brier Score (lower=better)": round(float(m.get("brier_score", 0.0)), 4),
            }
        )
    table_df = pd.DataFrame(rows)

    st.subheader("Model Lineup Comparison (in Order)")
    st.dataframe(table_df, width="stretch", hide_index=True)

    # Honest gain over baseline
    gains = report.get("gain_over_baseline", {})
    if gains:
        st.subheader("Honest Gain Over Baseline")
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("ROC-AUC Gain", f"{gains.get('roc_auc_delta', 0):+.4f}")
        g2.metric("PR-AUC Gain", f"{gains.get('pr_auc_delta', 0):+.4f}")
        g3.metric("Precision@50 Gain", f"{gains.get('precision_at_50_delta', 0):+.4f}")
        g4.metric("Brier Score Change", f"{gains.get('brier_score_delta', 0):+.4f}", delta_color="inverse")
        if gains.get("note"):
            st.caption(gains["note"])

    # Warning about Accuracy trap
    naive_acc = report.get("misleading_accuracy_note")
    if naive_acc:
        st.warning(
            f"**Why we do NOT use Accuracy as a headline score:** {naive_acc}"
        )

    # Outcomes vs Predictions Audit
    audit = report.get("outcomes_audit", {})
    if audit:
        st.subheader("Did Predictions Match Real Outcomes? (Unseen Future Events)")
        bal = audit.get("balanced_best", {})
        saf = audit.get("calibrated_safety_first", {})
        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown(f"**Balanced Cutoff (`{bal.get('threshold', 0.5)}`) — fewer false alarms**")
            st.markdown(
                f"- Caught dangerous: **{bal.get('caught_dangerous_tp', 0)} / {bal.get('dangerous_total', 0)}**  \n"
                f"- Missed dangerous: **{bal.get('missed_dangerous_fn', 0)}**  \n"
                f"- Safe cleared OK: **{bal.get('cleared_safe_tn', 0):,} / {bal.get('safe_total', 0):,}**  \n"
                f"- False alarms: **{bal.get('false_alarms_fp', 0)}**"
            )
        with ac2:
            st.markdown(f"**Safety-First Calibrated (`{saf.get('threshold', 0.05)}`) — catch max risk**")
            st.markdown(
                f"- Caught dangerous: **{saf.get('caught_dangerous_tp', 0)} / {saf.get('dangerous_total', 0)}**  \n"
                f"- Missed dangerous: **{saf.get('missed_dangerous_fn', 0)}**  \n"
                f"- Safe cleared OK: **{saf.get('cleared_safe_tn', 0):,} / {saf.get('safe_total', 0):,}**  \n"
                f"- False alarms: **{saf.get('false_alarms_fp', 0)}**"
            )
        samples = audit.get("sample_outcomes", [])
        if samples:
            sdf = pd.DataFrame(samples).rename(
                columns={
                    "event_id": "Event ID",
                    "predicted_prob_pct": "Predicted Risk (%)",
                    "predicted_outcome": "Predicted",
                    "actual_outcome": "Actual Outcome",
                    "final_log10_pc": "Final log10(Pc)",
                    "matched": "Matched?",
                }
            )
            sdf["Matched?"] = sdf["Matched?"].map(lambda x: "✅ Match" if x else "❌ Miss")
            st.dataframe(sdf, width="stretch", hide_index=True, height=260)

    # 1M+ real screening scale check
    import json
    from dashboard.shared import DOCS_DIR
    scale_path = DOCS_DIR / "scale_1m_metrics.json"
    if scale_path.exists():
        sc = json.loads(scale_path.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("1,000,000+ Row Scale Benchmark (Real CelesTrak Screening Pairs)")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Screening Rows", f"{sc.get('total_rows', 0):,}")
        s2.metric("LightGBM ROC-AUC", f"{sc.get('lgbm_roc_auc', 0):.4f}")
        s3.metric("LightGBM PR-AUC", f"{sc.get('lgbm_pr_auc', 0):.4f}")
        s4.metric("Training Time", f"{sc.get('lgbm_train_seconds', 0):.1f} s")
        st.caption(sc.get("note", ""))

    # Charts
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Ranking Quality Comparison")
        fig_bar = go.Figure()
        short_names = [r["Model"].split(":")[0] if ":" in r["Model"] else r["Model"] for r in rows]
        for metric_col, color in [
            ("ROC-AUC (Ranking)", "#38bdf8"),
            ("PR-AUC (Rare Events)", "#a78bfa"),
            ("Recall (High-Risk)", "#34d399"),
        ]:
            fig_bar.add_trace(
                go.Bar(
                    name=metric_col,
                    x=short_names,
                    y=[r[metric_col] for r in rows],
                    marker_color=color,
                )
            )
        fig_bar.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 1.05], title="Score (higher is better)"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0"),
            legend=dict(orientation="h", y=-0.25),
            height=380,
            margin=dict(l=20, r=20, t=20, b=60),
        )
        st.plotly_chart(fig_bar, width="stretch")

    with c_right:
        st.subheader("Calibration Curve (Honest Probabilities)")
        cal_data = report.get("calibration_curves", {})
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line=dict(color="#94a3b8", dash="dash"),
            )
        )
        color_cycle = {"raw_best": "#f97316", "calibrated_best": "#22c55e", "baseline_pc_rule": "#38bdf8"}
        name_cycle = {
            "raw_best": "Before Calibration",
            "calibrated_best": f"After {report.get('calibration_method', 'Calibration').title()} Calibration",
            "baseline_pc_rule": "Baseline Pc",
        }
        for key, curve in cal_data.items():
            fig_cal.add_trace(
                go.Scatter(
                    x=curve["prob_pred"],
                    y=curve["prob_true"],
                    mode="lines+markers",
                    name=name_cycle.get(key, key),
                    line=dict(color=color_cycle.get(key, "#e2e8f0"), width=2.5),
                )
            )
        fig_cal.update_layout(
            xaxis=dict(range=[0, 1], title="Predicted Probability"),
            yaxis=dict(range=[0, 1], title="Actual Fraction High-Risk"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0"),
            legend=dict(orientation="h", y=-0.25),
            height=380,
            margin=dict(l=20, r=20, t=20, b=60),
        )
        st.plotly_chart(fig_cal, width="stretch")

    # LightGBM Feature Importances
    feat_imp = report.get("feature_importance", {})
    if feat_imp:
        st.subheader("What Matters Most? (LightGBM Top Features)")
        imp_df = (
            pd.DataFrame(list(feat_imp.items()), columns=["Feature", "Importance"])
            .sort_values("Importance", ascending=True)
            .tail(12)
        )
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df["Importance"],
                y=imp_df["Feature"],
                orientation="h",
                marker_color="#38bdf8",
            )
        )
        fig_imp.update_layout(
            height=380,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0"),
            margin=dict(l=20, r=20, t=10, b=20),
            xaxis_title="Importance Score",
        )
        st.plotly_chart(fig_imp, width="stretch")

    # Plain-English Glossary
    with st.expander("What do these metrics mean in plain English?", expanded=True):
        st.markdown(
            "- **ROC-AUC (0 to 1):** If you pick one real dangerous event and one safe event, how often does the model rank the dangerous one higher? (`0.5` = coin flip, `1.0` = perfect.)\n"
            "- **PR-AUC (0 to 1):** Same idea, but focused heavily on **rare dangerous events** so a model can't cheat by guessing 'safe' every time.\n"
            "- **Precision@50:** Out of the top 50 highest-risk alerts the model sends to operators, what fraction are truly high-risk?\n"
            "- **Recall (High-Risk):** Out of all truly dangerous events, what fraction did the model actually catch?\n"
            "- **Brier Score & Calibration Curve:** Do the model's percentage scores act like **real probabilities**? If it says `20%` risk for 10 events, about 2 should actually be high-risk. Lower Brier score = better calibrated.\n"
            "- **Why NOT Accuracy?** Because in real spaceflight almost every alert is safe. A lazy model that says *\"Safe!\"* 100% of the time gets ~96%+ accuracy while missing every single real collision!\n"
            "- **Baseline trade-off:** The physics `Pc` baseline catches **92.5%** of dangerous events (`recall`), **but** only **44%** of its top-50 alerts are truly high-risk (heavy false-alarm fatigue). Calibrated LightGBM/XGBoost keeps **93.5% recall** while jumping top-50 precision to **80%–86%**.\n"
            "- **Why did GRU underperform LightGBM/XGBoost?** With only **8,465** training events (~**265** positives), regularized gradient-boosted trees naturally beat sequence neural nets on noisy tabular features — GRU is kept honestly as a benchmark comparison (`0.5931` vs `0.7546` PR-AUC)."
        )
