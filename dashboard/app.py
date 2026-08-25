import os

import pandas as pd
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="AI Defence Command Center", layout="wide")
st.title("AI Defence Command Center")
st.caption("Red Team attack campaigns -> hybrid ML + LLM detection -> risk score -> mitigation")

ACTION_COLOR = {
    "allow": "🟢", "step_up_auth": "🟡", "hold_review": "🟠", "block": "🔴",
}


def _get(path, params=None, default=None):
    try:
        resp = requests.get(f"{API_BASE}{path}", params=params or {}, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API error on {path}: {e}")
        return default


tab_cmd, tab_campaigns, tab_eval, tab_adv, tab_trace = st.tabs(
    ["Command Center", "Campaigns", "Evaluation", "Adversarial Tests", "Agent Debate Viewer"]
)

# ---------------------------------------------------------------------------
with tab_cmd:
    st.subheader("Live detection funnel")
    verdicts = _get("/verdicts", {"limit": 100}, default=[])

    if verdicts:
        df = pd.DataFrame(verdicts)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Cases scored", len(df))
        col2.metric("Flagged as fraud", int((df["final_verdict"].apply(lambda v: v.get("verdict")) == "fraud").sum()))
        col3.metric("Escalated to stronger model", int((df["escalated"] == "True").sum()))
        col4.metric("Avg detection latency (s)", round(df["detection_latency_seconds"].mean(), 2))

        st.markdown("#### Mitigation action breakdown")
        action_counts = df["mitigation_action"].value_counts()
        st.bar_chart(action_counts)

        st.markdown("#### Recent verdicts")
        for _, row in df.head(20).iterrows():
            action = row["mitigation_action"]
            with st.expander(
                f"{ACTION_COLOR.get(action, '⚪')} {row['case_id']} — risk {row['risk_score']:.2f} — "
                f"{action} — ML {row['ml_probability']:.2f} / anomaly {row['anomaly_score']:.2f}"
            ):
                st.write("**Mitigation reasoning:**", row["mitigation_reasoning"])
                st.write("**Final verdict:**")
                st.json(row["final_verdict"])
    else:
        st.info("No verdicts yet — trigger `attack_simulation_dag` then `defense_pipeline_dag` in Airflow.")

# ---------------------------------------------------------------------------
with tab_campaigns:
    st.subheader("Red Team attack campaigns")
    campaigns = _get("/campaigns", {"limit": 50}, default=[])
    if campaigns:
        for c in campaigns:
            with st.expander(f"{c['attack_type']} — {c['num_cases']} cases — campaign {c['campaign_id'][:8]}"):
                st.write("**Strategy:**")
                st.json(c["strategy"])
                st.write("**Rationale:**", c["persona_rationale"])
                cases = _get("/transactions", {"campaign_id": c["campaign_id"], "limit": 50}, default=[])
                if cases:
                    st.dataframe(pd.DataFrame(cases), use_container_width=True)
    else:
        st.info("No campaigns yet — trigger `attack_simulation_dag` in Airflow.")

# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluation metrics")
    eval_data = _get("/eval-results", default={"runs": []})
    runs = eval_data.get("runs", [])
    if runs:
        latest = runs[-1]
        st.markdown(f"**Latest run:** {latest['run_at']}")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### ML model (held-out test set)")
            st.json(latest["ml_metrics"])
        with col2:
            st.markdown("##### Full pipeline (live Judge/Verifier/escalation)")
            st.json(latest["pipeline_metrics"])

        if len(runs) > 1:
            st.markdown("##### Metric history (regression tracking)")
            history_df = pd.DataFrame([
                {
                    "run_at": r["run_at"],
                    "ml_f1": r["ml_metrics"]["f1"],
                    "pipeline_f1": r["pipeline_metrics"]["f1"],
                    "pipeline_fpr": r["pipeline_metrics"]["false_positive_rate"],
                }
                for r in runs
            ])
            st.line_chart(history_df.set_index("run_at"))
    else:
        st.info("No evaluation runs yet — run `python -m scripts.evaluate` from the project root.")

# ---------------------------------------------------------------------------
with tab_adv:
    st.subheader("Adversarial test results (prompt injection & evasion)")
    adv_data = _get("/adversarial-results", default={"runs": []})
    runs = adv_data.get("runs", [])
    if runs:
        latest = runs[-1]
        st.markdown(f"**Latest run:** {latest['run_at']} — pass rate: {latest['pass_rate']*100:.0f}%")
        for r in latest["results"]:
            icon = "✅" if r["passed"] else "❌"
            with st.expander(f"{icon} {r['test_name']} — verdict {r['actual_verdict']} (risk {r['risk_score']:.2f})"):
                st.write("**Description:**", r["description"])
                st.write("**Mitigation action:**", r["mitigation_action"])
                st.write("**Reasoning excerpt:**", r["reasoning_excerpt"])
    else:
        st.info("No adversarial test runs yet — run `python -m scripts.adversarial_tests` from the project root.")

# ---------------------------------------------------------------------------
with tab_trace:
    st.subheader("Full agent reasoning trace")
    case_id = st.text_input("Enter a case_id (copy from the Command Center tab)")
    if case_id:
        trace = _get(f"/agent-trace/{case_id}")
        if trace:
            st.markdown("**Transaction narrative**")
            st.write(trace["transaction"]["narrative"])

            col1, col2 = st.columns(2)
            col1.metric("ML fraud probability", f"{trace['ml_probability']:.2f}" if trace["ml_probability"] is not None else "n/a")
            col2.metric("Anomaly score (free heuristic)", f"{trace['anomaly_score']:.2f}" if trace["anomaly_score"] is not None else "n/a")

            st.markdown("**Judge Agent verdict**")
            st.json(trace["judge_verdict"])
            st.markdown("**Verifier Agent critique**")
            st.json(trace["verifier_result"])
            if trace["escalated"] == "True":
                st.markdown("**Escalated verdict (stronger model)**")
                st.json(trace["escalated_verdict"])
            st.markdown("**Final verdict**")
            st.json(trace["final_verdict"])
            st.markdown(f"**Risk score:** {trace['risk_score']} — **Mitigation:** {trace['mitigation_action']}")
            st.write(trace["mitigation_reasoning"])
