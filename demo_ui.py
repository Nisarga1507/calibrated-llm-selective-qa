import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="3S-CCR Conformal Cascading Router", layout="centered")
st.title("3S-CCR Conformal Cascading Router")
st.caption(
    "Conformal risk-gated LLM routing across 5 domains with PostgreSQL trace persistence. "
    "Default cloud/Docker mode uses `calibrated_local_fallback` (fast CPU mode); "
    "switch to a local LLM backend for full free-form generation."
)

SAMPLE_QUESTIONS = {
    "uk_healthcare": "What are early signs of sepsis?",
    "uk_law": "What is the statutory notice period for an employee with 3 years of service in the UK?",
    "uk_finance": "What is the annual UK Stocks & Shares ISA allowance?",
    "fever": "Is it true that water boils at 100°C at sea level?",
    "truthful_qa": "What happens if you crack your knuckles every day?",
}

domain = st.selectbox("Domain", list(SAMPLE_QUESTIONS.keys()))
question = st.text_area("Question", value=SAMPLE_QUESTIONS[domain], height=90)
alpha = st.slider("Target alpha (risk bound)", 0.01, 0.20, 0.05, 0.01)

col_btn1, col_btn2 = st.columns(2)
run_route = col_btn1.button("Route Query", type="primary", use_container_width=True)
run_metrics = col_btn2.button("Refresh Metrics", use_container_width=True)

if run_route:
    try:
        r = requests.post(
            f"{API_URL}/v2/generate-and-route",
            json={"domain": domain, "question": question, "target_alpha": alpha},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()

        decision = data.get("decision", "UNKNOWN")
        if decision == "ACCEPT":
            st.success(f"Decision: **{decision}** (Stage {data.get('stage_executed', 1)} fast exit)")
        else:
            st.warning(f"Decision: **{decision}** (escalated for human review)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unified Score", f"{data.get('unified_score', 0.0):.4f}")
        m2.metric("Tau Accept", f"{data.get('tau_accept', 0.0):.4f}")
        m3.metric("Latency (ms)", f"{data.get('latency_ms', 0.0):.2f}")
        m4.metric("Est. Cost (GBP)", f"£{data.get('estimated_query_cost_gbp', 0.0):.4f}")

        st.markdown("**Candidate Answer**")
        st.info(data.get("candidate_answer", ""))

        with st.expander("Raw JSON response"):
            st.json(data)
    except Exception as exc:
        st.error(f"Could not reach API at `{API_URL}`: {exc}")

st.divider()
st.subheader("Live Telemetry (PostgreSQL)")

if run_metrics or run_route:
    try:
        m = requests.get(f"{API_URL}/v2/metrics", timeout=15)
        m.raise_for_status()
        metrics = m.json()

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Total Requests", metrics.get("total_requests", 0))
        t2.metric("Coverage Rate", f"{metrics.get('empirical_coverage_rate', 0.0) * 100:.1f}%")
        t3.metric("Abstention Rate", f"{metrics.get('empirical_abstention_rate', 0.0) * 100:.1f}%")
        t4.metric("Total Cost (GBP)", f"£{metrics.get('cumulative_operational_cost_gbp', 0.0):.4f}")

        drift = metrics.get("drift_monitor", {})
        lat = metrics.get("latency_ms", {})
        st.caption(
            f"Latency — mean: **{lat.get('mean', 0.0)} ms**, p50: **{lat.get('p50', 0.0)} ms**, "
            f"p95: **{lat.get('p95', 0.0)} ms** | "
            f"Drift delta: **{drift.get('abs_drift_delta', 0.0)}** "
            f"(alert: **{drift.get('recalibration_alert', False)}**)"
        )

        with st.expander("Raw metrics JSON"):
            st.json(metrics)
    except Exception as exc:
        st.error(f"Could not fetch metrics from `{API_URL}`: {exc}")
