import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="3S-CCR Demo", layout="centered")
st.title("3S-CCR Conformal Cascading Router")

domain = st.selectbox("Domain", ["uk_healthcare", "uk_law", "uk_finance", "fever", "truthful_qa"])
question = st.text_area("Question", "What are early signs of sepsis?")
alpha = st.slider("Target alpha (risk bound)", 0.01, 0.20, 0.05, 0.01)

if st.button("Route Query"):
    r = requests.post(
        f"{API_URL}/v2/generate-and-route",
        json={"domain": domain, "question": question, "target_alpha": alpha},
        timeout=60,
    )
    st.json(r.json())

if st.button("Refresh Metrics"):
    m = requests.get(f"{API_URL}/v2/metrics", timeout=15)
    st.json(m.json())
