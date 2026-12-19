# 3S-CCR: Three-Signal Conformal Cascading Router for Selective LLM Question Answering

[![CI](https://github.com/Nisarga1507/calibrated-llm-selective-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Nisarga1507/calibrated-llm-selective-qa/actions)
[![API](https://img.shields.io/badge/API-v2.2.0-blue.svg)](https://threes-ccr-api.onrender.com/docs)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Live Demo:** Streamlit UI (`.streamlit.app`) · **API Docs:** <https://threes-ccr-api.onrender.com/docs>

**3S-CCR** (*Three-Signal Conformal Cascading Router*) is a finite-sample calibrated selective question-answering (QA) architecture and production FastAPI microservice (v2.2.0) built for regulated UK domains (**UK Healthcare**, **UK Statutory Law**, and **FCA-Regulated UK Finance**) alongside general factuality benchmarks (**TruthfulQA** and **FEVER**).

Instead of emitting unverified hallucinations or paying multi-sample retrieval latency on every query, 3S-CCR gates routine queries in **Stage 1** using fast token log-probability confidence ($S_{\text{logit}}$) and escalates only ambiguous boundary queries to **Stage 2** for stochastic semantic clustering ($S_{\text{sem}}$) and hybrid Reciprocal Rank Fusion + NLI evidence grounding ($S_{\text{ret}}$). Routing thresholds are calibrated via **Learn-Then-Test (LTT)** with exact **Clopper-Pearson upper confidence bounds** ($\alpha = 0.05, \delta = 0.05$), guaranteeing empirical selective risk $\le \alpha$ while reducing expected UK enterprise operational risk costs by **44.5% to 91.3%**.

> **Cloud / CPU Fallback Mode:** On Render's CPU Docker tier, generation defaults to `calibrated_local_fallback` with domain-aware framing (`uk_healthcare`, `uk_law`, `uk_finance`, `fever`, `truthful_qa`) and `s_sem` / `s_ret` reported as `null`. External callers can also supply precomputed signals via `POST /v2/route` (`external_caller_signals`).

---

## 1. System Architecture & How It Works

* **Stage 1 (Fast Gate — $S_{\text{logit}}$):** Computes length-normalized token log-probabilities and top-2 logit margins for fast routing; resolves routine queries without multi-sample or retrieval overhead.
* **Stage 2 (Boundary Escalation — $S_{\text{sem}} + S_{\text{ret}}$):** Escalates ambiguous queries ($0.35 \le S_{\text{logit}} < 0.85$) to $M=5$ stochastic semantic clustering ($S_{\text{sem}}$) and Hybrid BM25 + Dense RRF + NLI grounding ($S_{\text{ret}}$), fused as $0.45 S_{\text{logit}} + 0.25 S_{\text{sem}} + 0.30 S_{\text{ret}}$.
* **LTT Conformal Risk Control:** Selects `tau_accept` on `dev_calibration.jsonl` via exact Clopper-Pearson bounds ($\alpha = 0.05, \delta = 0.05$, sample floor $n_{\min} = 59$). Queries below `tau_accept` trigger `ABSTAIN_ESCALATE_HUMAN`.
* **Production Observability (`GET /v2/metrics`):** Persists traces to PostgreSQL (`ccr-traces-db`) and tracks `total_requests`, coverage/abstention rates, $p_{50}/p_{95}$ latency, cumulative GBP cost, and rolling $S_{\text{logit}}$ drift alerts ($|\Delta \bar{S}_{\text{logit}}| > 0.15$ against the `0.82` baseline; fallback runs with $\bar{S}_{\text{logit}} = 0.9728$ trigger `recalibration_alert: true` at `0.1528`).

---

## 2. Held-Out Test & Production Telemetry Results

| Benchmark | Test $N$ | Selective Risk | Coverage | Selective Acc | AUROC | dAURC | p-val | Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TruthfulQA** | 164 | **0.000** | 0.0% | 100.0% | 0.906 | **+0.1723** | **0.0005** | **91.3%** |
| **FEVER** | 400 | **0.043** | 94.0% | **95.7%** | 0.863 | **+0.0195** | **0.0130** | **57.8%** |
| **UK Healthcare** | 200 | **0.038** | 92.0% | **96.2%** | 0.914 | +0.0028 | 0.1065 | **63.9%** |
| **UK Law** | 195 | **0.000** | 0.0% | 100.0% | 0.939 | **+0.0007** | **0.0385** | **44.5%** |
| **UK Finance** | 240 | **0.037** | 90.4% | **96.3%** | 0.861 | **+0.0285** | **0.0065** | **63.1%** |

* **Offline Benchmark Reference:** 80.0% Stage-1 fast-exit rate, `2.45 ms` median latency ($p_{50}$), `21.47 ms` $p_{95}$, and nominal drift ($|\Delta \bar{S}_{\text{logit}}| = 0.0849 < 0.15$).

---

## 3. Visual Results

### 1. Conformal Risk Control & Coverage Sweep
![Conformal LTT Risk Control](results/figures/fig1_risk_coverage_alpha_sweep.png)

### 2. Four-Way Signal Ablation (AUROC & AURC)
![4-Way Signal Ablation](results/figures/fig2_ablation_auroc_aurc.png)

### 3. UK Enterprise Operational Risk Economics
![UK Enterprise GBP Economics](results/figures/fig3_uk_enterprise_economics.png)

---

## 4. Quickstart & Interactive API (Swagger)

1. **Install & Start:** `pip install -e ".[dev]" && uvicorn api:app --reload`
2. **Open Swagger UI:** Visit **`https://threes-ccr-api.onrender.com/docs`** (or local `http://127.0.0.1:8000/docs`).
3. **Endpoints:** Test **`GET /health`**, **`POST /v2/generate-and-route`**, **`POST /v2/route`**, and **`GET /v2/metrics`** via **Try it out → Execute**.
4. **Reproduce Pipeline:** `python scripts/run_pipeline.py && PYTHONPATH=scripts python scripts/05_run_statistical_suite.py && python scripts/06_generate_figures.py`

---

## 5. End-to-End Pipeline & Mathematical Methods

### Execution Pipeline (`scripts/01` through `07` + FastAPI)
1. **Leakage-Free Data Partitioning (`data/splits/`):** Deterministically splits $N = 5,988$ queries (TruthfulQA, FEVER, UK Healthcare, UK Law, UK Finance) 60% / 20% / 20% into `train.jsonl`, `dev_calibration.jsonl`, and `test.jsonl`.
2. **Stage-1 Signal Extraction (`internal_entropy.py`):** Computes length-normalized sequence log-probabilities and top-2 logit margins ($S_{\text{logit}} \in [0,1]$).
3. **Stage-2 Escalation (`semantic_entropy.py`, `hybrid_retriever.py`, `nli_grounding.py`):** Boundary queries ($0.35 \le S_{\text{logit}} < 0.85$) draw $M=5$ stochastic samples ($T=0.7$) for semantic cluster consistency ($S_{\text{sem}} = 1 - H(\mathcal{C})/\log M$) and query indexed domain corpora via Reciprocal Rank Fusion ($\kappa = 60$) + NLI entailment ($S_{\text{ret}}$), fused as $U(x) = 0.45 S_{\text{logit}} + 0.25 S_{\text{sem}} + 0.30 S_{\text{ret}}$.
4. **LTT Conformal Calibration (`ltt_calibrator.py`):** Selects $\hat{\tau}_{\text{accept}} = \min\{\tau : \mathrm{UCB}_{\mathrm{CP}}(k_{\text{err}}(\tau), n_{\text{acc}}(\tau), \delta) \le \alpha\}$ on `dev_calibration.jsonl` ($\alpha=0.05, \delta=0.05, n_{\min}=59$).
5. **Statistical Suite & Figures (`05_run_statistical_suite.py`, `06_generate_figures.py`):** Runs 4-way signal ablation, $B=2,000$ paired bootstrap + McNemar tests, and exports 300 DPI figures.
