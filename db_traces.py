import os
from typing import Any, Optional

DATABASE_URL = os.getenv("DATABASE_URL")


def _connect():
    if not DATABASE_URL:
        return None
    import psycopg
    return psycopg.connect(DATABASE_URL, autocommit=True)


def init_traces_table() -> None:
    conn = _connect()
    if conn is None:
        return
    with conn, conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS routing_traces (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                domain TEXT NOT NULL,
                decision TEXT NOT NULL,
                stage_executed INT NOT NULL,
                target_alpha DOUBLE PRECISION NOT NULL,
                s_logit DOUBLE PRECISION,
                latency_ms DOUBLE PRECISION NOT NULL,
                cost_gbp DOUBLE PRECISION NOT NULL
            )
            """
        )


def record_trace(payload: dict[str, Any]) -> None:
    conn = _connect()
    if conn is None:
        return
    with conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO routing_traces
                (domain, decision, stage_executed, target_alpha, s_logit, latency_ms, cost_gbp)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                payload["domain"],
                payload["decision"],
                int(payload["stage_executed"]),
                float(payload["target_alpha"]),
                payload.get("s_logit"),
                float(payload["latency_ms"]),
                float(payload["cost_gbp"]),
            ),
        )


def load_trace_summary() -> Optional[dict[str, Any]]:
    conn = _connect()
    if conn is None:
        return None
    with conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*)::int,
                COALESCE(AVG(CASE WHEN stage_executed = 1 THEN 1.0 ELSE 0.0 END), 0.0),
                COALESCE(AVG(CASE WHEN stage_executed = 2 THEN 1.0 ELSE 0.0 END), 0.0),
                COALESCE(AVG(CASE WHEN decision = 'ACCEPT' THEN 1.0 ELSE 0.0 END), 0.0),
                COALESCE(AVG(CASE WHEN decision != 'ACCEPT' THEN 1.0 ELSE 0.0 END), 0.0),
                COALESCE(SUM(cost_gbp), 0.0),
                COALESCE(AVG(latency_ms), 0.0),
                COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms), 0.0),
                COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0.0),
                COALESCE(AVG(s_logit), 0.82)
            FROM routing_traces
            """
        )
        row = cur.fetchone()
    if not row:
        return None
    total, s1, s2, cov, abst, cost, mean_ms, p50_ms, p95_ms, live_s = row
    return {
        "total_requests": total,
        "stage1_fast_exit_rate": round(float(s1), 4),
        "stage2_escalation_rate": round(float(s2), 4),
        "empirical_coverage_rate": round(float(cov), 4),
        "empirical_abstention_rate": round(float(abst), 4),
        "cumulative_operational_cost_gbp": round(float(cost), 6),
        "latency_ms": {
            "mean": round(float(mean_ms), 3),
            "p50": round(float(p50_ms), 3),
            "p95": round(float(p95_ms), 3),
        },
        "drift_monitor": {
            "baseline_s_logit_mean": 0.82,
            "live_s_logit_mean": round(float(live_s), 4),
            "abs_drift_delta": round(abs(float(live_s) - 0.82), 4),
            "recalibration_alert": abs(float(live_s) - 0.82) > 0.15,
        },
    }
