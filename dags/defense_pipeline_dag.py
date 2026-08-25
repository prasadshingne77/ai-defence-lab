"""
DAG 2: defense_pipeline_dag
Picks up synthetic transactions that don't yet have a verdict, runs the
hybrid ML + LLM Blue Team pipeline (Judge + Verifier, RAG-grounded, with
rate-limit-aware escalation, plus ML scoring and risk-based mitigation),
and writes the full verdict record to Postgres.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from agents.defense_agents import run_defense_pipeline
from agents.llm_client import RateLimitExceeded
from api.db import SessionLocal, SyntheticTransaction, Verdict, init_db

MAX_CASES_PER_RUN = 15  # stay comfortably inside the 500 RPD Flash Lite budget


def process_pending_cases(**_):
    init_db()
    session = SessionLocal()
    try:
        already_judged = {v.case_id for v in session.query(Verdict.case_id).all()}
        pending = (
            session.query(SyntheticTransaction)
            .filter(~SyntheticTransaction.case_id.in_(already_judged) if already_judged else True)
            .limit(MAX_CASES_PER_RUN)
            .all()
        )

        for txn in pending:
            case = {
                "case_id": txn.case_id,
                "campaign_id": txn.campaign_id,
                "attack_type": txn.attack_type,
                "amount": txn.amount,
                "merchant_category": txn.merchant_category,
                "hour_of_day": txn.hour_of_day,
                "device_signal": txn.device_signal,
                "narrative": txn.narrative,
            }
            try:
                result = run_defense_pipeline(case)
            except RateLimitExceeded:
                # Daily cap hit -- stop this run cleanly, next scheduled run picks up
                # the rest once quota resets (midnight Pacific Time).
                break

            session.merge(Verdict(
                case_id=result["case_id"],
                anomaly_score=result["anomaly_score"],
                ml_probability=result["ml_probability"],
                judge_verdict=result["judge_verdict"],
                verifier_result=result["verifier_result"],
                escalated=str(result["escalated"]),
                escalated_verdict=result["escalated_verdict"],
                final_verdict=result["final_verdict"],
                risk_score=result["risk_score"],
                mitigation_action=result["mitigation_action"],
                mitigation_reasoning=result["mitigation_reasoning"],
                detection_latency_seconds=result["detection_latency_seconds"],
            ))
        session.commit()
    finally:
        session.close()


default_args = {
    "owner": "prasad",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="defense_pipeline_dag",
    description="Blue Team: hybrid ML + Judge/Verifier pipeline with risk-based mitigation",
    default_args=default_args,
    schedule_interval="*/15 * * * *",
    start_date=datetime(2026, 8, 1),
    catchup=False,
    max_active_runs=1,   # prevent overlapping runs from competing for the same local Ollama server
    tags=["blue-team", "genai"],
) as dag:

    run_defense = PythonOperator(
        task_id="run_hybrid_defense_pipeline",
        python_callable=process_pending_cases,
    )
