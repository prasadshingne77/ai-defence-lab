"""
DAG 1: attack_simulation_dag
Runs the Red Team CAMPAIGN agent (local Ollama, free/unlimited) and writes
both the campaign record and every case in its wave to Postgres.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from agents.attack_agent import run_attack_campaign
from api.db import Campaign, SessionLocal, SyntheticTransaction, init_db

CAMPAIGNS_PER_RUN = 1  # each campaign produces a wave_size (3-8) of correlated cases

SEED_IDEAS = [
    "coordinated card testing burst against a single merchant category",
    "synthetic identity built up over several escalating purchases",
    "phone-based deepfake authorization campaign targeting high-value transfers",
    "AI-generated phishing wave against corporate employees",
]


def generate_campaigns(**_):
    init_db()
    session = SessionLocal()
    try:
        for i in range(CAMPAIGNS_PER_RUN):
            seed = SEED_IDEAS[i % len(SEED_IDEAS)]
            campaign = run_attack_campaign(seed)

            session.merge(Campaign(
                campaign_id=campaign["campaign_id"],
                attack_type=campaign["attack_type"],
                strategy=campaign["strategy"],
                persona_rationale=campaign["persona_rationale"],
                num_cases=len(campaign["cases"]),
            ))

            for case in campaign["cases"]:
                session.merge(SyntheticTransaction(
                    case_id=case["case_id"],
                    campaign_id=case["campaign_id"],
                    sequence_index=case.get("sequence_index", 0),
                    offset_minutes=case.get("offset_minutes", 0),
                    attack_type=case.get("attack_type"),
                    amount=case.get("amount"),
                    merchant_category=case.get("merchant_category"),
                    hour_of_day=case.get("hour_of_day"),
                    device_signal=case.get("device_signal"),
                    narrative=case.get("narrative"),
                    persona_rationale=case.get("persona_rationale"),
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
    dag_id="attack_simulation_dag",
    description="Red Team: generate coordinated GenAI-era fraud attack campaigns",
    default_args=default_args,
    schedule_interval="*/30 * * * *",  # every 30 min; tune freely, it's local/free
    start_date=datetime(2026, 8, 1),
    catchup=False,
    max_active_runs=1,   # prevent overlapping runs from competing for the same local Ollama server
    tags=["red-team", "genai"],
) as dag:

    generate_attack_campaigns = PythonOperator(
        task_id="generate_attack_campaigns",
        python_callable=generate_campaigns,
    )
