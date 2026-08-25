import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.db import Campaign, SessionLocal, SyntheticTransaction, Verdict, init_db

app = FastAPI(title="AI Defence Lab API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path(__file__).parent.parent / "data"


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/campaigns")
def list_campaigns(limit: int = 50):
    session = SessionLocal()
    try:
        rows = session.query(Campaign).order_by(Campaign.created_at.desc()).limit(limit).all()
        return [
            {
                "campaign_id": r.campaign_id,
                "attack_type": r.attack_type,
                "strategy": r.strategy,
                "persona_rationale": r.persona_rationale,
                "num_cases": r.num_cases,
                "created_at": r.created_at,
            }
            for r in rows
        ]
    finally:
        session.close()


@app.get("/transactions")
def list_transactions(limit: int = 50, campaign_id: str | None = None):
    session = SessionLocal()
    try:
        query = session.query(SyntheticTransaction)
        if campaign_id:
            query = query.filter(SyntheticTransaction.campaign_id == campaign_id)
        rows = query.order_by(SyntheticTransaction.created_at.desc()).limit(limit).all()
        return [
            {
                "case_id": r.case_id,
                "campaign_id": r.campaign_id,
                "sequence_index": r.sequence_index,
                "offset_minutes": r.offset_minutes,
                "attack_type": r.attack_type,
                "amount": r.amount,
                "merchant_category": r.merchant_category,
                "hour_of_day": r.hour_of_day,
                "device_signal": r.device_signal,
                "narrative": r.narrative,
                "created_at": r.created_at,
            }
            for r in rows
        ]
    finally:
        session.close()


@app.get("/verdicts")
def list_verdicts(limit: int = 50, only_fraud: bool = False, min_risk: float = 0.0):
    session = SessionLocal()
    try:
        rows = session.query(Verdict).order_by(Verdict.created_at.desc()).limit(limit).all()
        out = []
        for r in rows:
            verdict_label = (r.final_verdict or {}).get("verdict")
            if only_fraud and verdict_label != "fraud":
                continue
            if (r.risk_score or 0.0) < min_risk:
                continue
            out.append({
                "case_id": r.case_id,
                "anomaly_score": r.anomaly_score,
                "ml_probability": r.ml_probability,
                "final_verdict": r.final_verdict,
                "escalated": r.escalated,
                "risk_score": r.risk_score,
                "mitigation_action": r.mitigation_action,
                "mitigation_reasoning": r.mitigation_reasoning,
                "detection_latency_seconds": r.detection_latency_seconds,
                "created_at": r.created_at,
            })
        return out
    finally:
        session.close()


@app.get("/agent-trace/{case_id}")
def agent_trace(case_id: str):
    session = SessionLocal()
    try:
        txn = session.get(SyntheticTransaction, case_id)
        verdict = session.get(Verdict, case_id)
        if not txn:
            raise HTTPException(status_code=404, detail="case_id not found")
        return {
            "transaction": {
                "case_id": txn.case_id,
                "campaign_id": txn.campaign_id,
                "attack_type": txn.attack_type,
                "narrative": txn.narrative,
                "persona_rationale": txn.persona_rationale,
            },
            "anomaly_score": verdict.anomaly_score if verdict else None,
            "ml_probability": verdict.ml_probability if verdict else None,
            "judge_verdict": verdict.judge_verdict if verdict else None,
            "verifier_result": verdict.verifier_result if verdict else None,
            "escalated": verdict.escalated if verdict else None,
            "escalated_verdict": verdict.escalated_verdict if verdict else None,
            "final_verdict": verdict.final_verdict if verdict else None,
            "risk_score": verdict.risk_score if verdict else None,
            "mitigation_action": verdict.mitigation_action if verdict else None,
            "mitigation_reasoning": verdict.mitigation_reasoning if verdict else None,
            "detection_latency_seconds": verdict.detection_latency_seconds if verdict else None,
        }
    finally:
        session.close()


@app.get("/eval-results")
def eval_results():
    path = DATA_DIR / "eval_results.json"
    if not path.exists():
        return {"runs": [], "note": "Run `python -m scripts.evaluate` to generate results."}
    return {"runs": json.loads(path.read_text())}


@app.get("/adversarial-results")
def adversarial_results():
    path = DATA_DIR / "adversarial_test_results.json"
    if not path.exists():
        return {"runs": [], "note": "Run `python -m scripts.adversarial_tests` to generate results."}
    return {"runs": json.loads(path.read_text())}
