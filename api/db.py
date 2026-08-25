import os

from sqlalchemy import JSON, Column, DateTime, Float, String, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ai_defence_lab"
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Campaign(Base):
    __tablename__ = "campaigns"

    campaign_id = Column(String, primary_key=True)
    attack_type = Column(String)
    strategy = Column(JSON)          # wave_size, time_window_minutes, target_merchant_category, etc.
    persona_rationale = Column(String)
    num_cases = Column(Float)
    created_at = Column(DateTime, server_default=func.now())


class SyntheticTransaction(Base):
    __tablename__ = "synthetic_transactions"

    case_id = Column(String, primary_key=True)
    campaign_id = Column(String)     # FK to campaigns.campaign_id (no hard FK to keep sqlite/pg both simple)
    sequence_index = Column(Float)   # position within the campaign wave
    offset_minutes = Column(Float)   # minutes after campaign start
    attack_type = Column(String)
    amount = Column(Float)
    merchant_category = Column(String)
    hour_of_day = Column(Float)
    device_signal = Column(String)
    narrative = Column(String)
    persona_rationale = Column(String)
    created_at = Column(DateTime, server_default=func.now())


class Verdict(Base):
    __tablename__ = "verdicts"

    case_id = Column(String, primary_key=True)
    anomaly_score = Column(Float)
    ml_probability = Column(Float)
    judge_verdict = Column(JSON)
    verifier_result = Column(JSON)
    escalated = Column(String)
    escalated_verdict = Column(JSON)
    final_verdict = Column(JSON)
    risk_score = Column(Float)
    mitigation_action = Column(String)     # allow | step_up_auth | hold_review | block
    mitigation_reasoning = Column(String)
    detection_latency_seconds = Column(Float)
    created_at = Column(DateTime, server_default=func.now())


def init_db():
    Base.metadata.create_all(bind=engine)
