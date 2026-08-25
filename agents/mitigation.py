"""
Risk-based mitigation engine. Deliberately NOT an LLM call -- this is the
kind of decision (allow / step-up / hold / block) that needs to be fast,
deterministic, and auditable, so it's plain business logic that blends the
ML model's probability with the LLM Judge/Verifier's reasoning-based signal.

risk_score blend (documented weights, easy to defend in an interview):
    0.45 * ml_probability          -- fast, calibrated, cheap signal
    0.25 * anomaly_score           -- free heuristic, catches obvious flags
    0.30 * judge_signal            -- LLM's reasoning-grounded read, adjusted
                                       by whether the Verifier agreed and
                                       whether the case was escalated

judge_signal is judge_verdict's confidence if verdict == "fraud", else
(1 - confidence). If the case was escalated, the escalated verdict's
confidence is used instead of the original Judge's (the stronger model's
opinion wins once we've spent the budget on it).
"""

from dataclasses import dataclass

ALLOW_THRESHOLD = 0.35
STEP_UP_THRESHOLD = 0.60
HOLD_THRESHOLD = 0.85
# risk_score >= HOLD_THRESHOLD -> block


@dataclass
class MitigationDecision:
    risk_score: float
    action: str
    reasoning: str


def _judge_signal(judge_verdict: dict, escalated_verdict: dict | None) -> float:
    verdict_record = escalated_verdict if escalated_verdict and "verdict" in escalated_verdict else judge_verdict
    confidence = float(verdict_record.get("confidence", 0.5))
    if verdict_record.get("verdict") == "fraud":
        return confidence
    return 1.0 - confidence


def compute_risk_score(ml_probability: float, anomaly_score: float,
                        judge_verdict: dict, escalated_verdict: dict | None) -> float:
    judge_signal = _judge_signal(judge_verdict, escalated_verdict)
    score = 0.45 * ml_probability + 0.25 * anomaly_score + 0.30 * judge_signal
    return round(min(max(score, 0.0), 1.0), 4)


def decide_mitigation(risk_score: float) -> MitigationDecision:
    if risk_score >= HOLD_THRESHOLD:
        action = "block"
        reasoning = f"Risk score {risk_score} >= {HOLD_THRESHOLD} — strong agreement across ML, heuristic, and LLM signals that this is fraudulent. Block outright."
    elif risk_score >= STEP_UP_THRESHOLD:
        action = "hold_review"
        reasoning = f"Risk score {risk_score} in [{STEP_UP_THRESHOLD}, {HOLD_THRESHOLD}) — high risk but not unanimous. Hold for manual review rather than an irreversible block."
    elif risk_score >= ALLOW_THRESHOLD:
        action = "step_up_auth"
        reasoning = f"Risk score {risk_score} in [{ALLOW_THRESHOLD}, {STEP_UP_THRESHOLD}) — mixed signals. Require step-up authentication (OTP/biometric) rather than blocking a possibly-legitimate transaction."
    else:
        action = "allow"
        reasoning = f"Risk score {risk_score} < {ALLOW_THRESHOLD} — ML, heuristic, and LLM signals all indicate low risk. Allow."

    return MitigationDecision(risk_score=risk_score, action=action, reasoning=reasoning)
