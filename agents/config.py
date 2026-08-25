"""
Central model routing config.

Free-tier reality (checked from Prasad's own Google AI Studio account):
    Gemini 2.5 Flash        ->  5 RPM /  20 RPD   (too tight for a dev loop)
    Gemini 3.1 Flash Lite   -> 15 RPM / 500 RPD   (main workhorse)
    Ollama (local)          -> unlimited, $0, runs on your own machine

Strategy:
    - ATTACK agent runs many times per DAG run (needs volume) -> Ollama, local, free.
    - JUDGE + VERIFIER need better reasoning but run less often -> Gemini 3.1 Flash Lite.
    - Optional ESCALATION model for the small number of genuinely borderline /
      high-value cases -> Gemini 2.5 Flash (only 20 RPD, so used sparingly).

Everything is env-driven so you can flip providers without touching agent code.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Loads .env from the project root (wherever the process is run from) so
# GEMINI_API_KEY etc. are available via os.getenv/os.environ everywhere
# else in the codebase without every entrypoint needing to call this itself.
load_dotenv()


@dataclass(frozen=True)
class ModelSpec:
    provider: str          # "ollama" | "gemini"
    model_name: str
    rpd_budget: int | None  # None = effectively unlimited (local)


# ---- Roles -> models -----------------------------------------------------

ATTACK_MODEL = ModelSpec(
    provider="ollama",
    model_name=os.getenv("OLLAMA_ATTACK_MODEL", "llama3.1:8b"),
    rpd_budget=None,
)

JUDGE_MODEL = ModelSpec(
    provider="gemini",
    model_name=os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.1-flash-lite"),
    rpd_budget=500,
)

VERIFIER_MODEL = ModelSpec(
    provider="gemini",
    model_name=os.getenv("GEMINI_VERIFIER_MODEL", "gemini-3.1-flash-lite"),
    rpd_budget=500,
)

# Used only for the small slice of cases the Verifier flags as genuinely
# ambiguous -- keeps us inside the 20 RPD budget on the stronger model.
ESCALATION_MODEL = ModelSpec(
    provider="gemini",
    model_name=os.getenv("GEMINI_ESCALATION_MODEL", "gemini-2.5-flash"),
    rpd_budget=20,
)

# ---- Escalation policy ----------------------------------------------------
# Only escalate to the stronger/scarcer model when the cheap+local signals
# disagree or land in a genuine gray zone. This is what keeps us inside the
# real daily caps shown in AI Studio.
ANOMALY_SCORE_ESCALATION_BAND = (0.35, 0.65)   # score inside this range -> ambiguous
VERIFIER_DISAGREEMENT_ESCALATES = True          # Verifier overturning Judge -> escalate

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
