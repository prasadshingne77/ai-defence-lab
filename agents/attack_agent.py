"""
Red Team: Attack Campaign Agent -- LangGraph StateGraph.

Upgrade from single-scenario generation to coordinated CAMPAIGNS: a wave of
related synthetic cases sharing a strategy (same attack type, correlated
device signal, staggered timing, escalating amounts) -- much closer to how
real GenAI-era fraud actually operates (e.g. a BIN attack tests dozens of
cards in a burst, not one at a time).

Graph shape:

    plan_campaign --> generate_wave --> self_critique_campaign --(needs_revision)--> generate_wave
                                                  |
                                       (realistic / max loops hit)
                                                  v
                                                 END

Runs on a local Ollama model (free, unlimited) via the shared LangChain
chat-model wrapper in agents/llm_client.py.
"""

import json
import uuid
from typing import TypedDict

from langgraph.graph import END, StateGraph

from agents.config import ATTACK_MODEL
from agents.llm_client import invoke_json

PLANNER_SYSTEM_PROMPT = """You are a red-team campaign planner for a fraud
research simulation. Given a seed idea, design ONE coordinated attack
CAMPAIGN (not a single isolated case) using exactly one attack type from:
- synthetic_identity
- deepfake_voice_authorization
- ai_generated_phishing
- automated_card_testing

A campaign is a coordinated wave of related transactions -- e.g. a
card-testing campaign bursts many small transactions across different cards
in a short window; a synthetic-identity campaign might escalate amounts over
several transactions as trust is built.

Respond ONLY as JSON:
{
  "attack_type": "...",
  "wave_size": <integer 3-8>,
  "time_window_minutes": <integer 5-180>,
  "target_merchant_category": "...",
  "shared_device_signal": "short string describing the device/network signature shared across the wave, e.g. 'VOIP number, rotating IP block'",
  "rationale": "why this campaign shape is realistic for this attack type"
}"""

SINGLE_CASE_SYSTEM_PROMPT = """You are a synthetic fraud-campaign generator
for a defensive research sandbox. Given a campaign strategy and this case's
position within the wave (e.g. "case 2 of 4"), generate ONE plausible but
entirely fictional transaction that fits the shared campaign strategy (same
or closely related device signal, and amounts/behavior consistent with the
attack_type -- e.g. card-testing waves start with tiny amounts and may
escalate across the wave; synthetic-identity waves typically escalate amount
over time as trust is built). Consider any earlier cases in this wave (given
below) so this case reads as part of the same coordinated campaign, not a
disconnected scenario. Never use real names, card numbers, or personal data.

IMPORTANT: every field must be the exact type shown below. device_signal
MUST be a short plain string, never a nested object.

Respond ONLY as a single JSON object matching:
{
  "amount": <number>,
  "merchant_category": "string",
  "hour_of_day": <integer 0-23>,
  "device_signal": "string",
  "narrative": "one paragraph plain-text description of this specific case within the campaign"
}"""

CRITIQUE_SYSTEM_PROMPT = """You are a red-team self-critique agent. Given a
full campaign wave (strategy + list of cases), judge whether the wave is
REALISTIC and INTERNALLY COHERENT as a coordinated campaign (consistent
device signal, sensible time offsets, amount pattern fitting the attack
type) or whether it's too obviously fake / inconsistent / disconnected.

Respond ONLY as JSON:
{"verdict": "realistic" | "needs_revision", "feedback": "..."}"""


class CampaignState(TypedDict):
    seed_idea: str
    attack_type: str
    strategy: dict
    persona_rationale: str
    cases: list
    critique_verdict: str
    critique_feedback: str
    refine_count: int
    max_refine_loops: int


def plan_campaign(state: CampaignState) -> CampaignState:
    result = invoke_json(ATTACK_MODEL, PLANNER_SYSTEM_PROMPT, f"Seed idea: {state['seed_idea']}")
    state["attack_type"] = result["attack_type"]
    state["persona_rationale"] = result.get("rationale", "")
    state["strategy"] = {
        "wave_size": result.get("wave_size", 4),
        "time_window_minutes": result.get("time_window_minutes", 30),
        "target_merchant_category": result.get("target_merchant_category", ""),
        "shared_device_signal": result.get("shared_device_signal", ""),
    }
    return state


def _looks_like_case(result) -> dict | None:
    """
    Ollama's JSON mode occasionally wraps the single object we asked for in
    an extra layer (e.g. {"case": {...}} or {"transaction": {...}}) -- unwrap
    that instead of failing.
    """
    if isinstance(result, dict):
        if any(k in result for k in ("amount", "narrative", "device_signal")):
            return result
        for v in result.values():
            if isinstance(v, dict) and any(k in v for k in ("amount", "narrative", "device_signal")):
                return v
    return None


def generate_wave(state: CampaignState) -> CampaignState:
    """
    Generates the wave ONE CASE AT A TIME rather than asking the model for a
    full JSON array in a single call -- small local models (e.g. llama3.1:8b)
    are unreliable at producing valid multi-object arrays but are reliably
    good at a single object, so this plays to that strength. Timing offsets
    are computed programmatically instead of trusted from the model, which
    also makes the wave's internal timing more coherent.
    """
    strategy = state["strategy"]
    wave_size = max(int(strategy.get("wave_size", 4)), 1)
    time_window = strategy.get("time_window_minutes", 30)

    cases = []
    for i in range(wave_size):
        payload = {
            "attack_type": state["attack_type"],
            "strategy": strategy,
            "position_in_wave": f"case {i + 1} of {wave_size}",
            "earlier_cases_in_wave": cases,  # gives the model context to stay coherent
        }
        if state.get("critique_feedback"):
            payload["revision_feedback"] = state["critique_feedback"]

        result = invoke_json(ATTACK_MODEL, SINGLE_CASE_SYSTEM_PROMPT, json.dumps(payload))
        case = _looks_like_case(result)

        if case is None:
            print(f"[attack_agent] generate_wave: case {i + 1}/{wave_size} unusable, raw result: {result}")
            continue

        case["offset_minutes"] = round(i * (time_window / wave_size), 1)
        cases.append(case)

    state["cases"] = cases
    return state

def self_critique_campaign(state: CampaignState) -> CampaignState:
    payload = {"strategy": state["strategy"], "cases": state["cases"]}
    result = invoke_json(ATTACK_MODEL, CRITIQUE_SYSTEM_PROMPT, json.dumps(payload))
    state["critique_verdict"] = result["verdict"]
    state["critique_feedback"] = result.get("feedback", "")
    state["refine_count"] = state.get("refine_count", 0) + 1
    return state


def route_after_critique(state: CampaignState) -> str:
    wave_too_small = len(state.get("cases", [])) < 2
    if (
        (state["critique_verdict"] == "needs_revision" or wave_too_small)
        and state["refine_count"] < state["max_refine_loops"]
    ):
        return "generate_wave"
    return END


def build_attack_graph():
    graph = StateGraph(CampaignState)
    graph.add_node("plan_campaign", plan_campaign)
    graph.add_node("generate_wave", generate_wave)
    graph.add_node("self_critique_campaign", self_critique_campaign)

    graph.set_entry_point("plan_campaign")
    graph.add_edge("plan_campaign", "generate_wave")
    graph.add_edge("generate_wave", "self_critique_campaign")
    graph.add_conditional_edges(
        "self_critique_campaign", route_after_critique,
        {"generate_wave": "generate_wave", END: END},
    )
    return graph.compile()


_attack_graph = build_attack_graph()


def run_attack_campaign(seed_idea: str, max_refine_loops: int = 2) -> dict:
    """
    Runs the compiled LangGraph and returns a finished campaign:
    {campaign_id, attack_type, strategy, persona_rationale, cases: [...]}
    Each case gets a case_id, campaign_id, sequence_index, and falls back to
    the shared device signal / merchant category if the model omitted them.
    """
    initial_state: CampaignState = {
        "seed_idea": seed_idea,
        "attack_type": "",
        "strategy": {},
        "persona_rationale": "",
        "cases": [],
        "critique_verdict": "",
        "critique_feedback": "",
        "refine_count": 0,
        "max_refine_loops": max_refine_loops,
    }
    final_state = _attack_graph.invoke(initial_state)

    campaign_id = str(uuid.uuid4())
    strategy = final_state["strategy"]
    cases = final_state["cases"] or []

    finished_cases = []
    for i, case in enumerate(cases):
        case = dict(case)  # don't mutate the model's raw dict
        case["case_id"] = str(uuid.uuid4())
        case["campaign_id"] = campaign_id
        case["sequence_index"] = i
        case["attack_type"] = final_state["attack_type"]
        case.setdefault("device_signal", strategy.get("shared_device_signal", "unknown"))
        case.setdefault("merchant_category", strategy.get("target_merchant_category", "unknown"))
        case.setdefault("offset_minutes", i * (strategy.get("time_window_minutes", 30) / max(len(cases), 1)))
        case["campaign_burst_count"] = len(cases)  # feeds ML feature engineering directly
        case["persona_rationale"] = final_state["persona_rationale"]
        finished_cases.append(case)

    return {
        "campaign_id": campaign_id,
        "attack_type": final_state["attack_type"],
        "strategy": strategy,
        "persona_rationale": final_state["persona_rationale"],
        "cases": finished_cases,
    }


# Backwards-compatible alias so any existing callers/imports don't break.
run_attack_agent = run_attack_campaign


if __name__ == "__main__":
    result = run_attack_campaign("varied payment fraud for a research sandbox")
    print(json.dumps(result, indent=2))
