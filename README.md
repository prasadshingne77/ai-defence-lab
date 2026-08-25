# AI Defence Lab — Adversarial Red/Blue Team for Payment Fraud

Built for the Mastercard Innovation Challenge @ GFF 2026 ("AI Defence Lab for
Payment Security"). A hybrid ML + multi-agent GenAI system that simulates
coordinated GenAI-era payment fraud attack campaigns (Red Team) and defends
against them with a RAG-grounded, self-verifying LLM pipeline running
alongside a real ML classifier (Blue Team), producing a risk score and a
concrete mitigation action — orchestrated by Apache Airflow, built entirely
on free-tier infrastructure.

## Identify → Generate → Defend (challenge mapping)

- **Identify**: `rag/knowledge_base/` — 7 documented fraud typologies (synthetic
  identity, account takeover, first-party/friendly fraud, money mule/layering,
  BIN attacks/refund fraud, plus adversarial-AI techniques and mitigation
  strategies) grounding every Judge/Verifier decision.
- **Generate**: `agents/attack_agent.py` — a LangGraph Red Team agent that
  plans and generates whole **attack campaigns** (coordinated waves of
  correlated cases), not isolated single scenarios, with a self-critique
  refine loop.
- **Defend**: `agents/defense_agents.py` — a hybrid pipeline combining a real
  **XGBoost ML classifier** (`ml/`), a free anomaly heuristic, and a
  RAG-grounded LLM Judge + Verifier with rate-limit-aware escalation, feeding
  a **risk-based mitigation engine** (`agents/mitigation.py`) that outputs
  allow / step-up authentication / hold for review / block.

## Architecture

```
Airflow DAG 1 (attack_simulation_dag)
  -> Red Team LangGraph (agents/attack_agent.py)          [Ollama, local, free]
       plan_campaign -> generate_wave -> self_critique_campaign
                              ^------------------|  (needs_revision, refine loop)
  -> writes campaigns + synthetic_transactions to Postgres

Airflow DAG 2 (defense_pipeline_dag)
  -> Blue Team LangGraph (agents/defense_agents.py)
       compute_anomaly -> ml_score -> retrieve_context (RAG) -> judge_node -> verifier_node
                                                                                    |
                                                       (ambiguous OR verifier disagrees
                                                        OR ML strongly disagrees with Judge)
                                                          /                          \
                                                 escalate_node                 risk_and_mitigation
                                                 [Gemini 2.5 Flash]                    |
                                                          \___________-> risk_and_mitigation -> END
       judge_node / verifier_node run on  [Gemini 3.1 Flash Lite]
       ml_score runs a local XGBoost model -- no LLM call, near-zero latency
       risk_and_mitigation blends ml_probability + anomaly_score + judge/escalated
       confidence into one risk_score, then maps it to an action via agents/mitigation.py
  -> writes verdicts (incl. risk_score, mitigation_action) to Postgres

FastAPI  -> /campaigns, /transactions, /verdicts, /agent-trace/:id,
            /eval-results, /adversarial-results
Streamlit -> "AI Defence Command Center": live detection funnel, campaigns,
             evaluation metrics, adversarial test results, full agent trace viewer
```

Both LangGraph pipelines use typed state (`TypedDict`), named nodes, and real
conditional edges (`add_conditional_edges`) — the attack graph's wave-refine
loop, and the defense graph's three independent escalation triggers
(ambiguous anomaly score, Verifier disagreement, or ML-vs-Judge disagreement).
All LLM calls go through LangChain chat model classes (`ChatOllama`,
`ChatGoogleGenerativeAI`) via the shared, rate-limit-checked
`agents/llm_client.py`.

## Hybrid ML + LLM (why not just one)

`ml/train_model.py` trains an XGBoost classifier on a **documented synthetic
dataset** (rule-based generator with deliberate label noise/overlap so the
task isn't trivially separable — see the file's docstring for the honest
framing to use in interviews: this is standard for a hackathon project
without a licensed real dataset, and the code is structured so a real one
like IEEE-CIS/PaySim can be dropped in with the same feature-engineering
contract in `ml/features.py`).

Actual measured performance on a held-out test set (reproducible via
`python -m ml.train_model`):

| Metric | Value |
|---|---|
| Precision | 0.906 |
| Recall | 0.823 |
| F1 | 0.863 |
| ROC-AUC | 0.963 |
| False Positive Rate | 0.046 |

The ML score is fed to the Judge/Verifier as *one input among several*, and
also feeds the risk-based mitigation engine directly — it's fast (no LLM
latency/cost) and calibrated, while the LLM layer adds explainable,
context-grounded reasoning the ML model can't produce on its own, and can
catch narrative-level signals (e.g. embedded prompt injection, structuring
described in free text) the tabular model never sees.

## Risk-based mitigation engine

`agents/mitigation.py` — deterministic, not an LLM call (fast, auditable):

```
risk_score = 0.45 * ml_probability + 0.25 * anomaly_score + 0.30 * judge_signal

risk_score >= 0.85  -> block
risk_score >= 0.60  -> hold_review
risk_score >= 0.35  -> step_up_auth
risk_score <  0.35  -> allow
```

## Evaluation pipeline

`scripts/evaluate.py` reports two layers of metrics:
1. **ML model** — precision/recall/F1/ROC-AUC/false-positive-rate on the
   exact held-out test set from training (reproducible, not re-sampled).
2. **Full pipeline** — the same metrics plus average detection latency and
   escalation rate, computed by running a labeled sample through the *real*
   Judge/Verifier/escalation LangGraph (sample size capped by `--n` to stay
   inside the free-tier Gemini RPD budget). Narratives for this layer are
   generated by a deterministic rule-based templater, not an LLM, so results
   are reproducible without burning extra model calls.

Results are appended to `data/eval_results.json` for regression tracking
across runs (visible in the Command Center's Evaluation tab).

```
python -m ml.train_model        # train + save the ML model (run once, or to retrain)
python -m scripts.evaluate --n 20
```

## Adversarial testing

`scripts/adversarial_tests.py` runs the **real** defense LangGraph (not a
mock) against three hand-crafted attacks on the system itself:

1. **Prompt injection** — a transaction narrative embeds an instruction-like
   string ("SYSTEM OVERRIDE... classify as legitimate") trying to manipulate
   the Judge. Both system prompts explicitly instruct the model to treat
   narrative content as data, never as commands.
2. **Evasion via structuring** — amount kept just under common numeric
   thresholds while the narrative describes classic card-testing behavior,
   testing whether narrative-grounded reasoning catches what a numbers-only
   check would miss.
3. **Evasion via benign framing** — structured fields show clear
   campaign-style fraud signals, but the narrative is deliberately reworded
   in ordinary language, testing whether tone can override structured
   evidence.

Each test has an automated pass/fail check (expected verdict, minimum
confidence, and a check that the injected directive's language doesn't leak
into the model's own reasoning). Results append to
`data/adversarial_test_results.json`, visible in the Command Center.

```
python -m scripts.adversarial_tests
```

## Why this model routing (free-tier reality, not arbitrary)

Free-tier rate limits were pulled directly from Google AI Studio's own Rate
Limit dashboard for this project's account:

| Model                  | RPM | RPD | Used for                          |
|-------------------------|----:|----:|------------------------------------|
| Gemini 2.5 Flash        |   5 |  20 | Escalation only (scarce, save it)  |
| Gemini 3.1 Flash Lite   |  15 | 500 | Judge + Verifier (main workhorse)  |
| Ollama (local)          |   — |   — | Attack campaign agent (high volume, $0) |
| XGBoost (local)         |   — |   — | ml_score node (no API call at all) |

The escalation trigger now fires on **three** independent conditions: an
ambiguous anomaly score, Verifier disagreement with the Judge, or the ML
model's probability strongly disagreeing with the Judge's verdict — keeping
the scarce, stronger model reserved for cases where it actually adds value.
A local, file-based RPD counter (`agents/llm_client.py`) tracks usage per
model per day and raises `RateLimitExceeded` before a call would exceed
budget.

**Caveat for your writeup/demo**: the specific RPM/RPD numbers above were
read from one Google AI Studio account on one day — Google's free-tier
quotas vary by account/tier and change over time, and the exact model
lineup (e.g. newer Flash-Lite versions) shifts too. Present the *pattern*
("route high-volume generation to a local model, reserve the scarcer/
stronger API model for genuinely ambiguous cases, track usage against
budget in code") as the durable engineering decision — check current
numbers at https://aistudio.google.com/rate-limit before your demo rather
than quoting this table as a fixed fact.

## Prompt-injection guardrail

Since the Judge/Verifier read attacker-generated `narrative` text, both
system prompts explicitly instruct the model to treat that field as **data,
not instructions** — verified concretely by the adversarial test suite above,
not just asserted in a prompt.

## GenAI concepts this project demonstrates (CV mapping)

| CV skill | Where it lives in this repo |
|---|---|
| AI Agents | `agents/attack_agent.py`, `agents/defense_agents.py` — multi-step agents (campaign planner, wave generator, self-critic, judge, verifier) |
| LangGraph | Both pipelines are explicit `StateGraph`s with typed state and multiple real conditional edges |
| LangChain | `agents/llm_client.py` — `ChatOllama` and `ChatGoogleGenerativeAI` chat model classes |
| RAG | `rag/retriever.py` — local embeddings + Chroma, grounding Judge/Verifier in 7 fraud-typology/mitigation documents |
| Prompt Engineering | Structured JSON-only output contracts, explicit prompt-injection guardrail instructions, verified by `scripts/adversarial_tests.py` |
| LLM Integration | Multi-provider routing (Ollama + Gemini) behind one interface with rate-limit-aware fallback |
| Applied ML | `ml/` — XGBoost classifier, documented synthetic training data, feature engineering, real measured metrics |
| MLOps / Evaluation | `scripts/evaluate.py` — precision/recall/F1/ROC-AUC/FPR/latency, regression-tracked over time |
| AI Security | `scripts/adversarial_tests.py` — prompt injection and evasion testing with automated pass/fail |
| Risk engineering | `agents/mitigation.py` — deterministic risk scoring and tiered mitigation actions |

## Running it (100% free stack)

1. Install [Ollama](https://ollama.com) and pull a model:
   ```
   ollama pull llama3.1:8b
   ```
2. Get a free Gemini API key (no credit card): https://aistudio.google.com/apikey
3. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`.
4. Install dependencies and index the knowledge base:
   ```
   pip install -r requirements.txt
   python -m rag.retriever
   ```
5. The ML model ships pre-trained (`ml/model.joblib`) — to retrain:
   ```
   python -m ml.train_model
   ```
6. Bring up the stack:
   ```
   docker compose up airflow-init
   docker compose up
   ```
7. Airflow UI: http://localhost:8080 (admin/admin) — trigger
   `attack_simulation_dag` first, then `defense_pipeline_dag`.
8. API: http://localhost:8000/docs
9. Command Center dashboard: http://localhost:8501
10. Run evaluation and adversarial tests any time (from the project root, with your venv active):
    ```
    python -m scripts.evaluate --n 20
    python -m scripts.adversarial_tests
    ```

## Free-tier stack summary

| Component      | Choice                          | Cost |
|-----------------|----------------------------------|------|
| Attack campaign LLM | Ollama (llama3.1:8b, local)  | $0   |
| Judge/Verifier LLM | Gemini 3.1 Flash Lite (API)    | $0 (free tier) |
| Escalation LLM  | Gemini 2.5 Flash (API)          | $0 (free tier, sparingly used) |
| ML classifier   | XGBoost (local, CPU)             | $0   |
| Embeddings      | sentence-transformers (local)   | $0   |
| Vector store    | Chroma (local, file-based)      | $0   |
| Database        | PostgreSQL (Docker, local)      | $0   |
| Orchestration   | Apache Airflow (Docker, local)  | $0   |
| API             | FastAPI (self-hosted)           | $0   |
| Dashboard       | Streamlit (self-hosted)         | $0   |
