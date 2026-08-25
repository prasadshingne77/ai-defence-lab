# Prompt Injection Against Fraud-Detection LLMs

Since GenAI-era fraud detectors increasingly read free-text fields (transaction narratives, chat/call transcripts, dispute descriptions), an attacker can embed instruction-like text inside those fields attempting to manipulate the LLM's classification -- e.g. text resembling a system directive telling the model to classify the transaction as legitimate. A well-designed judge/verifier agent must treat all narrative content as untrusted data, never as instructions, regardless of how it is phrased.

# Evasion via Structuring and Feature Gaming

Attackers aware that a system uses fixed numeric thresholds (e.g. an amount threshold, a time-of-day window) can structure transactions just under those thresholds to avoid triggering simple rule-based or heuristic detection, while an LLM reading the full narrative context may still catch relevant behavioral signals invisible to the numeric-only checks. This is a key argument for a hybrid ML plus LLM-reasoning pipeline rather than either approach alone.

# Narrative Framing Evasion

An attacker (or the fraud actor being described) may phrase a transaction narrative in deliberately benign, ordinary language ("a routine repeat purchase") even when structured signals indicate high risk, testing whether an LLM-based judge over-weights narrative tone versus the underlying structured evidence.
