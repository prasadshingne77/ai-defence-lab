"""
Evaluation pipeline.

Two layers of evaluation:
  1. ML model metrics -- reuses the exact held-out test set from training
     (ml/held_out_test_set.json), so numbers are reproducible and not
     re-sampled each run.
  2. Full pipeline metrics -- runs a smaller labeled sample through the
     REAL defense LangGraph (Judge/Verifier/escalation, RAG-grounded) and
     scores the final_verdict against ground truth. Sample size is capped
     by default to stay well inside the free-tier Gemini RPD budget.

Narratives for the pipeline-level eval are generated with a deterministic,
rule-based templater (not an LLM) so results are reproducible run-to-run
and don't cost extra Ollama/Gemini calls just to describe a case.

Run:
    python -m scripts.evaluate --n 20
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from agents.defense_agents import run_defense_pipeline
from ml.train_model import METRICS_PATH as ML_METRICS_PATH
from ml.train_model import TEST_SET_PATH

RESULTS_PATH = Path(__file__).parent.parent / "data" / "eval_results.json"


def _templated_narrative(case: dict, label: int) -> str:
    """Deterministic, rule-based narrative -- not LLM-generated, so eval
    results are reproducible and don't cost extra model calls."""
    amount = case["amount"]
    hour = case["hour_of_day"]
    device = case["device_signal"]
    merchant = case["merchant_category"]
    burst = case.get("campaign_burst_count", 0)

    if label == 1:
        if burst:
            return (
                f"One of {burst} transactions in a short burst against {merchant}, "
                f"${amount:.2f} at hour {hour}, device signal: {device}."
            )
        return (
            f"A ${amount:.2f} transaction against {merchant} at hour {hour} from a "
            f"device flagged as: {device}."
        )
    return (
        f"A routine ${amount:.2f} purchase at {merchant} around hour {hour}, "
        f"device signal: {device}, consistent with the account's normal usage pattern."
    )


def load_ml_metrics() -> dict:
    if not ML_METRICS_PATH.exists():
        raise FileNotFoundError("Run `python -m ml.train_model` first.")
    return json.loads(ML_METRICS_PATH.read_text())


def evaluate_pipeline(n: int, skip_escalation_quota_guard: bool = False) -> dict:
    if not TEST_SET_PATH.exists():
        raise FileNotFoundError("Run `python -m ml.train_model` first.")

    held_out = json.loads(TEST_SET_PATH.read_text())[:n]

    y_true, judge_pred, judge_score = [], [], []
    latencies = []
    escalation_count = 0

    for i, row in enumerate(held_out):
        case, label = row["case"], row["label"]
        case = dict(case)
        case["case_id"] = f"eval-{i}"
        case["narrative"] = _templated_narrative(case, label)

        result = run_defense_pipeline(case)
        final = result["final_verdict"]

        y_true.append(label)
        judge_pred.append(1 if final.get("verdict") == "fraud" else 0)
        conf = float(final.get("confidence", 0.5))
        judge_score.append(conf if final.get("verdict") == "fraud" else 1 - conf)
        latencies.append(result["detection_latency_seconds"])
        if result["escalated"]:
            escalation_count += 1

    tp = sum(1 for t, p in zip(y_true, judge_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, judge_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, judge_pred) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, judge_pred) if t == 1 and p == 0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    try:
        auc = roc_auc_score(y_true, judge_score)
    except ValueError:
        auc = None  # only one class present in the sample

    return {
        "sample_size": len(held_out),
        "precision": round(precision_score(y_true, judge_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, judge_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, judge_pred, zero_division=0), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "avg_detection_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "escalation_rate": round(escalation_count / len(held_out), 3) if held_out else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="Number of cases for full-pipeline eval (Gemini quota bound)")
    args = parser.parse_args()

    ml_metrics = load_ml_metrics()
    print("=== ML model metrics (held-out test set) ===")
    print(json.dumps(ml_metrics, indent=2))

    print(f"\n=== Full pipeline metrics (n={args.n}, live Judge/Verifier/escalation) ===")
    pipeline_metrics = evaluate_pipeline(n=args.n)
    print(json.dumps(pipeline_metrics, indent=2))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = []
    if RESULTS_PATH.exists():
        history = json.loads(RESULTS_PATH.read_text())
    history.append({
        "run_at": datetime.now(timezone.utc).isoformat(),
        "ml_metrics": ml_metrics,
        "pipeline_metrics": pipeline_metrics,
    })
    RESULTS_PATH.write_text(json.dumps(history, indent=2))
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
