"""
Lazy-loaded fraud probability predictor. Loaded once per process and reused
across every case the defense LangGraph processes.
"""

from functools import lru_cache
from pathlib import Path

from ml.features import case_to_features

MODEL_PATH = Path(__file__).parent / "model.joblib"


@lru_cache(maxsize=1)
def _get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python -m ml.train_model` first."
        )
    import joblib
    return joblib.load(MODEL_PATH)


def predict_fraud_probability(case: dict) -> float:
    model = _get_model()
    features = [case_to_features(case)]
    return float(model.predict_proba(features)[0, 1])
