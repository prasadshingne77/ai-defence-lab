"""
Shared feature engineering for the fraud ML model.

Uses a hashing trick for merchant_category (fixed number of buckets) instead
of a fitted one-hot encoder, so train-time and inference-time feature
vectors are always aligned even if the LLM-generated cases introduce a
merchant category string never seen during training.
"""

import math

MERCHANT_CATEGORY_BUCKETS = 8

FEATURE_NAMES = [
    "amount_log",
    "hour_of_day",
    "is_night",
    "device_flag",
    "campaign_burst_count",
] + [f"merchant_bucket_{i}" for i in range(MERCHANT_CATEGORY_BUCKETS)]

DEVICE_FLAG_TERMS = ("unrecognized", "voip", "spoofed", "new device", "tor", "proxy")


def _device_flag(device_signal) -> int:
    if not isinstance(device_signal, str):
        device_signal = str(device_signal)
    text = device_signal.lower()
    return int(any(term in text for term in DEVICE_FLAG_TERMS))


def _merchant_bucket(merchant_category: str) -> int:
    return hash(merchant_category or "") % MERCHANT_CATEGORY_BUCKETS


def case_to_features(case: dict) -> list:
    """Converts a case dict into a fixed-length numeric feature vector."""
    amount = float(case.get("amount", 0) or 0)
    hour = float(case.get("hour_of_day", 12) or 12)
    is_night = 1.0 if (hour < 5 or hour > 23) else 0.0
    device_flag = float(_device_flag(case.get("device_signal", "")))
    campaign_burst_count = float(case.get("campaign_burst_count", 0) or 0)

    merchant_onehot = [0.0] * MERCHANT_CATEGORY_BUCKETS
    bucket = _merchant_bucket(case.get("merchant_category", ""))
    merchant_onehot[bucket] = 1.0

    return [math.log1p(amount), hour, is_night, device_flag, campaign_burst_count] + merchant_onehot
