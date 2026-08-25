# BIN Attack / Automated Card Testing (Expanded)

A BIN attack systematically generates card numbers sharing a real Bank Identification Number (BIN) prefix and tests them via small transactions to find valid, unexpired cards. This typically appears as a burst of near-identical low-value transactions across many distinct card numbers, sharing the same merchant, IP range, or device fingerprint, within a short time window.

# Refund/Return Fraud

Refund fraud includes returning stolen goods for store credit, using counterfeit receipts, or "wardrobing" (using and returning items). Signals include high return rates concentrated on high-resale-value items and return patterns that don't match typical purchase-to-return time distributions.

# Mitigation for BIN Attacks and Refund Fraud

Rate-limiting transaction attempts per IP/device within a time window, CAPTCHA or proof-of-work challenges after N failed authorizations, and cross-merchant BIN-attack signal sharing are standard countermeasures for BIN attacks. For refund fraud, tracking return velocity per identity and requiring original-receipt verification for high-value returns are standard mitigations.
