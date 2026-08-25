# Risk-Based Mitigation Strategies (Reference)

Fraud mitigation is not binary allow/block -- mature systems use a risk-tiered response:

- **Allow**: low risk score, transaction proceeds with no friction.
- **Step-up authentication**: medium risk, request an additional factor (biometric, hardware key, or in-app confirmation -- not SMS OTP where SIM-swap is a live concern) before completing the transaction.
- **Hold for manual review**: high risk but not certain, a human analyst reviews before the transaction settles, balancing false-positive cost against fraud loss.
- **Block**: very high risk, the transaction is declined outright and may trigger account-level monitoring.

# PSD2 Strong Customer Authentication (Context)

Regulatory frameworks like PSD2 in Europe mandate Strong Customer Authentication (two-factor: something you know, have, or are) for most electronic payments above a low-value exemption threshold, which is one reason step-up authentication is a standard mitigation tier rather than a purely discretionary one.
