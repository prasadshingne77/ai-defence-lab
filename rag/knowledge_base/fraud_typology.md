# Synthetic Identity Fraud

Synthetic identity fraud combines real and fabricated personal information to create a new, fictitious identity. Common signals include a thin or newly-established credit history, mismatched identity attributes (e.g. SSN issued decades before the stated date of birth), and rapid escalation of credit limits shortly after account opening.

# Deepfake Voice Authorization Fraud

Attackers use AI-generated voice clones to impersonate an account holder during phone-based transaction authorization. Signals include unusual call metadata (VOIP origin, spoofed caller ID), requests for unusually high-value or time-pressured transactions, and audio artifacts detectable by voice-liveness detection but easily missed by human agents.

# AI-Generated Phishing

Large language models allow attackers to generate highly personalized, grammatically flawless phishing messages at scale, removing the "broken English" signal that used to help flag phishing. Detection should focus on behavioral signals (sender domain age, link destination mismatch, urgency framing) rather than language quality.

# Automated Card Testing

Bots systematically attempt small transactions across many stolen card numbers to identify which are still valid, typically against low-friction merchants. Signals include a burst of small-value transactions across many distinct cards from the same IP/device fingerprint in a short time window, high decline rates, and merchant category concentration in low-verification categories.

# PCI-DSS Relevant Controls (Summary)

Payment processors are expected to encrypt cardholder data in transit and at rest, restrict access to cardholder data on a need-to-know basis, and maintain audit logs of all access to payment systems. Fraud detection systems should avoid persisting full card numbers or CVV values even in synthetic/test data.
