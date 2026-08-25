# Account Takeover (ATO)

Account takeover occurs when an attacker gains unauthorized access to a legitimate user's account, typically via credential stuffing (reusing breached passwords), phishing, or SIM-swap attacks that intercept SMS-based OTPs. Once inside, attackers often make small "test" purchases before large ones, change contact details to delay victim notification, and add new payment methods. Signals include a sudden change in login device/location combined with rapid changes to account settings (email, phone, shipping address) shortly before a high-value transaction.

# Mitigation for ATO

Effective mitigations include step-up authentication (biometric or hardware-key based, not SMS OTP, since SIM-swap defeats SMS) triggered by new-device login, mandatory cool-down periods between a contact-detail change and the ability to transact, and behavioral biometrics (typing cadence, mouse movement) as a passive secondary signal.
