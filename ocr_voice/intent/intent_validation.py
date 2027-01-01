
VALID_INTENTS = {
    "OPEN_SCENE",
    "OPEN_OCR",
    "OPEN_DETECT",
    "OPEN_REMINDERS",
    "TRIGGER_SOS",
    "OPEN_SETTINGS",
    "UNKNOWN"
}


def validate_intent(intent_result):

    if not isinstance(intent_result, dict):
        return {
            "is_valid": False,
            "status": "failed",
            "warnings": ["Invalid intent result."]
        }

    intent = intent_result.get("intent")
    confidence = intent_result.get("confidence")

    warnings = []

    if intent not in VALID_INTENTS:
        warnings.append("Unsupported intent.")

    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        warnings.append("Invalid confidence value.")
    elif not 0 <= confidence <= 1:
        warnings.append("Confidence must be between 0 and 1.")

    if intent == "TRIGGER_SOS":
        if not intent_result.get("requires_confirmation"):
            warnings.append("SOS requires user confirmation.")

        if intent_result.get("action_allowed"):
            warnings.append("SOS must not execute automatically.")

    return {
        "is_valid": len(warnings) == 0,
        "status": "completed" if not warnings else "needs_review",
        "warnings": warnings
    }
