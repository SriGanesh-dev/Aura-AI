
def validate_transcription(transcription_result):
    if not transcription_result.get("success"):
        return {
            "is_valid": False,
            "status": "failed",
            "warnings": [
                transcription_result.get("error", "Transcription failed.")
            ]
        }

    text = transcription_result.get("transcribed_text", "").strip()
    warnings = []

    if not text:
        warnings.append("No speech text detected.")

    if len(text) > 2000:
        warnings.append("Transcription is unusually long.")

    return {
        "is_valid": bool(text) and len(text) <= 2000,
        "status": "completed" if text and len(text) <= 2000 else "needs_review",
        "character_count": len(text),
        "warnings": warnings
    }
