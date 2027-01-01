
import re


INTENT_COMMANDS = {
    "OPEN_SCENE": [
        "open scene",
        "describe scene",
        "describe surroundings",
        "what is around me",
        "tell me my surroundings"
    ],
    "OPEN_OCR": [
        "open ocr",
        "read image",
        "read this image",
        "read text",
        "read document",
        "read book",
        "scan text"
    ],
    "OPEN_DETECT": [
        "open detect",
        "detect objects",
        "identify objects",
        "find objects",
        "what objects are there"
    ],
    "OPEN_REMINDERS": [
        "open reminders",
        "show reminders",
        "set reminder",
        "my reminders"
    ],
    "OPEN_SETTINGS": [
        "open settings",
        "show settings",
        "change settings"
    ],
    "TRIGGER_SOS": [
        "trigger sos",
        "emergency",
        "emergency help",
        "help me",
        "save me",
        "call for help"
    ]
}


def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def recognize_intent(text):
    """
    Identify the intent from a user's voice transcription.
    This function only identifies commands.
    It does not execute any action or send SOS.
    """

    if not isinstance(text, str) or not text.strip():
        return {
            "success": False,
            "intent": "UNKNOWN",
            "confidence": 0.0,
            "matched_command": None,
            "requires_confirmation": False,
            "action_allowed": False
        }

    normalized_text = normalize_text(text)

    for intent, commands in INTENT_COMMANDS.items():
        for command in commands:
            normalized_command = normalize_text(command)

            if normalized_command in normalized_text:
                is_sos = intent == "TRIGGER_SOS"

                return {
                    "success": True,
                    "intent": intent,
                    "confidence": 0.95,
                    "matched_command": command,
                    "requires_confirmation": is_sos,
                    "action_allowed": not is_sos
                }

    return {
        "success": True,
        "intent": "UNKNOWN",
        "confidence": 0.0,
        "matched_command": None,
        "requires_confirmation": False,
        "action_allowed": False
    }
