import unittest

from intent.intent_recognition import recognize_intent
from intent.intent_validation import validate_intent


class TestIntentRecognition(unittest.TestCase):

    def test_open_scene(self):
        self.assertEqual(
            recognize_intent("Open scene")["intent"],
            "OPEN_SCENE"
        )

    def test_open_ocr(self):
        self.assertEqual(
            recognize_intent("Open OCR")["intent"],
            "OPEN_OCR"
        )

    def test_detect_objects(self):
        self.assertEqual(
            recognize_intent("Detect objects")["intent"],
            "OPEN_DETECT"
        )

    def test_open_reminders(self):
        self.assertEqual(
            recognize_intent("Open reminders")["intent"],
            "OPEN_REMINDERS"
        )

    def test_open_settings(self):
        self.assertEqual(
            recognize_intent("Open settings")["intent"],
            "OPEN_SETTINGS"
        )

    def test_unknown_command(self):
        self.assertEqual(
            recognize_intent("Hello there")["intent"],
            "UNKNOWN"
        )

    def test_sos_requires_confirmation(self):
        result = recognize_intent("Trigger SOS")

        self.assertEqual(result["intent"], "TRIGGER_SOS")
        self.assertTrue(result["requires_confirmation"])
        self.assertFalse(result["action_allowed"])

        self.assertTrue(validate_intent(result)["is_valid"])


if __name__ == "__main__":
    unittest.main()