
import unittest

from speech.speech_validation import validate_transcription


class TestSpeech(unittest.TestCase):

    def test_valid_transcription(self):
        result = validate_transcription({
            "success": True,
            "transcribed_text": "Open OCR"
        })
        self.assertTrue(result["is_valid"])

    def test_empty_transcription(self):
        result = validate_transcription({
            "success": True,
            "transcribed_text": ""
        })
        self.assertFalse(result["is_valid"])

    def test_failed_transcription(self):
        result = validate_transcription({
            "success": False,
            "error": "Speech not recognized"
        })
        self.assertFalse(result["is_valid"])


if __name__ == "__main__":
    unittest.main()
