
import unittest

from ocr.medicine_extraction import extract_medicine_info
from ocr.medicine_validation import validate_medicine_info


class TestMedicine(unittest.TestCase):

    def test_medicine_name_extraction(self):
        result = extract_medicine_info(
            "Omeprazole IP 20 mg\nDOSAGE: As directed"
        )
        self.assertIsInstance(result, dict)
        self.assertIn("medicine_name", result)

    def test_empty_text_handling(self):
        result = extract_medicine_info("")
        self.assertIsInstance(result, dict)

    def test_medicine_validation(self):
        result = extract_medicine_info(
            "Omeprazole IP 20 mg\nDOSAGE: As directed"
        )
        validation = validate_medicine_info(result)
        self.assertIsInstance(validation, dict)
        self.assertIn("verification_required", validation)


if __name__ == "__main__":
    unittest.main()
