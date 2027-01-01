
import unittest
from pathlib import Path
import cv2

from ocr.image_preprocessing import preprocess_image
from ocr.text_extraction import extract_text


class TestOCR(unittest.TestCase):

    def setUp(self):
        self.project_folder = Path(__file__).resolve().parent.parent

        self.medicine_image = (
            self.project_folder / "sample_images" / "medicine.jpg"
        )

    def test_medicine_image_exists(self):
        self.assertTrue(
            self.medicine_image.is_file(),
            "Medicine image not found."
        )

    def test_image_can_be_loaded(self):
        image = cv2.imread(str(self.medicine_image))

        self.assertIsNotNone(
            image,
            "Unable to load medicine image."
        )

    def test_image_preprocessing(self):
        processed_path = preprocess_image(self.medicine_image)

        self.assertTrue(
            Path(processed_path).is_file(),
            "Processed image was not created."
        )

    def test_ocr_extracts_text(self):
        processed_path = preprocess_image(self.medicine_image)

        texts = extract_text(processed_path)

        self.assertIsInstance(texts, list)

        self.assertGreater(
            len(texts),
            0,
            "No text was extracted from the medicine image."
        )

    def test_invalid_image_path(self):
        invalid_path = self.project_folder / "sample_images" / "missing.jpg"

        with self.assertRaises(FileNotFoundError):
            preprocess_image(invalid_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
