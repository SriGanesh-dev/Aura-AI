
import cv2
import uuid
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps


def preprocess_image(image_path):
    """
    General image preprocessing for AURA AI OCR.
    Supports book pages, medicine labels, documents,
    notices and other text-containing images.
    Original image is not modified.
    """

    image_path = Path(image_path)

    # 1. Check image existence
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 2. Read image and correct EXIF orientation
    try:
        with Image.open(image_path) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image)
            pil_image = pil_image.convert("RGB")
            image = cv2.cvtColor(
                np.array(pil_image),
                cv2.COLOR_RGB2BGR
            )
    except Exception as error:
        raise ValueError(f"Unable to read image: {error}")

    if image is None:
        raise ValueError("Unable to read the image.")

    # 3. Resize small images while preserving aspect ratio
    height, width = image.shape[:2]

    if width < 1200:
        scale = min(1200 / width, 2.0)

        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    # 4. Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # 5. Reduce noise
    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        7,
        7,
        21
    )

    # 6. Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # 7. Save processed image with a unique filename
    output_folder = (
        Path(__file__).resolve().parent.parent / "results"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_folder / f"{uuid.uuid4().hex}_processed.jpg"
    )

    success = cv2.imwrite(
        str(output_path),
        enhanced
    )

    if not success:
        raise RuntimeError("Unable to save processed image.")

    return str(output_path)


if __name__ == "__main__":

    image_path = input("Enter image path: ").strip().strip('"')

    try:
        processed_path = preprocess_image(image_path)

        print("\nImage preprocessing completed!")
        print("Processed image:", processed_path)

    except Exception as error:
        print("\nError:", error)
