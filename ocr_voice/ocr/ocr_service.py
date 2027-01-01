
import tempfile
from pathlib import Path

from .image_preprocessing import preprocess_image
from .text_extraction import extract_text_with_details
from .medicine_extraction import extract_medicine_info
from .medicine_validation import validate_medicine_info


def process_uploaded_image(image_bytes, filename="uploaded_image.jpg"):
    """
    Process a medicine image uploaded by a mobile application.
    The user does not need to provide a local file path.
    """

    if not image_bytes:
        return {
            "success": False,
            "error": "No image received."
        }

    temp_path = None
    processed_path = None

    try:
        suffix = Path(filename).suffix.lower()

        if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
            suffix = ".jpg"

        # Save uploaded image temporarily
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:
            temp_file.write(image_bytes)
            temp_path = Path(temp_file.name)

        # Preprocess image
        processed_path = Path(
            preprocess_image(str(temp_path))
        )

        # Extract text with confidence details
        ocr_result = extract_text_with_details(
            str(processed_path)
        )

        extracted_text = ocr_result["extracted_text"]
        text_details = ocr_result["text_details"]

        if not extracted_text:
            return {
                "success": False,
                "error": (
                    "No readable text found. "
                    "Please capture the image again."
                ),
                "ocr_warnings": ocr_result["warnings"]
            }

        # Extract medicine information with OCR confidence
        medicine_info = extract_medicine_info(
            extracted_text,
            text_details
        )

        # Validate extracted medicine information
        validation = validate_medicine_info(
            medicine_info
        )

        return {
            "success": True,
            "filename": filename,
            "image_type": "medicine",
            "extracted_text": extracted_text,
            "text_details": text_details,
            "ocr_summary": {
                "total_text_lines": ocr_result["total_text_lines"],
                "average_confidence": ocr_result["average_confidence"],
                "confidence_available": ocr_result["confidence_available"],
                "processing_time_ms": ocr_result["processing_time_ms"],
                "warnings": ocr_result["warnings"]
            },
            "medicine_info": medicine_info,
            "validation": validation,
            "verification_required": True,
            "safe_to_use_as_medical_instruction": False
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }

    finally:
        # Remove temporary files
        if temp_path and temp_path.exists():
            temp_path.unlink()

        if processed_path and processed_path.exists():
            processed_path.unlink()


def process_general_image(image_bytes, filename="uploaded_image.jpg"):
    """
    Extract text from any text-containing image.

    Examples:
    - Book pages
    - Documents
    - Notices
    - Signboards
    - Labels

    Does not perform medicine-specific extraction.
    """

    if not image_bytes:
        return {
            "success": False,
            "error": "No image received."
        }

    temp_path = None
    processed_path = None

    try:
        suffix = Path(filename).suffix.lower()

        if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
            suffix = ".jpg"

        # Save uploaded image temporarily
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:
            temp_file.write(image_bytes)
            temp_path = Path(temp_file.name)

        # Preprocess image
        processed_path = Path(
            preprocess_image(str(temp_path))
        )

        # Extract text with confidence details
        ocr_result = extract_text_with_details(
            str(processed_path)
        )

        extracted_text = ocr_result["extracted_text"]

        if not extracted_text:
            return {
                "success": False,
                "error": (
                    "No readable text found. "
                    "Please capture the image again."
                ),
                "ocr_warnings": ocr_result["warnings"]
            }

        # Simple text preview for mobile voice output.
        # This is not a semantic AI-generated summary.
        spoken_text_preview = " ".join(extracted_text[:5])

        return {
            "success": True,
            "filename": filename,
            "image_type": "general",
            "extracted_text": extracted_text,
            "text_details": ocr_result["text_details"],
            "total_text_lines": ocr_result["total_text_lines"],
            "average_confidence": ocr_result["average_confidence"],
            "confidence_available": ocr_result["confidence_available"],
            "processing_time_ms": ocr_result["processing_time_ms"],
            "spoken_text_preview": spoken_text_preview,
            "warnings": ocr_result["warnings"],
            "verification_required": True
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }

    finally:
        # Remove temporary files
        if temp_path and temp_path.exists():
            temp_path.unlink()

        if processed_path and processed_path.exists():
            processed_path.unlink()
