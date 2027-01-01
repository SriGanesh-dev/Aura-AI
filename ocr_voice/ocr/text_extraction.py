import json
import time
from pathlib import Path

from paddleocr import PaddleOCR
from .image_preprocessing import preprocess_image


# OCR confidence threshold
CONFIDENCE_THRESHOLD = 0.75


# Initialize PaddleOCR

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,
    enable_mkldnn=False
)

def extract_text_with_details(image_path):
    """
    Extract text with confidence scores and processing time.

    Confidence scores are model estimates, not guarantees
    that the extracted text is correct.
    """

    start_time = time.perf_counter()

    results = ocr.predict(str(image_path))

    extracted_lines = []

    for result in results:

        data = result.json

        if callable(data):
            data = data()

        if not isinstance(data, dict):
            continue

        page_data = data.get("res", data)

        if not isinstance(page_data, dict):
            continue

        texts = page_data.get("rec_texts", [])
        scores = page_data.get("rec_scores", [])

        for index, text in enumerate(texts):

            if not isinstance(text, str) or not text.strip():
                continue

            # Get confidence score when available
            confidence = None

            if index < len(scores):
                try:
                    confidence = float(scores[index])
                except (TypeError, ValueError):
                    confidence = None

            extracted_lines.append({
                "text": text.strip(),
                "confidence": confidence
            })

    processing_time_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    # Calculate average confidence using available scores
    available_scores = [
        line["confidence"]
        for line in extracted_lines
        if line["confidence"] is not None
    ]

    average_confidence = None

    if available_scores:
        average_confidence = round(
            sum(available_scores) / len(available_scores),
            4
        )

    # Identify low-confidence lines
    low_confidence_lines = [
        line for line in extracted_lines
        if (
            line["confidence"] is not None
            and line["confidence"] < CONFIDENCE_THRESHOLD
        )
    ]

    # Generate warnings
    warnings = []

    if not extracted_lines:
        warnings.append(
            "No readable text detected. Please capture the image again."
        )

    if extracted_lines and not available_scores:
        warnings.append(
            "OCR confidence scores are unavailable."
        )

    if low_confidence_lines:
        warnings.append(
            "Some text may be unclear. Please verify the highlighted lines."
        )

    if average_confidence is not None and average_confidence < CONFIDENCE_THRESHOLD:
        warnings.append(
            "Overall OCR confidence is low. A clearer image is recommended."
        )

    return {
        "success": bool(extracted_lines),
        "extracted_text": [
            line["text"] for line in extracted_lines
        ],
        "text_details": extracted_lines,
        "total_text_lines": len(extracted_lines),
        "average_confidence": average_confidence,
        "confidence_available": bool(available_scores),
        "low_confidence_lines": low_confidence_lines,
        "processing_time_ms": processing_time_ms,
        "warnings": warnings
    }


def extract_text(image_path):
    """
    Compatibility function.

    Existing services can continue receiving a list of text lines.
    """

    details = extract_text_with_details(image_path)

    return details["extracted_text"]


if __name__ == "__main__":

    image_path = input("Enter image path: ").strip().strip('"')
    original_path = Path(image_path)

    if not original_path.is_file():
        print("Error: Image file not found!")
        raise SystemExit(1)

    processed_path = None

    try:
        print("\n--- IMAGE PREPROCESSING ---")

        processed_path = preprocess_image(original_path)

        print("Preprocessing completed!")
        print("Processed image:", processed_path)

        print("\n--- OCR TEXT EXTRACTION ---")

        output_data = extract_text_with_details(processed_path)

        for line in output_data["text_details"]:
            confidence = line["confidence"]

            if confidence is None:
                print(f'{line["text"]} | Confidence: unavailable')
            else:
                print(
                    f'{line["text"]} | Confidence: {confidence:.4f}'
                )

        print("\n--- OCR SUMMARY ---")
        print("Total text lines:", output_data["total_text_lines"])
        print("Average confidence:", output_data["average_confidence"])
        print("Processing time (ms):", output_data["processing_time_ms"])

        if output_data["warnings"]:
            print("\nWarnings:")

            for warning in output_data["warnings"]:
                print("-", warning)

        results_folder = (
            Path(__file__).resolve().parent.parent / "results"
        )
        results_folder.mkdir(parents=True, exist_ok=True)

        # Save plain text
        text_file = results_folder / "ocr_result.txt"

        text_file.write_text(
            "\n".join(output_data["extracted_text"]),
            encoding="utf-8"
        )

        # Save structured JSON
        output_data["original_image"] = str(original_path.resolve())
        output_data["processed_image"] = str(
            Path(processed_path).resolve()
        )

        json_file = results_folder / "ocr_result.json"

        with open(json_file, "w", encoding="utf-8") as file:
            json.dump(
                output_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n--- OUTPUT SAVED ---")
        print("Text file:", text_file)
        print("JSON file:", json_file)

    except Exception as error:
        print("\nError:", error)

    finally:
        if processed_path and Path(processed_path).exists():
            Path(processed_path).unlink()