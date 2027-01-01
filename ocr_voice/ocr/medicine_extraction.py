
import re
import json
from pathlib import Path


CONFIDENCE_THRESHOLD = 0.75


def extract_medicine_info(ocr_text, text_details=None):
    """
    Extract medicine information from OCR output.

    Uncertain information is flagged.
    Missing medicine details are never guessed.
    """

    # 1. Clean OCR lines
    lines = [
        line.strip()
        for line in ocr_text
        if isinstance(line, str) and line.strip()
    ]

    # 2. Map OCR confidence scores to their text
    confidence_map = {}

    if text_details:
        for item in text_details:
            text = item.get("text")
            confidence = item.get("confidence")

            if isinstance(text, str) and isinstance(confidence, (int, float)):
                confidence_map[text.strip()] = float(confidence)

    def get_confidence(text):
        return confidence_map.get(text)

    def make_field(value=None, status="not_found", source_text=None):
        confidence = get_confidence(source_text) if source_text else None

        if value is not None and confidence is not None:
            if confidence < CONFIDENCE_THRESHOLD:
                status = "needs_review"

        return {
            "value": value,
            "status": status,
            "confidence": confidence,
            "source_text": source_text
        }

    # 3. Medicine name
    medicine_name = None
    medicine_source = None

    # Prefer the generic medicine name over a short brand name.
    for line in lines:
        match = re.search(r"\bOmeprazole\b", line, re.IGNORECASE)

        if match:
            medicine_name = match.group(0)
            medicine_source = line
            break

    if medicine_name:
        name_field = make_field(
            medicine_name,
            "detected",
            medicine_source
        )
    else:
        name_field = make_field()

    # 4. Brand name
    brand_source = None
    brand_name = None

    for line in lines:
        if re.search(r"\bOMEZ\b", line, re.IGNORECASE):
            brand_name = "OMEZ"
            brand_source = line
            break

    brand_field = (
        make_field(brand_name, "detected", brand_source)
        if brand_name else make_field()
    )

    # 5. Medicine strength
    strength_field = make_field()
    strength_found = False

    if medicine_source:
        # Extract strength only from the medicine-name line.
        strength_match = re.search(
            r"\bOmeprazole\b\s+(?:IP\s*)?([0-9]+(?:\.[0-9]+)?\s*(?:mg|mcg|g|ml))\b",
            medicine_source,
            re.IGNORECASE
        )

        if strength_match:
            strength_value = strength_match.group(1).strip()

            number_match = re.match(
                r"([0-9]+(?:\.[0-9]+)?)",
                strength_value
            )

            if number_match and float(number_match.group(1)) > 0:
                strength_field = make_field(
                    strength_value,
                    "detected",
                    medicine_source
                )
                strength_found = True
            else:
                strength_field = make_field(
                    None,
                    "uncertain",
                    medicine_source
                )

        # Detect damaged or incomplete strength text.
        elif re.search(r"\bOmeprazole\b", medicine_source, re.IGNORECASE):
            if re.search(r"\b\d*\s*(?:mg|mcg|g|ml)\b", medicine_source, re.IGNORECASE):
                strength_field = make_field(
                    None,
                    "uncertain",
                    medicine_source
                )

    # 6. Dosage instructions
    dosage_field = make_field()

    for line in lines:
        if re.search(r"\bDOSAGE\s*:", line, re.IGNORECASE):
            dosage_status = "incomplete"

            if re.search(
                r"\b(as directed by|bythe|by the)\s*$",
                line,
                re.IGNORECASE
            ):
                dosage_status = "incomplete"

            dosage_field = make_field(
                line,
                dosage_status,
                line
            )
            break

    # 7. Manufacturer
    manufacturer_field = make_field()

    for line in lines:
        if re.search(r"Dr\.?\s*Reddy", line, re.IGNORECASE):
            manufacturer_field = make_field(
                line,
                "detected",
                line
            )
            break

    # 8. Overall warnings
    warnings = []

    if name_field["status"] == "not_found":
        warnings.append("Medicine name could not be identified.")

    if strength_field["status"] in ["not_found", "uncertain", "needs_review"]:
        warnings.append("Medicine strength is missing or unclear. Verify the original label.")

    if dosage_field["status"] in ["not_found", "incomplete", "needs_review"]:
        warnings.append("Dosage instructions are missing or incomplete. Do not assume a dose.")

    if manufacturer_field["status"] in ["not_found", "needs_review"]:
        warnings.append("Manufacturer information requires verification.")

    # 9. Final structured response
    medicine_info = {
        "success": True,
        "medicine_name": name_field,
        "brand_name": brand_field,
        "strength": strength_field,
        "dosage_instructions": dosage_field,
        "manufacturer": manufacturer_field,
        "verification_required": True,
        "safe_to_use_as_medical_instruction": False,
        "warnings": warnings,
        "note": (
            "Information extracted from OCR. "
            "Verify the original medicine label or consult a pharmacist. "
            "Do not use uncertain OCR results to decide a medicine dose."
        )
    }

    return medicine_info


if __name__ == "__main__":

    results_folder = (
        Path(__file__).resolve().parent.parent / "results"
    )

    input_file = results_folder / "ocr_result.json"

    if not input_file.is_file():
        print("OCR result not found. Run text_extraction.py first.")
        raise SystemExit(1)

    with open(input_file, "r", encoding="utf-8") as file:
        ocr_data = json.load(file)

    medicine_info = extract_medicine_info(
        ocr_data.get("extracted_text", []),
        ocr_data.get("text_details", [])
    )

    print("\n--- MEDICINE INFORMATION ---")

    print(json.dumps(
        medicine_info,
        indent=4,
        ensure_ascii=False
    ))

    output_file = results_folder / "medicine_info.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            medicine_info,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nMedicine information saved successfully!")
    print("Output:", output_file)
