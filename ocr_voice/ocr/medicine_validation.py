
import json
from pathlib import Path


CONFIDENCE_THRESHOLD = 0.80


def validate_medicine_info(medicine_info):
    """
    Validate structured medicine information.

    Detects missing, uncertain and low-confidence fields.
    OCR results are never treated as verified medical advice.
    """

    required_fields = [
        "medicine_name",
        "strength",
        "dosage_instructions",
        "manufacturer"
    ]

    missing_fields = []
    uncertain_fields = []
    needs_review_fields = []
    warnings = []

    # 1. Validate required fields
    for field in required_fields:

        field_data = medicine_info.get(field)

        # Check field structure
        if not isinstance(field_data, dict):
            missing_fields.append(field)
            warnings.append(
                f"{field} is missing or has an invalid structure."
            )
            continue

        value = field_data.get("value")
        status = field_data.get("status", "not_found")
        confidence = field_data.get("confidence")

        # Check confidence format
        if confidence is not None:
            if (
                not isinstance(confidence, (int, float))
                or isinstance(confidence, bool)
                or not 0 <= confidence <= 1
            ):
                warnings.append(
                    f"{field} has an invalid confidence value."
                )
                confidence = None

        # Check missing value
        if not isinstance(value, str) or not value.strip():

            if field not in missing_fields:
                missing_fields.append(field)

            if status == "uncertain":
                if field not in uncertain_fields:
                    uncertain_fields.append(field)

                warnings.append(
                    f"{field} could not be read clearly."
                )
            else:
                warnings.append(
                    f"{field} was not found in the image."
                )

            continue

        # Check uncertain or incomplete status
        if status in ["uncertain", "incomplete"]:
            if field not in uncertain_fields:
                uncertain_fields.append(field)

            warnings.append(
                f"{field} requires verification."
            )

        # Check extraction status
        if status == "needs_review":
            if field not in needs_review_fields:
                needs_review_fields.append(field)

            warnings.append(
                f"{field} has low OCR confidence."
            )

        # Check confidence threshold
        if confidence is not None and confidence < CONFIDENCE_THRESHOLD:

            if field not in needs_review_fields:
                needs_review_fields.append(field)

            warnings.append(
                f"{field} has low OCR confidence "
                "and requires manual review."
            )

    # 2. Validate medicine name
    name_data = medicine_info.get("medicine_name", {})

    medicine_name = (
        name_data.get("value")
        if isinstance(name_data, dict)
        else None
    )

    if medicine_name and len(medicine_name.strip()) < 3:
        warnings.append(
            "Medicine name may be unclear."
        )

    # 3. Validate medicine strength
    strength_data = medicine_info.get("strength", {})

    strength = (
        strength_data.get("value")
        if isinstance(strength_data, dict)
        else None
    )

    if strength:
        if not any(
            unit in strength.lower()
            for unit in ["mg", "mcg", "g", "ml"]
        ):
            warnings.append(
                "Strength format needs verification."
            )

    # 4. Validate dosage instructions
    dosage_data = medicine_info.get("dosage_instructions", {})

    dosage = (
        dosage_data.get("value")
        if isinstance(dosage_data, dict)
        else None
    )

    if dosage:

        incomplete_phrases = [
            "physician",
            "doctor",
            "as directed",
            "bythe",
            "by the"
        ]

        if any(
            phrase in dosage.lower()
            for phrase in incomplete_phrases
        ):

            if "dosage_instructions" not in uncertain_fields:
                uncertain_fields.append(
                    "dosage_instructions"
                )

            warnings.append(
                "Dosage instruction may be incomplete. "
                "Check the original medicine label."
            )

    # 5. Remove duplicate warnings
    warnings = list(dict.fromkeys(warnings))

    # 6. Determine completeness
    is_complete = (
        len(missing_fields) == 0
        and len(uncertain_fields) == 0
        and len(needs_review_fields) == 0
        and len(warnings) == 0
    )

    # 7. Final validation response
    validation_result = {
        "is_complete": is_complete,
        "missing_fields": missing_fields,
        "uncertain_fields": uncertain_fields,
        "needs_review_fields": needs_review_fields,
        "warnings": warnings,
        "verification_required": True,
        "safe_to_use_as_medical_instruction": False,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "note": (
            "OCR validation does not confirm medical accuracy. "
            "Always verify the original medicine label or consult "
            "a pharmacist. Never assume an uncertain dosage."
        )
    }

    return validation_result


if __name__ == "__main__":

    results_folder = (
        Path(__file__).resolve().parent.parent / "results"
    )

    input_file = results_folder / "medicine_info.json"

    if not input_file.is_file():
        print("Medicine information not found.")
        print("Run medicine_extraction.py first.")
        raise SystemExit(1)

    # Read medicine extraction JSON
    with open(input_file, "r", encoding="utf-8") as file:
        medicine_info = json.load(file)

    # Validate extracted medicine information
    validation = validate_medicine_info(medicine_info)

    print("\n--- MEDICINE VALIDATION ---")

    print(json.dumps(
        validation,
        indent=4,
        ensure_ascii=False
    ))

    # Save validation JSON
    output_file = results_folder / "medicine_validation.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            validation,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nMedicine validation completed!")
    print("Output:", output_file)
