from .intent.intent_recognition import recognize_intent
from .intent.intent_validation import validate_intent
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException

from .ocr.ocr_service import (
    process_uploaded_image,
    process_general_image
)

from .speech.speech_to_text import transcribe_audio
from .speech.speech_validation import validate_transcription


app = FastAPI(title="AURA AI OCR and Voice API")


@app.get("/")
def home():
    return {
        "message": "AURA AI OCR and Voice API is running",
        "status": "ready"
    }


@app.post("/upload-medicine")
async def upload_medicine(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png", "image/webp"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Please upload JPG, PNG or WEBP image."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image.")

    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

    result = process_uploaded_image(
        image_bytes,
        file.filename or "uploaded_image.jpg"
    )

    if not result.get("success"):
        raise HTTPException(
            status_code=422,
            detail=result.get("error")
        )

    return result


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png", "image/webp"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Please upload JPG, PNG or WEBP image."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image.")

    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")

    result = process_general_image(
        image_bytes,
        file.filename or "uploaded_image.jpg"
    )

    if not result.get("success"):
        raise HTTPException(
            status_code=422,
            detail=result.get("error")
        )

    return result


@app.post("/speech-to-text")
async def speech_to_text(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".wav":
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file."
        )

    allowed_types = [
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "application/octet-stream"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format. Please upload WAV."
        )

    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Empty audio file."
        )

    if len(audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Audio exceeds 10 MB."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        result = transcribe_audio(str(temp_path))

        if not result.get("success"):
            error_message = result.get("error", "Speech recognition failed.")

            if "service unavailable" in error_message.lower():
                raise HTTPException(status_code=503, detail=error_message)

            raise HTTPException(status_code=422, detail=error_message)

        validation = validate_transcription(result)

        return {
            "success": True,
            "transcription": result,
            "validation": validation
        }

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

@app.post("/voice-command")
async def voice_command(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".wav":
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file."
        )

    audio_bytes = await file.read()

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    if len(audio_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio exceeds 10 MB.")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        transcription = transcribe_audio(str(temp_path))

        if not transcription.get("success"):
            raise HTTPException(
                status_code=422,
                detail=transcription.get("error", "Speech recognition failed.")
            )

        intent_result = recognize_intent(
            transcription["transcribed_text"]
        )

        validation = validate_intent(intent_result)

        return {
            "success": True,
            "transcription": transcription,
            "intent_result": intent_result,
            "intent_validation": validation
        }

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
