
import time
import speech_recognition as sr

from .audio_preprocessing import validate_audio_file


def transcribe_audio(audio_path, language="en-IN"):
    """
    Convert speech in a WAV file into text using Google Speech Recognition.
    Internet connection is required.
    """

    validation = validate_audio_file(audio_path)

    if not validation["success"]:
        return {
            "success": False,
            "error": validation["error"]
        }

    recognizer = sr.Recognizer()
    start_time = time.perf_counter()

    try:
        with sr.AudioFile(str(audio_path)) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(
            audio_data,
            language=language
        )

        processing_time_ms = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        return {
            "success": True,
            "transcribed_text": text,
            "language": language,
            "duration_seconds": validation["duration_seconds"],
            "processing_time_ms": processing_time_ms,
            "recognition_engine": "Google Speech Recognition"
        }

    except sr.UnknownValueError:
        return {
            "success": False,
            "error": "Speech could not be understood. Please speak clearly."
        }

    except sr.RequestError:
        return {
            "success": False,
            "error": "Speech recognition service unavailable. Check internet connection."
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }
