
import wave
from pathlib import Path


def validate_audio_file(audio_path):
    """
    Validate WAV audio before speech recognition.
    """

    path = Path(audio_path)

    if not path.is_file():
        return {
            "success": False,
            "error": "Audio file not found."
        }

    if path.suffix.lower() != ".wav":
        return {
            "success": False,
            "error": "Only WAV audio files are supported currently."
        }

    try:
        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            sample_rate = audio.getframerate()
            frames = audio.getnframes()
            duration = frames / float(sample_rate)

        if duration <= 0:
            return {"success": False, "error": "Audio is empty."}

        if duration > 120:
            return {
                "success": False,
                "error": "Audio must be 120 seconds or shorter."
            }

        return {
            "success": True,
            "duration_seconds": round(duration, 2),
            "channels": channels,
            "sample_rate": sample_rate
        }

    except (wave.Error, EOFError):
        return {
            "success": False,
            "error": "Invalid or unsupported WAV audio file."
        }
