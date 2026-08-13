import io
import wave
from faster_whisper import WhisperModel

_model = None

# Rough speed factor: base model on CPU processes audio at ~6-8x real-time.
# i.e. a 30-min recording takes roughly 30/7 ≈ 4-5 minutes.
ESTIMATED_SPEED_FACTOR = 7


def get_model():
    global _model
    if _model is None:
        # "base" model = good balance of speed vs accuracy for CPU use
        _model = WhisperModel("base", device="cpu", compute_type="int8")
    return _model


def get_audio_duration_seconds(audio_bytes):
    """Estimate duration (in seconds) of a WAV audio file from its raw bytes."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate)
    except Exception:
        return None


def estimate_transcription_time(duration_seconds):
    """Return a rough estimate (in seconds) of how long transcription will take."""
    if duration_seconds is None:
        return None
    return duration_seconds / ESTIMATED_SPEED_FACTOR


def transcribe_audio(audio_bytes):
    """Takes raw audio bytes (wav) and returns transcribed text using faster-whisper (runs locally, no length limit)."""
    model = get_model()
    audio_file = io.BytesIO(audio_bytes)
    segments, info = model.transcribe(audio_file, beam_size=5)
    text = " ".join(segment.text.strip() for segment in segments)
    return text.strip() if text.strip() else "[Could not understand audio]"