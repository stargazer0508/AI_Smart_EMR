import whisper
from pydub import AudioSegment
import os
import audioop

# Load Whisper model (small or medium for faster inference)
model = whisper.load_model("small")

def transcribe_audio(audio_path: str):
    """
    Converts uploaded audio to text using Whisper, automatically detects
    Telugu + English (and other Indian languages if mixed).
    """
    # Convert input to WAV (if not already)
    if not audio_path.endswith(".wav"):
        sound = AudioSegment.from_file(audio_path)
        audio_path = audio_path.rsplit(".", 1)[0] + ".wav"
        sound.export(audio_path, format="wav")

    # Run Whisper transcription with language auto-detection
    result = model.transcribe(audio_path, task="transcribe", language=None)

    text = result["text"].strip()
    detected_lang = result.get("language", "unknown")

    print(f"🗣️ Detected Language: {detected_lang}")
    print(f"📝 Transcribed Text: {text}")

    return {"language": detected_lang, "text": text}
