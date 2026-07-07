"""
audio_utils.py

Handles the "any input audio -> known-good input" problem.

Design decision: instead of writing per-format parsers (WAV vs MP3 vs
M4A vs OGG vs ...), we normalize EVERYTHING to a single canonical format
before it ever touches the ASR model:

    16kHz, mono, 16-bit PCM WAV

Reasons:
- Whisper (and virtually every modern ASR model) was trained on 16kHz
  mono audio internally anyway -- feeding it anything else means the
  library silently resamples/downmixes for you, which (a) hides bugs,
  (b) makes behavior inconsistent across input formats, and (c) makes
  timestamp math harder to reason about.
- ffmpeg already understands ~every container/codec in the wild
  (mp3, wav, m4a/aac, flac, ogg/opus, webm, even video files with an
  audio track). Delegating format handling to ffmpeg means we don't
  maintain a format matrix ourselves.
- Normalizing once, up front, means every downstream component
  (chunker, transcriber) only ever has to deal with ONE format.
"""

import subprocess
import shutil
import json
import os
import tempfile


class AudioFormatError(RuntimeError):
    pass


def ensure_ffmpeg_available():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise AudioFormatError(
            "ffmpeg/ffprobe not found on PATH. Install ffmpeg to support "
            "arbitrary input audio/video formats."
        )


def probe_duration_seconds(path: str) -> float:
    """Use ffprobe to get duration without decoding the whole file."""
    ensure_ffmpeg_available()
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AudioFormatError(f"Could not probe '{path}': {result.stderr.strip()}")
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, ValueError) as e:
        raise AudioFormatError(f"Unexpected ffprobe output for '{path}'") from e


def normalize_to_wav(input_path: str, out_dir: str = None) -> str:
    """
    Convert an arbitrary audio (or video-with-audio) file into a
    canonical 16kHz mono 16-bit PCM WAV file, saved to a temp/out dir.

    Returns the path to the normalized WAV file.
    """
    ensure_ffmpeg_available()

    if not os.path.exists(input_path):
        raise AudioFormatError(f"Input file not found: {input_path}")

    out_dir = out_dir or tempfile.mkdtemp(prefix="asr_norm_")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f"{base}.norm.wav")

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",          # mono
        "-ar", "16000",      # 16kHz sample rate (Whisper's native rate)
        "-c:a", "pcm_s16le", # uncompressed 16-bit PCM
        "-vn",               # drop any video stream if present
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AudioFormatError(
            f"ffmpeg failed to normalize '{input_path}':\n{result.stderr[-1500:]}"
        )
    return out_path
