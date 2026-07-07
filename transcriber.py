"""
transcriber.py

Wraps the actual speech-to-text engine behind a small interface so the
rest of the pipeline (chunking, merging, API layer) never has to know
which ASR backend is in use.

Two backends are provided:

1. WhisperBackend   - real transcription using faster-whisper (CTranslate2
                       reimplementation of OpenAI Whisper). Chosen over the
                       original openai-whisper package because it's ~4x
                       faster on CPU and uses far less memory, which matters
                       a lot once you're processing long files or running
                       this as a service under load.

2. MockBackend       - deterministic fake segments, no model download or
                       GPU required. Used for local dev / unit tests / this
                       sandboxed environment where we can't pull multi-GB
                       model weights from the network. Swapping backends
                       is a one-line change (see pipeline.py).

Segment contract (shared by both backends):
    {"start": float_seconds, "end": float_seconds, "text": str}
"""

from dataclasses import dataclass
from typing import List, Protocol


@dataclass
class Segment:
    start: float
    end: float
    text: str

    def to_dict(self):
        return {"start": round(self.start, 2), "end": round(self.end, 2), "text": self.text}


class TranscriberBackend(Protocol):
    def transcribe(self, wav_path: str) -> List[Segment]:
        ...


class WhisperBackend:
    """Real backend using faster-whisper."""

    def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "int8"):
        # Imported lazily so the mock backend can be used without this
        # dependency (and its model download) being present at all.
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, wav_path: str) -> List[Segment]:
        segments, info = self.model.transcribe(
            wav_path,
            vad_filter=True,       # skip silence instead of hallucinating text on it
            beam_size=5,
        )
        return [Segment(start=s.start, end=s.end, text=s.text.strip()) for s in segments]


class MockBackend:
    """
    Fake backend for offline development/testing. Produces plausible,
    deterministic segments based on file duration so the rest of the
    pipeline (chunk merging, timestamp offsetting, API responses) can be
    fully exercised without a real model.
    """

    SAMPLE_SENTENCES = [
        "Thanks for calling support, how can I help you today.",
        "I'm having trouble accessing my account since yesterday.",
        "Sure, let me pull up your account details.",
        "Can you confirm the email address on file.",
        "Yes, it's the one ending in at example dot com.",
        "I see the issue, your account was temporarily locked.",
        "I've gone ahead and unlocked it for you now.",
        "Great, thank you so much for the quick help.",
        "You're welcome, is there anything else I can help with.",
        "No that's all, have a good day.",
    ]

    def __init__(self, avg_segment_seconds: float = 4.0):
        self.avg_segment_seconds = avg_segment_seconds

    def transcribe(self, wav_path: str) -> List[Segment]:
        from audio_utils import probe_duration_seconds
        duration = probe_duration_seconds(wav_path)

        segments = []
        t = 0.0
        i = 0
        while t < duration:
            seg_len = min(self.avg_segment_seconds, duration - t)
            text = self.SAMPLE_SENTENCES[i % len(self.SAMPLE_SENTENCES)]
            segments.append(Segment(start=t, end=t + seg_len, text=text))
            t += seg_len
            i += 1
        return segments
