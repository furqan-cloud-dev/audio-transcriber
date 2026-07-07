"""
chunker.py

Handles long audio files.

Why chunk at all:
- Whisper's own attention window is 30s internally; faster-whisper/openai-
  whisper already handle arbitrarily long files by sliding over that window
  themselves. So for correctness alone, chunking is NOT strictly required.
- We chunk anyway, at a higher level, for three practical engineering reasons:
    1. Memory/latency: decoding a 3-hour call as one giant request means no
       results until the whole thing is done, and one bad allocation can
       blow up the whole job. Chunking lets us stream partial results and
       bound worst-case memory.
    2. Parallelism: independent chunks can be transcribed concurrently
       (multiple workers/GPUs), turning a 3-hour file into a ~few-minute
       wall-clock job instead of a strictly serial one.
    3. Fault isolation & resumability: if chunk 47 of 60 fails (OOM, bad
       audio, worker crash), we only re-run that chunk, not the whole file.

Why silence-based (VAD) splitting instead of fixed-size slicing:
- Cutting exactly every N seconds will frequently slice a word in half,
  which either drops the word or produces two garbled half-transcriptions
  at the boundary.
- Splitting at detected silences means each chunk boundary falls in a
  natural pause, so we don't have to do any word-stitching, just simple
  segment concatenation with a timestamp offset.
- We additionally pad a small overlap around each cut point as a safety
  net for cases where "silence" detection is imperfect (e.g. background
  noise), and drop any duplicate text this creates at the boundary.
"""

from dataclasses import dataclass
from typing import List
from pydub import AudioSegment
from pydub.silence import detect_silence

from transcriber import Segment


LONG_AUDIO_THRESHOLD_SECONDS = 10 * 60      # >10 min triggers chunking
TARGET_CHUNK_SECONDS = 5 * 60               # aim for ~5 min chunks
MIN_SILENCE_LEN_MS = 500                    # what counts as a "pause"
SILENCE_THRESH_DB = -40                     # dBFS below which audio = silence
OVERLAP_MS = 500                            # safety-net overlap at cut points


@dataclass
class Chunk:
    path: str
    offset_seconds: float  # where this chunk starts in the ORIGINAL file


def _find_cut_points_ms(audio: AudioSegment) -> List[int]:
    """
    Find silence windows, then choose cut points near multiples of
    TARGET_CHUNK_SECONDS, snapped to the nearest silence midpoint so we
    never cut mid-word.
    """
    silences = detect_silence(
        audio, min_silence_len=MIN_SILENCE_LEN_MS, silence_thresh=SILENCE_THRESH_DB
    )
    silence_midpoints = [(s + e) // 2 for s, e in silences]

    duration_ms = len(audio)
    target_ms = TARGET_CHUNK_SECONDS * 1000
    cut_points = []
    next_target = target_ms
    for mid in silence_midpoints:
        if mid >= next_target:
            cut_points.append(mid)
            next_target = mid + target_ms
    return [p for p in cut_points if 0 < p < duration_ms]


def split_on_silence_boundaries(wav_path: str, out_dir: str) -> List[Chunk]:
    audio = AudioSegment.from_wav(wav_path)
    duration_ms = len(audio)

    if duration_ms <= LONG_AUDIO_THRESHOLD_SECONDS * 1000:
        return [Chunk(path=wav_path, offset_seconds=0.0)]

    cut_points = _find_cut_points_ms(audio)
    boundaries = [0] + cut_points + [duration_ms]

    chunks = []
    for i in range(len(boundaries) - 1):
        start = max(0, boundaries[i] - (OVERLAP_MS if i > 0 else 0))
        end = min(duration_ms, boundaries[i + 1] + OVERLAP_MS)
        piece = audio[start:end]
        out_path = f"{out_dir}/chunk_{i:03d}.wav"
        piece.export(out_path, format="wav")
        chunks.append(Chunk(path=out_path, offset_seconds=start / 1000.0))
    return chunks


def merge_chunk_segments(chunk_segment_lists: List[List[Segment]], chunks: List[Chunk]) -> List[Segment]:
    """
    Offset each chunk's segment timestamps back into the original file's
    timeline, and drop segments that are pure duplicates caused by the
    OVERLAP_MS safety margin (same text re-appearing at the start of the
    next chunk).
    """
    merged: List[Segment] = []
    for chunk, segments in zip(chunks, chunk_segment_lists):
        for seg in segments:
            absolute = Segment(
                start=seg.start + chunk.offset_seconds,
                end=seg.end + chunk.offset_seconds,
                text=seg.text,
            )
            if merged and merged[-1].text.strip() == absolute.text.strip() and \
               absolute.start < merged[-1].end + 1.0:
                continue  # skip duplicate from overlap region
            merged.append(absolute)
    return merged
