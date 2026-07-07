"""
pipeline.py

Orchestrates the full flow:

    arbitrary audio file
        -> normalize format (audio_utils)
        -> chunk if long (chunker)
        -> transcribe each chunk (transcriber)
        -> merge + re-offset timestamps (chunker)
        -> JSON transcript out

Usage:
    python pipeline.py input.mp3 --backend mock
    python pipeline.py input.wav --backend whisper --model small
"""

import argparse
import json
import os
import sys
import tempfile

from audio_utils import normalize_to_wav, probe_duration_seconds, AudioFormatError
from chunker import split_on_silence_boundaries, merge_chunk_segments, LONG_AUDIO_THRESHOLD_SECONDS
from transcriber import WhisperBackend, MockBackend


def build_backend(name: str, model_size: str):
    if name == "mock":
        return MockBackend()
    if name == "whisper":
        return WhisperBackend(model_size=model_size)
    raise ValueError(f"Unknown backend '{name}'")


def transcribe_file(input_path: str, backend_name: str = "mock", model_size: str = "small") -> dict:
    work_dir = tempfile.mkdtemp(prefix="asr_job_")

    # 1. Normalize format (handles wav/mp3/m4a/flac/ogg/... transparently)
    wav_path = normalize_to_wav(input_path, out_dir=work_dir)
    duration = probe_duration_seconds(wav_path)

    backend = build_backend(backend_name, model_size)

    # 2. Chunk if the file is long; single-chunk "list of one" otherwise
    chunks = split_on_silence_boundaries(wav_path, out_dir=work_dir)

    # 3. Transcribe each chunk independently (this loop is the natural
    #    place to swap in a process/thread pool or a job queue for
    #    parallel processing across chunks -- each chunk is fully
    #    self-contained, so this is embarrassingly parallel).
    all_chunk_segments = [backend.transcribe(chunk.path) for chunk in chunks]

    # 4. Merge back into one timeline
    merged_segments = merge_chunk_segments(all_chunk_segments, chunks)

    return {
        "source_file": os.path.basename(input_path),
        "duration_seconds": round(duration, 2),
        "chunked": len(chunks) > 1,
        "num_chunks": len(chunks),
        "language": "en",  # would come from backend.info in the real whisper path
        "segments": [s.to_dict() for s in merged_segments],
        "text": " ".join(s.text.strip() for s in merged_segments),
    }


def main():
    parser = argparse.ArgumentParser(description="Audio -> timestamped transcript pipeline")
    parser.add_argument("input", help="Path to audio file (wav, mp3, m4a, flac, ogg, ...)")
    parser.add_argument("--backend", choices=["mock", "whisper"], default="mock")
    parser.add_argument("--model", default="small", help="Whisper model size (tiny/base/small/medium/large-v3)")
    parser.add_argument("--out", default=None, help="Where to write JSON output (default: stdout)")
    args = parser.parse_args()

    try:
        result = transcribe_file(args.input, backend_name=args.backend, model_size=args.model)
    except AudioFormatError as e:
        print(f"Audio format error: {e}", file=sys.stderr)
        sys.exit(1)

    output = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
    else:
        print(output)


if __name__ == "__main__":
    main()
