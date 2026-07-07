# Audio Transcriber

# Transcription Pipeline

A small, testable pipeline that turns an arbitrary audio file into a
timestamped transcript, plus a thin HTTP wrapper around it.

```
audio file (any format)
      │
      ▼
audio_utils.normalize_to_wav()      # ffmpeg -> 16kHz mono PCM WAV
      │
      ▼
chunker.split_on_silence_boundaries() # no-op if short; splits at pauses if long
      │
      ▼
transcriber.WhisperBackend/MockBackend.transcribe()  # per chunk
      │
      ▼
chunker.merge_chunk_segments()      # re-offset timestamps, dedupe overlaps
      │
      ▼
JSON: { segments: [{start, end, text}], text, duration_seconds, ... }
```

## Files

| File | Responsibility |
|---|---|
| `audio_utils.py` | Format normalization + duration probing (ffmpeg/ffprobe) |
| `transcriber.py` | ASR backend interface: real (`faster-whisper`) and `Mock` |
| `chunker.py` | Long-file splitting on silence + timestamp re-merging |
| `pipeline.py` | Orchestration + CLI entrypoint |
| `service.py` | FastAPI wrapper (`POST /transcribe`) |

## Running it

```bash
pip install -r requirements.txt

# CLI, no model download required (uses the mock backend):
python pipeline.py my_audio.mp3 --backend mock

# CLI, real transcription:
python pipeline.py my_audio.mp3 --backend whisper --model small

# As a service:
uvicorn service:app --reload
curl -F "file=@my_audio.mp3" http://127.0.0.1:8000/transcribe
```

I used `faster-whisper` (CTranslate2 reimplementation of Whisper) rather
than the original `openai-whisper` package or a cloud API. Reasoning:
open weights (no per-request billing or data-leaves-the-building
concerns), and it's meaningfully faster/lighter on CPU than the
reference implementation, which matters once this is running as a
service under real load rather than a one-off script. I also included a
`MockBackend` behind the same interface — that's what actually let me
develop, run, and demo the rest of the pipeline (format handling,
chunking, timestamp merging, the API layer) in this sandbox, without
needing network access to pull multi-GB model weights. Swapping backends
is a one-line change in `pipeline.py`, which is really the point of
having the interface at all: the rest of the system genuinely doesn't
care which engine produced the segments.

## How I handle different audio formats

I normalize every input to one canonical format — **16kHz, mono, 16-bit
PCM WAV** — via `ffmpeg`, before anything else touches it (`audio_utils.py`).

Rather than writing per-format handling (WAV parsing here, MP3 decoding
there, M4A/AAC elsewhere), I delegate that entirely to ffmpeg, which
already understands essentially every container/codec you'll encounter
in practice (mp3, wav, m4a, flac, ogg/opus, webm — even pulling audio out
of a video file). That keeps the pipeline's own code format-agnostic:
everything downstream of `normalize_to_wav()` only ever sees one shape of
input.

16kHz mono is the specific target because that's Whisper's native
training rate — feeding it anything else means the library silently
resamples/downmixes on your behalf, which hides bugs and makes behavior
inconsistent across input formats. Doing it explicitly, up front, means
I can also reason cleanly about timestamps in one consistent unit
throughout the rest of the pipeline. Malformed or unsupported input
surfaces as a clear `AudioFormatError` (from a non-zero ffmpeg exit
code) rather than a confusing failure two layers deeper in the ASR
library.

## How I handle long audio files

Whisper-family models internally already handle arbitrarily long audio
by sliding a 30-second attention window over it — so pure *correctness*
doesn't strictly require chunking at the application level. I chunk
anyway, for practical engineering reasons (`chunker.py`):

1. **Bounded memory & streaming partial results.** A single 3-hour file
   as one request means no output until the entire job finishes, and one
   bad allocation can sink the whole thing. Chunking bounds memory per
   unit of work and lets partial results stream back as they're ready.
2. **Parallelism.** Chunks are independent, so they're embarrassingly
   parallel — a multi-hour file can be spread across several
   workers/GPUs and come back in a fraction of the wall-clock time of
   sequential processing. (In `pipeline.py`, the
   `[backend.transcribe(c.path) for c in chunks]` line is the natural
   spot to swap in a thread/process pool or a job queue.)
3. **Fault isolation.** If one chunk fails (OOM, corrupt audio segment,
   worker crash), only that chunk needs to be retried, not the whole
   file.

The chunking itself is **silence-aware, not fixed-interval**: I detect
silence windows with `pydub.silence.detect_silence` and cut near
multiples of a target chunk length (~5 min), snapped to the nearest
silence midpoint. Naively slicing every N seconds will regularly cut a
word in half, corrupting text at every boundary. Cutting at a natural
pause means each chunk's transcript can just be concatenated — no
word-level stitching logic needed. I also pad a small overlap (500ms)
around each cut as a safety margin for imperfect silence detection, and
drop the resulting duplicate segment text at merge time
(`merge_chunk_segments`).

Files under a ~10 minute threshold skip chunking entirely and go through
as a single "chunk," so the short-file path has no added complexity or
latency.

### What I'd add for a real production version
- Async job queue (Celery/RQ + Redis, or SQS) instead of a synchronous
  HTTP request for `/transcribe`, so long files don't risk client/proxy
  timeouts — `service.py` has a note on exactly where that swap goes.
- Real diarization/speaker labels if the use case needs "who said what,"
  not just "what was said" (e.g. `pyannote.audio`).
- Language detection returned per-file rather than the hardcoded `"en"`
  placeholder in the mock path — `faster-whisper`'s `info.language`
  already gives you this for free.
- Retries with backoff per chunk, and a dead-letter path for chunks that
  fail repeatedly, so one bad chunk doesn't block the rest of a large
  batch job.
