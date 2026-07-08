# Audio Transcriber

Build a transcription service using faster-whisper that handles various audio formats through ffmpeg normalization, processes long files via chunking and voice activity detection, and outputs timestamped segments.
A modular Python project with a core transcription pipeline that handles format conversion and chunking, plus a lightweight FastAPI wrapper to expose it as a service.

Include a mock transcriber backend for testing so the pipeline runs end-to-end without needing to download model weights, while keeping the real faster-whisper integration available for production use.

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


For the chunker module to handle long audio files by splitting them based on silence detection and managing timestamp offsets when merging segments back together.

Chunking correctly split the ~12 min file into 3 chunks at silence boundaries, and timestamps were re-offset seamlessly across the full 726s timeline with no gaps or overlaps. Now the FastAPI service wrapper, requirements, and README.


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




### Pipeline flow: 
audio (any format) → normalize_to_wav → split_on_silence_boundaries (no-op if short) → transcribe per chunk → merge_chunk_segments (re-offset + dedupe) → JSON transcript.
Files:

audio_utils.py — ffmpeg-based normalization to 16kHz mono WAV + duration probing
transcriber.py — backend interface with WhisperBackend (real, via faster-whisper) and MockBackend (deterministic fake segments, used here since this sandbox can't pull multi-GB model weights over the network)
chunker.py — silence-aware splitting for long files + timestamp re-merging
pipeline.py — CLI orchestration
service.py — FastAPI wrapper (POST /transcribe)



### Concurrent uploads
The core move is to decouple accepting an upload from processing it. A synchronous POST /transcribe that blocks until transcription finishes doesn't survive concurrency — one 3-hour call ties up a request thread/worker for the duration, and N concurrent long files means N blocked workers plus real risk of client/proxy timeouts.
So:

POST /transcribe does the minimum: validate the file, write it to durable storage (object store, not local disk — see below), enqueue a job, return a job_id immediately (202 Accepted).
A pool of stateless workers (Celery/RQ/Sidekiq-style, or just consumers off SQS/Kafka/Redis Streams) pull jobs off the queue and run the actual pipeline.
The queue is the concurrency control point: I'd size the worker pool to available CPU/GPU capacity and let the queue absorb bursts rather than trying to handle burst concurrency in the request path itself. Autoscaling workers on queue depth is the natural next step.
Within a single job, the chunking from Part 1 gives a second level of parallelism — chunks of one file can be fanned out across multiple workers and joined, which matters a lot for the "one huge file" case as opposed to "many concurrent files."
I'd rate-limit at the API layer (per API key/user) so one client can't starve the queue for everyone else, and separate queues/priorities if there's a mix of "interactive, needs low latency" vs "batch" workloads.

## Storing audio and transcripts
Two different lifecycles, so I'd treat them differently rather than shoving both in one system:

### Audio (raw input + normalized WAV):

Object storage (S3/GCS/Azure Blob), not a database or local disk — audio blobs are large, immutable once uploaded, and object stores give you cheap durability, lifecycle policies, and signed URLs for direct client upload/download without routing bytes through your API servers.
Key by something like {tenant_id}/{upload_id}/original.{ext} and .../normalized.wav. I'd keep the original as uploaded (for re-processing if the model/pipeline improves later) and the normalized WAV as a cache, with a lifecycle rule to expire the normalized copy after some retention window since it's regenerable.
Tiering: hot storage for recent/active jobs, moved to cold/archive storage (S3 Glacier etc.) after some age if there's a retention requirement but no ongoing access need. If there isn't a legal/product reason to keep raw audio long-term, I'd default to deleting it and keeping only the transcript — audio is the more sensitive artifact from a privacy standpoint.

### Transcripts:

Structured, queryable, comparatively small — this belongs in a database, not a blob store. A document store (Postgres with JSONB, or Mongo) works well: one row/document per job with segments as a JSON array ({start, end, text}), plus metadata (duration, language, backend/model version used, status, timestamps).
If downstream use cases need full-text search over transcripts (likely, e.g. "find calls where the customer mentioned refund"), I'd also index transcript text into something like Elasticsearch/OpenSearch or Postgres full-text search, keyed back to the job id.
I'd store which model/backend version produced a transcript — that's important for reproducibility and for knowing which jobs to re-run if you upgrade the ASR model later.


### Retry / recovery for failed transcriptions
A few layers, matching the failure modes:

Job-level status machine: each job has an explicit state — queued → processing → succeeded | failed | retrying. Persisted in the DB, not just in-memory in a worker, so a crashed worker doesn't silently lose track of a job.
Automatic retry with backoff for transient failures (worker OOM, network blip pulling from storage, model server momentarily unavailable): a bounded number of retries (e.g. 3) with exponential backoff, requeued rather than retried in-place so a different worker can pick it up.
Chunk-level retry, from Part 1's chunking design: if a job is split into chunks and one chunk fails, only that chunk gets retried/requeued, not the whole file. This is one of the main practical payoffs of chunking long files in the first place.
Dead-letter queue for jobs/chunks that exhaust retries — instead of endlessly retrying or silently dropping, they land somewhere visible for manual inspection (corrupt audio, unsupported codec that slipped past validation, pathological input that crashes the model). Alerting on DLQ depth so it's not console findings.
Distinguish retryable vs non-retryable errors early: an AudioFormatError (bad/corrupt file) should fail fast and not retry — retrying a fundamentally broken file 3 times just wastes a worker slot. A timeout or transient infra error should retry. This distinction has to be encoded explicitly or you end up either retry-storming on bad input or giving up too early on recoverable ones.
Idempotency: jobs keyed by a client-supplied idempotency key (or content hash of the audio) so a client retrying an upload after a timeout doesn't create duplicate jobs/transcripts.

### Exposing this as an API
I'd go with an async, job-based REST API rather than a single blocking call, for the same reasons as the concurrency section:

POST /v1/transcriptions
  multipart upload or { "audio_url": "s3://..." } for pre-uploaded files
  -> 202 { "job_id": "...", "status": "queued" }

GET /v1/transcriptions/{job_id}
  -> { "status": "processing" | "succeeded" | "failed",
       "segments": [...],       # present once succeeded
       "text": "...",
       "duration_seconds": ...,
       "error": "..."           # present if failed
     }

DELETE /v1/transcriptions/{job_id}
  -> deletes stored audio/transcript per retention policy