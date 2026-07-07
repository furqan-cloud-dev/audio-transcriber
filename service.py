"""
service.py

Thin HTTP wrapper around pipeline.transcribe_file so the pipeline can be
called as a service instead of a CLI script.

    POST /transcribe   (multipart file upload)  -> JSON transcript
    GET  /health

Run:
    uvicorn service:app --reload

Note: for a real production deployment, a synchronous request/response
model like this only makes sense for short-ish audio. For long files you'd
want this endpoint to just enqueue the job (e.g. to Celery/SQS/Redis
queue) and return a job_id immediately, with a separate GET /jobs/{id}
endpoint to poll for the result -- otherwise you risk HTTP timeouts on
multi-minute transcription jobs. That queueing layer is intentionally
left out here to keep the example focused, but it's a one-line swap:
replace the direct transcribe_file() call with `queue.enqueue(...)`.
"""

import os
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from pipeline import transcribe_file
from audio_utils import AudioFormatError

app = FastAPI(title="Transcription Pipeline")

# In-memory default; swap for env var / config in real deployments.
BACKEND = os.environ.get("ASR_BACKEND", "mock")
MODEL_SIZE = os.environ.get("ASR_MODEL_SIZE", "small")


@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".audio"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = transcribe_file(tmp_path, backend_name=BACKEND, model_size=MODEL_SIZE)
    except AudioFormatError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.remove(tmp_path)

    return JSONResponse(result)
