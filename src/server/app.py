"""FastAPI app exposing an OpenAI-compatible transcription endpoint.

Endpoints:
  - ``POST /v1/audio/transcriptions`` (multipart) → verbose JSON
  - ``POST /v1/speakers/embed`` (multipart) → speaker vectors for known time spans
  - ``GET /health`` → liveness

The response keeps the OpenAI ``language`` string (first detected language, for
client compatibility) and adds ``languages`` (distinct, in order of appearance).
``segments`` is a single timeline carrying both speech and non-speech sounds,
discriminated by ``kind``:
  - ``"speech"`` → ``text``, ``confidence``, optional per-chunk ``language``,
    optional ``speaker_id`` when diarization is enabled.
  - ``"sound"``  → AudioSet ``label`` (English), ``index`` among the 447 strong-label
    classes of the BEATs model, ``score`` and
    ``prompt_relevant`` (whether it should be fed to downstream LLMs).

Per-request form flags (default ``false``): ``align``, ``diarize``, ``sound_events``.
Server-side ``WORD_ALIGN_ENABLED``, ``SPEAKERS_ENABLED``, and ``SOUND_EVENTS_ENABLED`` must
also be on for the corresponding stage to run.

Top-level ``speakers`` roster (when diarization ran): ``id``, ``speech_seconds``,
``segment_count``, and — when enough speech — ``embedding`` (L2-normalized) with
``embedding_model``. Vectors from different models are not comparable.

Models load in the lifespan handler, so importing this module is cheap and the
server only accepts connections once Whisper and VAD are in memory.

Built to hold many connections at once while the GPU works through a few:

- Requests beyond ``MAX_CONCURRENT_REQUESTS`` wait in line on the event loop
  (:mod:`audio_intel.server.admission`), not in a parked server thread; past
  ``MAX_QUEUED_REQUESTS`` they get ``503`` at once. A queued request whose
  client disconnects leaves the line instead of running for nobody.
- Uploads stream to disk in one write (:mod:`audio_intel.server.uploads`), and
  the lane is checked when the file part begins, so a full lane answers ``503``
  before the file is sent. ``MAX_UPLOAD_MB`` caps the file (``413``).
- Job endpoints touch SQLite and the disk, so they run in worker threads and
  never block the event loop that ``/health`` and every other route share.
  ``GET /v1/jobs/{id}`` sends an ``ETag``; a poll with ``If-None-Match`` gets
  ``304`` until the job changes.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio.to_thread
from audio_intel.config import load_config
from audio_intel.jobs.lane import BatchBusyError
from audio_intel.jobs.service import JobService
from audio_intel.server.admission import Admission, ClientGone, Ticket
from audio_intel.server.forms import (
    EmbedForm,
    TranscriptionForm,
    multipart_openapi,
    validate_form,
)
from audio_intel.server.health import build_health_body, gpu_snapshot
from audio_intel.server.transcription import (
    build_aed_overrides,
    build_transcription_body,
    normalize_language,
    parse_speaker_spans,
)
from audio_intel.server.uploads import (
    Upload,
    check_content_length,
    clear_spool_dir,
    parse_flag,
    receive_upload,
)
from audio_intel.transcribe.service import ServiceBusyError, Transcriber
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.requests import ClientDisconnect

cfg = load_config()
logging.basicConfig(
    level=getattr(logging, cfg.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("audio-intel")

try:
    VERSION = importlib.metadata.version("audio-intel")
except importlib.metadata.PackageNotFoundError:  # running from a bare source tree
    VERSION = "0+unknown"

_MAX_UPLOAD_BYTES = cfg.max_upload_mb * 1024 * 1024

# nginx's code for "client closed the request": logged, never actually received.
_CLIENT_CLOSED = 499


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Blocking routes (job polls, downloads) share this pool; queued transcriptions
    # no longer park in it, so its size only bounds those short calls.
    anyio.to_thread.current_default_thread_limiter().total_tokens = cfg.http_threads
    left = clear_spool_dir(cfg.upload_dir)
    if left:
        log.info("Removed %d upload(s) a previous run left in %s", left, cfg.upload_dir)
    app.state.admission = Admission(
        concurrent=cfg.max_concurrent_requests, queue_max=cfg.max_queued_requests
    )
    app.state.transcriber = Transcriber(cfg)
    app.state.jobs = JobService(cfg, app.state.transcriber) if cfg.separate_enabled else None
    try:
        yield
    finally:
        if app.state.jobs is not None:
            app.state.jobs.close()
        app.state.transcriber.close()


app = FastAPI(title="audio-intel", version=VERSION, lifespan=lifespan)


def _transcriber(request: Request) -> Transcriber:
    return request.app.state.transcriber


def _jobs(request: Request) -> JobService:
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is None:
        raise HTTPException(status_code=404, detail="SEPARATE_ENABLED=0: no job lane")
    return jobs


def _admission(request: Request) -> Admission:
    return request.app.state.admission


def _busy(exc: Exception) -> HTTPException:
    log.warning("Rejecting request: %s", exc)
    return HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "30"})


def _disconnect_watch(request: Request):
    """A coroutine factory that returns once the client has gone away.

    Only valid after the body has been read: from then on the next ASGI message
    is ``http.disconnect``. When the server cannot tell, it waits forever.
    """

    async def wait() -> None:
        try:
            while True:
                message = await request.receive()
                if message["type"] == "http.disconnect":
                    return
        except Exception:  # noqa: BLE001 — no signal is not a disconnect
            await asyncio.Event().wait()

    return wait


def _json_bytes(body: Any) -> bytes:
    """What ``JSONResponse`` would send; built in the worker thread, off the event loop."""
    return json.dumps(
        body, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")
    ).encode("utf-8")


async def _discard(upload: Upload | None) -> None:
    if upload is not None and upload.path:
        await anyio.to_thread.run_sync(upload.discard)


async def _run_ticket(request: Request, ticket: Ticket, work) -> Any:
    """Wait in line and run ``work``; ``499`` if the client leaves while waiting."""
    try:
        return await ticket.run(work, disconnected=_disconnect_watch(request))
    except ClientGone:
        log.info("Client left while its request waited in line; dropped it")
        return Response(status_code=_CLIENT_CLOSED)
    except ServiceBusyError as exc:
        raise _busy(exc) from exc


@app.get("/health")
async def health(request: Request) -> dict:
    """Liveness probe used by the docker healthcheck, plus what the process holds.

    Async on purpose: it must answer even while every worker thread of the
    server is busy with (or waiting on) a transcription. Beyond the flags, the
    body reports resident model groups, request lanes, GPU tokens and VRAM so
    an outside scheduler can see what this instance is doing.
    """
    body = build_health_body(
        version=VERSION,
        cfg=cfg,
        service=getattr(request.app.state, "transcriber", None),
        gpu=gpu_snapshot(),
    )
    admission = getattr(request.app.state, "admission", None)
    if admission is not None:
        body["requests"] = admission.snapshot()
    jobs = getattr(request.app.state, "jobs", None)
    if jobs is not None:
        # The lane's lock is held only for list edits, never across a job.
        body.update(jobs.snapshot())
    return body


@app.post("/v1/audio/transcriptions", openapi_extra=multipart_openapi(TranscriptionForm))
async def transcribe(request: Request):
    """Transcribe an uploaded audio/video file (multipart: ``file`` plus form fields).

    The request takes its place in line when the file part begins: with the
    interactive lane full the answer is ``503`` before the file is uploaded.
    Clients that send ``separate`` before ``file`` are checked against the lane
    they asked for; without it, a full interactive lane still reads the body
    when the batch lane has room, since ``separate=true`` may follow the file.

    With ``separate=true`` the file becomes a separation job instead: the
    answer is ``202`` with the job id, and ``GET /v1/jobs/{id}`` has the
    transcript per speaker track plus the tracks once it is done.
    """
    check_content_length(request.headers, _MAX_UPLOAD_BYTES)
    admission = _admission(request)
    jobs = getattr(request.app.state, "jobs", None)
    if not admission.has_room() and (jobs is None or not jobs.has_room()):
        # No lane could take it, whatever the form says: answer before reading a
        # byte, so a client that sent ``Expect: 100-continue`` never uploads.
        raise _busy(ServiceBusyError(f"line full (MAX_QUEUED_REQUESTS={cfg.max_queued_requests})"))
    held: dict[str, Ticket] = {}

    def on_file_start(fields: dict[str, str]) -> None:
        separate = parse_flag(fields.get("separate"))
        if separate:
            if jobs is None:
                raise HTTPException(status_code=404, detail="SEPARATE_ENABLED=0: no job lane")
            if not jobs.has_room():
                raise _busy(BatchBusyError(f"BATCH_QUEUE_MAX={cfg.batch_queue_max} reached"))
            return
        try:
            held["ticket"] = admission.reserve()
        except ServiceBusyError as exc:
            if separate is None and jobs is not None and jobs.has_room():
                return  # may still turn out to be a job; decided after the body
            raise _busy(exc) from exc

    upload: Upload | None = None
    try:
        upload = await receive_upload(
            request.stream(),
            request.headers.get("content-type", ""),
            file_field="file",
            spool_dir=cfg.upload_dir,
            max_bytes=_MAX_UPLOAD_BYTES,
            on_file_start=on_file_start,
        )
        form: TranscriptionForm = validate_form(
            TranscriptionForm, upload.fields, has_file=upload.path is not None
        )
        try:
            forced = normalize_language(form.language)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        filename = upload.filename or "upload"

        if form.separate:
            if "ticket" in held:
                held.pop("ticket").release()
            jobs = _jobs(request)
            params = {"language": forced, "align": form.align, "sound_events": form.sound_events}
            try:
                job = await anyio.to_thread.run_sync(
                    jobs.submit_separation, upload.path, filename, params
                )
            except BatchBusyError as exc:
                raise _busy(exc) from exc
            log.info("Separation job %s queued: %s", job.id, filename)
            return JSONResponse(
                {"id": job.id, "status": job.status, "url": f"/v1/jobs/{job.id}"},
                status_code=202,
                headers={"Location": f"/v1/jobs/{job.id}"},
            )

        if "ticket" not in held:
            try:
                held["ticket"] = admission.reserve()
            except ServiceBusyError as exc:
                raise _busy(exc) from exc
        aed_overrides = build_aed_overrides(
            aed_min_score=form.aed_min_score,
            aed_top_k=form.aed_top_k,
            aed_merge_gap_s=form.aed_merge_gap_s,
            aed_min_duration_s=form.aed_min_duration_s,
            aed_exclude_speech=form.aed_exclude_speech,
            aed_smooth_s=form.aed_smooth_s,
        )
        log.info(
            "Transcription request: %s (%.1f KB, language=%s, align=%s, "
            "diarize=%s, sound_events=%s, aed_debug_top_n=%d)",
            filename,
            upload.size / 1024,
            forced or "auto",
            form.align,
            form.diarize,
            form.sound_events,
            form.aed_debug_top_n,
        )
        path = upload.path
        as_text = form.response_format == "text"

        def work() -> Response:
            result = _transcriber(request).transcribe(
                path,
                override_language=forced,
                align=form.align,
                diarize=form.diarize,
                sound_events=form.sound_events,
                aed_overrides=aed_overrides,
                aed_debug_top_n=form.aed_debug_top_n,
            )
            log.info(
                "Transcription response: %.1fs, %d segments, languages=%s, "
                "speakers=%d, align_failed=%s",
                result["duration"],
                len(result["segments"]),
                result["languages"],
                len(result.get("speakers") or []),
                result.get("alignment_failed"),
            )
            if as_text:
                return PlainTextResponse(result["text"])
            return Response(
                _json_bytes(build_transcription_body(result)), media_type="application/json"
            )

        return await _run_ticket(request, held["ticket"], work)
    except ClientDisconnect:
        log.info("Client left during the upload")
        return Response(status_code=_CLIENT_CLOSED)
    finally:
        if "ticket" in held:
            held["ticket"].release()
        await _discard(upload)


@app.post("/v1/speakers/embed", openapi_extra=multipart_openapi(EmbedForm))
async def embed_speakers(request: Request):
    """Embed speakers from known time spans, skipping ASR and diarization.

    ``speakers`` is JSON ``{"<id>": [[start_s, end_s], ...], ...}``. Each roster row
    returns ``embedding`` (``null`` below ``min_speech_s``) from the first
    ``max_clip_s`` seconds of its spans — the same clip rule transcription uses.
    Waits in the same line as transcriptions.
    """
    if not cfg.diarization_enabled:
        raise HTTPException(status_code=503, detail="SPEAKERS_ENABLED=0")
    check_content_length(request.headers, _MAX_UPLOAD_BYTES)
    admission = _admission(request)
    if not admission.has_room():
        raise _busy(ServiceBusyError(f"line full (MAX_QUEUED_REQUESTS={cfg.max_queued_requests})"))
    held: dict[str, Ticket] = {}

    def on_file_start(_fields: dict[str, str]) -> None:
        try:
            held["ticket"] = admission.reserve()
        except ServiceBusyError as exc:
            raise _busy(exc) from exc

    upload: Upload | None = None
    try:
        upload = await receive_upload(
            request.stream(),
            request.headers.get("content-type", ""),
            file_field="file",
            spool_dir=cfg.upload_dir,
            max_bytes=_MAX_UPLOAD_BYTES,
            on_file_start=on_file_start,
        )
        form: EmbedForm = validate_form(EmbedForm, upload.fields, has_file=upload.path is not None)
        try:
            spans_by_speaker = parse_speaker_spans(form.speakers)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        path = upload.path
        filename = upload.filename or "upload"

        def work() -> Response:
            result = _transcriber(request).embed_speakers(
                path,
                spans_by_speaker,
                min_speech_s=form.min_speech_s,
                max_clip_s=form.max_clip_s,
            )
            log.info(
                "Speaker embed response: %s, %d/%d speakers embedded",
                filename,
                sum(1 for row in result["speakers"] if row["embedding"]),
                len(result["speakers"]),
            )
            return Response(_json_bytes(result), media_type="application/json")

        return await _run_ticket(request, held["ticket"], work)
    except ClientDisconnect:
        log.info("Client left during the upload")
        return Response(status_code=_CLIENT_CLOSED)
    finally:
        if "ticket" in held:
            held["ticket"].release()
        await _discard(upload)


# The job routes are plain ``def``: FastAPI runs them in worker threads, because
# SQLite reads, result files and job-directory deletes block.


@app.get("/v1/jobs")
def list_jobs(request: Request, limit: int = 50) -> dict:
    return {"jobs": _jobs(request).list(max(1, min(limit, 500)))}


@app.get("/v1/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> Response:
    """State, stage and progress of a job; its result once ``status`` is ``done``.

    Sends an ``ETag``; with ``If-None-Match`` naming it the answer is ``304``
    and no body until the job changes, so polling costs next to nothing.
    """
    rendered = _jobs(request).render(job_id, request.headers.get("if-none-match"))
    if rendered is None:
        raise HTTPException(status_code=404, detail="no such job")
    body, etag = rendered
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if body is None:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="application/json", headers=headers)


@app.get("/v1/jobs/{job_id}/files/{name}")
def get_job_file(request: Request, job_id: str, name: str):
    """One output file of a finished job, by the name ``result.tracks`` lists."""
    path = _jobs(request).file_path(job_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail="no such file")
    return FileResponse(path, filename=name)


@app.delete("/v1/jobs/{job_id}")
def delete_job(request: Request, job_id: str) -> dict:
    """Cancel a queued or running job, or remove a finished one and its files."""
    if not _jobs(request).cancel_or_delete(job_id):
        raise HTTPException(status_code=404, detail="no such job")
    return {"id": job_id, "deleted": True}


if __name__ == "__main__":
    from audio_intel.server.__main__ import main

    main([])
