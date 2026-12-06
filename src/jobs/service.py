"""What the HTTP layer talks to: submit, poll, download, cancel, and the janitor.

Everything here blocks (SQLite, the file system), so the HTTP layer calls it
from worker threads, never from the event loop. The janitor runs on its own
thread: deleting expired job directories can take seconds and must not land in
whichever request happened to come in after the TTL ran out.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from audio_intel.jobs.lane import BatchBusyError, BatchLane
from audio_intel.jobs.separate_job import JobCancelled, run_separation_job
from audio_intel.jobs.store import JobStore
from audio_intel.separate.cache.store import CacheStore

log = logging.getLogger("audio-intel")

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")

# How often the janitor looks for expired jobs and stale cache entries.
PURGE_INTERVAL_S = 60.0


class JobService:
    def __init__(self, cfg: Any, transcriber: Any, *, clock=time.time) -> None:
        self.cfg = cfg
        self.transcriber = transcriber
        self._clock = clock
        self._ttl_s = cfg.jobs_result_ttl_h * 3600.0
        self.store = JobStore(cfg.jobs_dir, result_ttl_s=self._ttl_s, clock=clock)
        # The pipeline's stage cache (separation stems, diarization) lives next to the jobs
        # and is pruned on the same TTL, counted from the entry's last use.
        self.cache = CacheStore(Path(cfg.jobs_dir) / "cache")
        self.lane = BatchLane(
            workers=cfg.batch_concurrent_jobs, queue_max=cfg.batch_queue_max, run=self._run
        )
        self._purge_lock = threading.Lock()
        self._last_purge = 0.0
        self._janitor_stop = threading.Event()
        self._janitor = threading.Thread(
            target=self._janitor_loop, name="jobs-janitor", daemon=True
        )
        self.lane.start()
        self._janitor.start()
        log.info(
            "Batch lane started (workers=%d, queue=%d, jobs in %s, results kept %.0fh)",
            self.lane.workers,
            self.lane.queue_max,
            self.store.root,
            cfg.jobs_result_ttl_h,
        )

    def close(self) -> None:
        self._janitor_stop.set()
        self._janitor.join(timeout=5)
        self.lane.stop()
        self.store.close()

    def has_room(self) -> bool:
        """Whether a separation job would be queued right now (checked before an upload)."""
        return self.lane.has_room()

    # ---------------------------------------------------------------- submit
    def submit_separation(self, upload_path: str | Path, filename: str, params: dict) -> Any:
        """Move an uploaded file into a new job and queue it; raises BatchBusyError."""
        suffix = Path(filename or "").suffix.lower() or Path(str(upload_path)).suffix or ".bin"
        if not _SAFE_NAME.match(suffix.lstrip(".") or "bin"):
            suffix = ".bin"
        job = self.store.create(
            "separate", {**params, "input_file": f"input{suffix}"}, filename or "upload"
        )
        try:
            shutil.move(str(upload_path), self.store.job_dir(job.id) / f"input{suffix}")
            self.lane.submit(job.id)
        except BatchBusyError:
            self.store.delete(job.id)
            raise
        except Exception:
            self.store.delete(job.id)
            raise
        return job

    def _run(self, job_id: str, cancel: threading.Event) -> None:
        job = self.store.get(job_id)
        if job is None:
            return
        self.store.mark_running(job_id)
        try:
            result = run_separation_job(
                job, store=self.store, transcriber=self.transcriber, cancel=cancel
            )
            self.store.write_result(job_id, result)
            self.store.finish(job_id, "done")
            log.info("Job %s done in %ss", job_id, result.get("elapsed_s"))
        except JobCancelled:
            self.store.finish(job_id, "cancelled")
            log.info("Job %s cancelled", job_id)
        except Exception as exc:  # noqa: BLE001 — the job's failure is reported, not raised
            log.exception("Job %s failed", job_id)
            self.store.finish(job_id, "failed", error=f"{type(exc).__name__}: {exc}"[:500])

    # ------------------------------------------------------------------ read
    def get(self, job_id: str) -> dict[str, Any] | None:
        job = self.store.get(job_id)
        if job is None:
            return None
        body = job.to_public()
        if job.status == "done":
            result = self.store.read_result(job_id)
            if result is not None:
                body["result"] = result
        return body

    def render(
        self, job_id: str, if_none_match: str | None = None
    ) -> tuple[bytes | None, str] | None:
        """``GET /v1/jobs/{id}``: JSON bytes and a weak ETag; ``None`` for an unknown job.

        The bytes are ``None`` when ``if_none_match`` already names the current
        ETag, so a client polling with it costs one row read and one ``stat``.
        The ETag covers the row and the result file's size and mtime. The stored
        result is spliced in as written instead of being parsed and serialized
        again on every poll.
        """
        job = self.store.get(job_id)
        if job is None:
            return None
        public = json.dumps(job.to_public(), ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha1(public.encode("utf-8"))
        result_path = self.store.result_path(job_id) if job.status == "done" else None
        if result_path is not None:
            try:
                st = result_path.stat()
                digest.update(f"|{st.st_size}|{st.st_mtime_ns}".encode())
            except FileNotFoundError:
                result_path = None
        etag = f'W/"{digest.hexdigest()[:20]}"'
        if if_none_match is not None and etag in {t.strip() for t in if_none_match.split(",")}:
            return None, etag
        body = public.encode("utf-8")
        raw = self.store.read_result_bytes(job_id) if result_path is not None else None
        if raw is not None:
            body = body[:-1] + b',"result":' + raw.strip() + b"}"
        return body, etag

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return [job.to_public() for job in self.store.list(limit)]

    def file_path(self, job_id: str, name: str) -> Path | None:
        """A file of a finished job's output directory, by its bare name."""
        if not _SAFE_NAME.match(name) or name.startswith("."):
            return None
        job = self.store.get(job_id)
        if job is None or job.status != "done":
            return None
        path = self.store.output_dir(job_id) / name
        return path if path.is_file() else None

    # -------------------------------------------------------------- cancel
    def cancel_or_delete(self, job_id: str) -> bool:
        """Stop a queued or running job; remove a finished one. False when unknown."""
        job = self.store.get(job_id)
        if job is None:
            return False
        where = self.lane.cancel(job_id)
        if where == "queued":
            self.store.finish(job_id, "cancelled")
            self.store.delete(job_id)
            return True
        if where == "running":
            return True  # the worker marks it cancelled at the next stage boundary
        self.store.delete(job_id)
        return True

    # -------------------------------------------------------------- janitor
    def _janitor_loop(self) -> None:
        while not self._janitor_stop.wait(PURGE_INTERVAL_S):
            try:
                self.purge()
            except Exception:  # noqa: BLE001 — a failed sweep is retried on the next tick
                log.exception("Job janitor sweep failed")

    def purge(self, now: float | None = None) -> list[str]:
        now = self._clock() if now is None else now
        with self._purge_lock:
            if now - self._last_purge < 60 and now >= self._last_purge:
                return []
            self._last_purge = now
        ids = self.store.purge_expired(now)
        if ids:
            log.info("Purged %d expired job(s)", len(ids))
        pruned = self.cache.prune(self._ttl_s, now)
        if pruned:
            log.info("Pruned %d stage-cache file(s) unused for %.0fh", pruned, self._ttl_s / 3600)
        return ids

    def snapshot(self) -> dict[str, Any]:
        return {"batch": {**self.lane.snapshot(), "jobs": self.store.counts()}}
