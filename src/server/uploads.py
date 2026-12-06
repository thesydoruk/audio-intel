"""Stream a multipart upload straight to disk, deciding admission before the file.

FastAPI's ``UploadFile`` parameters read the whole body before the handler
runs: Starlette spools the file to a temporary file, and the handler then
copied it to a second one. Here the body is parsed as it arrives, the file part
goes to its final path in one write, and ``on_file_start`` sees the form fields
sent so far just before the first byte of the file is stored. That hook is
where a full lane answers ``503``, without the client uploading the file first.
``MAX_UPLOAD_MB`` caps the file; past it the answer is ``413``.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path

import anyio.to_thread
from fastapi import HTTPException

try:
    import python_multipart as multipart
    from python_multipart.multipart import parse_options_header
except ModuleNotFoundError:  # pragma: no cover - python-multipart < 0.0.13
    import multipart  # type: ignore[no-redef]
    from multipart.multipart import parse_options_header  # type: ignore[no-redef]

# Flush file data to disk in blocks of this size, from a worker thread.
WRITE_BLOCK = 1024 * 1024
# Plain (non-file) form fields: how many, and how large each may be.
MAX_FIELDS = 64
MAX_FIELD_BYTES = 1024 * 1024


@dataclass
class Upload:
    """A parsed request: its text fields and the one stored file."""

    fields: dict[str, str] = field(default_factory=dict)
    path: str | None = None
    filename: str | None = None
    size: int = 0

    def discard(self) -> None:
        if self.path and os.path.exists(self.path):
            os.unlink(self.path)


def check_content_length(headers, max_bytes: int) -> None:
    """``413`` before reading anything when the declared body is already too large."""
    if max_bytes <= 0:
        return
    raw = headers.get("content-length")
    if raw and raw.isdigit() and int(raw) > max_bytes + MAX_FIELDS * 4096:
        raise HTTPException(status_code=413, detail=_too_large(max_bytes))


def _too_large(max_bytes: int) -> str:
    return f"file larger than MAX_UPLOAD_MB={max_bytes // (1024 * 1024)}"


class _Events:
    """Collects parser callbacks in order; the async loop acts on them after each chunk."""

    def __init__(self, charset: str) -> None:
        self.charset = charset
        self.queue: list[tuple] = []
        self._header_name = b""
        self._header_value = b""
        self._disposition = b""
        self._name = ""
        self._is_file = False
        self._data = bytearray()
        self.fields = 0

    def callbacks(self) -> dict:
        return {
            "on_part_begin": self.on_part_begin,
            "on_part_data": self.on_part_data,
            "on_part_end": self.on_part_end,
            "on_header_field": self.on_header_field,
            "on_header_value": self.on_header_value,
            "on_header_end": self.on_header_end,
            "on_headers_finished": self.on_headers_finished,
        }

    def on_part_begin(self) -> None:
        self._disposition = b""
        self._name = ""
        self._is_file = False
        self._data = bytearray()

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_name += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]

    def on_header_end(self) -> None:
        if self._header_name.lower() == b"content-disposition":
            self._disposition = self._header_value
        self._header_name = b""
        self._header_value = b""

    def on_headers_finished(self) -> None:
        _, options = parse_options_header(self._disposition)
        if b"name" not in options:
            raise HTTPException(400, 'multipart part without a Content-Disposition "name"')
        self._name = options[b"name"].decode(self.charset, errors="replace")
        if b"filename" in options:
            self._is_file = True
            filename = options[b"filename"].decode(self.charset, errors="replace")
            self.queue.append(("file_start", self._name, filename))
        else:
            self.fields += 1
            if self.fields > MAX_FIELDS:
                raise HTTPException(400, f"more than {MAX_FIELDS} form fields")

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._is_file:
            self.queue.append(("file_data", self._name, data[start:end]))
            return
        if len(self._data) + (end - start) > MAX_FIELD_BYTES:
            raise HTTPException(400, f"form field {self._name!r} larger than 1 MiB")
        self._data += data[start:end]

    def on_part_end(self) -> None:
        if self._is_file:
            self.queue.append(("file_end", self._name, None))
        else:
            value = bytes(self._data).decode(self.charset, errors="replace")
            self.queue.append(("field", self._name, value))


async def receive_upload(
    stream: AsyncIterator[bytes],
    content_type: str,
    *,
    file_field: str,
    spool_dir: str | Path | None,
    max_bytes: int,
    on_file_start: Callable[[dict[str, str]], None] | None = None,
) -> Upload:
    """Parse ``stream`` as ``multipart/form-data`` into fields and one file on disk.

    ``on_file_start`` runs with the fields received so far when the part named
    ``file_field`` begins; whatever it raises aborts the request before any of
    the file is stored. File parts under other names are read and dropped.
    The caller owns ``Upload.path`` afterwards; on error the file is removed.
    """
    disposition, params = parse_options_header(content_type or "")
    if disposition != b"multipart/form-data" or b"boundary" not in params:
        raise HTTPException(400, "expected a multipart/form-data body with a file")
    charset = params.get(b"charset", b"utf-8").decode("latin-1")
    events = _Events(charset)
    parser = multipart.MultipartParser(params[b"boundary"], events.callbacks())

    upload = Upload()
    handle = None
    target = False  # inside the part named ``file_field``
    pending: list[bytes] = []
    pending_bytes = 0

    async def flush() -> None:
        nonlocal pending, pending_bytes
        if handle is not None and pending:
            block = b"".join(pending)
            pending, pending_bytes = [], 0
            await anyio.to_thread.run_sync(handle.write, block)

    try:
        async for chunk in stream:
            try:
                parser.write(chunk)
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 — python-multipart's parse errors
                raise HTTPException(400, f"malformed multipart body: {exc}") from exc
            queue, events.queue = events.queue, []
            for kind, name, payload in queue:
                if kind == "field":
                    upload.fields[name] = payload
                elif kind == "file_start":
                    if name != file_field:
                        continue
                    if upload.path is not None:
                        raise HTTPException(400, f"more than one {file_field!r} part")
                    if on_file_start is not None:
                        on_file_start(dict(upload.fields))
                    suffix = os.path.splitext(payload or "")[1][:16] or ".bin"
                    fd, path = await anyio.to_thread.run_sync(
                        lambda s=suffix: tempfile.mkstemp(suffix=s, dir=spool_dir)
                    )
                    upload.path, upload.filename = path, payload
                    handle = os.fdopen(fd, "wb")
                    target = True
                elif kind == "file_data" and target and name == file_field:
                    upload.size += len(payload)
                    if 0 < max_bytes < upload.size:
                        raise HTTPException(status_code=413, detail=_too_large(max_bytes))
                    pending.append(payload)
                    pending_bytes += len(payload)
                    if pending_bytes >= WRITE_BLOCK:
                        await flush()
                elif kind == "file_end" and target and name == file_field:
                    await flush()
                    target = False
        parser.finalize()
        await flush()
    except BaseException:
        if handle is not None:
            handle.close()
        upload.discard()
        raise
    if handle is not None:
        await anyio.to_thread.run_sync(handle.close)
    return upload


def parse_flag(raw: str | None) -> bool | None:
    """A form boolean as FastAPI reads it; ``None`` when absent or unreadable."""
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off", ""}:
        return False
    return None


def clear_spool_dir(path: str | Path) -> int:
    """Create the upload spool directory and drop what a previous run left in it."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    removed = 0
    for entry in root.iterdir():
        if entry.is_file():
            entry.unlink(missing_ok=True)
            removed += 1
    return removed
